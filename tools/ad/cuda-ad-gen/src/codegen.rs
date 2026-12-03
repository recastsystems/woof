// SPDX-License-Identifier: Apache-2.0
// Tangent-linear (_tl.cu) and reverse-mode (_ad.cu) CUDA source generator.
use crate::lexer::{TokKind, Token};
use crate::parser::{
    find_matching, is_passive_math_helper_name, ArgRole, Param, ParsedUnit, TopItem,
};
use std::collections::{BTreeSet, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdMode {
    TangentLinear,
    Reverse,
}

fn sanitize_ident(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out.as_bytes()[0].is_ascii_digit() {
        out.insert(0, '_');
    }
    out
}

/// A passive parameter as written, with a non-builtin scalar typedef name qualified by the
/// generated file's detail namespace (where the forward preamble, typedef included, is emitted).
fn render_param_type_qualified(toks: &[Token], start: usize, end: usize, scalar_type: &str,
                               detail_ns: &str) -> String {
    let builtin = matches!(scalar_type, "float" | "double");
    let mut s = String::new();
    for t in &toks[start..end] {
        if !builtin && t.is_ident(scalar_type) {
            s.push_str(detail_ns);
            s.push_str("::");
        }
        s.push_str(&t.text);
    }
    s
}

fn render_tokens_raw(toks: &[Token], start: usize, end: usize) -> String {
    let mut s = String::new();
    for t in &toks[start..end] {
        s.push_str(&t.text);
    }
    s
}

fn next_code_in(toks: &[Token], mut i: usize, end: usize) -> Option<usize> {
    while i < end {
        if toks[i].is_code() {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Try to rewrite a single-instruction PTX IEEE-RN `asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));`
/// into an active `ad::__fadd_rn(a, b)` call. Returns `Some((replacement, next_idx))`.
fn try_rewrite_rn_asm(toks: &[Token], i: usize, end: usize) -> Option<(String, usize)> {
    if !toks[i].is_ident("asm") && !toks[i].is_ident("__asm__") {
        return None;
    }
    let mut j = next_code_in(toks, i + 1, end)?;
    if toks[j].is_ident("volatile") || toks[j].is_ident("__volatile__") {
        j = next_code_in(toks, j + 1, end)?;
    }
    if !toks[j].is_punct("(") {
        return None;
    }
    let close = find_matching(toks, j, "(", ")")?;
    if close >= end {
        return None;
    }
    let semi = next_code_in(toks, close + 1, end)?;
    if !toks[semi].is_punct(";") {
        return None;
    }
    let inner = render_tokens_raw(toks, j + 1, close);
    let op_fn = if inner.contains("add.rn.f32") {
        "ad::__fadd_rn"
    } else if inner.contains("sub.rn.f32") {
        "ad::__fsub_rn"
    } else if inner.contains("mul.rn.f32") {
        "ad::__fmul_rn"
    } else if inner.contains("div.rn.f32") {
        "ad::__fdiv_rn"
    } else if inner.contains("fma.rn.f32") {
        "ad::__fmaf_rn"
    } else if inner.contains("sqrt.rn.f32") {
        "ad::__fsqrt_rn"
    } else if inner.contains("add.rn.f64") {
        "ad::__dadd_rn"
    } else if inner.contains("sub.rn.f64") {
        "ad::__dsub_rn"
    } else if inner.contains("mul.rn.f64") {
        "ad::__dmul_rn"
    } else if inner.contains("div.rn.f64") {
        "ad::__ddiv_rn"
    } else if inner.contains("fma.rn.f64") {
        "ad::__fma_rn"
    } else if inner.contains("sqrt.rn.f64") {
        "ad::__dsqrt_rn"
    } else if inner.contains("setp.gt.f32") || inner.contains("setp.lt.f32") || inner.contains("setp.ge.f32") || inner.contains("setp.le.f32") {
        let cmp = if inner.contains("setp.gt.f32") {
            ">"
        } else if inner.contains("setp.lt.f32") {
            "<"
        } else if inner.contains("setp.ge.f32") {
            ">="
        } else {
            "<="
        };
        let mut operands: Vec<String> = Vec::new();
        let mut k = j + 1;
        let mut saw_colon = false;
        while k < close {
            if toks[k].is_punct(":") { saw_colon = true; k += 1; continue; }
            if saw_colon && toks[k].is_punct("(") {
                if let Some(c2) = find_matching(toks, k, "(", ")") {
                    operands.push(render_tokens_raw(toks, k + 1, c2).trim().to_string());
                    k = c2 + 1;
                    continue;
                }
            }
            k += 1;
        }
        if operands.len() == 3 {
            return Some((format!("{} = ({} {} {}) ? 1u : 0u;", operands[0], operands[1], cmp, operands[2]), semi + 1));
        }
        return None;
    } else {
        return None;
    };

    // Extract parenthesised operand expressions after the first `:`
    let mut operands: Vec<String> = Vec::new();
    let mut k = j + 1;
    let mut saw_colon = false;
    while k < close {
        if toks[k].is_punct(":") {
            saw_colon = true;
            k += 1;
            continue;
        }
        if saw_colon && toks[k].is_punct("(") {
            if let Some(c2) = find_matching(toks, k, "(", ")") {
                operands.push(render_tokens_raw(toks, k + 1, c2).trim().to_string());
                k = c2 + 1;
                continue;
            }
        }
        k += 1;
    }
    if operands.len() == 3 && !op_fn.contains("fma") && !op_fn.contains("sqrt") {
        return Some((
            format!("{} = {}({}, {});", operands[0], op_fn, operands[1], operands[2]),
            semi + 1,
        ));
    }
    if operands.len() == 4 && op_fn.contains("fma") {
        return Some((
            format!(
                "{} = {}({}, {}, {});",
                operands[0], op_fn, operands[1], operands[2], operands[3]
            ),
            semi + 1,
        ));
    }
    if operands.len() == 2 && op_fn.contains("sqrt") {
        return Some((
            format!("{} = {}({});", operands[0], op_fn, operands[1]),
            semi + 1,
        ));
    }
    None
}

/// Try to rewrite a local active pointer or reference alias declaration in a kernel body,
/// e.g. `const real *s = sc + off;` -> `auto s = sc + off;` or `real& CWM = cwm[p];` -> `auto CWM = cwm[p];`
/// ONLY when the RHS references one of the kernel's active pointer view names.
fn try_rewrite_local_active_alias(
    toks: &[Token],
    i: usize,
    end: usize,
    scalar_type: &str,
    extra_scalar: Option<&str>,
    active_ptr_names: &mut HashSet<String>,
    active_ptr_roles: &mut std::collections::HashMap<String, &'static str>,
) -> Option<(String, usize)> {
    if active_ptr_names.is_empty() {
        return None;
    }
    // Check starting at `const` or `scalar_type` (or `extra_scalar`)
    let mut cur = i;
    if toks[cur].is_ident("const") {
        cur = next_code_in(toks, cur + 1, end)?;
    }
    let is_sc = toks[cur].is_ident(scalar_type) || extra_scalar.map(|e| toks[cur].is_ident(e)).unwrap_or(false);
    if !is_sc {
        return None;
    }
    // Must be at statement start (or after `;`, `{`, `}`)
    let mut prev = i;
    let mut at_stmt = true;
    while prev > 0 {
        prev -= 1;
        if toks[prev].is_code() {
            at_stmt = toks[prev].is_punct(";")
                || toks[prev].is_punct("{")
                || toks[prev].is_punct("}")
                || (toks[prev].is_punct(")") && toks[prev].line < toks[i].line);
            break;
        }
    }
    if !at_stmt {
        return None;
    }

    let p_tok = next_code_in(toks, cur + 1, end)?;
    if !toks[p_tok].is_punct("*") && !toks[p_tok].is_punct("&") {
        return None;
    }
    let mut name_tok = next_code_in(toks, p_tok + 1, end)?;
    if toks[name_tok].is_ident("const")
        || toks[name_tok].is_ident("__restrict__")
        || toks[name_tok].is_ident("restrict")
    {
        name_tok = next_code_in(toks, name_tok + 1, end)?;
    }
    if toks[name_tok].kind != TokKind::Ident {
        return None;
    }
    let eq_tok = next_code_in(toks, name_tok + 1, end)?;
    // Case A: local pointer array `const real *arr[N] = { p0, p1, ... };`
    if toks[eq_tok].is_punct("[") && toks[p_tok].is_punct("*") {
        if let Some(cb) = find_matching(toks, eq_tok, "[", "]") {
            if let Some(eq2) = next_code_in(toks, cb + 1, end) {
                if toks[eq2].is_punct("=") {
                    if let Some(ob) = next_code_in(toks, eq2 + 1, end) {
                        if toks[ob].is_punct("{") {
                            if let Some(clb) = find_matching(toks, ob, "{", "}") {
                                for kk in (ob + 1)..clb {
                                    if toks[kk].kind == TokKind::Ident {
                                        if let Some(&view_ty) = active_ptr_roles.get(&toks[kk].text) {
                                            active_ptr_names.insert(toks[name_tok].text.clone());
                                            active_ptr_roles.insert(toks[name_tok].text.clone(), view_ty);
                                            return Some((format!("{} {}", view_ty, toks[name_tok].text), name_tok + 1));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return None;
    }
    // Helper to detect active ptr role assigned later to an uninitialized pointer variable
    let find_later_role = |vname: &str, scan_from: usize| -> Option<&'static str> {
        let mut scan = scan_from;
        while scan < end {
            if toks[scan].is_ident(vname) {
                if let Some(eqs) = next_code_in(toks, scan + 1, end) {
                    if toks[eqs].is_punct("=") {
                        let mut rk = eqs + 1;
                        while rk < end && !toks[rk].is_punct(";") {
                            if toks[rk].kind == TokKind::Ident {
                                if let Some(&view_ty) = active_ptr_roles.get(&toks[rk].text) {
                                    return Some(view_ty);
                                }
                            }
                            rk += 1;
                        }
                    }
                }
            }
            scan += 1;
        }
        None
    };

    // Case B: uninitialized local pointer `const real *b;` assigned an active ptr later
    if toks[eq_tok].is_punct(";") && toks[p_tok].is_punct("*") {
        let vname = toks[name_tok].text.clone();
        if let Some(view_ty) = find_later_role(&vname, eq_tok + 1) {
            active_ptr_names.insert(vname.clone());
            active_ptr_roles.insert(vname.clone(), view_ty);
            return Some((format!("{} {}", view_ty, vname), name_tok + 1));
        }
        return None;
    }

    // Find semicolon and depth-0 commas for single OR multi-declarator statements:
    // e.g. `const real *c1h = profiles, *c2h = profiles + nz;`
    let mut k = p_tok;
    let mut depth = 0i32;
    let mut semi = None;
    let mut commas: Vec<usize> = Vec::new();
    while k < end {
        let tk = &toks[k];
        if tk.is_code() && tk.kind == TokKind::Punct {
            match tk.text.as_str() {
                "(" | "[" | "{" => depth += 1,
                ")" | "]" | "}" => depth -= 1,
                "," if depth == 0 => commas.push(k),
                ";" if depth == 0 => {
                    semi = Some(k);
                    break;
                }
                _ => {}
            }
        }
        k += 1;
    }
    let semi_idx = semi?;

    // Single declarator with `=`: fast path (keeps golden output 100% identical!)
    if commas.is_empty() {
        if !toks[eq_tok].is_punct("=") {
            return None;
        }
        let mut rhs_role: Option<&'static str> = None;
        let mut rhs_has_active_ptr = false;
        for kk in (eq_tok + 1)..semi_idx {
            if toks[kk].kind == TokKind::Ident && active_ptr_names.contains(&toks[kk].text) {
                rhs_has_active_ptr = true;
                if let Some(&r) = active_ptr_roles.get(&toks[kk].text) {
                    rhs_role = Some(r);
                }
            }
        }
        if !rhs_has_active_ptr {
            if toks[p_tok].is_punct("*") {
                let vname = toks[name_tok].text.clone();
                if let Some(view_ty) = find_later_role(&vname, semi_idx + 1) {
                    active_ptr_names.insert(vname.clone());
                    active_ptr_roles.insert(vname.clone(), view_ty);
                    return Some((format!("{} {}", view_ty, vname), name_tok + 1));
                }
            }
            return None;
        }
        let vname = toks[name_tok].text.clone();
        if toks[p_tok].is_punct("*") {
            active_ptr_names.insert(vname.clone());
            if let Some(r) = rhs_role {
                active_ptr_roles.insert(vname.clone(), r);
            }
        }
        return Some((format!("auto {}", vname), name_tok + 1));
    }

    // Multi-declarator pointer statement
    if !toks[p_tok].is_punct("*") {
        return None;
    }
    let mut segs: Vec<(usize, usize)> = Vec::new();
    let mut s_cur = p_tok;
    for &cm in &commas {
        segs.push((s_cur, cm));
        s_cur = cm + 1;
    }
    segs.push((s_cur, semi_idx));

    let mut parsed_decls: Vec<(String, Option<(usize, usize)>)> = Vec::new();
    for &(ds, de) in &segs {
        let star = next_code_in(toks, ds, de)?;
        if !toks[star].is_punct("*") {
            return None;
        }
        let mut nt = next_code_in(toks, star + 1, de)?;
        if toks[nt].is_ident("const") || toks[nt].is_ident("__restrict__") || toks[nt].is_ident("restrict") {
            nt = next_code_in(toks, nt + 1, de)?;
        }
        if toks[nt].kind != TokKind::Ident {
            return None;
        }
        let vname = toks[nt].text.clone();
        if let Some(eq) = next_code_in(toks, nt + 1, de) {
            if toks[eq].is_punct("=") {
                parsed_decls.push((vname, Some((eq + 1, de))));
            } else {
                return None;
            }
        } else {
            parsed_decls.push((vname, None));
        }
    }

    let mut probe_names = active_ptr_names.clone();
    let mut probe_roles = active_ptr_roles.clone();
    let mut any_active = false;
    let mut decl_roles: Vec<Option<&'static str>> = Vec::new();
    for (vname, init) in &parsed_decls {
        let mut role_found: Option<&'static str> = None;
        let mut is_act = false;
        if let Some((rs, re)) = init {
            for kk in *rs..*re {
                if toks[kk].kind == TokKind::Ident && probe_names.contains(&toks[kk].text) {
                    is_act = true;
                    if let Some(&r) = probe_roles.get(&toks[kk].text) {
                        role_found = Some(r);
                    }
                }
            }
        }
        if !is_act {
            if let Some(r) = find_later_role(vname, semi_idx + 1) {
                is_act = true;
                role_found = Some(r);
            }
        }
        if is_act {
            any_active = true;
            probe_names.insert(vname.clone());
            if let Some(r) = role_found {
                probe_roles.insert(vname.clone(), r);
            }
        }
        decl_roles.push(if is_act { role_found.or(Some("auto")) } else { None });
    }
    if !any_active {
        return None;
    }

    *active_ptr_names = probe_names;
    *active_ptr_roles = probe_roles;
    let mut parts: Vec<String> = Vec::new();
    for ((vname, init), d_role) in parsed_decls.iter().zip(decl_roles.iter()) {
        match (init, d_role) {
            (Some((rs, re)), Some(_)) => {
                let rhs = render_tokens_raw(toks, *rs, *re);
                parts.push(format!("auto {} ={};", vname, rhs));
            }
            (None, Some(r)) if *r != "auto" => {
                parts.push(format!("{} {};", r, vname));
            }
            (Some((rs, re)), None) => {
                let rhs = render_tokens_raw(toks, *rs, *re);
                parts.push(format!("const ad_t* {} ={};", vname, rhs));
            }
            _ => {
                parts.push(format!("ad_t* {};", vname));
            }
        }
    }
    Some((parts.join(" "), semi_idx + 1))
}

/// Rewrites active scalar tokens inside a struct, device helper, or kernel body.
/// Keeps `static const` / `__constant__` / `constexpr` lookup tables passive.
fn rewrite_active_tokens(
    toks: &[Token],
    start: usize,
    end: usize,
    scalar_type: &str,
    active_ptr_names_in: &HashSet<String>,
    active_ptr_roles_in: &std::collections::HashMap<String, &'static str>,
    extra_scalar: Option<&str>,
    allow_widening: bool,
) -> String {
    let mut out = String::with_capacity((end - start) * 6);
    let mut local_ptr_names = active_ptr_names_in.clone();
    let mut local_ptr_roles = active_ptr_roles_in.clone();
    let mut i = start;

    while i < end {
        let t = &toks[i];

        // Preserve comments, whitespace, preprocessor directives verbatim
        if !t.is_code() {
            out.push_str(&t.text);
            i += 1;
            continue;
        }

        // `return ::tanh(x);` (the global math function, as a helper template written for any T calls it):
        // drop the global qualifier, so `using namespace ad` supplies the active overload when the argument is
        // active; a primitive argument still resolves to the same global function.
        if t.is_punct("::") {
            const MATH: &[&str] = &["sqrt", "cbrt", "exp", "exp2", "expm1", "log", "log10", "log2", "log1p", "pow",
                "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "atanh", "erf", "erfc",
                "fabs", "floor", "ceil", "round", "trunc", "fmin", "fmax", "hypot"];
            const KEYWORDS: &[&str] = &["return", "else", "do", "case", "throw", "co_return"];
            let prev = (start..i).rev().find(|&q| toks[q].is_code());
            let qualified = prev.map_or(false, |q| {
                (toks[q].kind == TokKind::Ident && !KEYWORDS.contains(&toks[q].text.as_str())) || toks[q].is_punct(">")
            });
            let n1 = next_code_in(toks, i + 1, end);
            let n2 = n1.and_then(|q| next_code_in(toks, q + 1, end));
            if !qualified
                && n1.map_or(false, |q| toks[q].kind == TokKind::Ident && MATH.contains(&toks[q].text.as_str()))
                && n2.map_or(false, |q| toks[q].is_punct("("))
            {
                i += 1;
                continue;
            }
        }

        // Rewrite single-instruction PTX RN `asm("add.rn.f32 ...")` statements
        if t.is_ident("asm") || t.is_ident("__asm__") {
            if let Some((repl, next_i)) = try_rewrite_rn_asm(toks, i, end) {
                out.push_str(&repl);
                i = next_i;
                continue;
            }
        }

        // Rewrite per-thread `__shared__ <scalar_type>` -> `__shared__ ad_shared_t`
        if t.is_ident("__shared__") {
            if let Some(n1) = next_code_in(toks, i + 1, end) {
                if toks[n1].is_ident(scalar_type) {
                    out.push_str(&render_tokens_raw(toks, i, n1));
                    out.push_str("ad_shared_t");
                    i = n1 + 1;
                    continue;
                }
            }
        }

        // Rewrite `&active_ptr[expr]` -> `((active_ptr) + (expr))` (DualOutRef/RevInOutRef are prvalues)
        if t.is_punct("&") && !local_ptr_names.is_empty() {
            if let Some(id_tok) = next_code_in(toks, i + 1, end) {
                if toks[id_tok].kind == TokKind::Ident && local_ptr_names.contains(&toks[id_tok].text) {
                    if let Some(ob) = next_code_in(toks, id_tok + 1, end) {
                        if toks[ob].is_punct("[") {
                            if let Some(cb) = find_matching(toks, ob, "[", "]") {
                                if cb < end {
                                    let idx_expr = rewrite_active_tokens(
                                        toks, ob + 1, cb, scalar_type, &local_ptr_names, &local_ptr_roles, extra_scalar, allow_widening,
                                    );
                                    out.push_str(&format!("(({}) + ({}))", toks[id_tok].text, idx_expr));
                                    i = cb + 1;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Strip `volatile` immediately before an active scalar type (`volatile float x = ...;`)
        if t.is_ident("volatile") {
            if let Some(n1) = next_code_in(toks, i + 1, end) {
                if toks[n1].is_ident(scalar_type) || extra_scalar.map(|e| toks[n1].is_ident(e)).unwrap_or(false) {
                    i = n1;
                    continue;
                }
            }
        }

        // Preserve `static constexpr <scalar_type> name = ...;` as `static constexpr ad_scalar_t`
        if t.is_ident("static") || t.is_ident("constexpr") {
            if let Some(n1) = next_code_in(toks, i + 1, end) {
                let ce_pos = if t.is_ident("static") && toks[n1].is_ident("constexpr") {
                    Some(n1)
                } else if t.is_ident("constexpr") {
                    Some(i)
                } else {
                    None
                };
                if let Some(cp) = ce_pos {
                    if let Some(ty_pos) = next_code_in(toks, cp + 1, end) {
                        if toks[ty_pos].is_ident(scalar_type) || extra_scalar.map(|e| toks[ty_pos].is_ident(e)).unwrap_or(false) {
                            out.push_str(&render_tokens_raw(toks, i, ty_pos));
                            out.push_str("ad_scalar_t");
                            i = ty_pos + 1;
                            continue;
                        }
                        if allow_widening && (toks[ty_pos].is_ident("double") || toks[ty_pos].is_ident("float")) {
                            out.push_str(&render_tokens_raw(toks, i, ty_pos + 1));
                            i = ty_pos + 1;
                            continue;
                        }
                    }
                }
            }
        }

        // Rewrite local active pointer/reference aliases (`const real* s = sc + off;` -> `auto s = sc + off;`)
        if (t.is_ident("const") || t.is_ident(scalar_type) || extra_scalar.map(|e| t.is_ident(e)).unwrap_or(false))
            && !local_ptr_names.is_empty()
        {
            if let Some((repl, next_i)) = try_rewrite_local_active_alias(
                toks, i, end, scalar_type, extra_scalar, &mut local_ptr_names, &mut local_ptr_roles,
            ) {
                out.push_str(&repl);
                i = next_i;
                continue;
            }
        }

        // Preserve `static const` / `__constant__` / `constexpr` array lookup tables passive
        // (never treat `if constexpr (...)` as a constexpr lookup table)
        let is_if_constexpr = t.is_ident("constexpr") && {
            let mut pk = i;
            let mut prev_if = false;
            while pk > start {
                pk -= 1;
                if toks[pk].is_code() {
                    prev_if = toks[pk].is_ident("if");
                    break;
                }
            }
            prev_if
        };
        if !is_if_constexpr && (t.is_ident("static") || t.is_ident("__constant__") || t.is_ident("constexpr")) {
            let mut look = i;
            let mut saw_const = t.is_ident("__constant__") || t.is_ident("constexpr");
            let mut saw_brack = false;
            let mut semi_pos = None;
            let mut depth = 0i32;
            while look < end {
                if toks[look].is_ident("const") {
                    saw_const = true;
                }
                if toks[look].is_punct("[") && depth == 0 {
                    saw_brack = true;
                }
                if toks[look].is_punct("{") {
                    depth += 1;
                } else if toks[look].is_punct("}") {
                    depth -= 1;
                } else if toks[look].is_punct(";") && depth == 0 {
                    semi_pos = Some(look);
                    break;
                }
                look += 1;
            }
            if saw_const && saw_brack {
                if let Some(sp) = semi_pos {
                    out.push_str(&render_tokens_raw(toks, i, sp + 1));
                    i = sp + 1;
                    continue;
                }
            }
        }

        // Rewrite bit-casting intrinsics `__float_as_uint` / `__float_as_int`
        if t.is_ident("__float_as_uint") {
            out.push_str("ad::ad_float_as_uint");
            i += 1;
            continue;
        }
        if t.is_ident("__float_as_int") {
            out.push_str("ad::ad_float_as_int");
            i += 1;
            continue;
        }
        // Rewrite IEEE sign-bit flip `__int_as_float(__float_as_int(x) ^ (int)0x80000000U)` -> `(-x)`
        if t.is_ident("__int_as_float") {
            if let Some(op) = next_code_in(toks, i + 1, end) {
                if toks[op].is_punct("(") {
                    if let Some(cl) = find_matching(toks, op, "(", ")") {
                        let inner = render_tokens_raw(toks, op + 1, cl);
                        if inner.contains("__float_as_int") && inner.contains("0x80000000") {
                            if let Some(p1) = inner.find("__float_as_int(") {
                                let rest = &inner[p1 + "__float_as_int(".len()..];
                                if let Some(p2) = rest.find(')') {
                                    let arg = rest[..p2].trim();
                                    out.push_str(&format!("(-({}))", arg));
                                    i = cl + 1;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }
        // Wrap numeric literal in ternary `cond ? <num> : <active_ptr>[...]` or `cond ? <active_ptr>[...] : <num>`
        // so DualInOutRef/RevInOutRef has a common type (`ad_t`) with the numeric literal!
        let active_ptr_names = &local_ptr_names;
        if (t.is_punct("?") || t.is_punct(":")) && !active_ptr_names.is_empty() {
            if let Some(n1) = next_code_in(toks, i + 1, end) {
                let lit_start = n1;
                let mut lit_end = n1;
                let mut is_num_arm = false;
                if toks[n1].kind == TokKind::Number {
                    is_num_arm = true;
                } else if toks[n1].is_punct("-") || toks[n1].is_punct("+") {
                    if let Some(n2) = next_code_in(toks, n1 + 1, end) {
                        if toks[n2].kind == TokKind::Number {
                            lit_end = n2;
                            is_num_arm = true;
                        }
                    }
                }
                if is_num_arm {
                    let lit_txt = render_tokens_raw(toks, lit_start, lit_end + 1);
                    let looks_float = lit_txt.contains('.') || lit_txt.ends_with('f') || lit_txt.ends_with('F') || lit_txt.contains('e') || lit_txt.contains('E');
                    if looks_float {
                        if let Some(after) = next_code_in(toks, lit_end + 1, end) {
                            let is_arm_end = if t.is_punct("?") {
                                toks[after].is_punct(":")
                            } else {
                                toks[after].is_punct(";") || toks[after].is_punct(")") || toks[after].is_punct(",")
                            };
                            if is_arm_end {
                                // Check whether the sibling ternary arm touches an active pointer
                                let mut touches_active = false;
                                if t.is_punct("?") {
                                    let mut k = after + 1;
                                    let mut d = 0i32;
                                    while k < end {
                                        if toks[k].is_punct("(") || toks[k].is_punct("[") { d += 1; }
                                        else if toks[k].is_punct(")") || toks[k].is_punct("]") { if d == 0 { break; } d -= 1; }
                                        else if d == 0 && (toks[k].is_punct(";") || toks[k].is_punct(",")) { break; }
                                        if toks[k].kind == TokKind::Ident && active_ptr_names.contains(&toks[k].text) {
                                            touches_active = true;
                                            break;
                                        }
                                        k += 1;
                                    }
                                } else {
                                    // Scan backward to `?`
                                    let mut k = i;
                                    let mut d = 0i32;
                                    while k > start {
                                        k -= 1;
                                        if toks[k].is_punct(")") || toks[k].is_punct("]") { d += 1; }
                                        else if toks[k].is_punct("(") || toks[k].is_punct("[") { if d == 0 { break; } d -= 1; }
                                        else if d == 0 && toks[k].is_punct("?") { break; }
                                        if toks[k].kind == TokKind::Ident && active_ptr_names.contains(&toks[k].text) {
                                            touches_active = true;
                                            break;
                                        }
                                    }
                                }
                                if touches_active {
                                    out.push_str(&t.text);
                                    out.push_str(&render_tokens_raw(toks, i + 1, lit_start));
                                    out.push_str(&format!("ad_t({})", lit_txt));
                                    i = lit_end + 1;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Opt-in active-double widening (`--allow-widening`): rewrite `double` and `(double)`/`(float)` casts
        if allow_widening && scalar_type != "double" {
            // C-style `(double)` -> `(ad_wide_t)` and `(float)` -> `ad_narrow`
            if t.is_punct("(") {
                if let Some(a) = next_code_in(toks, i + 1, end) {
                    if let Some(b) = next_code_in(toks, a + 1, end) {
                        if toks[b].is_punct(")") {
                            if toks[a].is_ident("double") {
                                out.push_str("(ad_wide_t)");
                                i = b + 1;
                                continue;
                            } else if toks[a].is_ident("float") {
                                out.push_str("(ad_t)");
                                i = b + 1;
                                continue;
                            }
                        }
                    }
                }
            }
            if t.is_ident("static_cast") {
                if let Some(lt) = next_code_in(toks, i + 1, end) {
                    if let Some(ty) = next_code_in(toks, lt + 1, end) {
                        if let Some(gt) = next_code_in(toks, ty + 1, end) {
                            if toks[lt].is_punct("<") && toks[gt].is_punct(">") {
                                if toks[ty].is_ident("double") {
                                    out.push_str("static_cast<ad_wide_t>");
                                    i = gt + 1;
                                    continue;
                                } else if toks[ty].is_ident("float") {
                                    out.push_str("static_cast<ad_t>");
                                    i = gt + 1;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
            if t.is_ident("double") {
                let mut prev_is_member = false;
                let mut p = i;
                while p > start {
                    p -= 1;
                    if toks[p].is_code() {
                        if toks[p].is_punct(".") || toks[p].is_punct("->") || toks[p].is_punct("::") {
                            prev_is_member = true;
                        }
                        break;
                    }
                }
                // Keep passive `const double*` pointer declarations passive (e.g. lookup tables)
                let next_is_star = next_code_in(toks, i + 1, end).map_or(false, |n| toks[n].is_punct("*"));
                if !prev_is_member && !next_is_star {
                    out.push_str("ad_wide_t");
                    i += 1;
                    continue;
                }
            }
        }

        // Rewrite active scalar type identifier to `ad_t`
        if t.is_ident(scalar_type) || extra_scalar.map(|e| t.is_ident(e)).unwrap_or(false) {
            let mut prev_is_member = false;
            let mut p = i;
            while p > start {
                p -= 1;
                if toks[p].is_code() {
                    if toks[p].is_punct(".") || toks[p].is_punct("::") {
                        prev_is_member = true;
                    } else if toks[p].is_punct("->") {
                        // `) -> real_t` is a trailing return type (a lambda's or a function's), not a member access
                        let before = (start..p).rev().find(|&q| toks[q].is_code());
                        prev_is_member = !before.map_or(false, |q| toks[q].is_punct(")"));
                    }
                    break;
                }
            }
            // `name<real_t>()`: a call with no arguments of a function template specialised for the primitive
            // types only (a constant such as huge(), tiny(), epsilon()).  It returns a constant, so it stays
            // passive and the primitive specialisation is the one called; the value converts to ad_t where used.
            if !prev_is_member {
                let prev = (start..i).rev().find(|&q| toks[q].is_code());
                let prev2 = prev.and_then(|q| (start..q).rev().find(|&r| toks[r].is_code()));
                let n1 = next_code_in(toks, i + 1, end);
                let n2 = n1.and_then(|q| next_code_in(toks, q + 1, end));
                let n3 = n2.and_then(|q| next_code_in(toks, q + 1, end));
                let constant_call = prev.map_or(false, |q| toks[q].is_punct("<"))
                    && prev2.map_or(false, |q| toks[q].kind == TokKind::Ident)
                    && n1.map_or(false, |q| toks[q].is_punct(">"))
                    && n2.map_or(false, |q| toks[q].is_punct("("))
                    && n3.map_or(false, |q| toks[q].is_punct(")"));
                if constant_call {
                    out.push_str(&t.text);
                    i += 1;
                    continue;
                }
            }
            if !prev_is_member {
                out.push_str("ad_t");
                i += 1;
                continue;
            }
        }

        out.push_str(&t.text);
        i += 1;
    }

    out
}

/// Emit analytical AD overload wrapper right after a passive pure-math helper function.
fn passive_math_wrapper(name: &str, mode: AdMode) -> Option<String> {
    let m = match mode {
        AdMode::TangentLinear => "TL",
        AdMode::Reverse => "AD",
    };
    let s = match name {
        "gfk_exp" | "gfk_exp_fma" | "glibc_exp" | "glibc_expf" | "thompson_aa_expf" | "thompson_aa_exp" | "r_exp" | "plm_exp" | "mynn_glibc_expf" | "nmp_exp" => {
            format!("\nAD_WRAP_UNARY_MATH_{m}({name}, {name}, ad::p_exp, v)\n")
        }
        "gfk_log" | "glibc_log" | "glibc_logf" | "r_log" | "plm_log" | "mynn_glibc_logf" | "nmp_log" | "thompson_aa_log" | "thompson_aa_logf" => {
            format!("\nAD_WRAP_UNARY_MATH_{m}({name}, {name}, ad::p_log, (x.v > ad_scalar_t(0)) ? (ad_scalar_t(1) / x.v) : ad_scalar_t(0))\n")
        }
        n if n.ends_with("_log10") || n.ends_with("_log10f") => {
            format!("\nAD_WRAP_UNARY_MATH_{m}({name}, {name}, ad::p_log10, (x.v > ad_scalar_t(0)) ? (ad_scalar_t(1) / (x.v * ad::c_ln10<ad_scalar_t>())) : ad_scalar_t(0))\n")
        }
        "thompson_aa_log1p" => {
            format!("\nAD_WRAP_UNARY_MATH_{m}({name}, {name}, ad::p_log1p, (x.v > ad_scalar_t(-1)) ? (ad_scalar_t(1) / (ad_scalar_t(1) + x.v)) : ad_scalar_t(0))\n")
        }
        "gfk_expm1" | "mynn_glibc_expm1f" => {
            format!("\nAD_WRAP_UNARY_MATH_{m}({name}, {name}, ad::p_expm1, ad::p_exp(x.v))\n")
        }
        "gfk_tanh" | "mynn_glibc_tanhf" => {
            format!("\nAD_WRAP_UNARY_MATH_{m}({name}, {name}, ad::p_tanh, ad_scalar_t(1) - v * v)\n")
        }
        "gfk_cbrt" => {
            format!("\nAD_WRAP_UNARY_MATH_{m}({name}, {name}, ad::p_cbrt, (v != ad_scalar_t(0)) ? (ad_scalar_t(1) / (ad_scalar_t(3) * v * v)) : ad_scalar_t(0))\n")
        }
        "gfk_tgamma" => {
            format!("\nAD_WRAP_UNARY_MATH_{m}({name}, {name}, ad::p_tgamma, v * ad::p_digamma(x.v))\n")
        }
        "glibc_sinf" => {
            format!("\nAD_WRAP_UNARY_MATH_{m}({name}, {name}, ad::p_sin, ad::p_cos(x.v))\n")
        }
        "glibc_cosf" | "uw_cos" => {
            format!("\nAD_WRAP_UNARY_MATH_{m}({name}, {name}, ad::p_cos, -ad::p_sin(x.v))\n")
        }
        "glibc_tanf" => {
            format!("\nAD_WRAP_UNARY_MATH_{m}({name}, {name}, ad::p_tan, ad_scalar_t(1) / (ad::p_cos(x.v) * ad::p_cos(x.v)))\n")
        }
        "glibc_asinf" => {
            format!("\nAD_WRAP_UNARY_MATH_{m}({name}, {name}, ad::p_asin, ((ad_scalar_t(1) - x.v * x.v) > ad_scalar_t(0)) ? (ad_scalar_t(1) / ad::p_sqrt(ad_scalar_t(1) - x.v * x.v)) : ad_scalar_t(0))\n")
        }
        "glibc_acosf" | "uw_acos" => {
            format!("\nAD_WRAP_UNARY_MATH_{m}({name}, {name}, ad::p_acos, ((ad_scalar_t(1) - x.v * x.v) > ad_scalar_t(0)) ? (ad_scalar_t(-1) / ad::p_sqrt(ad_scalar_t(1) - x.v * x.v)) : ad_scalar_t(0))\n")
        }
        "glibc_atanf" | "wrf_atan_f32" | "mynn_glibc_atanf" | "sfc_classic_atanf" => {
            format!("\nAD_WRAP_UNARY_MATH_{m}({name}, {name}, ad::p_atan, ad_scalar_t(1) / (ad_scalar_t(1) + x.v * x.v))\n")
        }
        "gfk_pow" | "glibc_pow" | "glibc_powf" | "thompson_aa_powf" | "thompson_aa_pow" | "f32_powf" | "r_pow" | "plm_pow" | "mynn_glibc_powf" | "nmp_pow" => {
            format!("\nAD_WRAP_POW_MATH_{m}({name}, {name}, ad::p_pow)\n")
        }
        "surface_le_zero" => {
            if mode == AdMode::TangentLinear {
                "\n__device__ __forceinline__ bool surface_le_zero(const ad::Dual<ad_scalar_t>& x) { return x.v <= ad_scalar_t(0); }\n__device__ __forceinline__ bool surface_le_zero(const ad::DualInOutRef<ad_scalar_t>& x) { return ad::Dual<ad_scalar_t>(x).v <= ad_scalar_t(0); }\n".to_string()
            } else {
                "\n__device__ __forceinline__ bool surface_le_zero(const ad::RevVar<ad_scalar_t>& x) { return x.v <= ad_scalar_t(0); }\n__device__ __forceinline__ bool surface_le_zero(const ad::RevInOutRef<ad_scalar_t>& x) { return ad::RevVar<ad_scalar_t>(x).v <= ad_scalar_t(0); }\n".to_string()
            }
        }
        "surface_lt_zero" => {
            if mode == AdMode::TangentLinear {
                "\n__device__ __forceinline__ bool surface_lt_zero(const ad::Dual<ad_scalar_t>& x) { return x.v < ad_scalar_t(0); }\n__device__ __forceinline__ bool surface_lt_zero(const ad::DualInOutRef<ad_scalar_t>& x) { return ad::Dual<ad_scalar_t>(x).v < ad_scalar_t(0); }\n".to_string()
            } else {
                "\n__device__ __forceinline__ bool surface_lt_zero(const ad::RevVar<ad_scalar_t>& x) { return x.v < ad_scalar_t(0); }\n__device__ __forceinline__ bool surface_lt_zero(const ad::RevInOutRef<ad_scalar_t>& x) { return ad::RevVar<ad_scalar_t>(x).v < ad_scalar_t(0); }\n".to_string()
            }
        }
        "nmp_powi3" => {
            format!("\n__device__ __forceinline__ ad_t {name}(const ad_t& x) {{ return x * x * x; }}\n")
        }
        "sfc_log_zratio" => {
            if mode == AdMode::TangentLinear {
                "\n__device__ __forceinline__ ad::Dual<ad_scalar_t> sfc_log_zratio(const ad::Dual<ad_scalar_t>& a, const ad::Dual<ad_scalar_t>& b) { ad_scalar_t v = (sizeof(ad_scalar_t) == 4) ? sfc_log_zratio(a.v, b.v) : ad::p_log(a.v / b.v); ad_scalar_t da = (a.v > ad_scalar_t(0)) ? (ad_scalar_t(1) / a.v) : ad_scalar_t(0); ad_scalar_t db = (b.v > ad_scalar_t(0)) ? (ad_scalar_t(-1) / b.v) : ad_scalar_t(0); return ad::Dual<ad_scalar_t>(v, da * a.d + db * b.d); }\n".to_string()
            } else {
                "\n__device__ __forceinline__ ad::RevVar<ad_scalar_t> sfc_log_zratio(const ad::RevVar<ad_scalar_t>& a, const ad::RevVar<ad_scalar_t>& b) { ad_scalar_t v = (sizeof(ad_scalar_t) == 4) ? sfc_log_zratio(a.v, b.v) : ad::p_log(a.v / b.v); ad_scalar_t da = (a.v > ad_scalar_t(0)) ? (ad_scalar_t(1) / a.v) : ad_scalar_t(0); ad_scalar_t db = (b.v > ad_scalar_t(0)) ? (ad_scalar_t(-1) / b.v) : ad_scalar_t(0); return ad::rev_binary(a, b, v, da, db); }\n".to_string()
            }
        }
        "gfk_d2f_rn" | "mynn_d2f" | "mynn_d2f_rn" | "nmp_d2f_rn" | "thompson_aa_d2f" | "gt_d2f" => {
            format!("\n__device__ __forceinline__ ad_t {name}(const ad_t& x) {{ return x; }}\n                     template <typename _W, typename = typename ad::enable_if<!ad::is_arith<_W>::value>::type>\n                     __device__ __forceinline__ ad_t {name}(const _W& x) {{ return static_cast<ad_t>(x); }}\n")
        }
        _ => return None,
    };
    Some(s)
}

fn emit_device_fwd_decl(
    toks: &[Token],
    name: &str,
    start: usize,
    params_open: usize,
    params_close: usize,
    end: usize,
    params: &[Param],
    scalar_type: &str,
    extra_scalar: Option<&str>,
    allow_widening: bool,
) -> String {
    let all_prim_params = !params.iter().any(|p| matches!(p.base_type.as_str(), "R8" | "R4" | "ad_t" | "ad_wide_t"));
    if is_passive_math_helper_name(name) && all_prim_params {
        return render_tokens_raw(toks, start, end);
    }
    let empty_ptrs = HashSet::new();
    let empty_roles: std::collections::HashMap<String, &'static str> = std::collections::HashMap::new();
    let mut tpl_params: Vec<(usize, String, bool)> = Vec::new();
    for (idx, p) in params.iter().enumerate() {
        let is_act = p.is_active_scalar_type || extra_scalar.map(|e| p.base_type == e).unwrap_or(false) || (allow_widening && p.base_type == "double");
        let has_amp = (p.start..p.end).any(|k| toks[k].is_punct("&"));
        let has_const = (p.start..p.end).any(|k| toks[k].is_ident("const"));
        let has_eq = (p.start..p.end).any(|k| toks[k].is_punct("="));
        if p.ptr_depth == 1 && is_act && !has_eq {
            tpl_params.push((idx, format!("_AdP{}", idx), false));
        } else if p.ptr_depth == 0 && is_act && has_amp && !has_const && !has_eq && !p.name.is_empty() {
            tpl_params.push((idx, format!("_AdR{}", idx), true));
        }
    }
    let mut out = String::new();
    let mut prefix_raw = rewrite_active_tokens(toks, start, params_open, scalar_type, &empty_ptrs, &empty_roles, extra_scalar, allow_widening)
        .replace("__forceinline__", "inline");
    if !tpl_params.is_empty() {
        prefix_raw = prefix_raw.replace("extern \"C\" ", "").replace("extern \"C\"", "");
        let tpl_list: Vec<String> = tpl_params.iter().map(|(_, tn, _)| format!("typename {}", tn)).collect();
        if let Some(pos) = prefix_raw.find("template") {
            let bytes = prefix_raw.as_bytes();
            let mut k = pos + "template".len();
            let mut depth = 0i32;
            let mut ins_pos = None;
            while k < bytes.len() {
                if bytes[k] == b'<' { depth += 1; }
                else if bytes[k] == b'>' { depth -= 1; if depth == 0 { ins_pos = Some(k); break; } }
                k += 1;
            }
            if let Some(ins) = ins_pos {
                out.push_str(&prefix_raw[..ins]);
                out.push_str(", ");
                out.push_str(&tpl_list.join(", "));
                out.push_str(&prefix_raw[ins..]);
            } else {
                out.push_str(&format!("template <{}>\n", tpl_list.join(", ")));
                out.push_str(&prefix_raw);
            }
        } else {
            out.push_str(&format!("template <{}>\n", tpl_list.join(", ")));
            out.push_str(&prefix_raw);
        }
    } else {
        out.push_str(&prefix_raw);
    }
    out.push('(');
    for (idx, p) in params.iter().enumerate() {
        if idx > 0 { out.push_str(", "); }
        if let Some((_, tn, is_ref)) = tpl_params.iter().find(|(pi, _, _)| *pi == idx) {
            if *is_ref {
                out.push_str(&format!("{}&& {}", tn, p.name));
            } else if p.name.is_empty() {
                out.push_str(tn);
            } else {
                out.push_str(&format!("{} {}", tn, p.name));
            }
        } else {
            out.push_str(
                rewrite_active_tokens(toks, p.start, p.end, scalar_type, &empty_ptrs, &empty_roles, extra_scalar, allow_widening).trim(),
            );
        }
    }
    out.push(')');
    out.push_str(&render_tokens_raw(toks, params_close + 1, end));
    out
}

fn emit_device_func(
    toks: &[Token],
    name: &str,
    start: usize,
    params_open: usize,
    params_close: usize,
    body_open: usize,
    body_close: usize,
    params: &[Param],
    scalar_type: &str,
    extra_scalar: Option<&str>,
    mode: AdMode,
    allow_widening: bool,
    emitted_math_wrappers: &mut HashSet<String>,
) -> String {
    // Keep bit-exact pure-math helpers passive and attach exact analytical AD overloads once!
    let all_prim_params = !params.iter().any(|p| matches!(p.base_type.as_str(), "R8" | "R4" | "ad_t" | "ad_wide_t"));
    if is_passive_math_helper_name(name) && all_prim_params {
        let mut out = render_tokens_raw(toks, start, body_close + 1);
        // One wrapper per definition the compiler can reach: a helper defined once in each arm of an
        // `#if ... #else ... #endif` (a strict binary64 libm in one arm, the CUDA libm in the other) gets one in
        // each arm, or the arm a build selects has no active overload.  Helpers outside such arms keep one wrapper.
        let arm = toks[..start]
            .iter()
            .filter(|t| t.kind == TokKind::Preprocessor && {
                let d = t.text.trim_start().trim_start_matches('#').trim_start();
                d.starts_with("else") || d.starts_with("elif")
            })
            .count();
        let key = if arm == 0 { name.to_string() } else { format!("{}#arm{}", name, arm) };
        if !emitted_math_wrappers.contains(&key) {
            if let Some(w) = passive_math_wrapper(name, mode) {
                emitted_math_wrappers.insert(key);
                out.push_str(&w);
            }
        }
        return out;
    }

    let empty_ptrs = HashSet::new();
    let empty_roles: std::collections::HashMap<String, &'static str> = std::collections::HashMap::new();
    // (param_idx, template_param_name, is_fwd_ref)
    let mut tpl_params: Vec<(usize, String, bool)> = Vec::new();
    let mut helper_ptr_names: HashSet<String> = HashSet::new();
    for (idx, p) in params.iter().enumerate() {
        let is_act = p.is_active_scalar_type || extra_scalar.map(|e| p.base_type == e).unwrap_or(false) || (allow_widening && p.base_type == "double");
        let has_amp = (p.start..p.end).any(|k| toks[k].is_punct("&"));
        let has_const = (p.start..p.end).any(|k| toks[k].is_ident("const"));
        let has_eq = (p.start..p.end).any(|k| toks[k].is_punct("="));
        if p.ptr_depth == 1 && is_act && !has_eq {
            tpl_params.push((idx, format!("_AdP{}", idx), false));
            if !p.name.is_empty() {
                helper_ptr_names.insert(p.name.clone());
            }
        } else if p.ptr_depth == 0 && is_act && has_amp && !has_const && !has_eq && !p.name.is_empty() {
            tpl_params.push((idx, format!("_AdR{}", idx), true));
        }
    }

    let mut out = String::new();
    if matches!(name, "mynn_add" | "mynn_sub" | "mynn_mul" | "mynn_div" | "mynn_fma" | "mynn_sqrt" | "mynn_gt" | "mynn_lt" | "mynn_ge" | "mynn_le") {
        out.push_str(&render_tokens_raw(toks, start, body_close + 1));
        out.push('\n');
    }

    // Emit header before `(` (relax __forceinline__ -> inline to prevent cicc IR blowup on deep AD helpers)
    let mut prefix_raw = rewrite_active_tokens(toks, start, params_open, scalar_type, &empty_ptrs, &empty_roles, extra_scalar, allow_widening)
        .replace("__forceinline__", "inline");
    if !tpl_params.is_empty() {
        prefix_raw = prefix_raw.replace("extern \"C\" ", "").replace("extern \"C\"", "");
        let tpl_list: Vec<String> = tpl_params
            .iter()
            .map(|(_, tn, _)| format!("typename {}", tn))
            .collect();
        if let Some(pos) = prefix_raw.find("template") {
            let bytes = prefix_raw.as_bytes();
            let mut k = pos + "template".len();
            let mut depth = 0i32;
            let mut ins_pos = None;
            while k < bytes.len() {
                if bytes[k] == b'<' {
                    depth += 1;
                } else if bytes[k] == b'>' {
                    depth -= 1;
                    if depth == 0 {
                        ins_pos = Some(k);
                        break;
                    }
                }
                k += 1;
            }
            if let Some(ins) = ins_pos {
                out.push_str(&prefix_raw[..ins]);
                out.push_str(", ");
                out.push_str(&tpl_list.join(", "));
                out.push_str(&prefix_raw[ins..]);
            } else {
                out.push_str(&format!("template <{}>\n", tpl_list.join(", ")));
                out.push_str(&prefix_raw);
            }
        } else {
            out.push_str(&format!("template <{}>\n", tpl_list.join(", ")));
            out.push_str(&prefix_raw);
        }
    } else {
        out.push_str(&prefix_raw);
    }

    out.push('(');
    for (idx, p) in params.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        if let Some((_, tn, is_ref)) = tpl_params.iter().find(|(pi, _, _)| *pi == idx) {
            if *is_ref {
                out.push_str(&format!("{}&& {}", tn, p.name));
            } else {
                out.push_str(&format!("{} {}", tn, p.name));
            }
        } else {
            out.push_str(
                rewrite_active_tokens(toks, p.start, p.end, scalar_type, &empty_ptrs, &empty_roles, extra_scalar, allow_widening).trim(),
            );
        }
    }
    out.push(')');

    let between_raw = render_tokens_raw(toks, params_close + 1, body_open);
    // Avoid emitting a dangling `#endif` if an `#if ... #else ... ) #endif` closed inside the parameter list
    let between_clean: String = between_raw
        .lines()
        .filter(|l| !l.trim_start().starts_with("#endif"))
        .collect::<Vec<_>>()
        .join("\n");
    out.push_str(&between_clean);
    if between_raw.ends_with('\n') && !between_clean.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(&rewrite_active_tokens(
        toks,
        body_open,
        body_close + 1,
        scalar_type,
        &helper_ptr_names,
        &empty_roles,
        extra_scalar,
        allow_widening,
    ));
    out
}

/// `"__restrict__ "` when the forward declares parameter `p` restrict (its own promise that
/// no other argument reaches its words), else `""`: without that promise the engine may bind
/// one array to two parameters, and a restrict derivative view would then be undefined.
fn restrict_qualifier(toks: &[Token], p: &Param) -> &'static str {
    let declared = (p.start..p.end.min(toks.len())).any(|i| {
        toks[i].is_ident("__restrict__") || toks[i].is_ident("__restrict") || toks[i].is_ident("restrict")
    });
    if declared {
        "__restrict__ "
    } else {
        ""
    }
}

fn emit_kernel(
    toks: &[Token],
    name: &str,
    params: &[Param],
    body_open: usize,
    body_close: usize,
    scalar_type: &str,
    unit_has_real_typedef: bool,
    detail_ns: &str,
    mode: AdMode,
    allow_widening: bool,
) -> String {
    let suffix = match mode {
        AdMode::TangentLinear => "_tl",
        AdMode::Reverse => "_ad",
    };

    let mut out = String::new();
    out.push_str(&format!(
        "\nextern \"C\" __global__\nvoid {}{}(\n",
        name, suffix
    ));

    let mut sig_args: Vec<String> = Vec::new();
    let mut active_in_grads: Vec<(String, String)> = Vec::new();
    let mut active_ptr_names: HashSet<String> = HashSet::new();
    let mut active_ptr_roles: std::collections::HashMap<String, &'static str> = std::collections::HashMap::new();
    let has_f = params.iter().any(|p| p.ptr_depth > 0 && p.base_type == "float");
    let has_d = params.iter().any(|p| p.ptr_depth > 0 && p.base_type == "double");
    let extra_k_scalar = if has_f && has_d && scalar_type == "float" {
        Some("double")
    } else if unit_has_real_typedef && scalar_type == "float" {
        Some("real")
    } else if unit_has_real_typedef && scalar_type == "real" {
        Some("float")
    } else {
        None
    };

    for p in params {
        match p.role {
            ArgRole::ActiveIn => {
                active_ptr_names.insert(p.name.clone());
                active_ptr_roles.insert(p.name.clone(), "ad_in_ptr");
            }
            ArgRole::ActiveOut => {
                active_ptr_names.insert(p.name.clone());
                active_ptr_roles.insert(p.name.clone(), "ad_out_ptr");
            }
            ArgRole::ActiveInOut => {
                active_ptr_names.insert(p.name.clone());
                active_ptr_roles.insert(p.name.clone(), "ad_inout_ptr");
            }
            _ => {}
        }
        // `__restrict__` is a promise that no other argument reaches the same words. The
        // generator makes it only where the forward made it for that parameter, and never on
        // the views of an in-out array: those name ONE array twice (the word as it came in and
        // the word as it is now), and the in-out view reads the word through either. With
        // `_ad_vin_` const and restrict, NVRTC compiles that read as a non-coherent load
        // (ld.global.nc), which on sm_89 returns the word as it came in even after this
        // thread has stored to it (tests/golden/inout_rw.cu: every word wrong on an RTX 4090,
        // right on sm_120; tests/test_ad_restrict_gpu.py).
        let rq = restrict_qualifier(toks, p);
        match (mode, p.role) {
            (AdMode::TangentLinear, ArgRole::ActiveIn) => {
                sig_args.push(format!("    const ad_scalar_t* {}_ad_v_{}", rq, p.name));
                sig_args.push(format!("    const ad_scalar_t* {}_ad_d_{}", rq, p.name));
            }
            (AdMode::TangentLinear, ArgRole::ActiveOut) => {
                sig_args.push(format!("    ad_scalar_t* {}_ad_v_{}", rq, p.name));
                sig_args.push(format!("    ad_scalar_t* {}_ad_d_{}", rq, p.name));
            }
            (AdMode::TangentLinear, ArgRole::ActiveInOut) => {
                sig_args.push(format!("    const ad_scalar_t* _ad_vin_{}", p.name));
                sig_args.push(format!("    const ad_scalar_t* _ad_din_{}", p.name));
                sig_args.push(format!("    ad_scalar_t* _ad_vout_{}", p.name));
                sig_args.push(format!("    ad_scalar_t* _ad_dout_{}", p.name));
            }
            (AdMode::Reverse, ArgRole::ActiveIn) => {
                let gname = format!("_ad_g_{}", p.name);
                sig_args.push(format!("    const ad_scalar_t* {}_ad_v_{}", rq, p.name));
                sig_args.push(format!("    ad_scalar_t* {}{}", rq, gname));
                active_in_grads.push((p.name.clone(), gname));
            }
            (AdMode::Reverse, ArgRole::ActiveOut) => {
                sig_args.push(format!("    ad_scalar_t* {}_ad_v_{}", rq, p.name));
                sig_args.push(format!("    const ad_scalar_t* {}_ad_gy_{}", rq, p.name));
            }
            (AdMode::Reverse, ArgRole::ActiveInOut) => {
                // No `__restrict__` on any view of an in-out array (see above).
                let gname = format!("_ad_gx_{}", p.name);
                sig_args.push(format!("    const ad_scalar_t* _ad_vin_{}", p.name));
                sig_args.push(format!("    ad_scalar_t* _ad_vout_{}", p.name));
                sig_args.push(format!("    const ad_scalar_t* _ad_gy_{}", p.name));
                sig_args.push(format!("    ad_scalar_t* {}", gname));
                active_in_grads.push((p.name.clone(), gname));
            }
            (_, ArgRole::Workspace) => {
                sig_args.push(format!("    {}::ad_t* {}{}", detail_ns, rq, p.name));
            }
            (_, ArgRole::PassivePtr) => {
                // The forward source declares its scalar typedef (for example `typedef REAL_T
                // real;`) inside the detail namespace of the generated file, but the kernel
                // signature is at global scope: name the typedef through that namespace.
                // (A passive pointer of the kernel's scalar typedef.)
                let raw = render_param_type_qualified(toks, p.start, p.end, scalar_type, detail_ns);
                sig_args.push(format!("    {}", raw.trim()));
            }
            (_, ArgRole::PassiveScalar) => {
                if p.is_active_scalar_type {
                    sig_args.push(format!("    ad_scalar_t {}", p.name));
                } else {
                    let raw = render_tokens_raw(toks, p.start, p.end);
                    sig_args.push(format!("    {}", raw.trim()));
                }
            }
        }
    }

    if mode == AdMode::Reverse {
        sig_args.push("    ad::RevNode<ad_scalar_t>* _ad_tape_nodes".into());
        sig_args.push("    ad_scalar_t* _ad_tape_adj".into());
        sig_args.push("    size_t _ad_tape_max_threads".into());
        sig_args.push("    uint32_t _ad_tape_max_nodes".into());
        sig_args.push("    int* _ad_tape_overflow".into());
        sig_args.push("    int _ad_use_atomic".into());
        sig_args.push("    uint32_t* _ad_thread_n_nodes".into());
        sig_args.push("    uint32_t* _ad_peak_nodes".into());
    }

    out.push_str(&sig_args.join(",\n"));
    out.push_str(")\n{\n");
    out.push_str(&format!("    using namespace {};\n", detail_ns));
    out.push_str("    using namespace ad;\n");

    if mode == AdMode::Reverse {
        out.push_str(
            "    ad::RevTape<ad_scalar_t> _ad_tape(\n        \
             _ad_tape_nodes, _ad_tape_adj, ad::ad_flat_tid(), _ad_tape_max_threads,\n        \
             _ad_tape_max_nodes, _ad_tape_overflow, _ad_thread_n_nodes, _ad_peak_nodes);\n",
        );
        let n_in = active_in_grads.len().max(1);
        let init_list = if active_in_grads.is_empty() {
            "nullptr".to_string()
        } else {
            active_in_grads
                .iter()
                .map(|(_, g)| g.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        };
        out.push_str(&format!(
            "    ad_scalar_t* _ad_grad_inputs[{}] = {{ {} }};\n",
            n_in, init_list
        ));
        out.push_str(
            "    ad::RevSweepGuard<ad_scalar_t> _ad_guard{&_ad_tape, _ad_grad_inputs, _ad_use_atomic == 1, _ad_use_atomic == 2};\n",
        );
    }

    let mut arr_id = 0u32;
    for p in params {
        match (mode, p.role) {
            (AdMode::TangentLinear, ArgRole::ActiveIn) => {
                out.push_str(&format!(
                    "    ad_in_ptr {}{{{}, {}}};\n",
                    p.name,
                    format!("_ad_v_{}", p.name),
                    format!("_ad_d_{}", p.name)
                ));
            }
            (AdMode::TangentLinear, ArgRole::ActiveOut) => {
                out.push_str(&format!(
                    "    ad_out_ptr {}{{{}, {}}};\n",
                    p.name,
                    format!("_ad_v_{}", p.name),
                    format!("_ad_d_{}", p.name)
                ));
            }
            (AdMode::TangentLinear, ArgRole::ActiveInOut) => {
                out.push_str(&format!(
                    "    ad_inout_ptr {}{{{}, {}, {}, {}}};\n",
                    p.name,
                    format!("_ad_vin_{}", p.name),
                    format!("_ad_din_{}", p.name),
                    format!("_ad_vout_{}", p.name),
                    format!("_ad_dout_{}", p.name)
                ));
            }
            (AdMode::Reverse, ArgRole::ActiveIn) => {
                out.push_str(&format!(
                    "    ad_in_ptr {}{{{}, &_ad_tape, {}u, 0}};\n",
                    p.name,
                    format!("_ad_v_{}", p.name),
                    arr_id
                ));
                arr_id += 1;
            }
            (AdMode::Reverse, ArgRole::ActiveOut) => {
                out.push_str(&format!(
                    "    ad_out_ptr {}{{{}, {}, &_ad_tape}};\n",
                    p.name,
                    format!("_ad_v_{}", p.name),
                    format!("_ad_gy_{}", p.name)
                ));
            }
            (AdMode::Reverse, ArgRole::ActiveInOut) => {
                out.push_str(&format!(
                    "    ad_inout_ptr {}{{{}, {}, {}, &_ad_tape, {}u, 0}};\n",
                    p.name,
                    format!("_ad_vin_{}", p.name),
                    format!("_ad_vout_{}", p.name),
                    format!("_ad_gy_{}", p.name),
                    arr_id
                ));
                arr_id += 1;
            }
            _ => {}
        }
    }

    out.push_str(&rewrite_active_tokens(
        toks,
        body_open + 1,
        body_close,
        scalar_type,
        &active_ptr_names,
        &active_ptr_roles,
        extra_k_scalar,
        allow_widening,
    ));
    out.push_str("\n}\n");
    out
}

fn is_builtin_type(t: &str) -> bool {
    matches!(
        t,
        "void"
            | "bool"
            | "char"
            | "short"
            | "int"
            | "long"
            | "float"
            | "double"
            | "unsigned"
            | "signed"
            | "size_t"
            | "ptrdiff_t"
            | "int8_t"
            | "uint8_t"
            | "int16_t"
            | "uint16_t"
            | "int32_t"
            | "uint32_t"
            | "int64_t"
            | "uint64_t"
            | "real"
            | "ad_scalar_t"
    )
}

fn is_nvrtc_system_include(line: &str) -> bool {
    let t = line.trim();
    t.contains("<stdint.h>")
        || t.contains("<stddef.h>")
        || t.contains("<math.h>")
        || t.contains("<cmath>")
        || t.contains("<cstdint>")
        || t.contains("<cstddef>")
        || t.contains("<float.h>")
        || t.contains("<cfloat>")
        || t.contains("<limits.h>")
        || t.contains("<climits>")
        || t.contains("<stdio.h>")
        || t.contains("<stdlib.h>")
}

/// Where a generated file comes from, written into its first lines.
pub struct Provenance<'a> {
    pub label: &'a str,
    pub sha256: Option<&'a str>,
    pub notice: Option<&'a str>,
}

#[allow(dead_code)]
pub fn generate_source(
    prov: &Provenance,
    stem: &str,
    toks: &[Token],
    unit: &ParsedUnit,
    selected_kernels: Option<&HashSet<String>>,
    mode: AdMode,
) -> String {
    generate_source_with_options(prov, stem, toks, unit, selected_kernels, mode, false)
}


/// Replace bare `nullptr` arguments in calls to templated device helpers at positions
/// whose parameter was templated (`_AdP{idx}`) with `(ad_t*)nullptr`, preventing
/// `std::nullptr_t` deduction (which has no `operator[]` / `operator*`).
fn rewrite_templated_nullptr_args(
    src: &str,
    tpl_ptr_pos: &std::collections::HashMap<String, HashSet<usize>>,
) -> String {
    if tpl_ptr_pos.is_empty() || !src.contains("nullptr") {
        return src.to_string();
    }
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut res = String::with_capacity(n + 128);
    let mut i = 0usize;
    while i < n {
        // Fast skip non-ident chars
        let b = bytes[i];
        if !(b.is_ascii_alphabetic() || b == b'_') {
            res.push(b as char);
            i += 1;
            continue;
        }
        let id_start = i;
        while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        let ident = &src[id_start..i];
        res.push_str(ident);
        let Some(pos_set) = tpl_ptr_pos.get(ident) else {
            continue;
        };
        // Check if followed by optional `<...>` then `(`
        let mut j = i;
        while j < n && bytes[j].is_ascii_whitespace() { j += 1; }
        if j < n && bytes[j] == b'<' {
            let mut ad = 1i32;
            j += 1;
            while j < n && ad > 0 {
                if bytes[j] == b'<' { ad += 1; }
                else if bytes[j] == b'>' { ad -= 1; }
                else if bytes[j] == b';' || bytes[j] == b'{' { break; }
                j += 1;
            }
            if ad != 0 { continue; }
            while j < n && bytes[j].is_ascii_whitespace() { j += 1; }
        }
        if j >= n || bytes[j] != b'(' {
            continue;
        }
        // Make sure this is a call, not a function declaration/definition (no `{` right after matching `)`)
        let open_p = j;
        let mut depth = 1i32;
        let mut k = open_p + 1;
        while k < n && depth > 0 {
            if bytes[k] == b'(' { depth += 1; }
            else if bytes[k] == b')' { depth -= 1; }
            k += 1;
        }
        if depth != 0 { continue; }
        let close_p = k - 1;
        // Skip if this is a definition (`) {`) or declaration preceded by `void`/`__device__`
        let mut after = k;
        while after < n && bytes[after].is_ascii_whitespace() { after += 1; }
        if after < n && bytes[after] == b'{' {
            continue;
        }
        let call_slice = &src[open_p + 1..close_p];
        if !call_slice.contains("nullptr") {
            continue;
        }
        // Emit text between ident and `(` verbatim, then rewrite top-level args
        res.push_str(&src[i..open_p + 1]);
        let mut arg_idx = 0usize;
        let mut seg_start = open_p + 1;
        let mut d_p = 0i32;
        let mut d_b = 0i32;
        let mut p = open_p + 1;
        while p <= close_p {
            let at_end = p == close_p;
            let ch = if at_end { b',' } else { bytes[p] };
            if !at_end {
                if ch == b'(' { d_p += 1; }
                else if ch == b')' { d_p -= 1; }
                else if ch == b'[' { d_b += 1; }
                else if ch == b']' { d_b -= 1; }
            }
            if at_end || (ch == b',' && d_p == 0 && d_b == 0) {
                let raw_arg = &src[seg_start..p];
                if pos_set.contains(&arg_idx) && raw_arg.trim() == "nullptr" {
                    let lead = raw_arg.len() - raw_arg.trim_start().len();
                    let trail = raw_arg.len() - raw_arg.trim_end().len();
                    res.push_str(&raw_arg[..lead]);
                    res.push_str("(ad_t*)nullptr");
                    res.push_str(&raw_arg[raw_arg.len() - trail..]);
                } else {
                    res.push_str(raw_arg);
                }
                if !at_end {
                    res.push(',');
                }
                seg_start = p + 1;
                arg_idx += 1;
            }
            p += 1;
        }
        res.push(')');
        i = close_p + 1;
    }
    res
}

pub fn generate_source_with_options(
    prov: &Provenance,
    stem: &str,
    toks: &[Token],
    unit: &ParsedUnit,
    selected_kernels: Option<&HashSet<String>>,
    mode: AdMode,
    allow_widening: bool,
) -> String {
    let mode_tag = match mode {
        AdMode::TangentLinear => "tl",
        AdMode::Reverse => "ad",
    };
    let detail_ns = format!("ad_{}_{}_detail", sanitize_ident(stem), mode_tag);

    let mut out = String::with_capacity(toks.len() * 8);
    out.push_str(&format!(
        "// Generated by cuda-ad-gen ({} mode) from {}. Do not edit: regenerate.\n",
        mode_tag.to_uppercase(),
        prov.label
    ));
    if let Some(h) = prov.sha256 {
        out.push_str(&format!("// Forward source sha256: {}\n", h));
    }
    match prov.notice {
        Some(n) => out.push_str(&format!("// Notice: {}\n", n)),
        None => out.push_str("// Notice: carries the notice of the forward source named above.\n"),
    }
    out.push_str(&format!(
        "// Active scalar type detected: {}\n\
         #pragma once\n\
         #include \"ad_dual_rev.cuh\"\n\
         #ifndef AD_REAL\n\
         #define AD_REAL float\n\
         #endif\n\
         using ad_scalar_t = AD_REAL;\n\n",
        unit.scalar_type
    ));

    // Only hoist unguarded top-level local `#include "..."` directives (pp_depth == 0),
    // NEVER yank `#include <stdint.h>` out of `#ifndef __CUDACC_RTC__` guards!
    let mut hoisted_tok_idxs: HashSet<usize> = HashSet::new();
    let mut pp_depth = 0i32;
    for item in &unit.items {
        if let TopItem::Verbatim(s, e) = item {
            for idx in *s..*e {
                let t = &toks[idx];
                if t.kind == TokKind::Preprocessor {
                    let tr = t.text.trim_start();
                    if let Some(rest) = tr.strip_prefix('#') {
                        let d = rest.trim_start();
                        if d.starts_with("if") {
                            pp_depth += 1;
                        } else if d.starts_with("endif") {
                            pp_depth = (pp_depth - 1).max(0);
                        } else if d.starts_with("include") && pp_depth == 0 {
                            if is_nvrtc_system_include(tr) {
                                out.push_str("#ifndef __CUDACC_RTC__\n");
                                out.push_str(&t.text);
                                out.push_str("\n#endif\n");
                            } else {
                                out.push_str(&t.text);
                                out.push('\n');
                            }
                            hoisted_tok_idxs.insert(idx);
                        }
                    }
                }
            }
        }
    }

    // Check if any active __shared__ exists in the unit (only emit `ad_shared_t` alias if needed,
    // keeping golden files byte-identical for plain kernels!)
    let needs_shared_alias = toks.iter().any(|t| t.is_ident("__shared__"));
    let needs_ad_wide = toks.iter().any(|t| t.is_ident("AD_WIDE"));
    let needs_mut_ptr = unit.items.iter().any(|it| matches!(it, TopItem::StructDef { .. })) || toks.iter().any(|t| t.is_ident("MynnColumn"));

    out.push_str(&format!("\nnamespace {} {{\n", detail_ns));
    out.push_str("using namespace ad;\n");
    out.push_str("AD_DECLARE_FP64_LITERAL_SHIMS()\n");
    match mode {
        AdMode::TangentLinear => {
            out.push_str("using ad_t = ad::Dual<ad_scalar_t>;\n");
            out.push_str("using ad_in_ptr = ad::DualInPtr<ad_scalar_t>;\n");
            out.push_str("using ad_out_ptr = ad::DualOutPtr<ad_scalar_t>;\n");
            out.push_str("using ad_inout_ptr = ad::DualInOutPtr<ad_scalar_t>;\n");
            if needs_mut_ptr { out.push_str("using ad_mut_ptr = ad::DualMutPtr<ad_scalar_t>;\n"); }
            if needs_shared_alias {
                out.push_str("using ad_shared_t = ad::SharedDual<ad_scalar_t>;\n");
            }
            if needs_ad_wide {
                out.push_str("using ad_wide_t = ad::Dual<double>;\n#undef AD_WIDE\n#define AD_WIDE ad_wide_t\n");
            } else if allow_widening && unit.scalar_type != "double" {
                out.push_str("using ad_wide_t = ad::Dual<double>;\n");
            }
            out.push('\n');
        }
        AdMode::Reverse => {
            out.push_str("using ad_t = ad::RevVar<ad_scalar_t>;\n");
            out.push_str("using ad_in_ptr = ad::RevInPtr<ad_scalar_t>;\n");
            out.push_str("using ad_out_ptr = ad::RevOutPtr<ad_scalar_t>;\n");
            out.push_str("using ad_inout_ptr = ad::RevInOutPtr<ad_scalar_t>;\n");
            if needs_mut_ptr { out.push_str("using ad_mut_ptr = ad::RevMutPtr<ad_scalar_t>;\n"); }
            if needs_shared_alias {
                out.push_str("using ad_shared_t = ad::SharedRev<ad_scalar_t>;\n");
            }
            if needs_ad_wide {
                out.push_str("using ad_wide_t = ad::RevWide<ad_scalar_t>;\n#undef AD_WIDE\n#define AD_WIDE ad_wide_t\n");
            } else if allow_widening && unit.scalar_type != "double" {
                out.push_str("using ad_wide_t = ad::RevWide<ad_scalar_t>;\n");
            }
            out.push('\n');
        }
    }

    let empty_ptrs = HashSet::new();
    let empty_roles: std::collections::HashMap<String, &'static str> = std::collections::HashMap::new();
    let code_toks_only: Vec<&str> = toks.iter().filter(|t| t.is_code()).map(|t| t.text.as_str()).collect();
    let unit_has_real_typedef = code_toks_only.windows(3).any(|c| c == ["typedef", "float", "real"]);
    // If a unit has `typedef float real;` and mixes `real` and `float`, rewrite both in non-passive helpers & structs.
    let helper_extra_scalar: Option<&str> = if unit.scalar_type == "real" && unit_has_real_typedef {
        Some("float")
    } else if unit.scalar_type == "float" && unit_has_real_typedef {
        Some("real")
    } else if unit.scalar_type == "real"
        && unit.items.iter().any(|it| matches!(it, TopItem::GlobalKernel { scalar_type: ks, .. } if ks == "float"))
    {
        Some("float")
    } else if unit.scalar_type == "double" && unit_has_real_typedef && allow_widening {
        Some("float")
    } else {
        None
    };
    let mut kernels_buf = String::new();
    let mut tpl_ptr_pos: std::collections::HashMap<String, HashSet<usize>> = std::collections::HashMap::new();
    for item in &unit.items {
        if let TopItem::DeviceFunc { name, params, .. } = item {
            let all_prim = !params.iter().any(|p| matches!(p.base_type.as_str(), "R8" | "R4" | "ad_t" | "ad_wide_t"));
            if is_passive_math_helper_name(name) && all_prim {
                continue;
            }
            for (idx, p) in params.iter().enumerate() {
                let is_act = p.is_active_scalar_type
                    || helper_extra_scalar.map(|e| p.base_type == e).unwrap_or(false)
                    || (allow_widening && p.base_type == "double");
                let has_eq = (p.start..p.end).any(|k| toks[k].is_punct("="));
                if p.ptr_depth == 1 && is_act && !has_eq {
                    tpl_ptr_pos.entry(name.clone()).or_default().insert(idx);
                }
            }
        }
    }
    let mut deferred_undefs = String::new();
    let mut saw_first_kernel = false;
    let mut exported_types: BTreeSet<String> = BTreeSet::new();
    let mut defined_types: HashSet<String> = HashSet::new();
    let mut emitted_math_wrappers: HashSet<String> = HashSet::new();
    let mut emitted_kernels: HashSet<String> = HashSet::new();
    // Track enclosing top-level `#if/#ifdef/#ifndef/#else/#elif/#endif` guards so moved
    // `__global__` kernels keep the exact same preprocessor visibility as the helpers they call.
    let mut pp_cond_stack: Vec<Vec<String>> = Vec::new();
    let mut macro_bodies: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    for t in toks {
        if t.kind == TokKind::Preprocessor {
            let tr = t.text.trim_start();
            if let Some(r) = tr.strip_prefix('#').and_then(|s| s.trim_start().strip_prefix("define")) {
                let r = r.trim_start();
                let mut parts = r.splitn(2, |c: char| c.is_whitespace() || c == '(');
                if let (Some(mn), Some(mb)) = (parts.next(), parts.next()) {
                    if !mn.is_empty() {
                        macro_bodies.entry(mn.to_string()).or_default().push_str(mb);
                        macro_bodies.entry(mn.to_string()).or_default().push(' ');
                    }
                }
            }
        }
    }

    // Record custom types defined inside detail_ns (structs + typedefs + usings)
    for item in &unit.items {
        match item {
            TopItem::StructDef { name, .. } => {
                defined_types.insert(name.clone());
            }
            TopItem::Verbatim(s, e) | TopItem::ConstDecl { start: s, end: e } => {
                for idx in *s..*e {
                    if toks[idx].is_ident("typedef") {
                        // last ident before `;` is typedef name
                        if let Some(semi) = (idx..*e).find(|&k| toks[k].is_punct(";")) {
                            if let Some(ti) = (idx..semi).rev().find(|&k| toks[k].kind == TokKind::Ident) {
                                defined_types.insert(toks[ti].text.clone());
                            }
                        }
                    } else if toks[idx].is_ident("using") {
                        if let Some(ti) = next_code_in(toks, idx + 1, *e) {
                            if toks[ti].kind == TokKind::Ident {
                                defined_types.insert(toks[ti].text.clone());
                            }
                        }
                    } else if toks[idx].is_ident("struct") {
                        if let Some(ti) = next_code_in(toks, idx + 1, *e) {
                            if toks[ti].kind == TokKind::Ident {
                                defined_types.insert(toks[ti].text.clone());
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    for item in &unit.items {
        match item {
            TopItem::Verbatim(s, e) => {
                for idx in *s..*e {
                    if hoisted_tok_idxs.contains(&idx) {
                        continue;
                    }
                    let t = &toks[idx];
                    if t.kind == TokKind::Preprocessor {
                        let tr = t.text.trim();
                        if let Some(rest) = tr.strip_prefix('#') {
                            let d = rest.trim_start();
                            if d.starts_with("ifdef") || d.starts_with("ifndef") || (d.starts_with("if") && d.as_bytes().get(2).map_or(false, |b| b.is_ascii_whitespace() || *b == b'(')) {
                                // Only track normal conditional guards (never `#ifndef AD_REAL` / `#pragma`)
                                pp_cond_stack.push(vec![tr.to_string()]);
                            } else if d.starts_with("elif") {
                                if let Some(frame) = pp_cond_stack.last_mut() {
                                    frame.push(tr.to_string());
                                }
                            } else if d.starts_with("else") {
                                if let Some(frame) = pp_cond_stack.last_mut() {
                                    frame.push("#else".to_string());
                                }
                            } else if d.starts_with("endif") {
                                pp_cond_stack.pop();
                            }
                        }
                    }
                    // Defer `#undef NAME` lines after the first __global__ kernel ONLY when `NAME`
                    // appears in already-deferred kernels (avoiding breaking helper-local #undefs like Noah NOPAC).
                    if saw_first_kernel && t.kind == TokKind::Preprocessor {
                        if let Some(rest) = t.text.trim_start().strip_prefix('#') {
                            if let Some(after_u) = rest.trim_start().strip_prefix("undef") {
                                let mname = after_u.trim().split_whitespace().next().unwrap_or("");
                                if !mname.is_empty() && kernels_buf.contains(mname) {
                                    deferred_undefs.push_str(&t.text);
                                    deferred_undefs.push('\n');
                                    continue;
                                }
                            }
                        }
                    }
                    // Guard any remaining bare system C header include inside NVRTC
                    if t.kind == TokKind::Preprocessor
                        && t.text.trim_start().starts_with("#include")
                        && is_nvrtc_system_include(&t.text)
                    {
                        out.push_str("#ifndef __CUDACC_RTC__\n");
                        out.push_str(&t.text);
                        out.push_str("\n#endif");
                        continue;
                    }
                    out.push_str(&t.text);
                }
                let verb_slice = render_tokens_raw(toks, *s, *e);
                if verb_slice.contains("namespace g64_log") && !emitted_math_wrappers.contains("g64_log::log") {
                    emitted_math_wrappers.insert("g64_log::log".to_string());
                    let m = if mode == AdMode::TangentLinear { "TL" } else { "AD" };
                    out.push_str(&format!(
                        "\nnamespace g64_log {{\nAD_WRAP_UNARY_MATH_{m}(log, g64_log::log, ad::p_log, (x.v > ad_scalar_t(0)) ? (ad_scalar_t(1) / x.v) : ad_scalar_t(0))\n}}\n"
                    ));
                }
                if verb_slice.contains("namespace g64_pow") && !emitted_math_wrappers.contains("g64_pow::pow") {
                    emitted_math_wrappers.insert("g64_pow::pow".to_string());
                    let m = if mode == AdMode::TangentLinear { "TL" } else { "AD" };
                    out.push_str(&format!(
                        "\nnamespace g64_pow {{\nAD_WRAP_POW_MATH_{m}(pow, g64_pow::pow, ad::p_pow)\n}}\n"
                    ));
                }
                if verb_slice.contains("namespace g64_exp") && !emitted_math_wrappers.contains("g64_exp::exp") {
                    emitted_math_wrappers.insert("g64_exp::exp".to_string());
                    let m = if mode == AdMode::TangentLinear { "TL" } else { "AD" };
                    out.push_str(&format!(
                        "\nnamespace g64_exp {{\nAD_WRAP_UNARY_MATH_{m}(exp, g64_exp::exp, ad::p_exp, v)\n}}\n"
                    ));
                }
                if verb_slice.contains("struct MynnColumn") && !emitted_math_wrappers.contains("MynnColumn_spec") {
                    emitted_math_wrappers.insert("MynnColumn_spec".to_string());
                    let ref_ty = if mode == AdMode::TangentLinear { "ad::DualMutRef<ad_scalar_t>" } else { "ad::RevMutRef<ad_scalar_t>" };
                    out.push_str(&format!(
                        "\ntemplate<> struct MynnColumn<const ad_t> {{\n    ad_in_ptr p;\n    size_t stride;\n    __device__ const ad_t operator[](size_t i) const {{ return p[i * stride]; }}\n    __device__ MynnColumn operator+(size_t i) const {{ return {{p + (ptrdiff_t)(i * stride), stride}}; }}\n}};\ntemplate<> struct MynnColumn<ad_t> {{\n    ad_mut_ptr p;\n    size_t stride;\n    __device__ operator MynnColumn<const ad_t>() const {{ return {{ad_in_ptr(p), stride}}; }}\n    __device__ {ref_ty} operator[](size_t i) const {{ return p[i * stride]; }}\n    __device__ MynnColumn operator+(size_t i) const {{ return {{p + (ptrdiff_t)(i * stride), stride}}; }}\n}};\n"
                    ));
                }
            }
            TopItem::ConstDecl { start, end } => {
                out.push_str(&render_tokens_raw(toks, *start, *end));
            }
            TopItem::StructDef { name: sname, start, end } => {
                // A struct a selected kernel receives only through a `const` passive pointer is host-packed data
                // (tables): its words carry no derivative and its layout is the host's, so it stays as written.
                let passive_table = unit.items.iter().any(|it| match it {
                    TopItem::GlobalKernel { name: kname, params, .. } => {
                        selected_kernels.map_or(true, |sel| sel.contains(kname))
                            && params.iter().any(|p| p.base_type == *sname && p.ptr_depth == 1 && p.is_const
                                && p.role == ArgRole::PassivePtr)
                    }
                    _ => false,
                });
                if passive_table || sname.starts_with("gt_") || sname.starts_with("g64_") || sname.starts_with("glibc_") || sname.starts_with("gfk_") {
                    out.push_str(&render_tokens_raw(toks, *start, *end));
                    continue;
                }
                let mut s_txt = rewrite_active_tokens(
                    toks,
                    *start,
                    *end,
                    &unit.scalar_type,
                    &empty_ptrs,
                    &empty_roles,
                    helper_extra_scalar,
                    allow_widening,
                );
                // If a struct holds `const ad_t *` fields (e.g. Diff1, VertmxColumn, YsuBep),
                // convert `const ad_t *a, *b;` member declarations to `ad_in_ptr a, b;` (stripping `*` on every declarator!).
                if (s_txt.contains("const ad_t*") || s_txt.contains("const ad_t *")) && !s_txt.contains("operator[]") {
                    let mut fixed = String::with_capacity(s_txt.len());
                    for line in s_txt.split_inclusive('\n') {
                        let trimmed = line.trim_start();
                        let is_field_decl = (trimmed.contains("const ad_t *") || trimmed.contains("const ad_t*"))
                            && !trimmed.contains('(')
                            && trimmed.contains(';');
                        if is_field_decl {
                            let replaced = line
                                .replacen("const ad_t *", "ad_in_ptr ", 1)
                                .replacen("const ad_t*", "ad_in_ptr ", 1);
                            if let Some(semi_idx) = replaced.find(';') {
                                let (head, tail) = replaced.split_at(semi_idx);
                                let head_clean = head.replace(", *", ", ").replace(",*", ", ");
                                fixed.push_str(&head_clean);
                                fixed.push_str(tail);
                            } else {
                                fixed.push_str(&replaced);
                            }
                        } else {
                            fixed.push_str(&line.replace("const ad_t *", "ad_in_ptr ").replace("const ad_t*", "ad_in_ptr "));
                        }
                    }
                    s_txt = fixed;
                }
                // Convert non-const `ad_t *` member declarations in plain structs (no operator[]) to `ad_mut_ptr`
                // so active out/inout/local pointers all bind cleanly (YsuTopo, SetcoefOut, FerSetupOut, GfSink, etc.).
                if (s_txt.contains("ad_t*") || s_txt.contains("ad_t *")) && !s_txt.contains("operator[]") && !s_txt.contains("operator()") && !s_txt.contains("reinterpret_cast") && !s_txt.contains("TfCol") && !s_txt.contains("ad_t &") && !s_txt.contains("ad_t&") && !s_txt.contains("template") {
                    let mut fixed2 = String::with_capacity(s_txt.len());
                    for line in s_txt.split_inclusive('\n') {
                        let trimmed = line.trim_start();
                        let is_mut_field = (trimmed.starts_with("ad_t *") || trimmed.starts_with("ad_t*"))
                            && !trimmed.contains('(')
                            && trimmed.contains(';');
                        if is_mut_field {
                            let replaced = line
                                .replacen("ad_t *", "ad_mut_ptr ", 1)
                                .replacen("ad_t*", "ad_mut_ptr ", 1);
                            if let Some(semi_idx) = replaced.find(';') {
                                let (head, tail) = replaced.split_at(semi_idx);
                                let head_clean = head.replace(", *", ", ").replace(",*", ", ");
                                fixed2.push_str(&head_clean);
                                fixed2.push_str(tail);
                            } else {
                                fixed2.push_str(&replaced);
                            }
                        } else {
                            fixed2.push_str(line);
                        }
                    }
                    s_txt = fixed2;
                }
                for rq in ["ad_in_ptr  __restrict__ ", "ad_in_ptr __restrict__ ", "ad_in_ptr  __restrict ", "ad_in_ptr __restrict ", "ad_in_ptr  restrict ", "ad_in_ptr restrict "] {
                    if s_txt.contains(rq) { s_txt = s_txt.replace(rq, "ad_in_ptr "); }
                }
                for rq in ["ad_mut_ptr  __restrict__ ", "ad_mut_ptr __restrict__ ", "ad_mut_ptr  __restrict ", "ad_mut_ptr __restrict ", "ad_mut_ptr  restrict ", "ad_mut_ptr restrict "] {
                    if s_txt.contains(rq) { s_txt = s_txt.replace(rq, "ad_mut_ptr "); }
                }
                out.push_str(&s_txt);
                if sname == "MynnColumn" {
                    let ref_ty = if mode == AdMode::TangentLinear { "ad::DualMutRef<ad_scalar_t>" } else { "ad::RevMutRef<ad_scalar_t>" };
                    out.push_str(&format!(
                        "\ntemplate<> struct MynnColumn<const ad_t> {{\n    ad_in_ptr p;\n    size_t stride;\n    __device__ const ad_t operator[](size_t i) const {{ return p[i * stride]; }}\n    __device__ MynnColumn operator+(size_t i) const {{ return {{p + (ptrdiff_t)(i * stride), stride}}; }}\n}};\ntemplate<> struct MynnColumn<ad_t> {{\n    ad_mut_ptr p;\n    size_t stride;\n    __device__ operator MynnColumn<const ad_t>() const {{ return {{ad_in_ptr(p), stride}}; }}\n    __device__ {ref_ty} operator[](size_t i) const {{ return p[i * stride]; }}\n    __device__ MynnColumn operator+(size_t i) const {{ return {{p + (ptrdiff_t)(i * stride), stride}}; }}\n}};\n"
                    ));
                }
            }
            TopItem::DeviceFwdDecl {
                name,
                start,
                params_open,
                params_close,
                end,
                params,
            } => {
                out.push_str(&emit_device_fwd_decl(
                    toks,
                    name,
                    *start,
                    *params_open,
                    *params_close,
                    *end,
                    params,
                    &unit.scalar_type,
                    helper_extra_scalar,
                    allow_widening,
                ));
            }
            TopItem::DeviceFunc {
                name,
                start,
                params_open,
                params_close,
                body_open,
                body_close,
                params,
                ..
            } => {
                out.push_str(&emit_device_func(
                    toks,
                    name,
                    *start,
                    *params_open,
                    *params_close,
                    *body_open,
                    *body_close,
                    params,
                    &unit.scalar_type,
                    helper_extra_scalar,
                    mode,
                    allow_widening,
                    &mut emitted_math_wrappers,
                ));
            }
            TopItem::GlobalKernel {
                name,
                params,
                body_open,
                body_close,
                scalar_type: k_scalar,
                ..
            } => {
                let keep = (!emitted_kernels.contains(name) || !pp_cond_stack.is_empty()) && match selected_kernels {
                    None => true,
                    Some(set) => set.contains(name),
                };
                if keep { emitted_kernels.insert(name.clone()); }
                saw_first_kernel = true;
                if keep {
                    for p in params {
                        if matches!(p.role, ArgRole::PassivePtr | ArgRole::PassiveScalar)
                            && !is_builtin_type(&p.base_type)
                            && defined_types.contains(&p.base_type)
                        {
                            exported_types.insert(p.base_type.clone());
                        }
                        if let Some(mb) = macro_bodies.get(&p.base_type) {
                            for dt in &defined_types {
                                if mb.contains(dt.as_str()) {
                                    exported_types.insert(dt.clone());
                                }
                            }
                        }
                        if unit_has_real_typedef && p.name.is_empty() && !p.base_type.is_empty()
                            && p.base_type.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
                        {
                            exported_types.insert("real".to_string());
                        }
                    }
                    let eff_scalar = if k_scalar.is_empty() {
                        &unit.scalar_type
                    } else {
                        k_scalar
                    };
                    // Re-open enclosing `#if`/`#ifdef`/`#ifndef` guards around this moved kernel
                    // (skipping file-level include guards like `#ifndef FOO_H`).
                    let mut open_guards: Vec<String> = Vec::new();
                    for frame in &pp_cond_stack {
                        let first = &frame[0];
                        let is_incl_guard = first.contains("_H") || first.contains("_CUH") || first.contains("ONCE");
                        if is_incl_guard && frame.len() == 1 {
                            continue;
                        }
                        if frame.len() == 1 {
                            open_guards.push(first.clone());
                        } else if frame.last().map(|s| s.as_str()) == Some("#else") {
                            // Negate `#if X` / `#ifdef X` / `#ifndef X`
                            let rest = first.trim_start_matches('#').trim_start();
                            if let Some(sym) = rest.strip_prefix("ifdef").map(|s| s.trim()) {
                                open_guards.push(format!("#ifndef {}", sym));
                            } else if let Some(sym) = rest.strip_prefix("ifndef").map(|s| s.trim()) {
                                open_guards.push(format!("#ifdef {}", sym));
                            } else if let Some(expr) = rest.strip_prefix("if").map(|s| s.trim()) {
                                open_guards.push(format!("#if !({})", expr));
                            }
                        } else if let Some(last_elif) = frame.last() {
                            if let Some(expr) = last_elif.trim_start_matches('#').trim_start().strip_prefix("elif").map(|s| s.trim()) {
                                open_guards.push(format!("#if {}", expr));
                            }
                        }
                    }
                    for g in &open_guards {
                        kernels_buf.push('\n');
                        kernels_buf.push_str(g);
                    }
                    kernels_buf.push_str(&emit_kernel(
                        toks,
                        name,
                        params,
                        *body_open,
                        *body_close,
                        eff_scalar,
                        unit_has_real_typedef,
                        &detail_ns,
                        mode,
                        allow_widening,
                    ));
                    for _ in &open_guards {
                        kernels_buf.push_str("\n#endif\n");
                    }
                }
            }
        }
    }

    out.push_str(&format!("\n}} // namespace {}\n", detail_ns));
    for ty in &exported_types {
        out.push_str(&format!("using {}::{};\n", detail_ns, ty));
    }
    out.push_str(&kernels_buf);
    if !deferred_undefs.is_empty() {
        out.push('\n');
        out.push_str(&deferred_undefs);
    }
    rewrite_templated_nullptr_args(&out, &tpl_ptr_pos)
}

pub fn generate_metadata_json(
    prov: &Provenance,
    unit: &ParsedUnit,
    selected_kernels: Option<&HashSet<String>>,
) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str(&format!("  \"source\": \"{}\",\n", prov.label.replace('\\', "/")));
    if let Some(h) = prov.sha256 {
        out.push_str(&format!("  \"source_sha256\": \"{}\",\n", h));
    }
    out.push_str(&format!("  \"scalar_type\": \"{}\",\n", unit.scalar_type));
    out.push_str("  \"kernels\": [\n");
    let mut first_k = true;
    for item in &unit.items {
        if let TopItem::GlobalKernel { name, params, .. } = item {
            if let Some(set) = selected_kernels {
                if !set.contains(name) {
                    continue;
                }
            }
            if !first_k {
                out.push_str(",\n");
            }
            first_k = false;
            out.push_str("    {\n");
            out.push_str(&format!("      \"name\": \"{}\",\n", name));
            out.push_str(&format!("      \"tl_name\": \"{}_tl\",\n", name));
            out.push_str(&format!("      \"ad_name\": \"{}_ad\",\n", name));
            out.push_str("      \"args\": [\n");
            let mut arr_id = 0u32;
            for (i, p) in params.iter().enumerate() {
                let id_field = if matches!(p.role, ArgRole::ActiveIn | ArgRole::ActiveInOut) {
                    let s = format!(", \"array_id\": {}", arr_id);
                    arr_id += 1;
                    s
                } else {
                    String::new()
                };
                let comma = if i + 1 < params.len() { "," } else { "" };
                out.push_str(&format!(
                    "        {{\"name\": \"{}\", \"type\": \"{}\", \"role\": \"{}\"{}}}{}\n",
                    p.name,
                    p.base_type,
                    p.role.as_str(),
                    id_field,
                    comma
                ));
            }
            out.push_str("      ]\n");
            out.push_str("    }");
        }
    }
    out.push_str("\n  ]\n}\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{lexer, parser};

    #[test]
    fn generates_tl_and_ad_without_absolute_paths() {
        let sample = r#"
__global__ void simple_add(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = a[i] * b[i] + sinf(a[i]);
        out[i] = x;
    }
}
"#;
        let toks = lexer::tokenize(sample);
        let unit = parser::parse_cuda(&toks, Some("float"), None).expect("parse sample");
        let prov = Provenance { label: "simple_add.cu", sha256: Some("ab12"), notice: Some("test notice") };
        let tl = generate_source(&prov, "simple_add", &toks, &unit, None, AdMode::TangentLinear);
        let ad = generate_source(&prov, "simple_add", &toks, &unit, None, AdMode::Reverse);
        let meta = generate_metadata_json(&prov, &unit, None);
        assert!(tl.contains("simple_add_tl"));
        assert!(ad.contains("simple_add_ad"));
        assert!(tl.starts_with("// Generated by cuda-ad-gen (TL mode) from simple_add.cu."));
        assert!(ad.contains("// Forward source sha256: ab12\n// Notice: test notice\n"));
        assert!(meta.contains("\"source\": \"simple_add.cu\""));
        assert!(meta.contains("\"source_sha256\": \"ab12\""));
    }

    #[test]
    fn fault8_sas_workspace_macro_classifies_ws_as_workspace() {
        let sample = r#"
extern "C" __global__ void sas_ksas_column(const float* t3d, float* rthcuten, float* ws, int n) {
#define W_(s, k) ws[(s) * n + (k)]
#define F_(a, k) a[(k)]
    W_(0, 0) = F_(t3d, 0);
    F_(rthcuten, 0) = W_(0, 0) - F_(t3d, 0);
}
"#;
        let toks = lexer::tokenize(sample);
        let unit = parser::parse_cuda(&toks, None, None).expect("parse sas");
        let prov = Provenance { label: "sas.cu", sha256: None, notice: None };
        let meta = generate_metadata_json(&prov, &unit, None);
        assert!(meta.contains("{\"name\": \"ws\", \"type\": \"float\", \"role\": \"workspace\"}"), "{}", meta);
        assert!(meta.contains("{\"name\": \"rthcuten\", \"type\": \"float\", \"role\": \"out\"}"), "{}", meta);
    }

    #[test]
    fn fault3_macro_output_classifies_as_out() {
        let sample = r#"
extern "C" __global__ void setalb(const float* x, float* sfcalb, int n) {
#define SA(k) sfcalb[(k)]
    SA(0) = x[0] * 2.0f;
}
"#;
        let toks = lexer::tokenize(sample);
        let unit = parser::parse_cuda(&toks, None, None).expect("parse setalb");
        let prov = Provenance { label: "setalb.cu", sha256: None, notice: None };
        let meta = generate_metadata_json(&prov, &unit, None);
        assert!(meta.contains("{\"name\": \"sfcalb\", \"type\": \"float\", \"role\": \"out\"}"), "{}", meta);
    }

    #[test]
    fn extern_c_block_and_ifdef_braces_parse_cleanly() {
        let sample = r#"
extern "C" {
__global__ void uh_k(const float* a, float* b) {
#ifdef FOO
    if (a[0] > 0.f) {
#else
    if (a[0] >= 0.f) {
#endif
        b[0] = a[0];
    }
}
}
"#;
        let toks = lexer::tokenize(sample);
        let unit = parser::parse_cuda(&toks, None, None).expect("parse extern C + ifdef");
        assert!(unit.items.iter().any(|it| matches!(it, TopItem::GlobalKernel { name, .. } if name == "uh_k")));
    }

    #[test]
    fn ptx_rn_asm_rewrites_to_ad_rn() {
        let sample = r#"
static __device__ __forceinline__ float arn_add(float a, float b) {
    float r;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__global__ void k(const float* a, float* b) { b[0] = arn_add(a[0], 1.0f); }
"#;
        let toks = lexer::tokenize(sample);
        let unit = parser::parse_cuda(&toks, None, None).expect("parse asm");
        let prov = Provenance { label: "k.cu", sha256: None, notice: None };
        let tl = generate_source(&prov, "k", &toks, &unit, None, AdMode::TangentLinear);
        assert!(tl.contains("r = ad::__fadd_rn(a, b);"), "{}", tl);
    }

    #[test]
    fn passive_typedef_pointer_is_named_through_the_detail_namespace() {
        let src = r#"
#ifndef REAL_T
#define REAL_T double
#endif
typedef REAL_T real;
extern "C" __global__
void masked_scale(const real* __restrict__ x, const real* __restrict__ mask, real* __restrict__ y, real k, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = mask[i] * k * x[i] * x[i];
}
"#;
        let spec = crate::json::parse_json(r#"{"kernels": {"masked_scale": {"args": {"mask": "passive"}}}}"#).unwrap();
        let toks = crate::lexer::tokenize(src);
        let unit = crate::parser::parse_cuda(&toks, None, Some(&spec)).expect("parse");
        let prov = Provenance { label: "passive_typedef.cu", sha256: None, notice: None };
        let tl = generate_source(&prov, "passive_typedef", &toks, &unit, None, AdMode::TangentLinear);
        assert!(tl.contains("const ad_passive_typedef_tl_detail::real* __restrict__ mask"), "{}", tl);
    }

    #[test]
    fn ifdef_in_kernel_params_skips_undefined_macro_args() {
        let src = r#"
__global__ void k(const float* a,
#if UNDEFINED_FLAG
                  const float* skipped,
#endif
                  float* b, int n) {
    int i = threadIdx.x;
    if (i < n) b[i] = a[i] * 2.0f;
}
"#;
        let toks = crate::lexer::tokenize(src);
        let unit = crate::parser::parse_cuda(&toks, None, None).unwrap();
        let names: Vec<String> = match &unit.items.iter().find(|it| matches!(it, TopItem::GlobalKernel { .. })).unwrap() {
            TopItem::GlobalKernel { params, .. } => params.iter().map(|p| p.name.clone()).collect(),
            _ => unreachable!(),
        };
        assert_eq!(names, vec!["a", "b", "n"]);
    }

    #[test]
    fn chained_and_multidecl_pointer_aliases_and_deferred_undefs() {
        let src = r#"
#define S(a,b) ((a)-(b))
__global__ void k(const float* p, float* out, int n) {
    const float *a = p, *b = a + n;
    const float *c = b + n;
    out[0] = S(c[0], a[0]);
}
#undef S
"#;
        let toks = crate::lexer::tokenize(src);
        let unit = crate::parser::parse_cuda(&toks, None, None).unwrap();
        let prov = Provenance { label: "test.cu", sha256: None, notice: None };
        let tl = generate_source(&prov, "test", &toks, &unit, None, AdMode::TangentLinear);
        assert!(tl.contains("auto a ="), "missing auto a: {}", tl);
        assert!(tl.contains("auto b ="), "missing auto b: {}", tl);
        assert!(tl.contains("auto c ="), "missing auto c: {}", tl);
        let k_pos = tl.find("void k_tl").unwrap();
        let u_pos = tl.find("#undef S").unwrap();
        assert!(u_pos > k_pos, "#undef S must be deferred after k_tl");
    }

    #[test]
    fn gpuwm_ad_mode_forward_arm_is_skipped_and_ad_wide_is_bound() {
        let src = r#"
#ifndef AD_WIDE
#define AD_WIDE double
#endif
__global__ void k(const float* x, float* y, int n) {
    int i = threadIdx.x;
    if (i < n) {
#ifdef GPUWM_AD_MODE
        AD_WIDE w = AD_WIDEN(x[i]);
        y[i] = AD_NARROW(w * w);
#else
        double w = (double)x[i];
        y[i] = (float)(w * w);
#endif
    }
}
"#;
        let toks = crate::lexer::tokenize(src);
        let unit = crate::parser::parse_cuda(&toks, None, None).unwrap();
        let refs = crate::refuse::scan_unit(&toks, &unit);
        assert!(refs.is_empty(), "forward #else arm must not trigger refusal: {:?}", refs);
        let prov = Provenance { label: "ad_wide_test.cu", sha256: None, notice: None };
        let tl = generate_source(&prov, "ad_wide_test", &toks, &unit, None, AdMode::TangentLinear);
        let ad = generate_source(&prov, "ad_wide_test", &toks, &unit, None, AdMode::Reverse);
        assert!(tl.contains("#define AD_WIDE ad_wide_t"), "{}", tl);
        assert!(ad.contains("using ad_wide_t = ad::RevWide<ad_scalar_t>;"), "{}", ad);
    }

    #[test]
    fn allow_widening_opt_in_accepts_active_double_cast() {
        let src = r#"
__global__ void k(const float* a, float* b, int n) {
    int i = threadIdx.x;
    if (i < n) {
        double x = (double)a[i];
        b[i] = (float)(x * x);
    }
}
"#;
        let toks = crate::lexer::tokenize(src);
        let unit = crate::parser::parse_cuda(&toks, None, None).unwrap();
        assert!(!crate::refuse::scan_unit_with_options(&toks, &unit, false).is_empty());
        assert!(crate::refuse::scan_unit_with_options(&toks, &unit, true).is_empty());
        let prov = Provenance { label: "w.cu", sha256: None, notice: None };
        let tl = generate_source_with_options(&prov, "w", &toks, &unit, None, AdMode::TangentLinear, true);
        assert!(tl.contains("using ad_wide_t = ad::Dual<double>;"));
        assert!(tl.contains("ad_wide_t x = (ad_wide_t)a[i];"));
    }

    #[test]
    fn allow_widening_takes_the_rrtm_driver_call_double_casts() {
        // woof-nam phys_rrtm_driver_call.cu lines 207 and 214: active float values widened to
        // double for one expression and narrowed back. Refused by default; under
        // --allow-widening every cast keeps the derivative (no plain `(double)` is left).
        let src = r#"
extern "C" __global__ void phys_rrtm_driver_call(const float* P_PHY, const float* OMGALF, float* PRSLK, float* VVEL) {
    float prsl = P_PHY[0] / 1000.0f;
    PRSLK[0] = (float)pow((double)prsl * 0.01, (double)0.2857f);
    VVEL[0] = (float)((double)OMGALF[0] * 1000.0 * (double)prsl);
}
"#;
        let toks = crate::lexer::tokenize(src);
        let unit = crate::parser::parse_cuda(&toks, Some("float"), None).unwrap();
        assert_eq!(crate::refuse::scan_unit_with_options(&toks, &unit, false).len(), 3);
        assert!(crate::refuse::scan_unit_with_options(&toks, &unit, true).is_empty());
        let prov = Provenance { label: "phys_rrtm_driver_call.cu", sha256: None, notice: None };
        for mode in [AdMode::TangentLinear, AdMode::Reverse] {
            let out = generate_source_with_options(&prov, "drv", &toks, &unit, None, mode, true);
            assert!(!out.contains("(double)"), "a plain (double) cast is left:\n{}", out);
            assert!(out.contains("(ad_wide_t)prsl"), "{}", out);
            assert!(out.contains("(ad_wide_t)OMGALF[0]"), "{}", out);
            assert!(out.contains("PRSLK[0] = (ad_t)pow("), "{}", out);
        }
    }

    #[test]
    fn inout_params_omit_restrict_for_sm89_aliasing_safety() {
        let src = r#"
extern "C" __global__
void update_state(const float* __restrict__ a, float* __restrict__ state, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) state[i] = state[i] + 2.0f * a[i];
}
"#;
        let toks = crate::lexer::tokenize(src);
        let unit = crate::parser::parse_cuda(&toks, None, None).unwrap();
        let prov = Provenance { label: "inout_restrict.cu", sha256: None, notice: None };
        let tl = generate_source(&prov, "inout_restrict", &toks, &unit, None, AdMode::TangentLinear);
        let ad = generate_source(&prov, "inout_restrict", &toks, &unit, None, AdMode::Reverse);
        for pat in [
            "__restrict__ _ad_vin_state",
            "__restrict__ _ad_din_state",
            "__restrict__ _ad_vout_state",
            "__restrict__ _ad_dout_state",
            "__restrict__ _ad_gy_state",
            "__restrict__ _ad_gx_state",
        ] {
            assert!(!tl.contains(pat), "TL must not emit `{}`:\n{}", pat, tl);
            assert!(!ad.contains(pat), "AD must not emit `{}`:\n{}", pat, ad);
        }
        assert!(tl.contains("const ad_scalar_t* _ad_vin_state"));
        assert!(tl.contains("ad_scalar_t* _ad_vout_state"));
        assert!(ad.contains("const ad_scalar_t* _ad_vin_state"));
        assert!(ad.contains("ad_scalar_t* _ad_gx_state"));
    }

    #[test]
    fn allow_widening_still_refuses_cross_thread_double_shared() {
        let src = r#"
__global__ void reduce_blk(const float* x, float* out, int n) {
    __shared__ double s[32];
    int t = threadIdx.x;
    s[t] = (t < n) ? (double)x[t] : 0.0;
    __syncthreads();
    if (t == 0) out[0] = (float)(s[0] + s[1]);
}
"#;
        let toks = crate::lexer::tokenize(src);
        let unit = crate::parser::parse_cuda(&toks, None, None).unwrap();
        let refs = crate::refuse::scan_unit_with_options(&toks, &unit, true);
        assert!(
            refs.iter().any(|r| r.what.contains("__shared__")),
            "expected cross-thread __shared__ double refusal under --allow-widening, got {:?}",
            refs
        );
    }

    #[test]
    fn ref_alias_writes_classify_inout() {
        let sample = r#"
extern "C" __global__ void upd(float* cwm, const float* dt, int n) {
    int p = threadIdx.x;
    float& CWM = cwm[p];
    CWM = CWM + dt[p];
}
"#;
        let toks = lexer::tokenize(sample);
        let unit = parser::parse_cuda(&toks, None, None).expect("parse upd");
        let prov = Provenance { label: "upd.cu", sha256: None, notice: None };
        let meta = generate_metadata_json(&prov, &unit, None);
        assert!(meta.contains("{\"name\": \"cwm\", \"type\": \"float\", \"role\": \"inout\", \"array_id\": 0}"), "{}", meta);
    }
}

#[cfg(test)]
mod passive_typedef_tests {
    use super::*;
    use crate::{json, lexer, parser};

    #[test]
    fn passive_typedef_pointer_is_named_through_the_detail_namespace() {
        // The passive-typedef case: the typedef lives in the detail
        // namespace, the kernel signature at global scope.
        let src = "#ifndef REAL_T\n#define REAL_T double\n#endif\ntypedef REAL_T real;\n\
                   extern \"C\" __global__\nvoid masked_scale(const real* __restrict__ x, \
                   const real* __restrict__ mask, real* __restrict__ y, real k, int n)\n{\n\
                   int i = blockIdx.x * blockDim.x + threadIdx.x;\n if (i >= n) return;\n\
                   y[i] = mask[i] * k * x[i] * x[i];\n}\n";
        let spec = json::parse_json("{\"kernels\": {\"masked_scale\": {\"args\": {\"mask\": \"passive\"}}}}").unwrap();
        let toks = lexer::tokenize(src);
        let unit = parser::parse_cuda(&toks, None, Some(&spec)).expect("parse");
        let prov = Provenance { label: "passive_typedef.cu", sha256: None, notice: None };
        let tl = generate_source(&prov, "passive_typedef", &toks, &unit, None, AdMode::TangentLinear);
        assert!(tl.contains("const ad_passive_typedef_tl_detail::real* __restrict__ mask"), "{}", tl);
    }
}

#[cfg(test)]
mod alias_tests {
    use super::*;
    use crate::{lexer, parser};

    fn signature(src: &str, mode: AdMode) -> String {
        let toks = lexer::tokenize(src);
        let unit = parser::parse_cuda(&toks, None, None).expect("parse");
        let prov = Provenance { label: "k.cu", sha256: None, notice: None };
        let out = generate_source(&prov, "k", &toks, &unit, None, mode);
        let start = out.find("extern \"C\" __global__").expect("kernel");
        let end = out[start..].find('{').expect("body") + start;
        out[start..end].to_string()
    }

    #[test]
    fn frontier_v5_params_before_ifdef_struct_multidecl_fwddecl_and_nullptr() {
        let src = r#"
struct Col { const float * __restrict__ a, *b; };
__device__ void helper(float* dst, const float* src, int n);
extern "C" __device__ void helper(float* dst, const float* src, int n) {
    if (dst) dst[0] = src[0];
}
#ifdef OPTIONAL_EXTRA
__device__ float opt_fn(float x) { return x * 2.0f; }
extern "C" __global__ void opt_k(const float* x, float* y) { y[0] = opt_fn(x[0]); }
#endif
extern "C" __global__ void main_k(const float* x, float* y, int ny, int nx
#if UNDEF_FLAG
, const float* extra
#endif
) {
    helper(nullptr, x, nx + ny);
    y[0] = x[0];
}
"#;
        let toks = crate::lexer::tokenize(src);
        let unit = crate::parser::parse_cuda(&toks, None, None).unwrap();
        let prov = Provenance { label: "test.cu", sha256: None, notice: None };
        let tl = generate_source_with_options(&prov, "test_v5", &toks, &unit, None, AdMode::TangentLinear, true);
        assert!(tl.contains("ad_in_ptr a, b;"), "multidecl struct:\n{}", tl);
        assert!(!tl.contains("ad_in_ptr __restrict__"), "restrict stripped:\n{}", tl);
        assert!(tl.contains("int nx)"), "param before #if preserved:\n{}", tl);
        assert!(tl.contains("helper((ad_t*)nullptr, x, nx + ny)"), "nullptr cast:\n{}", tl);
        assert!(!tl.contains("extern \"C\" __device__ void helper"), "extern C stripped on template:\n{}", tl);
        assert!(tl.contains("#ifdef OPTIONAL_EXTRA") && tl.contains("void opt_k_tl"), "kernel guard:\n{}", tl);
    }

    #[test]
    fn inout_views_are_never_restrict() {
        // The value and tangent (adjoint) views of an in-out array name one array; the
        // in-out read goes through either, so no view of it may promise no aliasing
        // (golden inout_rw: wrong on sm_89 when `_ad_vin_` was restrict).
        let src = "extern \"C\" __global__ void k(float* __restrict__ a, const float* __restrict__ b, int n) {\n\
                   int i = threadIdx.x; if (i >= n) return;\n a[i] = a[i] * b[i];\n a[i] = a[i] + 1.0f;\n}\n";
        for mode in [AdMode::TangentLinear, AdMode::Reverse] {
            let sig = signature(src, mode);
            for view in ["_ad_vin_a", "_ad_din_a", "_ad_vout_a", "_ad_dout_a", "_ad_gy_a", "_ad_gx_a"] {
                assert!(!sig.contains(&format!("__restrict__ {}", view)), "{}", sig);
            }
            // b is restrict in the forward: its views keep the promise
            assert!(sig.contains("__restrict__ _ad_v_b"), "{}", sig);
        }
    }

    #[test]
    fn views_follow_the_forward_restrict() {
        // Without the forward's own restrict the engine may bind x and y to one array.
        let src = "extern \"C\" __global__ void k(const float* x, float* y, int n) {\n\
                   int i = threadIdx.x; if (i >= n) return;\n y[i] = 2.0f * x[i];\n}\n";
        for mode in [AdMode::TangentLinear, AdMode::Reverse] {
            let sig = signature(src, mode);
            assert!(!sig.contains("__restrict__"), "{}", sig);
        }
    }

    #[test]
    fn ref_alias_writes_classify_inout() {
        // A reference alias: `float& CWM = cwm[p]; CWM = ...` writes cwm.
        let sample = r#"
extern "C" __global__ void upd(float* cwm, const float* dt, int n) {
    int p = threadIdx.x;
    float& CWM = cwm[p];
    CWM = CWM + dt[p];
}
"#;
        let toks = lexer::tokenize(sample);
        let unit = parser::parse_cuda(&toks, None, None).expect("parse upd");
        let prov = Provenance { label: "upd.cu", sha256: None, notice: None };
        let meta = generate_metadata_json(&prov, &unit, None);
        assert!(meta.contains("{\"name\": \"cwm\", \"type\": \"float\", \"role\": \"inout\", \"array_id\": 0}"), "{}", meta);
    }
}
