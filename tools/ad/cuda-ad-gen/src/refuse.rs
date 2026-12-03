// SPDX-License-Identifier: Apache-2.0
// Refusals: kernel constructs whose derivative operator overloading would lose
// or get wrong.  The generator stops and names the line instead of writing a
// file that compiles to a wrong derivative or fails later in NVRTC.
use crate::lexer::{TokKind, Token};
use crate::parser::{is_passive_math_helper_name, is_passive_math_namespace, ParsedUnit, TopItem};
use std::collections::HashSet;

/// Fast approximate intrinsics, warp exchanges and votes, and nextafter.
/// Analytical math functions (`fmod`, `remainder`, `sincos`, `ldexp`, `scalbn`,
/// `frexp`, `modf`) and exact IEEE-RN intrinsics (`__fadd_rn`, `__frcp_rn`,
/// `__frsqrt_rn`, etc.) are now differentiated directly in `ad_dual_rev.cuh`.
const REFUSED_CALLS: &[&str] = &[
    "__exp10f", "__logf", "__log2f", "__log10f", "__sinf", "__cosf",
    "__tanf", "__sincosf", "__saturatef", "__frcp_rz", "__frcp_ru",
    "__frcp_rd", "__reduce_add_sync", "ilogb", "ilogbf", "nextafter", "nextafterf",
];

/// Warp shuffle intrinsics: refused ONLY when the shuffled value argument is an active variable.
/// Passive integer lane exchanges (e.g. error flags, warp scheduling counters) and boolean votes
/// (`__ballot_sync`, `__any_sync`, `__all_sync`) never carry floating-point derivatives and are allowed.
const SHFL_SYNC_CALLS: &[&str] = &[
    "__shfl_sync", "__shfl_up_sync", "__shfl_down_sync", "__shfl_xor_sync",
];
const SHFL_LEGACY_CALLS: &[&str] = &[
    "__shfl", "__shfl_up", "__shfl_down", "__shfl_xor",
];

/// Atomic intrinsics: refused ONLY when an active variable appears in their arguments.
/// Passive `int*`/`unsigned*` error flags and counters (e.g. `atomicExch(invalid, 1)`) are allowed.
const ATOMIC_CALLS: &[&str] = &[
    "atomicAdd", "atomicSub", "atomicExch", "atomicMin", "atomicMax", "atomicCAS",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    pub line: usize,
    pub what: String,
}

fn next_code(toks: &[Token], mut i: usize) -> Option<usize> {
    while i < toks.len() {
        if toks[i].is_code() {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn is_float_type(word: &str) -> bool {
    word == "float" || word == "double"
}

/// The floating type `real` (or the detected active type) names in this unit.
pub fn concrete_active_type(toks: &[Token], scalar_type: &str) -> String {
    if is_float_type(scalar_type) {
        return scalar_type.to_string();
    }
    for i in 0..toks.len() {
        if toks[i].is_ident("typedef") {
            if let Some(a) = next_code(toks, i + 1) {
                if let Some(b) = next_code(toks, a + 1) {
                    if is_float_type(&toks[a].text) && toks[b].is_ident(scalar_type) {
                        return toks[a].text.clone();
                    }
                }
            }
        }
        if toks[i].is_ident("using") {
            if let Some(a) = next_code(toks, i + 1) {
                if toks[a].is_ident(scalar_type) {
                    if let Some(eq) = next_code(toks, a + 1) {
                        if let Some(b) = next_code(toks, eq + 1) {
                            if toks[eq].is_punct("=") && is_float_type(&toks[b].text) {
                                return toks[b].text.clone();
                            }
                        }
                    }
                }
            }
        }
    }
    "float".to_string()
}

fn active_names(toks: &[Token], start: usize, end: usize, scalar_type: &str) -> HashSet<String> {
    let mut names = HashSet::new();
    let mut i = start;
    while i < end {
        let t = &toks[i];
        if t.kind == TokKind::Ident && t.text == scalar_type {
            let mut j = i + 1;
            let mut depth = 0i32;
            let mut expect_name = true;
            while j < end {
                let u = &toks[j];
                if !u.is_code() {
                    j += 1;
                    continue;
                }
                if u.kind == TokKind::Punct {
                    match u.text.as_str() {
                        "(" | "[" | "{" => depth += 1,
                        ")" | "]" | "}" => {
                            if depth == 0 {
                                break;
                            }
                            depth -= 1;
                        }
                        ";" if depth == 0 => break,
                        "," if depth == 0 => expect_name = true,
                        "=" if depth == 0 => expect_name = false,
                        _ => {}
                    }
                    j += 1;
                    continue;
                }
                if u.kind == TokKind::Ident && depth == 0 && expect_name {
                    // An identifier followed by another identifier is a type: after a comma a
                    // parameter list (`real dt, int nz`) or a declaration switches type, and
                    // what follows is not of the active type (openbc: `unsigned` was taken for
                    // an active name, and an integer counter's atomicAdd refused the unit).
                    let follows = (j + 1..end).find(|&q| toks[q].is_code());
                    let is_type = follows.map_or(false, |q| toks[q].kind == TokKind::Ident);
                    match u.text.as_str() {
                        "const" | "__restrict__" | "restrict" | "__restrict" | "volatile" => {}
                        _ if is_type => break,
                        _ => {
                            names.insert(u.text.clone());
                            expect_name = false;
                        }
                    }
                }
                j += 1;
            }
        }
        i += 1;
    }
    names
}

/// Active variable names declared in the enclosing function (plus passive-int exclusions)
/// so an unrelated `float i;` or `float err;` in function A never falsely flags an `int* err`
/// or `int i` atomic in function B.
fn local_active_names_around(toks: &[Token], pos: usize, start: usize, end: usize, scalar_type: &str) -> HashSet<String> {
    let mut best_open = start;
    let mut best_close = end;
    let mut depth = 0i32;
    let mut cur_open = start;
    for k in start..end {
        if toks[k].is_punct("{") {
            if depth == 0 {
                cur_open = k;
            }
            depth += 1;
        } else if toks[k].is_punct("}") {
            depth -= 1;
            if depth == 0 {
                if cur_open <= pos && pos <= k {
                    let mut sig = cur_open;
                    while sig > start {
                        sig -= 1;
                        if toks[sig].is_punct(";") || toks[sig].is_punct("}") {
                            sig += 1;
                            break;
                        }
                    }
                    best_open = sig;
                    best_close = k + 1;
                    break;
                }
            }
        }
    }
    let mut loc = active_names(toks, best_open, best_close, scalar_type);
    let mut k = best_open;
    while k < best_close {
        let tk = &toks[k];
        if tk.kind == TokKind::Ident
            && matches!(
                tk.text.as_str(),
                "int" | "unsigned" | "long" | "short" | "size_t" | "uint32_t" | "int32_t" | "int64_t" | "uint64_t" | "bool"
            )
        {
            let mut j = k + 1;
            let mut d = 0i32;
            let mut expect = true;
            while j < best_close {
                let u = &toks[j];
                if !u.is_code() { j += 1; continue; }
                if u.kind == TokKind::Punct {
                    match u.text.as_str() {
                        "(" | "[" | "{" => d += 1,
                        ")" | "]" | "}" => { if d == 0 { break; } d -= 1; }
                        ";" if d == 0 => break,
                        "," if d == 0 => expect = true,
                        "=" if d == 0 => expect = false,
                        _ => {}
                    }
                    j += 1;
                    continue;
                }
                if u.kind == TokKind::Ident && d == 0 && expect {
                    match u.text.as_str() {
                        "int" | "unsigned" | "long" | "short" | "const" | "__restrict__" | "restrict" | "__restrict" | "volatile" => {}
                        _ => {
                            let follows = (j + 1..best_close).find(|&q| toks[q].is_code());
                            let is_type = follows.map_or(false, |q| toks[q].kind == TokKind::Ident);
                            if is_type { break; }
                            loc.remove(&u.text);
                            expect = false;
                        }
                    }
                }
                j += 1;
            }
        }
        k += 1;
    }
    for kw in ["int", "unsigned", "long", "short", "float", "double", "void", "size_t", "const", "static", "bool"] {
        loc.remove(kw);
    }
    loc
}

/// Check whether argument `arg_idx` (0-based) of a call starting at `open` (`(`) contains an active name.
/// When `ignore_subscript` is true, identifiers inside `[...]` are skipped (e.g., `&counts[inc > 0 ? 0 : 1]`
/// targets passive `counts`, not active `inc`).
fn active_in_call_arg(
    toks: &[Token],
    open: usize,
    arg_idx: usize,
    names: &HashSet<String>,
    ignore_subscript: bool,
) -> Option<String> {
    let mut depth = 0i32;
    let mut brk = 0i32;
    let mut cur_arg = 0usize;
    let mut i = open + 1;
    // Skip C-style cast to integer at start of the target argument
    while i < toks.len() {
        let t = &toks[i];
        if !t.is_code() { i += 1; continue; }
        if t.is_punct("(") {
            if cur_arg == arg_idx && depth == 0 && brk == 0 {
                if let Some(ty) = next_code(toks, i + 1) {
                    if matches!(toks[ty].text.as_str(), "int" | "unsigned" | "long" | "short" | "size_t" | "uint32_t" | "int32_t" | "int64_t" | "uint64_t") {
                        return None;
                    }
                }
            }
            depth += 1;
        } else if t.is_punct(")") {
            if depth == 0 { break; }
            depth -= 1;
        } else if t.is_punct("[") {
            brk += 1;
        } else if t.is_punct("]") {
            if brk > 0 { brk -= 1; }
        } else if t.is_punct(",") && depth == 0 && brk == 0 {
            cur_arg += 1;
        } else if cur_arg == arg_idx {
            if !(ignore_subscript && brk > 0) && t.kind == TokKind::Ident && names.contains(&t.text) {
                return Some(t.text.clone());
            }
        }
        i += 1;
    }
    None
}

fn active_in_atomic_call(toks: &[Token], open: usize, names: &HashSet<String>) -> Option<String> {
    // Check target address (arg 0, ignoring index subscripts `[...]`) and value args (arg 1, 2)
    if let Some(a) = active_in_call_arg(toks, open, 0, names, true) {
        return Some(a);
    }
    if let Some(a) = active_in_call_arg(toks, open, 1, names, false) {
        return Some(a);
    }
    active_in_call_arg(toks, open, 2, names, false)
}

fn active_inside(toks: &[Token], open: usize, names: &HashSet<String>) -> Option<String> {
    if let Some(a) = next_code(toks, open + 1) {
        if toks[a].is_punct("(") {
            if let Some(ty) = next_code(toks, a + 1) {
                if matches!(toks[ty].text.as_str(), "int" | "unsigned" | "long" | "short" | "size_t" | "uint32_t" | "int32_t" | "int64_t" | "uint64_t") {
                    return None;
                }
            }
        }
        if toks[a].is_ident("AD_PASSIVE_VAL") {
            return None;
        }
    }
    let mut depth = 0i32;
    let mut i = open;
    while i < toks.len() {
        let t = &toks[i];
        if t.is_punct("(") {
            depth += 1;
        } else if t.is_punct(")") {
            depth -= 1;
            if depth == 0 {
                return None;
            }
        } else if t.kind == TokKind::Ident && names.contains(&t.text) {
            return Some(t.text.clone());
        }
        i += 1;
    }
    None
}

/// Detect integer-to-floating-pointer cast `(float*)(size_t)...` (pointer-table kernels).
fn is_int_to_float_ptr_cast(toks: &[Token], open_paren: usize, scalar_type: &str) -> bool {
    let a = next_code(toks, open_paren + 1);
    let Some(a) = a else { return false };
    let is_fp = is_float_type(&toks[a].text) || toks[a].text == scalar_type;
    if !is_fp {
        return false;
    }
    let b = next_code(toks, a + 1);
    let Some(b) = b else { return false };
    if !toks[b].is_punct("*") {
        return false;
    }
    let c = next_code(toks, b + 1);
    let Some(c) = c else { return false };
    if !toks[c].is_punct(")") {
        return false;
    }
    let d = next_code(toks, c + 1);
    let Some(d) = d else { return false };
    if toks[d].is_punct("(") {
        if let Some(e) = next_code(toks, d + 1) {
            if matches!(
                toks[e].text.as_str(),
                "size_t" | "uintptr_t" | "uint64_t" | "unsigned" | "long" | "intptr_t"
            ) {
                return true;
            }
        }
    }
    false
}

/// Collect token ranges of passive pure-math helpers and passive math namespaces
/// so refusal checks do not reject bit-exact math headers (`glibc_flt32.cuh`, etc.).
fn passive_skip_ranges(toks: &[Token], unit: &ParsedUnit) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    for item in &unit.items {
        match item {
            TopItem::DeviceFunc {
                name,
                start,
                body_close,
                ..
            } => {
                if is_passive_math_helper_name(name) {
                    ranges.push((*start, *body_close + 1));
                }
            }
            TopItem::Verbatim(s, e) => {
                if *s < *e && toks[*s].is_ident("namespace") {
                    if let Some(ni) = next_code(toks, *s + 1) {
                        if toks[ni].kind == TokKind::Ident && is_passive_math_namespace(&toks[ni].text) {
                            ranges.push((*s, *e));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    ranges
}

/// Collect token ranges of forward-only `#ifndef GPUWM_AD_MODE` arms (or `#else` arms of
/// `#ifdef GPUWM_AD_MODE`) so refusal checks inspect the active AD arm rather than dead forward code.
fn ad_mode_forward_skip_ranges(toks: &[Token]) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut stack: Vec<(bool, bool, Option<usize>)> = Vec::new();
    for (idx, t) in toks.iter().enumerate() {
        if t.kind != TokKind::Preprocessor {
            continue;
        }
        let d = t.text.trim_start().trim_start_matches('#').trim_start();
        if d.starts_with("ifndef") {
            let rest = d.trim_start_matches("ifndef").trim();
            let is_ad = rest.split_whitespace().next() == Some("GPUWM_AD_MODE");
            stack.push((is_ad, is_ad, if is_ad { Some(idx) } else { None }));
        } else if d.starts_with("ifdef") {
            let rest = d.trim_start_matches("ifdef").trim();
            let is_ad = rest.split_whitespace().next() == Some("GPUWM_AD_MODE");
            stack.push((false, is_ad, None));
        } else if d.starts_with("if ") || d.starts_with("if(") {
            let cond = d[2..].trim();
            let is_not_ad = cond.contains("!defined(GPUWM_AD_MODE)")
                || cond.contains("! defined(GPUWM_AD_MODE)");
            let is_ad = !is_not_ad && cond.contains("defined(GPUWM_AD_MODE)");
            if is_not_ad {
                stack.push((true, true, Some(idx)));
            } else if is_ad {
                stack.push((false, true, None));
            } else {
                stack.push((false, false, None));
            }
        } else if d.starts_with("else") {
            if let Some(top) = stack.last_mut() {
                if top.1 {
                    if top.0 {
                        if let Some(st) = top.2.take() {
                            ranges.push((st, idx + 1));
                        }
                        top.0 = false;
                    } else {
                        top.0 = true;
                        top.2 = Some(idx);
                    }
                }
            }
        } else if d.starts_with("endif") {
            if let Some(top) = stack.pop() {
                if top.0 {
                    if let Some(st) = top.2 {
                        ranges.push((st, idx + 1));
                    }
                }
            }
        }
    }
    ranges
}

#[allow(dead_code)]
pub fn scan_unit(toks: &[Token], unit: &ParsedUnit) -> Vec<Refusal> {
    scan_unit_with_options_selected(toks, unit, None, false)
}

#[allow(dead_code)]
pub fn scan_unit_with_options(toks: &[Token], unit: &ParsedUnit, allow_widening: bool) -> Vec<Refusal> {
    scan_unit_with_options_selected(toks, unit, None, allow_widening)
}

pub fn scan_unit_with_options_selected(
    toks: &[Token],
    unit: &ParsedUnit,
    selected: Option<&HashSet<String>>,
    allow_widening: bool,
) -> Vec<Refusal> {
    let mut skip = passive_skip_ranges(toks, unit);
    skip.extend(ad_mode_forward_skip_ranges(toks));
    if let Some(sel) = selected {
        for item in &unit.items {
            if let TopItem::GlobalKernel { name, start, body_close, .. } = item {
                if !sel.contains(name) {
                    skip.push((*start, *body_close + 1));
                }
            }
        }
    }
    let has_syncthreads = toks.iter().enumerate().any(|(idx, t)| {
        t.is_ident("__syncthreads") && !skip.iter().any(|&(ss, se)| idx >= ss && idx < se)
    });
    scan_with_options(toks, 0, toks.len(), &unit.scalar_type, &skip, has_syncthreads, allow_widening)
}

/// Every refusal in tokens [start, end).
#[allow(dead_code)]
pub fn scan(toks: &[Token], start: usize, end: usize, scalar_type: &str) -> Vec<Refusal> {
    let skip = ad_mode_forward_skip_ranges(toks);
    let has_syncthreads = toks[start..end].iter().enumerate().any(|(off, t)| {
        let idx = start + off;
        t.is_ident("__syncthreads") && !skip.iter().any(|&(ss, se)| idx >= ss && idx < se)
    });
    scan_with_options(toks, start, end, scalar_type, &skip, has_syncthreads, false)
}

fn scan_with_options(
    toks: &[Token],
    start: usize,
    end: usize,
    scalar_type: &str,
    skip_ranges: &[(usize, usize)],
    has_syncthreads: bool,
    allow_widening: bool,
) -> Vec<Refusal> {
    let concrete = concrete_active_type(toks, scalar_type);
    let other = if concrete == "double" { "float" } else { "double" };
    let names = active_names(toks, start, end, scalar_type);
    let refused: HashSet<&str> = REFUSED_CALLS.iter().copied().collect();
    let atomics: HashSet<&str> = ATOMIC_CALLS.iter().copied().collect();
    let shfl_sync: HashSet<&str> = SHFL_SYNC_CALLS.iter().copied().collect();
    let shfl_legacy: HashSet<&str> = SHFL_LEGACY_CALLS.iter().copied().collect();
    let mut out = Vec::new();
    let mut i = start;
    while i < end {
        if let Some(&(_, se)) = skip_ranges.iter().find(|&&(ss, se)| i >= ss && i < se) {
            i = se;
            continue;
        }
        let t = &toks[i];
        if !t.is_code() {
            i += 1;
            continue;
        }
        if t.kind == TokKind::Ident && refused.contains(t.text.as_str()) {
            if let Some(n) = next_code(toks, i + 1) {
                if toks[n].is_punct("(") {
                    out.push(Refusal {
                        line: t.line,
                        what: format!("`{}` has no derivative in ad_dual_rev.cuh", t.text),
                    });
                }
            }
        }
        // Warp shuffles: only refuse when the shuffled value argument is an active variable
        if t.kind == TokKind::Ident && (shfl_sync.contains(t.text.as_str()) || shfl_legacy.contains(t.text.as_str())) {
            if let Some(n) = next_code(toks, i + 1) {
                if toks[n].is_punct("(") {
                    let loc_names = local_active_names_around(toks, i, start, end, scalar_type);
                    let val_arg = if shfl_sync.contains(t.text.as_str()) { 1 } else { 0 };
                    if let Some(aname) = active_in_call_arg(toks, n, val_arg, &loc_names, false) {
                        out.push(Refusal {
                            line: t.line,
                            what: format!(
                                "`{}` on active value `{}` has no derivative in ad_dual_rev.cuh",
                                t.text, aname
                            ),
                        });
                    }
                }
            }
        }
        // Atomics: only refuse when the target pointer or value argument is an active variable
        if t.kind == TokKind::Ident && atomics.contains(t.text.as_str()) {
            if let Some(n) = next_code(toks, i + 1) {
                if toks[n].is_punct("(") {
                    let loc_names = local_active_names_around(toks, i, start, end, scalar_type);
                    if let Some(aname) = active_in_atomic_call(toks, n, &loc_names) {
                        out.push(Refusal {
                            line: t.line,
                            what: format!(
                                "`{}` on active value `{}` has no derivative in ad_dual_rev.cuh",
                                t.text, aname
                            ),
                        });
                    }
                }
            }
        }
        // Active __shared__ array: allow per-thread shared buffers (no __syncthreads);
        // refuse cross-thread shared memory communication.
        if t.is_ident("__shared__") {
            if let Some(n) = next_code(toks, i + 1) {
                if (toks[n].text == scalar_type || (allow_widening && is_float_type(&toks[n].text))) && has_syncthreads {
                    out.push(Refusal {
                        line: t.line,
                        what: "a cross-thread active __shared__ array with __syncthreads (the per-thread tape cannot follow cross-thread sharing)".into(),
                    });
                }
            }
        }
        // Integer-to-floating-pointer cast `(float*)(size_t)tbl[...]`
        if t.is_punct("(") && is_int_to_float_ptr_cast(toks, i, scalar_type) {
            out.push(Refusal {
                line: t.line,
                what: "integer-to-floating-pointer cast (pointer-table indirection hides active arrays)".into(),
            });
        }
        // C cast: ( other ) <expr> (allowed when --allow-widening is enabled)
        if !allow_widening && t.is_punct("(") {
            let a = next_code(toks, i + 1);
            let b = a.and_then(|a| next_code(toks, a + 1));
            if let (Some(a), Some(b)) = (a, b) {
                if toks[a].is_ident(other) && toks[b].is_punct(")") {
                    if let Some(c) = next_code(toks, b + 1) {
                        let hit = if toks[c].is_ident("AD_PASSIVE_VAL") {
                            None
                        } else if toks[c].kind == TokKind::Ident && names.contains(&toks[c].text) {
                            Some(toks[c].text.clone())
                        } else if toks[c].is_punct("(") {
                            active_inside(toks, c, &names)
                        } else {
                            None
                        };
                        if let Some(name) = hit {
                            out.push(Refusal {
                                line: t.line,
                                what: format!(
                                    "cast of active value `{}` to {} (its derivative would be dropped)",
                                    name, other
                                ),
                            });
                        }
                    }
                }
            }
        }
        // static_cast < other > ( expr ) (allowed when --allow-widening is enabled)
        if !allow_widening && t.is_ident("static_cast") {
            if let Some(lt) = next_code(toks, i + 1) {
                if let Some(ty) = next_code(toks, lt + 1) {
                    if let Some(gt) = next_code(toks, ty + 1) {
                        if toks[lt].is_punct("<") && toks[ty].is_ident(other) && toks[gt].is_punct(">") {
                            if let Some(open) = next_code(toks, gt + 1) {
                                if toks[open].is_punct("(") {
                                    if let Some(name) = active_inside(toks, open, &names) {
                                        out.push(Refusal {
                                            line: t.line,
                                            what: format!(
                                                "static_cast of active value `{}` to {} (its derivative would be dropped)",
                                                name, other
                                            ),
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexer::tokenize;

    fn refusals(src: &str, scalar: &str) -> Vec<Refusal> {
        let toks = tokenize(src);
        scan(&toks, 0, toks.len(), scalar)
    }

    #[test]
    fn plain_kernel_is_accepted() {
        let r = refusals(
            "__global__ void k(const float* a, float* b, int n) { int i = threadIdx.x; float x = a[i]; b[i] = expf(x) * x; }",
            "float",
        );
        assert!(r.is_empty(), "{:?}", r);
    }

    #[test]
    fn fast_intrinsic_is_refused_with_its_line() {
        let r_ok = refusals("__global__ void k(const float* a, float* b) {\n  b[0] = __fdividef(__expf(a[0]), __powf(a[0], 2.0f));\n}", "float");
        assert!(r_ok.is_empty(), "{:?}", r_ok);
        let r = refusals("__global__ void k(const float* a, float* b) {\n  b[0] = nextafterf(a[0], 1.0f);\n}", "float");
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].line, 2);
        assert!(r[0].what.contains("nextafterf"));
    }

    #[test]
    fn shuffle_and_active_atomic_are_refused() {
        let r = refusals(
            "__global__ void k(float* a) { float m = a[0]; a[0] = __shfl_down_sync(0xffffffffu, m, 1); atomicAdd(&a[1], m); }",
            "float",
        );
        let what: Vec<String> = r.iter().map(|x| x.what.clone()).collect();
        assert_eq!(r.len(), 2, "{:?}", what);
    }

    #[test]
    fn passive_int_atomic_is_accepted() {
        let r = refusals(
            "__global__ void k(const float* a, float* b, int* invalid) { if (a[0] < 0.0f) atomicExch(invalid, 1); b[0] = a[0]; }",
            "float",
        );
        assert!(r.is_empty(), "{:?}", r);
    }

    #[test]
    fn integer_counter_atomic_after_a_typed_parameter_list_is_accepted() {
        // openbc w_cfl_stat: `real dt, ..., unsigned int* out` then atomicAdd(&out[2], (unsigned int)...)
        let r = refusals(
            "__global__ void k(const float* a, float dt, unsigned int* out, int n) { \
             float c = a[0] * dt; if (c > 1.0f) atomicAdd(&out[2], (unsigned int)min(n, 4)); }",
            "float",
        );
        assert!(r.is_empty(), "{:?}", r);
        // and an atomic on the active value is still refused
        let r = refusals("__global__ void k(float* a, float dt, int n) { float m = a[0] * dt; atomicAdd(&a[1], m); }", "float");
        assert_eq!(r.len(), 1, "{:?}", r.iter().map(|x| x.what.clone()).collect::<Vec<_>>());
    }

    #[test]
    fn fmodf_and_sincosf_are_accepted() {
        let r = refusals(
            "__global__ void k(const float* a, float* b) { float s, c; sincosf(a[0], &s, &c); b[0] = fmodf(s + c, 1.0f); }",
            "float",
        );
        assert!(r.is_empty(), "{:?}", r);
    }

    #[test]
    fn cast_of_active_value_to_double_is_refused() {
        let r = refusals(
            "typedef float real;\n__device__ real f(real x) {\n  return (real)(log((double)x));\n}",
            "real",
        );
        assert_eq!(r.len(), 1, "{:?}", r);
        assert_eq!(r[0].line, 3);
        assert!(r[0].what.contains("`x`"));
    }

    #[test]
    fn static_cast_of_active_value_is_refused() {
        let r = refusals("__device__ float f(float x) { double y = static_cast<double>(x * 2.0f); return (float)y; }", "float");
        assert!(r.iter().any(|x| x.what.contains("static_cast")), "{:?}", r);
    }

    #[test]
    fn cast_of_passive_integer_is_accepted() {
        let r = refusals(
            "typedef float real;\n__device__ real f(real x, unsigned int ix) { double v = (double)(ix & 0x7fffffu) * 0x1p-149; return x; }",
            "real",
        );
        assert!(r.is_empty(), "{:?}", r);
    }

    #[test]
    fn plain_float_helper_beside_real_code_is_passive_and_accepted() {
        let r = refusals(
            "typedef float real;\n__device__ float f2d(float x) { return (float)((double)x * 2.0); }\n__global__ void k(const real* a, real* b) { b[0] = a[0] * 2.0f; }",
            "real",
        );
        assert!(r.is_empty(), "{:?}", r);
    }

    #[test]
    fn double_kernel_casting_down_is_refused() {
        let r = refusals("__global__ void k(const double* a, double* b) { b[0] = (double)((float)a[0]); }", "double");
        assert!(r.iter().any(|x| x.what.contains("to float")), "{:?}", r);
    }

    #[test]
    fn cross_thread_shared_array_is_refused_but_per_thread_shared_is_accepted() {
        let r_sync = refusals(
            "__global__ void k(const float* a, float* b) { __shared__ float s[64]; s[threadIdx.x] = a[0]; __syncthreads(); b[0] = s[0]; }",
            "float",
        );
        assert_eq!(r_sync.len(), 1, "{:?}", r_sync);
        let r_local = refusals(
            "__global__ void k(const float* a, float* b) { extern __shared__ float s[]; s[threadIdx.x] = a[threadIdx.x]; b[threadIdx.x] = s[threadIdx.x]; }",
            "float",
        );
        assert!(r_local.is_empty(), "{:?}", r_local);
    }

    #[test]
    fn passive_ballot_passive_shfl_and_indexed_counter_atomic_are_accepted() {
        let r = refusals(
            "__global__ void k(const float* a, float* b, unsigned long long* counts) { \
             int flag = a[0] > 0.0f; unsigned m = __ballot_sync(0xffffffffu, flag); \
             int lane0 = __shfl_sync(0xffffffffu, flag, 0); \
             if (m && lane0) atomicAdd(&counts[a[0] > 1.0f ? 0 : 1], 1ULL); \
             b[0] = a[0] * 2.0f; }",
            "float",
        );
        assert!(r.is_empty(), "{:?}", r);
    }

    #[test]
    fn active_shuffle_is_still_refused_by_name() {
        let r = refusals(
            "__global__ void k(const float* a, float* b) { float v = a[0]; b[0] = __shfl_sync(0xffffffffu, v, 0); }",
            "float",
        );
        assert_eq!(r.len(), 1, "{:?}", r);
        assert!(r[0].what.contains("__shfl_sync"));
    }

    #[test]
    fn pointer_table_cast_is_refused() {
        let r = refusals(
            "__global__ void k(const unsigned long long* tbl) { float* p = (float*)(size_t)tbl[0]; p[0] = 1.0f; }",
            "float",
        );
        assert_eq!(r.len(), 1, "{:?}", r);
    }
}
