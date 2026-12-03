// SPDX-License-Identifier: Apache-2.0
// Top-level and parameter analysis of a CUDA translation unit.
#![allow(dead_code)]
use crate::json::JsonVal;
use crate::lexer::{TokKind, Token};
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArgRole {
    ActiveIn,
    ActiveOut,
    ActiveInOut,
    Workspace,
    PassivePtr,
    PassiveScalar,
}

impl ArgRole {
    pub fn as_str(&self) -> &'static str {
        match self {
            ArgRole::ActiveIn => "in",
            ArgRole::ActiveOut => "out",
            ArgRole::ActiveInOut => "inout",
            ArgRole::Workspace => "workspace",
            ArgRole::PassivePtr => "passive_ptr",
            ArgRole::PassiveScalar => "passive_scalar",
        }
    }

    pub fn from_spec(s: &str, is_ptr: bool) -> Result<Self, String> {
        match s {
            "in" | "active_in" => Ok(ArgRole::ActiveIn),
            "out" | "active_out" => Ok(ArgRole::ActiveOut),
            "inout" | "active_inout" => Ok(ArgRole::ActiveInOut),
            "workspace" | "ws" => Ok(ArgRole::Workspace),
            "passive" => Ok(if is_ptr { ArgRole::PassivePtr } else { ArgRole::PassiveScalar }),
            "passive_ptr" => Ok(ArgRole::PassivePtr),
            "passive_scalar" => Ok(ArgRole::PassiveScalar),
            other => Err(format!("unknown arg role '{}' in spec", other)),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Param {
    pub start: usize,
    pub end: usize, // exclusive
    pub is_const: bool,
    pub ptr_depth: usize,
    pub is_ref: bool,
    pub base_type: String,
    pub name: String,
    pub role: ArgRole,
    pub is_active_scalar_type: bool,
}

#[derive(Debug, Clone)]
pub enum TopItem {
    Verbatim(usize, usize), // [start, end)
    StructDef {
        name: String,
        start: usize,
        end: usize,
    },
    ConstDecl {
        start: usize,
        end: usize,
    },
    DeviceFunc {
        name: String,
        start: usize,
        ret_start: usize,
        ret_end: usize,
        params_open: usize,
        params_close: usize,
        body_open: usize,
        body_close: usize,
        params: Vec<Param>,
    },
    DeviceFwdDecl {
        name: String,
        start: usize,
        params_open: usize,
        params_close: usize,
        end: usize,
        params: Vec<Param>,
    },
    GlobalKernel {
        name: String,
        start: usize,
        params_open: usize,
        params_close: usize,
        body_open: usize,
        body_close: usize,
        params: Vec<Param>,
        scalar_type: String,
    },
}

pub struct ParsedUnit {
    pub scalar_type: String,
    pub items: Vec<TopItem>,
}

/// Pure bit-exact math helper functions whose internal double/bit-cast
/// implementations must stay passive (not rewritten to ad_t) and be paired
/// with analytical AD overloads.
pub fn is_passive_math_helper_name(name: &str) -> bool {
    name.starts_with("gfk_")
        || name.starts_with("gt_")
        || name.starts_with("g64_")
        || name.starts_with("glibc_")
        || name.starts_with("wrf471_")
        || name.starts_with("thompson_aa_exp")
        || name.starts_with("thompson_aa_log")
        || (name.starts_with("thompson_aa_pow") && !name.starts_with("thompson_aa_powi"))
        || name.starts_with("__math_")
        || name.starts_with("mynn_glibc_")
        || name.starts_with("plm_")
        || matches!(
            name,
            "nmp_d2f_rn"
                | "nmp_exp2_core"
                | "nmp_exp"
                | "nmp_log"
                | "nmp_pow"
                | "nmp_powi3"
                | "nmp_log_core"
                | "nmp_powf_log2"
                | "nmp_checkint"
                | "nmp_zeroinfnan"
                | "surface_le_zero"
                | "surface_lt_zero"
                | "sfc_classic_atanf"
                | "sfc_log_zratio"
                | "mynn_d2f_rn"
                | "mynn_exp2_core"
                | "mynn_powf_log2"
                | "mynn_checkint"
                | "mynn_zeroinfnan"
        )
        || name.ends_with("_log10")
        || name.ends_with("_log10f")
        || name.ends_with("_log10_special")
        || name == "thompson_aa_d2f"
        || name == "f32_powf"
        || matches!(
            name,
            "powf_log2_inline"
                | "powf_exp2_inline"
                | "r_exp"
                | "asuint64"
                | "asdouble"
                | "asuint"
                | "asfloat"
                | "issignaling_inline"
                | "r_log"
                | "r_pow"
                | "wrf_atan_f32"
                | "dsw_log10f"
                | "woof_log10f"
                | "uw_cos"
                | "uw_acos"
                | "mynn_d2f"
        )
}

pub fn is_passive_math_namespace(name: &str) -> bool {
    name.starts_with("g64_") || name.starts_with("glibc_") || name.starts_with("gt_")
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

/// Preprocessor-aware delimiter matching.
/// Handles `#ifdef FOO { #else { #endif` blocks cleanly without losing brace depth.
pub fn find_matching(toks: &[Token], open_idx: usize, open_ch: &str, close_ch: &str) -> Option<usize> {
    let mut depth = 0i32;
    let mut i = open_idx;
    // Stack of (depth_at_if, depth_after_first_branch_if_seen)
    let mut pp_stack: Vec<(i32, Option<i32>)> = Vec::new();
    let track_pp = open_ch == "{";

    while i < toks.len() {
        if track_pp && toks[i].kind == TokKind::Preprocessor {
            let trimmed = toks[i].text.trim_start();
            if let Some(rest) = trimmed.strip_prefix('#') {
                let dir = rest.trim_start();
                if dir.starts_with("if") {
                    pp_stack.push((depth, None));
                } else if dir.starts_with("else") || dir.starts_with("elif") {
                    if let Some((base_d, saved)) = pp_stack.last_mut() {
                        if saved.is_none() {
                            *saved = Some(depth);
                        }
                        depth = *base_d;
                    }
                } else if dir.starts_with("endif") {
                    if let Some((_base_d, saved)) = pp_stack.pop() {
                        if let Some(sd) = saved {
                            // Prefer the branch that kept depth closest to balanced
                            if depth != sd && sd >= 0 {
                                depth = depth.max(sd);
                            }
                        }
                    }
                }
            }
            i += 1;
            continue;
        }
        if toks[i].kind == TokKind::Punct {
            if toks[i].text == open_ch {
                depth += 1;
            } else if toks[i].text == close_ch {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
        }
        i += 1;
    }
    None
}

fn parse_param_slice(toks: &[Token], mut start: usize, mut end: usize) -> Option<Param> {
    // Trim leading/trailing trivia and preprocessor directives so `#ifdef ... #endif`
    // inside kernel parameter lists never leaks dangling `#endif` into emitted signatures.
    while start < end && !toks[start].is_code() {
        start += 1;
    }
    while end > start && !toks[end - 1].is_code() {
        end -= 1;
    }
    if start >= end {
        return None;
    }

    let mut is_const = false;
    let mut ptr_depth = 0usize;
    let mut is_ref = false;
    let mut idents: Vec<String> = Vec::new();
    let mut i = start;
    while i < end {
        let t = &toks[i];
        if !t.is_code() {
            i += 1;
            continue;
        }
        if t.is_punct("*") {
            ptr_depth += 1;
        } else if t.is_punct("&") {
            is_ref = true;
        } else if t.is_punct("[") {
            if let Some(c) = find_matching(toks, i, "[", "]") {
                ptr_depth += 1;
                i = c + 1;
                continue;
            }
        } else if t.is_punct("=") {
            // Stop before default argument value
            break;
        } else if t.kind == TokKind::Ident {
            match t.text.as_str() {
                "const" => is_const = true,
                "__restrict__" | "restrict" | "__restrict" | "volatile" | "signed" | "unsigned"
                | "struct" | "typename" | "class" => {}
                _ => idents.push(t.text.clone()),
            }
        }
        i += 1;
    }
    if idents.is_empty() {
        return None;
    }
    let name = if idents.len() >= 2 {
        idents.last().unwrap().clone()
    } else {
        String::new()
    };
    let base_type = if idents.len() >= 2 {
        idents[idents.len() - 2].clone()
    } else {
        idents[0].clone()
    };
    Some(Param {
        start,
        end,
        is_const,
        ptr_depth,
        is_ref,
        base_type,
        name,
        role: ArgRole::PassiveScalar,
        is_active_scalar_type: false,
    })
}

fn collect_defined_macro_names(toks: &[Token]) -> HashSet<String> {
    let mut defs = HashSet::new();
    for t in toks {
        if t.kind == TokKind::Preprocessor {
            if let Some(rest) = t.text.trim_start().strip_prefix('#') {
                let d = rest.trim_start();
                if let Some(after) = d.strip_prefix("define") {
                    let after = after.trim_start();
                    let name_end = after
                        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                        .unwrap_or(after.len());
                    if name_end > 0 {
                        // Exclude `#define FOO 0` (treated as falsy for `#if FOO`)
                        let rest_val = after[name_end..].trim();
                        if rest_val != "0" {
                            defs.insert(after[..name_end].to_string());
                        }
                    }
                }
            }
        }
    }
    defs
}

fn find_matching_paren_pp(
    toks: &[Token],
    open_idx: usize,
    limit: usize,
    defined_macros: &HashSet<String>,
) -> Option<usize> {
    let mut depth = 0i32;
    let mut cond_stack: Vec<bool> = Vec::new();
    let mut i = open_idx;
    while i < limit {
        let is_active = cond_stack.iter().all(|&b| b);
        if toks[i].kind == TokKind::Preprocessor {
            if let Some(rest) = toks[i].text.trim_start().strip_prefix('#') {
                let dir = rest.trim_start();
                if let Some(after) = dir.strip_prefix("ifdef") {
                    let sym = after.trim().split_whitespace().next().unwrap_or("");
                    cond_stack.push(defined_macros.contains(sym));
                } else if let Some(after) = dir.strip_prefix("ifndef") {
                    let sym = after.trim().split_whitespace().next().unwrap_or("");
                    cond_stack.push(!defined_macros.contains(sym));
                } else if let Some(after) = dir.strip_prefix("if") {
                    if after.starts_with(|c: char| c.is_whitespace() || c == '(') {
                        let expr = after.trim();
                        let val = if expr == "0" {
                            false
                        } else if expr == "1" {
                            true
                        } else if expr.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                            defined_macros.contains(expr)
                        } else {
                            true
                        };
                        cond_stack.push(val);
                    }
                } else if dir.starts_with("else") {
                    if let Some(top) = cond_stack.last_mut() {
                        *top = !*top;
                    }
                } else if dir.starts_with("endif") {
                    cond_stack.pop();
                }
            }
            i += 1;
            continue;
        }
        if !is_active {
            i += 1;
            continue;
        }
        if toks[i].kind == TokKind::Punct {
            if toks[i].text == "(" {
                depth += 1;
            } else if toks[i].text == ")" {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
        }
        i += 1;
    }
    None
}

fn parse_params(toks: &[Token], open_idx: usize, close_idx: usize, defined_macros: &HashSet<String>) -> Vec<Param> {
    let mut out = Vec::new();
    let mut cur = open_idx + 1;
    let mut depth_paren = 0i32;
    let mut depth_angle = 0i32;
    let mut depth_brack = 0i32;
    let mut i = cur;
    // Stack of active booleans for `#if`/`#ifdef`/`#ifndef`/`#else`/`#endif` inside parameter lists.
    let mut cond_stack: Vec<bool> = Vec::new();
    while i < close_idx {
        let is_active = cond_stack.iter().all(|&b| b);
        if toks[i].kind == TokKind::Preprocessor {
            let trimmed = toks[i].text.trim_start();
            if let Some(rest) = trimmed.strip_prefix('#') {
                let dir = rest.trim_start();
                if let Some(after) = dir.strip_prefix("ifdef") {
                    let sym = after.trim().split_whitespace().next().unwrap_or("");
                    cond_stack.push(defined_macros.contains(sym));
                } else if let Some(after) = dir.strip_prefix("ifndef") {
                    let sym = after.trim().split_whitespace().next().unwrap_or("");
                    cond_stack.push(!defined_macros.contains(sym));
                } else if let Some(after) = dir.strip_prefix("if") {
                    if after.starts_with(|c: char| c.is_whitespace() || c == '(') {
                        let expr = after.trim();
                        let val = if expr == "0" {
                            false
                        } else if expr == "1" {
                            true
                        } else if expr.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                            defined_macros.contains(expr)
                        } else {
                            // Complex `#if` expression: default active unless explicitly falsy
                            true
                        };
                        cond_stack.push(val);
                    }
                } else if dir.starts_with("else") {
                    if let Some(top) = cond_stack.last_mut() {
                        *top = !*top;
                    }
                } else if dir.starts_with("endif") {
                    cond_stack.pop();
                }
                let now_active = cond_stack.iter().all(|&b| b);
                if is_active && !now_active && depth_paren == 0 && depth_angle == 0 && depth_brack == 0 {
                    if let Some(p) = parse_param_slice(toks, cur, i) {
                        out.push(p);
                    }
                    cur = i + 1;
                } else if now_active && !is_active {
                    cur = i + 1;
                }
            }
            i += 1;
            continue;
        }
        if !is_active {
            i += 1;
            continue;
        }
        if toks[i].kind == TokKind::Punct {
            match toks[i].text.as_str() {
                "(" => depth_paren += 1,
                ")" => depth_paren -= 1,
                "<" => depth_angle += 1,
                ">" => {
                    if depth_angle > 0 {
                        depth_angle -= 1;
                    }
                }
                "[" => depth_brack += 1,
                "]" => depth_brack -= 1,
                "," if depth_paren == 0 && depth_angle == 0 && depth_brack == 0 => {
                    if let Some(p) = parse_param_slice(toks, cur, i) {
                        out.push(p);
                    }
                    cur = i + 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    if cur < close_idx && cond_stack.iter().all(|&b| b) {
        if let Some(p) = parse_param_slice(toks, cur, close_idx) {
            out.push(p);
        }
    }
    out
}

/// Macro definition collected from `#define` directives in the unit.
#[derive(Debug, Clone)]
struct MacroDef {
    name: String,
    params: Option<Vec<String>>,
    body: String,
}

fn collect_macros(toks: &[Token]) -> Vec<MacroDef> {
    let mut out = Vec::new();
    for t in toks {
        if t.kind != TokKind::Preprocessor {
            continue;
        }
        let s = t.text.trim_start();
        let Some(rest) = s.strip_prefix('#') else { continue };
        let rest = rest.trim_start();
        let Some(rest) = rest.strip_prefix("define") else { continue };
        if !rest.starts_with(|c: char| c.is_ascii_whitespace()) {
            continue;
        }
        let rest = rest.trim_start();
        let name_end = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(rest.len());
        if name_end == 0 {
            continue;
        }
        let name = rest[..name_end].to_string();
        let after = &rest[name_end..];
        if let Some(after_lp) = after.strip_prefix('(') {
            if let Some(rp) = after_lp.find(')') {
                let params: Vec<String> = after_lp[..rp]
                    .split(',')
                    .map(|p| p.trim().to_string())
                    .filter(|p| !p.is_empty())
                    .collect();
                let body = after_lp[rp + 1..].trim().to_string();
                out.push(MacroDef {
                    name,
                    params: Some(params),
                    body,
                });
            }
        } else {
            let body = after.trim().to_string();
            out.push(MacroDef {
                name,
                params: None,
                body,
            });
        }
    }
    out
}

fn check_assign_after(toks: &[Token], close_idx: usize, read: &mut bool, written: &mut bool) {
    if let Some(after) = next_code(toks, close_idx + 1) {
        if toks[after].kind == TokKind::Punct {
            match toks[after].text.as_str() {
                "=" => *written = true,
                "+=" | "-=" | "*=" | "/=" => {
                    *written = true;
                    *read = true;
                }
                _ => *read = true,
            }
        } else {
            *read = true;
        }
    } else {
        *read = true;
    }
}

/// Extract the first identifier inside each comma-separated argument of a call `f(arg0, arg1, ...)`.
fn call_arg_first_idents(toks: &[Token], open_paren: usize, close_paren: usize) -> Vec<Option<String>> {
    let mut args = Vec::new();
    let mut cur = open_paren + 1;
    let mut depth = 0i32;
    let mut i = cur;
    while i < close_paren {
        if toks[i].kind == TokKind::Punct {
            match toks[i].text.as_str() {
                "(" | "[" | "{" => depth += 1,
                ")" | "]" | "}" => depth -= 1,
                "," if depth == 0 => {
                    let first = (cur..i)
                        .find(|&k| toks[k].kind == TokKind::Ident)
                        .map(|k| toks[k].text.clone());
                    args.push(first);
                    cur = i + 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    if cur < close_paren {
        let first = (cur..close_paren)
            .find(|&k| toks[k].kind == TokKind::Ident)
            .map(|k| toks[k].text.clone());
        args.push(first);
    }
    args
}

fn is_workspace_name(name: &str) -> bool {
    let lname = name.to_ascii_lowercase();
    lname == "ws"
        || lname == "work"
        || lname == "workspace"
        || lname == "scratch"
        || lname.ends_with("_ws")
        || lname.starts_with("ws_")
}

fn classify_kernel_arg(
    toks: &[Token],
    body_open: usize,
    body_close: usize,
    p: &Param,
    scalar_type: &str,
    macros: &[MacroDef],
    device_param_constness: &HashMap<String, Vec<bool>>,
) -> ArgRole {
    if p.ptr_depth == 0 {
        return ArgRole::PassiveScalar;
    }
    if !p.is_active_scalar_type && p.base_type != scalar_type {
        return ArgRole::PassivePtr;
    }
    if p.is_const {
        return ArgRole::ActiveIn;
    }

    // Non-const scratch workspace pointers (e.g. `real *ws` in ysu.cu, `float *ws` in sas.cu)
    // are per-thread / tile scratch buffers, also when accessed via `#define W_(s,k) ws[...]`.
    // A pointer the body indexes itself is judged by its uses instead: woof-nam
    // io_quasipost_mslp_copy's `work` is its output (`work[...] = next[...]`), and as a
    // workspace its derivative was never written.
    if is_workspace_name(&p.name) {
        let indexed_directly = ((body_open + 1)..body_close).any(|i| {
            toks[i].kind == TokKind::Ident
                && toks[i].text == p.name
                && next_code(toks, i + 1).map_or(false, |n| toks[n].is_punct("["))
        });
        if !indexed_directly {
            return ArgRole::Workspace;
        }
    }

    let name = &p.name;
    let mut written = false;
    let mut read = false;

    // Build sets of macros referencing `name` directly (e.g. `#define SA(k) sfcalb[...]`)
    // and parametric macros indexing their k-th arg (e.g. `#define LV(a, l) a[...]`, `#define F_(a, k) a[...]`).
    // A body may parenthesise the name before indexing it (woof-nam phys_myj_myjpbl.cu:
    // `#define MYJ_G3(p, K) ((p)[...])`); missed, a read through it was not seen and an
    // in-out array (`q2_g`) was classified output-only.
    let pat_direct = format!("{}[", name);
    let pat_direct_paren = format!("({})[", name);
    let mut direct_macros: HashSet<String> = HashSet::new();
    let mut param_idx_macros: HashMap<String, Vec<usize>> = HashMap::new();

    for m in macros {
        if m.body.contains(&pat_direct) || m.body.contains(&pat_direct_paren) {
            direct_macros.insert(m.name.clone());
        }
        if let Some(ref ps) = m.params {
            let mut idxs = Vec::new();
            for (pi, pn) in ps.iter().enumerate() {
                if m.body.contains(&format!("{}[", pn)) || m.body.contains(&format!("({})[", pn)) {
                    idxs.push(pi);
                }
            }
            if !idxs.is_empty() {
                param_idx_macros.insert(m.name.clone(), idxs);
            }
        }
    }
    // Second-level macro closure (e.g. `#define del(k) W_(S_DEL, k)` or `#define T1(k) F_(t1, k)`)
    let mut changed = true;
    while changed {
        changed = false;
        for m in macros {
            if direct_macros.contains(&m.name) {
                continue;
            }
            for dm in direct_macros.clone() {
                if m.body.contains(&format!("{}(", dm)) {
                    direct_macros.insert(m.name.clone());
                    changed = true;
                    break;
                }
            }
            if direct_macros.contains(&m.name) {
                continue;
            }
            for (pm, idxs) in &param_idx_macros {
                if let Some(pos) = m.body.find(&format!("{}(", pm)) {
                    let sub = &m.body[pos + pm.len() + 1..];
                    let parts: Vec<&str> = sub.split(',').map(|s| s.trim()).collect();
                    for &pi in idxs {
                        if parts.get(pi).map(|s| s.trim_end_matches(')') == name).unwrap_or(false) {
                            direct_macros.insert(m.name.clone());
                            changed = true;
                            break;
                        }
                    }
                }
            }
        }
    }

    // Track local aliases: pointer aliases (`float* s = tab + off;`) and
    // element reference aliases (`float& x = arr[i];` where bare `x = ...` writes `arr`).
    let mut alias_names: HashSet<String> = HashSet::new();
    let mut ref_aliases: HashSet<String> = HashSet::new();
    alias_names.insert(name.clone());

    for i in (body_open + 1)..body_close {
        let t = &toks[i];
        if !t.is_code() {
            continue;
        }
        // Detect simple local alias `... alias = name ...`
        if t.kind == TokKind::Ident && t.text == *name {
            // Look back for `ident = name`
            if i >= 2 {
                let mut p1 = i;
                while p1 > body_open + 1 {
                    p1 -= 1;
                    if toks[p1].is_code() {
                        break;
                    }
                }
                if toks[p1].is_punct("=") {
                    let mut p2 = p1;
                    while p2 > body_open + 1 {
                        p2 -= 1;
                        if toks[p2].is_code() {
                            break;
                        }
                    }
                    if toks[p2].kind == TokKind::Ident {
                        // Only treat as pointer/ref alias if preceded by `*` or `&`
                        let mut p3 = p2;
                        while p3 > body_open + 1 {
                            p3 -= 1;
                            if toks[p3].is_code() {
                                break;
                            }
                        }
                        if toks[p3].is_punct("*") {
                            alias_names.insert(toks[p2].text.clone());
                        } else if toks[p3].is_punct("&") {
                            alias_names.insert(toks[p2].text.clone());
                            ref_aliases.insert(toks[p2].text.clone());
                        }
                    }
                }
            }
        }
    }

    // Scan kernel body for direct, alias, macro, and helper-call reads/writes
    for i in (body_open + 1)..body_close {
        let t = &toks[i];
        if !t.is_code() {
            continue;
        }
        if t.kind == TokKind::Ident && alias_names.contains(&t.text) {
            if ref_aliases.contains(&t.text) {
                // Skip the declaration `float& CWM = cwm[p];` itself; any later use reads/writes the element.
                let mut prev = i;
                while prev > body_open + 1 {
                    prev -= 1;
                    if toks[prev].is_code() {
                        break;
                    }
                }
                if !toks[prev].is_punct("&") {
                    check_assign_after(toks, i, &mut read, &mut written);
                }
            }
            if let Some(n1) = next_code(toks, i + 1) {
                if toks[n1].is_punct("[") {
                    if let Some(cb) = find_matching(toks, n1, "[", "]") {
                        check_assign_after(toks, cb, &mut read, &mut written);
                    }
                }
            }
            // Check dereference `*name`
            let mut prev = i;
            while prev > body_open + 1 {
                prev -= 1;
                if toks[prev].is_code() {
                    break;
                }
            }
            if toks[prev].is_punct("*") {
                check_assign_after(toks, i, &mut read, &mut written);
            }
        } else if t.kind == TokKind::Ident && direct_macros.contains(&t.text) {
            if let Some(n1) = next_code(toks, i + 1) {
                if toks[n1].is_punct("(") {
                    if let Some(cp) = find_matching(toks, n1, "(", ")") {
                        check_assign_after(toks, cp, &mut read, &mut written);
                    }
                } else {
                    check_assign_after(toks, i, &mut read, &mut written);
                }
            }
        } else if t.kind == TokKind::Ident && param_idx_macros.contains_key(&t.text) {
            if let Some(n1) = next_code(toks, i + 1) {
                if toks[n1].is_punct("(") {
                    if let Some(cp) = find_matching(toks, n1, "(", ")") {
                        let args = call_arg_first_idents(toks, n1, cp);
                        if let Some(idxs) = param_idx_macros.get(&t.text) {
                            let matches_me = idxs.iter().any(|&pi| {
                                args.get(pi)
                                    .and_then(|o| o.as_ref())
                                    .map(|a| alias_names.contains(a))
                                    .unwrap_or(false)
                            });
                            if matches_me {
                                check_assign_after(toks, cp, &mut read, &mut written);
                            }
                        }
                    }
                }
            }
        } else if t.kind == TokKind::Ident {
            // Check if passed to a __device__ helper call
            if let Some(constness) = device_param_constness.get(&t.text) {
                if let Some(n1) = next_code(toks, i + 1) {
                    if toks[n1].is_punct("(") {
                        if let Some(cp) = find_matching(toks, n1, "(", ")") {
                            let args = call_arg_first_idents(toks, n1, cp);
                            for (ai, aopt) in args.iter().enumerate() {
                                if let Some(a) = aopt {
                                    if alias_names.contains(a) {
                                        let is_c = constness.get(ai).copied().unwrap_or(false);
                                        if is_c {
                                            read = true;
                                        } else {
                                            read = true;
                                            written = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Also check if an alias is assigned into a struct member (e.g. `col.chem = chem;`):
    // the struct helper will read through that pointer, so it must be marked `read = true`.
    for i in body_open..body_close {
        if toks[i].is_punct("=") {
            if let Some(rhs) = next_code(toks, i + 1) {
                if toks[rhs].kind == TokKind::Ident && alias_names.contains(&toks[rhs].text) {
                    // Check LHS ends with `.ident` or `->ident`
                    let mut p = i;
                    let mut lhs_ident = None;
                    while p > body_open {
                        p -= 1;
                        if toks[p].is_code() {
                            if toks[p].kind == TokKind::Ident { lhs_ident = Some(p); }
                            break;
                        }
                    }
                    if let Some(li) = lhs_ident {
                        let mut q = li;
                        while q > body_open {
                            q -= 1;
                            if toks[q].is_code() {
                                if toks[q].is_punct(".") || toks[q].is_punct("->") {
                                    read = true;
                                }
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    match (read, written) {
        (true, true) => ArgRole::ActiveInOut,
        (false, true) => ArgRole::ActiveOut,
        (true, false) => ArgRole::ActiveIn,
        (false, false) => ArgRole::ActiveOut,
    }
}

fn parse_range(toks: &[Token], start: usize, end: usize, defined_macros: &HashSet<String>, items: &mut Vec<TopItem>) {
    let mut i = start;

    while i < end {
        // Trivia or preprocessor -> verbatim
        if !toks[i].is_code() {
            let s = i;
            i += 1;
            items.push(TopItem::Verbatim(s, i));
            continue;
        }

        // Handle `extern "C" { ... }` block by descending inside it!
        if toks[i].is_ident("extern") {
            if let Some(s1) = next_code(toks, i + 1) {
                if toks[s1].kind == TokKind::StringLit && toks[s1].text == "\"C\"" {
                    if let Some(bi) = next_code(toks, s1 + 1) {
                        if toks[bi].is_punct("{") {
                            if let Some(be) = find_matching(toks, bi, "{", "}") {
                                if be < end {
                                    // Descend inside `extern "C" { ... }` (omit wrapper braces since
                                    // detail_ns holds helpers and kernels get their own `extern "C"`).
                                    parse_range(toks, bi + 1, be, defined_macros, items);
                                    i = be + 1;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Handle `namespace Foo { ... }` at top level:
        // keep passive math namespaces (e.g. `g64_exp`) verbatim, otherwise descend if it contains `__global__`.
        if toks[i].is_ident("namespace") {
            let nstart = i;
            let mut look = i + 1;
            let mut ns_name = String::new();
            if let Some(ni) = next_code(toks, look) {
                if toks[ni].kind == TokKind::Ident {
                    ns_name = toks[ni].text.clone();
                    look = ni + 1;
                }
            }
            if let Some(bi) = next_code(toks, look) {
                if toks[bi].is_punct("{") {
                    if let Some(be) = find_matching(toks, bi, "{", "}") {
                        if be < end {
                            let has_func_inside = (bi + 1..be).any(|k| toks[k].is_ident("__global__") || toks[k].is_ident("__device__"));
                            if is_passive_math_namespace(&ns_name) || !has_func_inside {
                                items.push(TopItem::Verbatim(nstart, be + 1));
                                i = be + 1;
                                continue;
                            } else {
                                items.push(TopItem::Verbatim(nstart, bi + 1));
                                parse_range(toks, bi + 1, be, defined_macros, items);
                                items.push(TopItem::Verbatim(be, be + 1));
                                i = be + 1;
                                continue;
                            }
                        }
                    }
                }
            }
        }

        // Check for C-style `typedef struct [Tag] { ... } Name;`
        if toks[i].is_ident("typedef") {
            if let Some(st) = next_code(toks, i + 1) {
                if st < end && toks[st].is_ident("struct") {
                    let mut scan = st + 1;
                    if let Some(n1) = next_code(toks, scan) {
                        if n1 < end && toks[n1].kind == TokKind::Ident {
                            scan = n1 + 1;
                        }
                    }
                    if let Some(bi) = next_code(toks, scan) {
                        if bi < end && toks[bi].is_punct("{") {
                            if let Some(be) = find_matching(toks, bi, "{", "}") {
                                if be < end {
                                    if let Some(alias) = next_code(toks, be + 1) {
                                        if alias < end && toks[alias].kind == TokKind::Ident {
                                            let sname = toks[alias].text.clone();
                                            let mut send = alias + 1;
                                            if let Some(semi) = next_code(toks, alias + 1) {
                                                if semi < end && toks[semi].is_punct(";") {
                                                    send = semi + 1;
                                                }
                                            }
                                            items.push(TopItem::StructDef {
                                                name: sname,
                                                start: i,
                                                end: send,
                                            });
                                            i = send;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Check for struct definition at top level: `struct [__align__(N)] Name { ... };`
        if toks[i].is_ident("struct") {
            let sstart = i;
            let mut slook = i + 1;
            if let Some(ai) = next_code(toks, slook) {
                if toks[ai].is_ident("__align__") {
                    if let Some(po) = next_code(toks, ai + 1) {
                        if toks[po].is_punct("(") {
                            if let Some(pc) = find_matching(toks, po, "(", ")") {
                                slook = pc + 1;
                            }
                        }
                    }
                }
            }
            if let Some(ni) = next_code(toks, slook) {
                if toks[ni].kind == TokKind::Ident {
                    let sname = toks[ni].text.clone();
                    if let Some(bi) = next_code(toks, ni + 1) {
                        if toks[bi].is_punct("{") {
                            if let Some(be) = find_matching(toks, bi, "{", "}") {
                                if be < end {
                                    let mut send = be + 1;
                                    if let Some(semi) = next_code(toks, be + 1) {
                                        if semi < end && toks[semi].is_punct(";") {
                                            send = semi + 1;
                                        }
                                    }
                                    items.push(TopItem::StructDef {
                                        name: sname,
                                        start: sstart,
                                        end: send,
                                    });
                                    i = send;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Scan forward at depth 0 until we hit `{` or `;` to classify declaration vs function
        let decl_start = i;
        let mut has_global = false;
        let mut has_device = false;
        let mut has_const_qual = false;
        let mut has_static_or_constant = false;
        let mut paren_open: Option<usize> = None;
        let mut paren_close: Option<usize> = None;
        let mut name_idx: Option<usize> = None;
        let mut ret_start: Option<usize> = None;
        let mut j = i;
        let mut hit_brace = None;
        let mut hit_semi = None;

        while j < end {
            let t = &toks[j];
            if !t.is_code() {
                j += 1;
                continue;
            }
            if t.is_punct(";") {
                hit_semi = Some(j);
                break;
            }
            if t.is_punct("{") {
                hit_brace = Some(j);
                break;
            }
            if t.is_punct("(") {
                if let Some(cl) = find_matching(toks, j, "(", ")") {
                    // Skip `__launch_bounds__(...)` or `__attribute__((...))` parens
                    let mut k = j;
                    let mut prev_ident: Option<usize> = None;
                    while k > decl_start {
                        k -= 1;
                        if toks[k].is_code() {
                            if toks[k].kind == TokKind::Ident {
                                prev_ident = Some(k);
                            }
                            break;
                        }
                    }
                    let is_attr = prev_ident
                        .map(|pi| matches!(toks[pi].text.as_str(), "__launch_bounds__" | "__attribute__"))
                        .unwrap_or(false);
                    if !is_attr {
                        paren_open = Some(j);
                        paren_close = Some(cl);
                        name_idx = prev_ident;
                    }
                    j = cl + 1;
                    continue;
                }
            }
            if t.is_punct("<") && paren_open.is_none() {
                // Skip template<...>
                let mut depth = 1i32;
                j += 1;
                while j < end && depth > 0 {
                    if toks[j].is_punct("<") {
                        depth += 1;
                    } else if toks[j].is_punct(">") {
                        depth -= 1;
                    } else if toks[j].is_punct(">>") {
                        depth -= 2;
                    }
                    j += 1;
                }
                continue;
            }
            if t.kind == TokKind::Ident {
                match t.text.as_str() {
                    "__global__" => has_global = true,
                    "__device__" | "GD_DEVICE" => has_device = true,
                    "__constant__" | "static" | "constexpr" => has_static_or_constant = true,
                    "const" => has_const_qual = true,
                    "extern" | "inline" | "__forceinline__" | "__host__" | "__noinline__"
                    | "__launch_bounds__" => {}
                    _ => {
                        if ret_start.is_none() && (has_device || has_global) {
                            ret_start = Some(j);
                        }
                    }
                }
            }
            j += 1;
        }

        if let Some(bo) = hit_brace {
            if let Some(bc) = find_matching(toks, bo, "{", "}") {
                if bc < end {
                    // Function definition!
                    if (has_global || has_device) && paren_open.is_some() && name_idx.is_some() {
                        let po = paren_open.unwrap();
                        let pc = find_matching_paren_pp(toks, po, bo, defined_macros).unwrap_or_else(|| paren_close.unwrap());
                        let ni = name_idx.unwrap();
                        let fname = toks[ni].text.clone();
                        let params = parse_params(toks, po, pc, defined_macros);
                        if has_global {
                            items.push(TopItem::GlobalKernel {
                                name: fname,
                                start: decl_start,
                                params_open: po,
                                params_close: pc,
                                body_open: bo,
                                body_close: bc,
                                params,
                                scalar_type: String::new(),
                            });
                        } else {
                            let rs = ret_start.unwrap_or(decl_start);
                            items.push(TopItem::DeviceFunc {
                                name: fname,
                                start: decl_start,
                                ret_start: rs,
                                ret_end: ni,
                                params_open: po,
                                params_close: pc,
                                body_open: bo,
                                body_close: bc,
                                params,
                            });
                        }
                        i = bc + 1;
                        continue;
                    }
                    let mut bend = bc + 1;
                    if let Some(semi) = next_code(toks, bc + 1) {
                        if semi < end && toks[semi].is_punct(";") {
                            bend = semi + 1;
                        }
                    }
                    if has_const_qual || has_static_or_constant {
                        items.push(TopItem::ConstDecl {
                            start: decl_start,
                            end: bend,
                        });
                    } else {
                        items.push(TopItem::Verbatim(decl_start, bend));
                    }
                    i = bend;
                    continue;
                }
            }
        }

        if let Some(semi) = hit_semi {
            let send = semi + 1;
            if has_device && !has_global && paren_open.is_some() && name_idx.is_some() {
                let po = paren_open.unwrap();
                let pc = find_matching_paren_pp(toks, po, semi, defined_macros).unwrap_or_else(|| paren_close.unwrap());
                let ni = name_idx.unwrap();
                let fname = toks[ni].text.clone();
                let params = parse_params(toks, po, pc, defined_macros);
                items.push(TopItem::DeviceFwdDecl {
                    name: fname,
                    start: decl_start,
                    params_open: po,
                    params_close: pc,
                    end: send,
                    params,
                });
                i = send;
                continue;
            }
            if has_const_qual || has_static_or_constant {
                items.push(TopItem::ConstDecl {
                    start: decl_start,
                    end: send,
                });
            } else {
                items.push(TopItem::Verbatim(decl_start, send));
            }
            i = send;
            continue;
        }

        // Fallback advance
        items.push(TopItem::Verbatim(decl_start, end));
        break;
    }
}

pub fn parse_cuda(
    toks: &[Token],
    scalar_override: Option<&str>,
    spec: Option<&JsonVal>,
) -> Result<ParsedUnit, String> {
    let mut items = Vec::new();
    let defined_macros = collect_defined_macro_names(toks);
    parse_range(toks, 0, toks.len(), &defined_macros, &mut items);

    // Auto-detect active scalar type (`real`, `float`, or `double`)
    let scalar_type = if let Some(ov) = scalar_override {
        if ov != "auto" {
            ov.to_string()
        } else {
            detect_scalar(&items)
        }
    } else {
        detect_scalar(&items)
    };

    let macros = collect_macros(toks);

    // Map __device__ helper name -> parameter constness vector
    let mut device_param_constness: HashMap<String, Vec<bool>> = HashMap::new();
    for item in &items {
        if let TopItem::DeviceFunc { name, params, .. } = item {
            device_param_constness.insert(
                name.clone(),
                params.iter().map(|p| p.is_const).collect(),
            );
        }
    }

    // Build per-kernel spec override lookup
    let mut spec_map: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    let mut flat_spec: BTreeMap<String, String> = BTreeMap::new();
    if let Some(sv) = spec {
        if let Some(obj) = sv.as_obj() {
            if let Some(JsonVal::Obj(args)) = obj.get("args") {
                for (k, v) in args {
                    if let Some(rs) = v.as_str() {
                        flat_spec.insert(k.clone(), rs.to_string());
                    }
                }
            }
            if let Some(JsonVal::Obj(kernels)) = obj.get("kernels") {
                for (kname, kv) in kernels {
                    if let Some(kobj) = kv.as_obj() {
                        let args_obj = kobj.get("args").and_then(|x| x.as_obj()).unwrap_or(kobj);
                        let mut m = BTreeMap::new();
                        for (aname, av) in args_obj {
                            if let Some(rs) = av.as_str() {
                                m.insert(aname.clone(), rs.to_string());
                            }
                        }
                        spec_map.insert(kname.clone(), m);
                    }
                }
            }
        }
    }

    let auto_mode = scalar_override.map(|s| s == "auto").unwrap_or(true);

    // Classify every parameter of every GlobalKernel and mark scalar types
    for item in &mut items {
        match item {
            TopItem::GlobalKernel {
                name,
                body_open,
                body_close,
                params,
                scalar_type: k_scalar,
                ..
            } => {
                // Detect the active scalar type per kernel when in auto mode
                let chosen = if auto_mode {
                    detect_scalar_for_params(params).unwrap_or_else(|| scalar_type.clone())
                } else {
                    scalar_type.clone()
                };
                *k_scalar = chosen.clone();
                // Check if this kernel mixes float* and double* pointers (e.g. physics_params.cu)
                let has_float_ptr = params.iter().any(|p| p.ptr_depth > 0 && p.base_type == "float");
                let has_double_ptr = params.iter().any(|p| p.ptr_depth > 0 && p.base_type == "double" && !p.is_const);
                let mixed_fp_ptrs = auto_mode && has_float_ptr && has_double_ptr && chosen != "real";

                let kspec = spec_map.get(name);
                for p in params.iter_mut() {
                    p.is_active_scalar_type = p.base_type == chosen
                        || (mixed_fp_ptrs && p.ptr_depth > 0 && (p.base_type == "float" || p.base_type == "double"));
                    let spec_role = kspec
                        .and_then(|m| m.get(&p.name))
                        .or_else(|| flat_spec.get(&p.name));
                    if let Some(rs) = spec_role {
                        p.role = ArgRole::from_spec(rs, p.ptr_depth > 0)?;
                    } else {
                        p.role = classify_kernel_arg(
                            toks,
                            *body_open,
                            *body_close,
                            p,
                            &chosen,
                            &macros,
                            &device_param_constness,
                        );
                    }
                }
            }
            TopItem::DeviceFunc { params, .. } => {
                for p in params.iter_mut() {
                    p.is_active_scalar_type = p.base_type == scalar_type;
                }
            }
            TopItem::DeviceFwdDecl { params, .. } => {
                for p in params.iter_mut() {
                    p.is_active_scalar_type = p.base_type == scalar_type;
                }
            }
            _ => {}
        }
    }

    Ok(ParsedUnit { scalar_type, items })
}

fn detect_scalar_for_params(params: &[Param]) -> Option<String> {
    let mut types = HashSet::new();
    for p in params {
        if p.ptr_depth > 0 {
            types.insert(p.base_type.as_str());
        }
    }
    if types.contains("real") {
        Some("real".to_string())
    } else if types.contains("float") {
        Some("float".to_string())
    } else if types.contains("double") {
        Some("double".to_string())
    } else {
        None
    }
}

fn detect_scalar(items: &[TopItem]) -> String {
    let mut types = HashSet::new();
    for item in items {
        if let TopItem::GlobalKernel { params, .. } = item {
            for p in params {
                if p.ptr_depth > 0 {
                    types.insert(p.base_type.as_str());
                }
            }
        }
    }
    if types.contains("real") {
        "real".to_string()
    } else if types.contains("float") {
        "float".to_string()
    } else if types.contains("double") {
        "double".to_string()
    } else {
        "real".to_string()
    }
}

#[cfg(test)]
mod workspace_name_tests {
    use super::*;
    use crate::lexer::tokenize;

    fn role(src: &str, arg: &str) -> String {
        let toks = tokenize(src);
        let unit = parse_cuda(&toks, None, None).expect("parse");
        for it in &unit.items {
            if let TopItem::GlobalKernel { params, .. } = it {
                if let Some(p) = params.iter().find(|p| p.name == arg) {
                    return p.role.as_str().to_string();
                }
            }
        }
        panic!("no argument {}", arg)
    }

    #[test]
    fn an_output_named_work_that_the_body_indexes_is_an_output() {
        // woof-nam io_quasipost_mslp_copy
        let src = "extern \"C\" __global__ void k(const int n, const float* next, float* work) {\n\
                   int i = threadIdx.x; if (i < n) work[i] = next[i];\n}";
        assert_eq!(role(src, "work"), "out");
    }

    #[test]
    fn a_workspace_reached_only_through_macros_is_a_workspace() {
        // sas.cu
        let src = "extern \"C\" __global__ void k(const float* t, float* out, float* ws, int n) {\n\
                   #define W_(s, k) ws[(s) * n + (k)]\n\
                   W_(0, 1) = t[0];\n out[0] = W_(0, 1);\n}";
        assert_eq!(role(src, "ws"), "workspace");
    }

    #[test]
    fn parenthesized_macro_param_indexing_classifies_inout() {
        // woof-nam phys_myj_myjpbl.cu: #define MYJ_G3(p, K) ((p)[...])
        let src = "#define MYJ_G3(p, K) ((p)[(K) - 1])\n\
                   extern \"C\" __global__ void k(float* __restrict__ q2_g, float* __restrict__ exch_h_g) {\n\
                     float x = MYJ_G3(q2_g, 1);\n\
                     MYJ_G3(q2_g, 1) = x * 2.0f;\n\
                     MYJ_G3(exch_h_g, 1) = x;\n\
                   }";
        assert_eq!(role(src, "q2_g"), "inout");
        assert_eq!(role(src, "exch_h_g"), "out");
    }

    #[test]
    fn parenthesized_direct_macro_indexing_classifies_inout() {
        // the same through a macro that names the array itself: #define Q2(K) ((q2_g)[K])
        let src = "#define Q2(K) ((q2_g)[(K) - 1])\n\
                   extern \"C\" __global__ void k(float* q2_g) {\n\
                     float x = Q2(1);\n\
                     Q2(1) = x * 2.0f;\n\
                   }";
        assert_eq!(role(src, "q2_g"), "inout");
    }
}
