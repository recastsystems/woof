// SPDX-License-Identifier: Apache-2.0
// Source-to-source compiled reverse-mode AD for CUDA solver and reduction code.
//
// Parses CUDA statements and expressions directly from a forward kernel file into an AST,
// performs single-assignment versioning and automatic array-overwrite snapshotting, and
// emits zero-tape binary64 reverse-mode CUDA device functions plus fixed-order reductions.

use crate::lexer::{tokenize, TokKind, Token};
use crate::parser::find_matching;
use std::collections::{BTreeSet, HashMap, HashSet};

#[derive(Debug, Clone)]
pub enum Expr {
    Num(String),
    Ident(String),
    Cast(String, Box<Expr>),
    Index(Box<Expr>, Box<Expr>),
    Field(Box<Expr>, String),
    Unary(String, Box<Expr>),
    Binary(String, Box<Expr>, Box<Expr>),
    Ternary(Box<Expr>, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
}

#[derive(Debug, Clone)]
pub enum LValue {
    Var(String),
    Index(String, Expr),
    FieldIndex(String, String, Expr),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssignOp {
    Eq,
    AddEq,
    SubEq,
}

#[derive(Debug, Clone)]
pub enum Stmt {
    VarDecl {
        ty: String,
        name: String,
        init: Option<Expr>,
    },
    Assign {
        target: LValue,
        op: AssignOp,
        rhs: Expr,
    },
    For {
        var: String,
        init: Expr,
        cmp: String,
        bound: Expr,
        step_dir: i32, // +1 for ++k/k++, -1 for --k/k--
        body: Vec<Stmt>,
    },
    If {
        cond: Expr,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
    Call {
        name: String,
        args: Vec<Expr>,
    },
    Block(Vec<Stmt>),
}

// ============================================================================
// Token-stream recursive-descent parser for CUDA statements & expressions
// ============================================================================

struct Cur<'a> {
    toks: Vec<&'a Token>,
    pos: usize,
}

impl<'a> Cur<'a> {
    fn new(toks: &'a [Token], start: usize, end: usize) -> Self {
        let code: Vec<&Token> = toks[start..end].iter().filter(|t| t.is_code()).collect();
        Self { toks: code, pos: 0 }
    }

    fn peek(&self) -> Option<&'a Token> {
        self.toks.get(self.pos).copied()
    }

    fn peek_n(&self, n: usize) -> Option<&'a Token> {
        self.toks.get(self.pos + n).copied()
    }

    fn bump(&mut self) -> Option<&'a Token> {
        let t = self.toks.get(self.pos).copied();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn is_punct(&self, s: &str) -> bool {
        self.peek().map_or(false, |t| t.is_punct(s))
    }

    fn is_ident(&self, s: &str) -> bool {
        self.peek().map_or(false, |t| t.is_ident(s))
    }

    fn expect_punct(&mut self, s: &str) -> Result<(), String> {
        match self.bump() {
            Some(t) if t.is_punct(s) => Ok(()),
            Some(t) => Err(format!("line {}: expected '{}', got '{}'", t.line, s, t.text)),
            None => Err(format!("unexpected EOF expecting '{}'", s)),
        }
    }

    fn expect_ident(&mut self) -> Result<String, String> {
        match self.bump() {
            Some(t) if t.kind == TokKind::Ident => Ok(t.text.clone()),
            Some(t) => Err(format!("line {}: expected ident, got '{}'", t.line, t.text)),
            None => Err("unexpected EOF expecting ident".to_string()),
        }
    }

    fn parse_stmts(&mut self) -> Result<Vec<Stmt>, String> {
        let mut out = Vec::new();
        while let Some(t) = self.peek() {
            if t.is_punct("}") {
                break;
            }
            out.extend(self.parse_stmt()?);
        }
        Ok(out)
    }

    fn parse_stmt_or_block(&mut self) -> Result<Vec<Stmt>, String> {
        if self.is_punct("{") {
            self.bump();
            let s = self.parse_stmts()?;
            self.expect_punct("}")?;
            Ok(s)
        } else {
            self.parse_stmt()
        }
    }

    fn is_type_start(&self) -> bool {
        let mut k = 0usize;
        if let Some(t) = self.peek_n(k) {
            if t.is_ident("const") {
                k += 1;
            }
        }
        let Some(t0) = self.peek_n(k) else { return false };
        if t0.kind != TokKind::Ident {
            return false;
        }
        let known = matches!(
            t0.text.as_str(),
            "R" | "D" | "double" | "float" | "int" | "size_t" | "bool" | "unsigned" | "long"
        );
        if !known {
            return false;
        }
        let Some(t1) = self.peek_n(k + 1) else { return false };
        t1.kind == TokKind::Ident || t1.is_punct("*")
    }

    fn parse_stmt(&mut self) -> Result<Vec<Stmt>, String> {
        if self.is_punct(";") {
            self.bump();
            return Ok(vec![]);
        }
        if self.is_punct("{") {
            self.bump();
            let s = self.parse_stmts()?;
            self.expect_punct("}")?;
            return Ok(vec![Stmt::Block(s)]);
        }
        if self.is_ident("for") {
            return Ok(vec![self.parse_for()?]);
        }
        if self.is_ident("if") {
            return Ok(vec![self.parse_if()?]);
        }
        if self.is_ident("return") {
            return Err("return statement is not supported in compiled reverse region".into());
        }
        if self.is_type_start() {
            return self.parse_var_decl();
        }
        let expr = self.parse_expr()?;
        if self.is_punct("=") || self.is_punct("+=") || self.is_punct("-=") {
            let op_tok = self.bump().unwrap();
            let op = match op_tok.text.as_str() {
                "=" => AssignOp::Eq,
                "+=" => AssignOp::AddEq,
                "-=" => AssignOp::SubEq,
                _ => unreachable!(),
            };
            let rhs = self.parse_expr()?;
            self.expect_punct(";")?;
            let target = expr_to_lvalue(expr)?;
            return Ok(vec![Stmt::Assign { target, op, rhs }]);
        }
        self.expect_punct(";")?;
        match expr {
            Expr::Call(name, args) => Ok(vec![Stmt::Call { name, args }]),
            other => Err(format!("unsupported expression statement: {:?}", other)),
        }
    }

    fn parse_var_decl(&mut self) -> Result<Vec<Stmt>, String> {
        if self.is_ident("const") {
            self.bump();
        }
        let mut ty = self.expect_ident()?;
        while matches!(ty.as_str(), "unsigned" | "long")
            && self.peek().map_or(false, |t| matches!(t.text.as_str(), "int" | "long"))
        {
            ty.push(' ');
            ty.push_str(&self.expect_ident()?);
        }
        while self.is_punct("*") {
            self.bump();
            ty.push('*');
        }
        let mut out = Vec::new();
        loop {
            let name = self.expect_ident()?;
            let init = if self.is_punct("=") {
                self.bump();
                Some(self.parse_expr()?)
            } else {
                None
            };
            out.push(Stmt::VarDecl {
                ty: ty.clone(),
                name,
                init,
            });
            if self.is_punct(",") {
                self.bump();
                continue;
            }
            break;
        }
        self.expect_punct(";")?;
        Ok(out)
    }

    fn parse_for(&mut self) -> Result<Stmt, String> {
        self.expect_ident()?; // for
        self.expect_punct("(")?;
        if self.is_ident("const") {
            self.bump();
        }
        if self.is_ident("int") || self.is_ident("size_t") {
            self.bump();
        }
        let var = self.expect_ident()?;
        self.expect_punct("=")?;
        let init = self.parse_expr()?;
        self.expect_punct(";")?;
        let cmp_lhs = self.expect_ident()?;
        if cmp_lhs != var {
            return Err(format!("for-loop condition var '{}' != '{}'", cmp_lhs, var));
        }
        let cmp_tok = self.bump().ok_or("EOF in for cond")?;
        let cmp = cmp_tok.text.clone();
        let bound = self.parse_expr()?;
        self.expect_punct(";")?;
        let step_dir = if self.is_punct("++") {
            self.bump();
            let v = self.expect_ident()?;
            if v != var {
                return Err(format!("for-loop step var '{}' != '{}'", v, var));
            }
            1
        } else if self.is_punct("--") {
            self.bump();
            let v = self.expect_ident()?;
            if v != var {
                return Err(format!("for-loop step var '{}' != '{}'", v, var));
            }
            -1
        } else {
            let v = self.expect_ident()?;
            if v != var {
                return Err(format!("for-loop step var '{}' != '{}'", v, var));
            }
            if self.is_punct("++") {
                self.bump();
                1
            } else if self.is_punct("--") {
                self.bump();
                -1
            } else if self.is_punct("+=") {
                self.bump();
                let step = self.parse_expr()?;
                match step {
                    Expr::Num(ref n) if n == "1" => 1,
                    other => return Err(format!("non-unit loop stride += {:?} is not supported in compiled reverse", other)),
                }
            } else if self.is_punct("-=") {
                self.bump();
                let step = self.parse_expr()?;
                match step {
                    Expr::Num(ref n) if n == "1" => -1,
                    other => return Err(format!("non-unit loop stride -= {:?} is not supported in compiled reverse", other)),
                }
            } else {
                return Err(format!("unsupported for-loop step for '{}'", var));
            }
        };
        self.expect_punct(")")?;
        let body = self.parse_stmt_or_block()?;
        Ok(Stmt::For {
            var,
            init,
            cmp,
            bound,
            step_dir,
            body,
        })
    }

    fn parse_if(&mut self) -> Result<Stmt, String> {
        self.expect_ident()?; // if
        self.expect_punct("(")?;
        let cond = self.parse_expr()?;
        self.expect_punct(")")?;
        let then_body = self.parse_stmt_or_block()?;
        let else_body = if self.is_ident("else") {
            self.bump();
            self.parse_stmt_or_block()?
        } else {
            vec![]
        };
        Ok(Stmt::If {
            cond,
            then_body,
            else_body,
        })
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        self.parse_ternary()
    }

    fn parse_ternary(&mut self) -> Result<Expr, String> {
        let c = self.parse_or()?;
        if self.is_punct("?") {
            self.bump();
            let a = self.parse_expr()?;
            self.expect_punct(":")?;
            let b = self.parse_ternary()?;
            Ok(Expr::Ternary(Box::new(c), Box::new(a), Box::new(b)))
        } else {
            Ok(c)
        }
    }

    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_and()?;
        while self.is_punct("||") {
            self.bump();
            let rhs = self.parse_and()?;
            lhs = Expr::Binary("||".into(), Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_eq()?;
        while self.is_punct("&&") {
            self.bump();
            let rhs = self.parse_eq()?;
            lhs = Expr::Binary("&&".into(), Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_eq(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_rel()?;
        while self.is_punct("==") || self.is_punct("!=") {
            let op = self.bump().unwrap().text.clone();
            let rhs = self.parse_rel()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_rel(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_add()?;
        while self.is_punct("<") || self.is_punct("<=") || self.is_punct(">") || self.is_punct(">=") {
            let op = self.bump().unwrap().text.clone();
            let rhs = self.parse_add()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_mul()?;
        while self.is_punct("+") || self.is_punct("-") {
            let op = self.bump().unwrap().text.clone();
            let rhs = self.parse_mul()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_unary()?;
        while self.is_punct("*") || self.is_punct("/") || self.is_punct("%") {
            let op = self.bump().unwrap().text.clone();
            let rhs = self.parse_unary()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        if self.is_punct("-") || self.is_punct("+") || self.is_punct("!") {
            let op = self.bump().unwrap().text.clone();
            let e = self.parse_unary()?;
            if op == "+" {
                return Ok(e);
            }
            return Ok(Expr::Unary(op, Box::new(e)));
        }
        if self.is_punct("(") {
            if let (Some(t1), Some(t2)) = (self.peek_n(1), self.peek_n(2)) {
                if t1.kind == TokKind::Ident
                    && matches!(t1.text.as_str(), "R" | "D" | "double" | "float" | "int" | "size_t")
                    && t2.is_punct(")")
                {
                    let ty = t1.text.clone();
                    self.bump();
                    self.bump();
                    self.bump();
                    let e = self.parse_unary()?;
                    return Ok(Expr::Cast(ty, Box::new(e)));
                }
            }
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<Expr, String> {
        let mut e = self.parse_primary()?;
        loop {
            if self.is_punct("[") {
                self.bump();
                let idx = self.parse_expr()?;
                self.expect_punct("]")?;
                e = Expr::Index(Box::new(e), Box::new(idx));
            } else if self.is_punct(".") {
                self.bump();
                let f = self.expect_ident()?;
                e = Expr::Field(Box::new(e), f);
            } else if self.is_punct("(") {
                if let Expr::Ident(name) = e {
                    self.bump();
                    let mut args = Vec::new();
                    if !self.is_punct(")") {
                        loop {
                            args.push(self.parse_expr()?);
                            if self.is_punct(",") {
                                self.bump();
                                continue;
                            }
                            break;
                        }
                    }
                    self.expect_punct(")")?;
                    e = Expr::Call(name, args);
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        Ok(e)
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        let Some(t) = self.peek() else {
            return Err("unexpected EOF in expression".to_string());
        };
        if t.is_punct("(") {
            self.bump();
            let e = self.parse_expr()?;
            self.expect_punct(")")?;
            return Ok(e);
        }
        if t.kind == TokKind::Number {
            let s = self.bump().unwrap().text.clone();
            return Ok(Expr::Num(s));
        }
        if t.kind == TokKind::Ident {
            let mut s = self.bump().unwrap().text.clone();
            while self.is_punct("::") {
                self.bump();
                s.push_str("::");
                s.push_str(&self.expect_ident()?);
            }
            return Ok(Expr::Ident(s));
        }
        Err(format!("line {}: unexpected token '{}' in expression", t.line, t.text))
    }
}

fn expr_to_lvalue(e: Expr) -> Result<LValue, String> {
    match e {
        Expr::Ident(s) => Ok(LValue::Var(s)),
        Expr::Index(base, idx) => match *base {
            Expr::Ident(arr) => Ok(LValue::Index(arr, *idx)),
            Expr::Field(obj, field) => match *obj {
                Expr::Ident(o) => Ok(LValue::FieldIndex(o, field, *idx)),
                other => Err(format!("unsupported lvalue field base: {:?}", other)),
            },
            other => Err(format!("unsupported lvalue index base: {:?}", other)),
        },
        other => Err(format!("unsupported lvalue: {:?}", other)),
    }
}

// ============================================================================
// AST helpers: formatting, constant/macro rewriting, active-variable analysis
// ============================================================================

#[derive(Clone)]
struct CompileCtx {
    active_scalars: HashSet<String>,
    active_arrays: HashSet<String>,
    output_seeds: HashMap<(String, String), String>,
    passive_expr_map: HashMap<String, String>,
    macro_consts: HashMap<String, String>,
    array_sizes: HashMap<String, String>,
    call_map: HashMap<String, (String, String)>,
    ssa: HashMap<String, String>,
    arr_snap_override: HashMap<String, String>,
    tmp_id: usize,
}

impl CompileCtx {
    fn fresh(&mut self, prefix: &str) -> String {
        let id = self.tmp_id;
        self.tmp_id += 1;
        format!("_{}{}", prefix, id)
    }

    fn resolve_var(&self, name: &str) -> String {
        self.ssa.get(name).cloned().unwrap_or_else(|| name.to_string())
    }

    fn resolve_arr(&self, name: &str) -> String {
        self.arr_snap_override
            .get(name)
            .cloned()
            .unwrap_or_else(|| name.to_string())
    }

    fn is_active_expr(&self, e: &Expr) -> bool {
        match e {
            Expr::Num(_) => false,
            Expr::Ident(s) => {
                if self.macro_consts.contains_key(s) {
                    return false;
                }
                self.active_scalars.contains(s) || self.active_arrays.contains(s)
            }
            Expr::Cast(ty, inner) => {
                if matches!(ty.as_str(), "int" | "size_t") {
                    false
                } else {
                    self.is_active_expr(inner)
                }
            }
            Expr::Index(base, _) => {
                let raw = format_expr_raw(e);
                if self.passive_expr_map.contains_key(&raw) {
                    return false;
                }
                self.is_active_expr(base)
            }
            Expr::Field(_, _) => false,
            Expr::Unary(op, inner) => op != "!" && self.is_active_expr(inner),
            Expr::Binary(op, a, b) => {
                if matches!(op.as_str(), "<" | "<=" | ">" | ">=" | "==" | "!=" | "&&" | "||") {
                    false
                } else {
                    self.is_active_expr(a) || self.is_active_expr(b)
                }
            }
            Expr::Ternary(_, a, b) => self.is_active_expr(a) || self.is_active_expr(b),
            Expr::Call(_, args) => args.iter().any(|a| self.is_active_expr(a)),
        }
    }

    fn render_expr(&self, e: &Expr) -> String {
        let raw = format_expr_raw(e);
        if let Some(rep) = self.passive_expr_map.get(&raw) {
            return rep.clone();
        }
        match e {
            Expr::Num(s) => s.clone(),
            Expr::Ident(s) => {
                if let Some(c) = self.macro_consts.get(s) {
                    return c.clone();
                }
                if self.active_arrays.contains(s) {
                    self.resolve_arr(s)
                } else {
                    self.resolve_var(s)
                }
            }
            Expr::Cast(ty, inner) => {
                let dst = if ty == "R" || ty == "D" { "double" } else { ty.as_str() };
                format!("(({})({}))", dst, self.render_expr(inner))
            }
            Expr::Index(base, idx) => {
                let b = match base.as_ref() {
                    Expr::Ident(name) => self.resolve_arr(name),
                    other => self.render_expr(other),
                };
                format!("{}[{}]", b, self.render_expr(idx))
            }
            Expr::Field(obj, f) => format!("{}.{}", self.render_expr(obj), f),
            Expr::Unary(op, inner) => format!("({}({}))", op, self.render_expr(inner)),
            Expr::Binary(op, a, b) => format!("({} {} {})", self.render_expr(a), op, self.render_expr(b)),
            Expr::Ternary(c, a, b) => format!(
                "(({}) ? ({}) : ({}))",
                self.render_expr(c),
                self.render_expr(a),
                self.render_expr(b)
            ),
            Expr::Call(name, args) => {
                let rargs: Vec<String> = args.iter().map(|a| self.render_expr(a)).collect();
                match name.as_str() {
                    "sqrt" => format!("::sqrt({})", rargs[0]),
                    "exp" => format!("::exp({})", rargs[0]),
                    "fabs" => format!("::fabs({})", rargs[0]),
                    "dmax" | "rmax" => format!("(({0}) > ({1}) ? ({0}) : ({1}))", rargs[0], rargs[1]),
                    "dmin" | "rmin" => format!("(({0}) < ({1}) ? ({0}) : ({1}))", rargs[0], rargs[1]),
                    _ => format!("{}({})", name, rargs.join(", ")),
                }
            }
        }
    }

    fn emit_diff(&mut self, e: &Expr, adj_expr: &str, indent: &str, out: &mut String) {
        if !self.is_active_expr(e) {
            return;
        }
        match e {
            Expr::Num(_) | Expr::Field(_, _) => {}
            Expr::Ident(name) => {
                if self.active_scalars.contains(name) {
                    let vn = self.resolve_var(name);
                    out.push_str(&format!("{}a_{} += ({});\n", indent, vn, adj_expr));
                }
            }
            Expr::Cast(ty, inner) => {
                if !matches!(ty.as_str(), "int" | "size_t") {
                    self.emit_diff(inner, adj_expr, indent, out);
                }
            }
            Expr::Index(base, idx) => {
                if let Expr::Ident(arr) = base.as_ref() {
                    if self.active_arrays.contains(arr) {
                        out.push_str(&format!(
                            "{}a_{}[{}] += ({});\n",
                            indent,
                            arr,
                            self.render_expr(idx),
                            adj_expr
                        ));
                    }
                }
            }
            Expr::Unary(op, inner) => {
                if op == "-" {
                    let t = self.fresh("u");
                    out.push_str(&format!("{}const double {} = -({});\n", indent, t, adj_expr));
                    self.emit_diff(inner, &t, indent, out);
                }
            }
            Expr::Binary(op, a, b) => match op.as_str() {
                "+" => {
                    let t = self.fresh("ad");
                    out.push_str(&format!("{}const double {} = ({});\n", indent, t, adj_expr));
                    self.emit_diff(a, &t, indent, out);
                    self.emit_diff(b, &t, indent, out);
                }
                "-" => {
                    let t = self.fresh("sb");
                    out.push_str(&format!("{}const double {} = ({});\n", indent, t, adj_expr));
                    self.emit_diff(a, &t, indent, out);
                    if self.is_active_expr(b) {
                        let tn = self.fresh("sbn");
                        out.push_str(&format!("{}const double {} = -{};\n", indent, tn, t));
                        self.emit_diff(b, &tn, indent, out);
                    }
                }
                "*" => {
                    let a_act = self.is_active_expr(a);
                    let b_act = self.is_active_expr(b);
                    let t = self.fresh("ml");
                    out.push_str(&format!("{}const double {} = ({});\n", indent, t, adj_expr));
                    if a_act {
                        let vb = self.render_expr(b);
                        let ta = self.fresh("mla");
                        out.push_str(&format!("{}const double {} = {} * ({});\n", indent, ta, t, vb));
                        self.emit_diff(a, &ta, indent, out);
                    }
                    if b_act {
                        let va = self.render_expr(a);
                        let tb = self.fresh("mlb");
                        out.push_str(&format!("{}const double {} = {} * ({});\n", indent, tb, t, va));
                        self.emit_diff(b, &tb, indent, out);
                    }
                }
                "/" => {
                    let a_act = self.is_active_expr(a);
                    let b_act = self.is_active_expr(b);
                    let t = self.fresh("dv");
                    let vb = self.fresh("dvb");
                    let inv = self.fresh("inv");
                    out.push_str(&format!("{}const double {} = ({});\n", indent, t, adj_expr));
                    out.push_str(&format!("{}const double {} = ({});\n", indent, vb, self.render_expr(b)));
                    out.push_str(&format!("{}const double {} = 1.0 / {};\n", indent, inv, vb));
                    if a_act {
                        let ta = self.fresh("dva");
                        out.push_str(&format!("{}const double {} = {} * {};\n", indent, ta, t, inv));
                        self.emit_diff(a, &ta, indent, out);
                    }
                    if b_act {
                        let va = self.render_expr(a);
                        let tb = self.fresh("dvba");
                        out.push_str(&format!(
                            "{}const double {} = -{} * ({}) * {} * {};\n",
                            indent, tb, t, va, inv, inv
                        ));
                        self.emit_diff(b, &tb, indent, out);
                    }
                }
                _ => {}
            },
            Expr::Ternary(cond, a, b) => {
                let t = self.fresh("tn");
                out.push_str(&format!("{}const double {} = ({});\n", indent, t, adj_expr));
                out.push_str(&format!("{}if ({}) {{\n", indent, self.render_expr(cond)));
                let sub = format!("{}  ", indent);
                self.emit_diff(a, &t, &sub, out);
                out.push_str(&format!("{}}} else {{\n", indent));
                self.emit_diff(b, &t, &sub, out);
                out.push_str(&format!("{}}}\n", indent));
            }
            Expr::Call(name, args) => match name.as_str() {
                "sqrt" => {
                    let t = self.fresh("sq");
                    let vx = self.fresh("sqx");
                    let vs = self.fresh("sqs");
                    out.push_str(&format!("{}const double {} = ({});\n", indent, t, adj_expr));
                    out.push_str(&format!("{}const double {} = ({});\n", indent, vx, self.render_expr(&args[0])));
                    out.push_str(&format!("{}const double {} = ::sqrt({});\n", indent, vs, vx));
                    out.push_str(&format!("{}if ({} > 0.0) {{\n", indent, vs));
                    let sub = format!("{}  ", indent);
                    let ta = self.fresh("sqa");
                    out.push_str(&format!("{}const double {} = {} * (0.5 / {});\n", sub, ta, t, vs));
                    self.emit_diff(&args[0], &ta, &sub, out);
                    out.push_str(&format!("{}}}\n", indent));
                }
                "exp" => {
                    let t = self.fresh("ex");
                    let ve = self.fresh("exv");
                    let ta = self.fresh("exa");
                    out.push_str(&format!("{}const double {} = ({});\n", indent, t, adj_expr));
                    out.push_str(&format!("{}const double {} = ::exp({});\n", indent, ve, self.render_expr(&args[0])));
                    out.push_str(&format!("{}const double {} = {} * {};\n", indent, ta, t, ve));
                    self.emit_diff(&args[0], &ta, indent, out);
                }
                "dmax" | "rmax" => {
                    let t = self.fresh("mx");
                    let va = self.fresh("mxa");
                    let vb = self.fresh("mxb");
                    out.push_str(&format!("{}const double {} = ({});\n", indent, t, adj_expr));
                    out.push_str(&format!("{}const double {} = ({});\n", indent, va, self.render_expr(&args[0])));
                    out.push_str(&format!("{}const double {} = ({});\n", indent, vb, self.render_expr(&args[1])));
                    out.push_str(&format!("{}if ({} > {}) {{\n", indent, va, vb));
                    let sub = format!("{}  ", indent);
                    self.emit_diff(&args[0], &t, &sub, out);
                    out.push_str(&format!("{}}} else {{\n", indent));
                    self.emit_diff(&args[1], &t, &sub, out);
                    out.push_str(&format!("{}}}\n", indent));
                }
                "dmin" | "rmin" => {
                    let t = self.fresh("mn");
                    let va = self.fresh("mna");
                    let vb = self.fresh("mnb");
                    out.push_str(&format!("{}const double {} = ({});\n", indent, t, adj_expr));
                    out.push_str(&format!("{}const double {} = ({});\n", indent, va, self.render_expr(&args[0])));
                    out.push_str(&format!("{}const double {} = ({});\n", indent, vb, self.render_expr(&args[1])));
                    out.push_str(&format!("{}if ({} < {}) {{\n", indent, va, vb));
                    let sub = format!("{}  ", indent);
                    self.emit_diff(&args[0], &t, &sub, out);
                    out.push_str(&format!("{}}} else {{\n", indent));
                    self.emit_diff(&args[1], &t, &sub, out);
                    out.push_str(&format!("{}}}\n", indent));
                }
                other => {
                    panic!("compiled_rev: unsupported differentiable call '{}'", other);
                }
            },
        }
    }
}

fn format_expr_raw(e: &Expr) -> String {
    match e {
        Expr::Num(s) => s.clone(),
        Expr::Ident(s) => s.clone(),
        Expr::Cast(t, x) => format!("({}){}", t, format_expr_raw(x)),
        Expr::Index(b, i) => format!("{}[{}]", format_expr_raw(b), format_expr_raw(i)),
        Expr::Field(o, f) => format!("{}.{}", format_expr_raw(o), f),
        Expr::Unary(op, x) => format!("{}{}", op, format_expr_raw(x)),
        Expr::Binary(op, a, b) => format!("({}{}{})", format_expr_raw(a), op, format_expr_raw(b)),
        Expr::Ternary(c, a, b) => format!("({}?{}:{})", format_expr_raw(c), format_expr_raw(a), format_expr_raw(b)),
        Expr::Call(n, a) => format!(
            "{}({})",
            n,
            a.iter().map(format_expr_raw).collect::<Vec<_>>().join(",")
        ),
    }
}

fn reverse_for_header(
    var: &str,
    init: &Expr,
    cmp: &str,
    bound: &Expr,
    step_dir: i32,
    ctx: &CompileCtx,
) -> String {
    let i_s = ctx.render_expr(init);
    let b_s = ctx.render_expr(bound);
    match (step_dir, cmp) {
        (1, "<") => format!("for (int {v} = ({b}) - 1; {v} >= ({i}); --{v})", v = var, i = i_s, b = b_s),
        (1, "<=") => format!("for (int {v} = ({b}); {v} >= ({i}); --{v})", v = var, i = i_s, b = b_s),
        (-1, ">=") => format!("for (int {v} = ({b}); {v} <= ({i}); ++{v})", v = var, i = i_s, b = b_s),
        (-1, ">") => format!("for (int {v} = ({b}) + 1; {v} <= ({i}); ++{v})", v = var, i = i_s, b = b_s),
        _ => panic!("unsupported loop direction/cmp: step={} cmp={}", step_dir, cmp),
    }
}

fn forward_for_header(
    var: &str,
    init: &Expr,
    cmp: &str,
    bound: &Expr,
    step_dir: i32,
    ctx: &CompileCtx,
) -> String {
    let step = if step_dir > 0 { format!("++{}", var) } else { format!("--{}", var) };
    format!(
        "for (int {v} = {i}; {v} {c} {b}; {s})",
        v = var,
        i = ctx.render_expr(init),
        c = cmp,
        b = ctx.render_expr(bound),
        s = step
    )
}

fn collect_written_arrays(stmts: &[Stmt], out: &mut BTreeSet<String>) {
    for s in stmts {
        match s {
            Stmt::Assign {
                target: LValue::Index(arr, _),
                ..
            } => {
                out.insert(arr.clone());
            }
            Stmt::For { body, .. } | Stmt::Block(body) => collect_written_arrays(body, out),
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_written_arrays(then_body, out);
                collect_written_arrays(else_body, out);
            }
            Stmt::Call { name, args } => {
                if name == "lw_sources" && args.len() == 7 {
                    if let Expr::Ident(a) = &args[5] {
                        out.insert(a.clone());
                    }
                    if let Expr::Ident(a) = &args[6] {
                        out.insert(a.clone());
                    }
                }
            }
            _ => {}
        }
    }
}

fn collect_loop_written_arrays(stmts: &[Stmt], out: &mut BTreeSet<String>) {
    for s in stmts {
        match s {
            Stmt::For { body, .. } => collect_written_arrays(body, out),
            Stmt::Block(body) => collect_loop_written_arrays(body, out),
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_loop_written_arrays(then_body, out);
                collect_loop_written_arrays(else_body, out);
            }
            Stmt::Call { name, args } => {
                if name == "lw_sources" && args.len() == 7 {
                    if let Expr::Ident(a) = &args[5] {
                        out.insert(a.clone());
                    }
                    if let Expr::Ident(a) = &args[6] {
                        out.insert(a.clone());
                    }
                }
            }
            _ => {}
        }
    }
}

fn collect_read_arrays_expr(e: &Expr, out: &mut BTreeSet<String>) {
    match e {
        Expr::Index(base, idx) => {
            if let Expr::Ident(arr) = base.as_ref() {
                out.insert(arr.clone());
            } else {
                collect_read_arrays_expr(base, out);
            }
            collect_read_arrays_expr(idx, out);
        }
        Expr::Cast(_, x) | Expr::Unary(_, x) | Expr::Field(x, _) => collect_read_arrays_expr(x, out),
        Expr::Binary(_, a, b) => {
            collect_read_arrays_expr(a, out);
            collect_read_arrays_expr(b, out);
        }
        Expr::Ternary(c, a, b) => {
            collect_read_arrays_expr(c, out);
            collect_read_arrays_expr(a, out);
            collect_read_arrays_expr(b, out);
        }
        Expr::Call(_, args) => {
            for a in args {
                collect_read_arrays_expr(a, out);
            }
        }
        _ => {}
    }
}

fn collect_read_arrays_stmts(stmts: &[Stmt], out: &mut BTreeSet<String>) {
    for s in stmts {
        match s {
            Stmt::VarDecl { init: Some(e), .. } | Stmt::Assign { rhs: e, .. } => {
                collect_read_arrays_expr(e, out);
            }
            Stmt::For { body, .. } | Stmt::Block(body) => collect_read_arrays_stmts(body, out),
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_read_arrays_expr(cond, out);
                collect_read_arrays_stmts(then_body, out);
                collect_read_arrays_stmts(else_body, out);
            }
            Stmt::Call { args, .. } => {
                for a in args {
                    if let Expr::Ident(arr) = a {
                        out.insert(arr.clone());
                    } else {
                        collect_read_arrays_expr(a, out);
                    }
                }
            }
            _ => {}
        }
    }
}

fn collect_if_assigned_scalars(stmts: &[Stmt], out: &mut HashSet<String>) {
    for s in stmts {
        match s {
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_direct_assigned_scalars(then_body, out);
                collect_direct_assigned_scalars(else_body, out);
            }
            Stmt::Block(b) => collect_if_assigned_scalars(b, out),
            _ => {}
        }
    }
}

fn collect_direct_assigned_scalars(stmts: &[Stmt], out: &mut HashSet<String>) {
    for s in stmts {
        match s {
            Stmt::Assign {
                target: LValue::Var(v),
                ..
            } => {
                out.insert(v.clone());
            }
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_direct_assigned_scalars(then_body, out);
                collect_direct_assigned_scalars(else_body, out);
            }
            Stmt::Block(b) | Stmt::For { body: b, .. } => collect_direct_assigned_scalars(b, out),
            _ => {}
        }
    }
}

// ============================================================================
// Straight-line / per-iteration SSA forward+reverse code generator
// ============================================================================

#[derive(Clone)]
enum RecordedStep {
    LocalScalar {
        ssa_lhs: String,
        is_overwrite: bool,
        rhs: Expr,
        ssa_env: HashMap<String, String>,
    },
    ArrayAssign {
        arr: String,
        idx: Expr,
        op: AssignOp,
        rhs: Expr,
        ssa_env: HashMap<String, String>,
    },
    OutputAssign {
        seed_arr: String,
        loop_var: String,
        rhs: Expr,
        ssa_env: HashMap<String, String>,
    },
    If {
        cond: Expr,
        ssa_env: HashMap<String, String>,
        then_steps: Vec<RecordedStep>,
        else_steps: Vec<RecordedStep>,
    },
    SwBeamHook {
        ts: String,
        w0: String,
        gs: String,
        mu: String,
        k_mu: String,
        rdir: String,
        tdir: String,
    },
}

fn emit_block_fwd_ssa(
    stmts: &[Stmt],
    ctx: &mut CompileCtx,
    non_ssa_vars: &HashSet<String>,
    version_counts: &mut HashMap<String, usize>,
    loop_var_opt: Option<&str>,
    indent: &str,
    fwd_out: &mut String,
    adj_decls: &mut Vec<String>,
) -> Vec<RecordedStep> {
    let mut steps = Vec::new();
    for (stmt_i, s) in stmts.iter().enumerate() {
        match s {
            Stmt::VarDecl { ty, name, init } => {
                let is_float = matches!(ty.as_str(), "R" | "D" | "double" | "float");
                if is_float {
                    if let Some(rhs) = init {
                        let act = ctx.is_active_expr(rhs);
                        let env_before = ctx.ssa.clone();
                        let ssa_name = if non_ssa_vars.contains(name) {
                            name.clone()
                        } else {
                            let c = version_counts.entry(name.clone()).or_insert(0);
                            let n = if *c == 0 {
                                name.clone()
                            } else {
                                format!("{}__v{}", name, *c)
                            };
                            *c += 1;
                            n
                        };
                        let rhs_s = ctx.render_expr(rhs);
                        if non_ssa_vars.contains(name) {
                            fwd_out.push_str(&format!("{}double {} = {};\n", indent, ssa_name, rhs_s));
                        } else {
                            fwd_out.push_str(&format!("{}const double {} = {};\n", indent, ssa_name, rhs_s));
                        }
                        if act {
                            ctx.active_scalars.insert(name.clone());
                            ctx.active_scalars.insert(ssa_name.clone());
                            adj_decls.push(ssa_name.clone());
                            steps.push(RecordedStep::LocalScalar {
                                ssa_lhs: ssa_name.clone(),
                                is_overwrite: false,
                                rhs: rhs.clone(),
                                ssa_env: env_before,
                            });
                        }
                        ctx.ssa.insert(name.clone(), ssa_name);
                    } else {
                        fwd_out.push_str(&format!("{}double {} = 0.0;\n", indent, name));
                        ctx.active_scalars.insert(name.clone());
                        adj_decls.push(name.clone());
                        ctx.ssa.insert(name.clone(), name.clone());
                    }
                } else if let Some(rhs) = init {
                    fwd_out.push_str(&format!(
                        "{}const {} {} = {};\n",
                        indent,
                        ty,
                        name,
                        ctx.render_expr(rhs)
                    ));
                } else {
                    fwd_out.push_str(&format!("{}{} {};\n", indent, ty, name));
                }
            }
            Stmt::Assign { target, op, rhs } => match target {
                LValue::Var(name) => {
                    let env_before = ctx.ssa.clone();
                    let rhs_s = ctx.render_expr(rhs);
                    if non_ssa_vars.contains(name) {
                        let op_s = match op {
                            AssignOp::Eq => "=",
                            AssignOp::AddEq => "+=",
                            AssignOp::SubEq => "-=",
                        };
                        fwd_out.push_str(&format!("{}{} {} {};\n", indent, name, op_s, rhs_s));
                        if ctx.active_scalars.contains(name) || ctx.is_active_expr(rhs) {
                            ctx.active_scalars.insert(name.clone());
                            let step_rhs = if *op == AssignOp::SubEq {
                                Expr::Unary("-".into(), Box::new(rhs.clone()))
                            } else {
                                rhs.clone()
                            };
                            steps.push(RecordedStep::LocalScalar {
                                ssa_lhs: name.clone(),
                                is_overwrite: *op == AssignOp::Eq,
                                rhs: step_rhs,
                                ssa_env: env_before,
                            });
                        }
                    } else {
                        let c = version_counts.entry(name.clone()).or_insert(0);
                        let ssa_name = format!("{}__v{}", name, *c);
                        *c += 1;
                        let full_rhs = match op {
                            AssignOp::Eq => rhs.clone(),
                            AssignOp::AddEq => Expr::Binary(
                                "+".into(),
                                Box::new(Expr::Ident(name.clone())),
                                Box::new(rhs.clone()),
                            ),
                            AssignOp::SubEq => Expr::Binary(
                                "-".into(),
                                Box::new(Expr::Ident(name.clone())),
                                Box::new(rhs.clone()),
                            ),
                        };
                        let full_rhs_s = ctx.render_expr(&full_rhs);
                        fwd_out.push_str(&format!("{}const double {} = {};\n", indent, ssa_name, full_rhs_s));
                        if ctx.active_scalars.contains(name) || ctx.is_active_expr(&full_rhs) {
                            ctx.active_scalars.insert(name.clone());
                            ctx.active_scalars.insert(ssa_name.clone());
                            adj_decls.push(ssa_name.clone());
                            steps.push(RecordedStep::LocalScalar {
                                ssa_lhs: ssa_name.clone(),
                                is_overwrite: false,
                                rhs: full_rhs,
                                ssa_env: env_before,
                            });
                        }
                        ctx.ssa.insert(name.clone(), ssa_name);
                    }
                }
                LValue::Index(arr, idx) => {
                    if *op == AssignOp::Eq && is_dead_array_overwrite(stmts, stmt_i, arr, idx, ctx) {
                        continue;
                    }
                    let env_before = ctx.ssa.clone();
                    let op_s = match op {
                        AssignOp::Eq => "=",
                        AssignOp::AddEq => "+=",
                        AssignOp::SubEq => "-=",
                    };
                    fwd_out.push_str(&format!(
                        "{}{}[{}] {} {};\n",
                        indent,
                        arr,
                        ctx.render_expr(idx),
                        op_s,
                        ctx.render_expr(rhs)
                    ));
                    if ctx.active_arrays.contains(arr) {
                        steps.push(RecordedStep::ArrayAssign {
                            arr: arr.clone(),
                            idx: idx.clone(),
                            op: *op,
                            rhs: rhs.clone(),
                            ssa_env: env_before,
                        });
                    }
                }
                LValue::FieldIndex(obj, field, _idx) => {
                    if let Some(seed_arr) = ctx.output_seeds.get(&(obj.clone(), field.clone())).cloned() {
                        let lv = loop_var_opt.unwrap_or("k").to_string();
                        steps.push(RecordedStep::OutputAssign {
                            seed_arr,
                            loop_var: lv,
                            rhs: rhs.clone(),
                            ssa_env: ctx.ssa.clone(),
                        });
                    }
                }
            },
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let env_cond = ctx.ssa.clone();
                let cond_s = ctx.render_expr(cond);
                let sub = format!("{}  ", indent);
                fwd_out.push_str(&format!("{}if ({}) {{\n", indent, cond_s));
                let then_steps = emit_block_fwd_ssa(
                    then_body,
                    ctx,
                    non_ssa_vars,
                    version_counts,
                    loop_var_opt,
                    &sub,
                    fwd_out,
                    adj_decls,
                );
                let else_steps = if !else_body.is_empty() {
                    fwd_out.push_str(&format!("{}}} else {{\n", indent));
                    emit_block_fwd_ssa(
                        else_body,
                        ctx,
                        non_ssa_vars,
                        version_counts,
                        loop_var_opt,
                        &sub,
                        fwd_out,
                        adj_decls,
                    )
                } else {
                    vec![]
                };
                fwd_out.push_str(&format!("{}}}\n", indent));
                steps.push(RecordedStep::If {
                    cond: cond.clone(),
                    ssa_env: env_cond,
                    then_steps,
                    else_steps,
                });
            }
            Stmt::Call { name, args } if name == "gfs_sw_beam" => {
                let arg_name = |i: usize| match &args[i] {
                    Expr::Ident(s) => ctx.resolve_var(s),
                    other => panic!("gfs_sw_beam arg {} not ident: {:?}", i, other),
                };
                steps.push(RecordedStep::SwBeamHook {
                    ts: arg_name(0),
                    w0: arg_name(1),
                    gs: arg_name(2),
                    mu: arg_name(3),
                    k_mu: arg_name(4),
                    rdir: arg_name(5),
                    tdir: arg_name(6),
                });
            }
            Stmt::Block(inner) => {
                let mut sub = emit_block_fwd_ssa(
                    inner,
                    ctx,
                    non_ssa_vars,
                    version_counts,
                    loop_var_opt,
                    indent,
                    fwd_out,
                    adj_decls,
                );
                steps.append(&mut sub);
            }
            other => panic!("unexpected stmt inside straight-line block: {:?}", other),
        }
    }
    steps
}

fn emit_recorded_steps_rev(steps: &[RecordedStep], ctx: &mut CompileCtx, indent: &str, out: &mut String) {
    let saved_ssa = ctx.ssa.clone();
    for st in steps.iter().rev() {
        match st {
            RecordedStep::LocalScalar {
                ssa_lhs,
                is_overwrite,
                rhs,
                ssa_env,
            } => {
                ctx.ssa = ssa_env.clone();
                let t = ctx.fresh("a");
                out.push_str(&format!("{}if (a_{} != 0.0) {{\n", indent, ssa_lhs));
                let sub = format!("{}  ", indent);
                out.push_str(&format!("{}const double {} = a_{};\n", sub, t, ssa_lhs));
                if *is_overwrite {
                    out.push_str(&format!("{}a_{} = 0.0;\n", sub, ssa_lhs));
                }
                ctx.emit_diff(rhs, &t, &sub, out);
                out.push_str(&format!("{}}}\n", indent));
            }
            RecordedStep::ArrayAssign {
                arr,
                idx,
                op,
                rhs,
                ssa_env,
            } => {
                ctx.ssa = ssa_env.clone();
                let idx_s = ctx.render_expr(idx);
                let t = ctx.fresh("a");
                out.push_str(&format!("{}if (a_{}[{}] != 0.0) {{\n", indent, arr, idx_s));
                let sub = format!("{}  ", indent);
                out.push_str(&format!("{}const double {} = a_{}[{}];\n", sub, t, arr, idx_s));
                if *op == AssignOp::Eq {
                    out.push_str(&format!("{}a_{}[{}] = 0.0;\n", sub, arr, idx_s));
                }
                if *op == AssignOp::SubEq {
                    let tn = ctx.fresh("an");
                    out.push_str(&format!("{}const double {} = -{};\n", sub, tn, t));
                    ctx.emit_diff(rhs, &tn, &sub, out);
                } else {
                    ctx.emit_diff(rhs, &t, &sub, out);
                }
                out.push_str(&format!("{}}}\n", indent));
            }
            RecordedStep::OutputAssign {
                seed_arr,
                loop_var,
                rhs,
                ssa_env,
            } => {
                ctx.ssa = ssa_env.clone();
                let t = ctx.fresh("s");
                out.push_str(&format!("{}const double {} = {}[{}];\n", indent, t, seed_arr, loop_var));
                out.push_str(&format!("{}if ({} != 0.0) {{\n", indent, t));
                let sub = format!("{}  ", indent);
                ctx.emit_diff(rhs, &t, &sub, out);
                out.push_str(&format!("{}}}\n", indent));
            }
            RecordedStep::If {
                cond,
                ssa_env,
                then_steps,
                else_steps,
            } => {
                ctx.ssa = ssa_env.clone();
                let cond_s = ctx.render_expr(cond);
                let sub = format!("{}  ", indent);
                out.push_str(&format!("{}if ({}) {{\n", indent, cond_s));
                emit_recorded_steps_rev(then_steps, ctx, &sub, out);
                if !else_steps.is_empty() {
                    out.push_str(&format!("{}}} else {{\n", indent));
                    emit_recorded_steps_rev(else_steps, ctx, &sub, out);
                }
                out.push_str(&format!("{}}}\n", indent));
            }
            RecordedStep::SwBeamHook {
                ts,
                w0,
                gs,
                mu,
                k_mu,
                rdir,
                tdir,
            } => {
                out.push_str(&format!("{}if (gsb::near({})) {{\n", indent, k_mu));
                out.push_str(&format!("{}  gsb::J jr, jt;\n", indent));
                out.push_str(&format!("{}  gsb::beam({}, {}, {}, {}, jr, jt);\n", indent, ts, w0, gs, mu));
                out.push_str(&format!("{}  a_{} += jr.d[0] * a_{} + jt.d[0] * a_{};\n", indent, ts, rdir, tdir));
                out.push_str(&format!("{}  a_{} += jr.d[1] * a_{} + jt.d[1] * a_{};\n", indent, w0, rdir, tdir));
                out.push_str(&format!("{}  a_{} += jr.d[2] * a_{} + jt.d[2] * a_{};\n", indent, gs, rdir, tdir));
                out.push_str(&format!("{}  a_{} += jr.d[3] * a_{} + jt.d[3] * a_{};\n", indent, mu, rdir, tdir));
                out.push_str(&format!("{}  a_{} = 0.0;\n", indent, rdir));
                out.push_str(&format!("{}  a_{} = 0.0;\n", indent, tdir));
                out.push_str(&format!("{}}}\n", indent));
            }
        }
    }
    ctx.ssa = saved_ssa;
}

// ============================================================================
// Top-level solver-sequence compiler (forward + snapshot + reverse sweeps)
// ============================================================================

fn compile_solver_sequence(
    stmts: &[Stmt],
    ctx: &mut CompileCtx,
    indent: &str,
) -> (String, String, Vec<String>, BTreeSet<String>) {
    let n = stmts.len();
    let mut loop_written_before: BTreeSet<String> = BTreeSet::new();
    let mut read_before: BTreeSet<String> = BTreeSet::new();
    let mut snapshots_at: Vec<Vec<(String, String)>> = vec![vec![]; n];
    let mut snap_decls: Vec<String> = Vec::new();
    let mut snap_count: HashMap<String, usize> = HashMap::new();

    for (i, s) in stmts.iter().enumerate() {
        let mut w = BTreeSet::new();
        collect_loop_written_arrays(std::slice::from_ref(s), &mut w);
        for arr in &w {
            if loop_written_before.contains(arr)
                && read_before.contains(arr)
                && ctx.array_sizes.contains_key(arr)
            {
                let id = snap_count.entry(arr.clone()).or_insert(0);
                let sname = format!("{}__s{}", arr, *id);
                *id += 1;
                let sz = ctx.array_sizes[arr].clone();
                snap_decls.push(format!("double {}[{}];", sname, sz));
                snapshots_at[i].push((arr.clone(), sname));
            }
        }
        loop_written_before.extend(w);
        collect_read_arrays_stmts(std::slice::from_ref(s), &mut read_before);
    }

    let mut arr_view_at: Vec<HashMap<String, String>> = vec![HashMap::new(); n];
    for i in 0..n {
        let mut view = HashMap::new();
        for j in (i + 1)..n {
            for (arr, sname) in &snapshots_at[j] {
                view.entry(arr.clone()).or_insert_with(|| sname.clone());
            }
        }
        arr_view_at[i] = view;
    }

    let mut fwd = String::new();
    let mut rev_chunks: Vec<String> = Vec::new();
    let mut top_active_scalars: BTreeSet<String> = BTreeSet::new();
    let mut top_non_ssa: HashSet<String> = HashSet::new();
    collect_if_assigned_scalars(stmts, &mut top_non_ssa);
    for s in stmts {
        if let Stmt::Assign { target: LValue::Var(v), .. } = s {
            top_non_ssa.insert(v.clone());
        }
    }
    for s in stmts {
        if let Stmt::For { body, .. } = s {
            let mut assigned = HashSet::new();
            collect_direct_assigned_scalars(body, &mut assigned);
            // Only outer variables already declared before the loop stay non-SSA
            for v in assigned {
                if stmts.iter().any(|st| matches!(st, Stmt::VarDecl { name, .. } if name == &v)) {
                    top_non_ssa.insert(v);
                }
            }
        }
    }

    for (i, s) in stmts.iter().enumerate() {
        for (arr, sname) in &snapshots_at[i] {
            let sz = ctx.array_sizes[arr].clone();
            let live_sz = sz.replace("MAXLAY", "L");
            fwd.push_str(&format!(
                "{}for (int _si = 0; _si < ({}); ++_si) {}[_si] = {}[_si];\n",
                indent, live_sz, sname, arr
            ));
        }

        match s {
            Stmt::VarDecl { ty, name, init } => {
                let is_float = matches!(ty.as_str(), "R" | "D" | "double" | "float");
                if is_float {
                    let rhs_s = init.as_ref().map(|e| ctx.render_expr(e)).unwrap_or_else(|| "0.0".into());
                    let is_mut = top_non_ssa.contains(name) || init.is_none();
                    if is_mut {
                        fwd.push_str(&format!("{}double {} = {};\n", indent, name, rhs_s));
                    } else {
                        fwd.push_str(&format!("{}const double {} = {};\n", indent, name, rhs_s));
                    }
                    let act = init.as_ref().map_or(true, |e| ctx.is_active_expr(e));
                    if act || is_mut {
                        ctx.active_scalars.insert(name.clone());
                        top_active_scalars.insert(name.clone());
                    }
                    if let Some(rhs) = init {
                        if ctx.is_active_expr(rhs) {
                            ctx.arr_snap_override = arr_view_at[i].clone();
                            let mut rc = String::new();
                            let t = ctx.fresh("a");
                            rc.push_str(&format!("{}if (a_{} != 0.0) {{\n", indent, name));
                            let sub = format!("{}  ", indent);
                            rc.push_str(&format!("{}const double {} = a_{};\n", sub, t, name));
                            rc.push_str(&format!("{}a_{} = 0.0;\n", sub, name));
                            ctx.emit_diff(rhs, &t, &sub, &mut rc);
                            rc.push_str(&format!("{}}}\n", indent));
                            ctx.arr_snap_override.clear();
                            rev_chunks.push(rc);
                        }
                    }
                } else if let Some(rhs) = init {
                    fwd.push_str(&format!(
                        "{}const {} {} = {};\n",
                        indent,
                        ty,
                        name,
                        ctx.render_expr(rhs)
                    ));
                }
            }
            Stmt::Assign { target, op, rhs } => match target {
                LValue::Index(arr, idx) => {
                    let op_s = match op {
                        AssignOp::Eq => "=",
                        AssignOp::AddEq => "+=",
                        AssignOp::SubEq => "-=",
                    };
                    fwd.push_str(&format!(
                        "{}{}[{}] {} {};\n",
                        indent,
                        arr,
                        ctx.render_expr(idx),
                        op_s,
                        ctx.render_expr(rhs)
                    ));
                    if ctx.active_arrays.contains(arr) {
                        ctx.arr_snap_override = arr_view_at[i].clone();
                        let mut rc = String::new();
                        let idx_s = ctx.render_expr(idx);
                        let t = ctx.fresh("a");
                        rc.push_str(&format!("{}if (a_{}[{}] != 0.0) {{\n", indent, arr, idx_s));
                        let sub = format!("{}  ", indent);
                        let sign_p = if *op == AssignOp::SubEq { "-" } else { "" };
                        rc.push_str(&format!("{}const double {} = {}a_{}[{}];\n", sub, t, sign_p, arr, idx_s));
                        if *op == AssignOp::Eq {
                            rc.push_str(&format!("{}a_{}[{}] = 0.0;\n", sub, arr, idx_s));
                        }
                        ctx.emit_diff(rhs, &t, &sub, &mut rc);
                        rc.push_str(&format!("{}}}\n", indent));
                        ctx.arr_snap_override.clear();
                        rev_chunks.push(rc);
                    }
                }
                LValue::Var(name) => {
                    let op_s = match op {
                        AssignOp::Eq => "=",
                        AssignOp::AddEq => "+=",
                        AssignOp::SubEq => "-=",
                    };
                    fwd.push_str(&format!("{}{} {} {};\n", indent, name, op_s, ctx.render_expr(rhs)));
                    ctx.arr_snap_override = arr_view_at[i].clone();
                    let mut rc = String::new();
                    let t = ctx.fresh("a");
                    rc.push_str(&format!("{}if (a_{} != 0.0) {{\n", indent, name));
                    let sub = format!("{}  ", indent);
                    match op {
                        AssignOp::Eq => {
                            rc.push_str(&format!("{}const double {} = a_{};\n", sub, t, name));
                            rc.push_str(&format!("{}a_{} = 0.0;\n", sub, name));
                        }
                        AssignOp::AddEq => {
                            rc.push_str(&format!("{}const double {} = a_{};\n", sub, t, name));
                        }
                        AssignOp::SubEq => {
                            rc.push_str(&format!("{}const double {} = -a_{};\n", sub, t, name));
                        }
                    }
                    ctx.emit_diff(rhs, &t, &sub, &mut rc);
                    rc.push_str(&format!("{}}}\n", indent));
                    ctx.arr_snap_override.clear();
                    rev_chunks.push(rc);
                }
                _ => {}
            },
            Stmt::Call { name, args } => {
                if let Some((fwd_fn, rev_fn)) = ctx.call_map.get(name).cloned() {
                    let rargs: Vec<String> = args.iter().map(|a| ctx.render_expr(a)).collect();
                    fwd.push_str(&format!("{}{}({});\n", indent, fwd_fn, rargs.join(", ")));
                    ctx.arr_snap_override = arr_view_at[i].clone();
                    let ra: Vec<String> = args.iter().map(|a| ctx.render_expr(a)).collect();
                    let mut rev_args = vec![ra[0].clone(), ra[1].clone(), ra[2].clone(), ra[3].clone(), ra[4].clone()];
                    for a in &args[1..] {
                        if let Expr::Ident(an) = a {
                            rev_args.push(format!("a_{}", an));
                        }
                    }
                    ctx.arr_snap_override.clear();
                    rev_chunks.push(format!("{}{}({});\n", indent, rev_fn, rev_args.join(", ")));
                } else {
                    panic!("compiled_rev: unknown top-level call '{}'", name);
                }
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cond_s = ctx.render_expr(cond);
                let sub = format!("{}  ", indent);
                let (tf, tr, tsd, tsa) = compile_solver_sequence(then_body, ctx, &sub);
                let (ef, er, esd, esa) = compile_solver_sequence(else_body, ctx, &sub);
                snap_decls.extend(tsd);
                snap_decls.extend(esd);
                top_active_scalars.extend(tsa);
                top_active_scalars.extend(esa);
                fwd.push_str(&format!("{}if ({}) {{\n{}{}", indent, cond_s, tf, indent));
                if !else_body.is_empty() {
                    fwd.push_str(&format!("}} else {{\n{}{}}}\n", ef, indent));
                } else {
                    fwd.push_str("}\n");
                }
                let mut rc = String::new();
                rc.push_str(&format!("{}if ({}) {{\n{}{}", indent, cond_s, tr, indent));
                if !else_body.is_empty() {
                    rc.push_str(&format!("}} else {{\n{}{}}}\n", er, indent));
                } else {
                    rc.push_str("}\n");
                }
                rev_chunks.push(rc);
            }
            Stmt::For {
                var,
                init,
                cmp,
                bound,
                step_dir,
                body,
            } => {
                let is_output_only = body.iter().all(|bs| match bs {
                    Stmt::VarDecl { ty, .. } => !matches!(ty.as_str(), "R" | "D" | "double" | "float"),
                    Stmt::Assign {
                        target: LValue::FieldIndex(..),
                        ..
                    } => true,
                    _ => false,
                });

                let mut body_non_ssa: HashSet<String> = top_non_ssa.clone();
                collect_if_assigned_scalars(body, &mut body_non_ssa);
                for k in &top_active_scalars {
                    body_non_ssa.insert(k.clone());
                }

                if !is_output_only {
                    let fh = forward_for_header(var, init, cmp, bound, *step_dir, ctx);
                    let sub = format!("{}  ", indent);
                    let saved_ssa = ctx.ssa.clone();
                    let saved_act = ctx.active_scalars.clone();
                    let mut vcnt = HashMap::new();
                    let mut dummy_decls = Vec::new();
                    let mut bf = String::new();
                    let _ = emit_block_fwd_ssa(
                        body,
                        ctx,
                        &body_non_ssa,
                        &mut vcnt,
                        Some(var),
                        &sub,
                        &mut bf,
                        &mut dummy_decls,
                    );
                    ctx.ssa = saved_ssa;
                    ctx.active_scalars = saved_act;
                    fwd.push_str(&format!("{}{} {{\n{}{}}}\n", indent, fh, bf, indent));
                }

                let rh = reverse_for_header(var, init, cmp, bound, *step_dir, ctx);
                let sub = format!("{}  ", indent);
                let saved_ssa = ctx.ssa.clone();
                let saved_act = ctx.active_scalars.clone();
                ctx.arr_snap_override = arr_view_at[i].clone();

                let mut vcnt = HashMap::new();
                let mut adj_decls: Vec<String> = Vec::new();
                let mut recompute_fwd = String::new();
                let steps = emit_block_fwd_ssa(
                    body,
                    ctx,
                    &body_non_ssa,
                    &mut vcnt,
                    Some(var),
                    &sub,
                    &mut recompute_fwd,
                    &mut adj_decls,
                );
                let mut clean_recompute = String::new();
                for line in recompute_fwd.lines() {
                    let tr = line.trim();
                    let writes_arr = ctx.active_arrays.iter().any(|a| tr.starts_with(&format!("{}[", a)));
                    let writes_outer = top_active_scalars
                        .iter()
                        .any(|s| tr.starts_with(&format!("{} =", s)) || tr.starts_with(&format!("{} +=", s)));
                    if !writes_arr && !writes_outer {
                        clean_recompute.push_str(line);
                        clean_recompute.push('\n');
                    }
                }

                let mut rev_body = String::new();
                if !is_output_only {
                    rev_body.push_str(&clean_recompute);
                }
                let mut seen_decl = HashSet::new();
                for dn in &adj_decls {
                    if !top_active_scalars.contains(dn) && seen_decl.insert(dn.clone()) {
                        rev_body.push_str(&format!("{}double a_{} = 0.0;\n", sub, dn));
                    }
                }
                emit_recorded_steps_rev(&steps, ctx, &sub, &mut rev_body);

                ctx.arr_snap_override.clear();
                ctx.ssa = saved_ssa;
                ctx.active_scalars = saved_act;

                rev_chunks.push(format!("{}{} {{\n{}{}}}\n", indent, rh, rev_body, indent));
            }
            Stmt::Block(inner) => {
                let (bf, br, bsd, bsa) = compile_solver_sequence(inner, ctx, indent);
                snap_decls.extend(bsd);
                top_active_scalars.extend(bsa);
                fwd.push_str(&bf);
                rev_chunks.push(br);
            }
        }
    }

    let mut rev = String::new();
    for c in rev_chunks.into_iter().rev() {
        rev.push_str(&c);
    }
    (fwd, rev, snap_decls, top_active_scalars)
}

// ============================================================================
// Extraction from gpuwm/core/kernels/gfs_rrtmgp.cu
// ============================================================================

fn find_func_body(toks: &[Token], func_name: &str) -> Result<(usize, usize), String> {
    for i in 0..toks.len() {
        if toks[i].is_ident(func_name) {
            let mut p = i;
            while p > 0 {
                p -= 1;
                if toks[p].is_code() {
                    break;
                }
            }
            if !toks[p].is_ident("void") {
                continue;
            }
            let mut j = i + 1;
            while j < toks.len() && !toks[j].is_code() {
                j += 1;
            }
            if j >= toks.len() || !toks[j].is_punct("(") {
                continue;
            }
            let close_p = find_matching(toks, j, "(", ")")
                .ok_or_else(|| format!("unmatched '(' in {}", func_name))?;
            let mut k = close_p + 1;
            while k < toks.len() && !toks[k].is_code() {
                k += 1;
            }
            if k < toks.len() && toks[k].is_punct("{") {
                let close_b = find_matching(toks, k, "{", "}")
                    .ok_or_else(|| format!("unmatched '{{' in {}", func_name))?;
                return Ok((k + 1, close_b));
            }
        }
    }
    Err(format!("function '{}' not found in forward source", func_name))
}

fn extract_snippet_stmts(src: &str, start_pat: &str, end_pat: &str) -> Result<Vec<Stmt>, String> {
    let s0 = src
        .find(start_pat)
        .ok_or_else(|| format!("start marker not found: {}", start_pat))?;
    let s1_rel = src[s0..]
        .find(end_pat)
        .ok_or_else(|| format!("end marker not found after start: {}", end_pat))?;
    let snippet = &src[s0..s0 + s1_rel + end_pat.len()];
    let toks = tokenize(snippet);
    let mut cur = Cur::new(&toks, 0, toks.len());
    cur.parse_stmts()
}

fn parse_func_stmts(src: &str, func_name: &str) -> Result<Vec<Stmt>, String> {
    let toks = tokenize(src);
    let (b0, b1) = find_func_body(&toks, func_name)?;
    let mut cur = Cur::new(&toks, b0, b1);
    cur.parse_stmts()
}

/// Extract a provable affine index `(var, offset)` from simple index forms `v`, `v + c`, `v - c`.
fn index_affine(e: &Expr) -> Option<(&str, i64)> {
    match e {
        Expr::Ident(v) => Some((v.as_str(), 0)),
        Expr::Binary(op, a, b) if op == "+" || op == "-" => {
            if let (Expr::Ident(v), Expr::Num(n)) = (a.as_ref(), b.as_ref()) {
                if let Ok(c) = n.parse::<i64>() {
                    return Some((v.as_str(), if op == "+" { c } else { -c }));
                }
            }
            None
        }
        _ => None,
    }
}

/// Conservative alias check: returns true if `e` reads `arr` at ANY index that is NOT provably
/// distinct from `write_idx` (e.g. `a[k]` vs `a[k + 0]` returns true; `a[k]` vs `a[k + 1]` returns false).
fn expr_may_read_arr_at(e: &Expr, arr: &str, write_idx: &Expr) -> bool {
    match e {
        Expr::Index(base, ix) => {
            if matches!(base.as_ref(), Expr::Ident(n) if n == arr) {
                let provably_disjoint = match (index_affine(write_idx), index_affine(ix)) {
                    (Some((v1, c1)), Some((v2, c2))) if v1 == v2 && c1 != c2 => true,
                    _ => false,
                };
                if !provably_disjoint {
                    return true;
                }
            }
            expr_may_read_arr_at(base, arr, write_idx) || expr_may_read_arr_at(ix, arr, write_idx)
        }
        Expr::Ident(_) | Expr::Num(_) => false,
        Expr::Unary(_, a) | Expr::Cast(_, a) | Expr::Field(a, _) => expr_may_read_arr_at(a, arr, write_idx),
        Expr::Binary(_, a, b) => expr_may_read_arr_at(a, arr, write_idx) || expr_may_read_arr_at(b, arr, write_idx),
        Expr::Ternary(c, t, f) => {
            expr_may_read_arr_at(c, arr, write_idx)
                || expr_may_read_arr_at(t, arr, write_idx)
                || expr_may_read_arr_at(f, arr, write_idx)
        }
        Expr::Call(_, args) => args.iter().any(|a| expr_may_read_arr_at(a, arr, write_idx)),
    }
}

fn stmt_may_read_arr_at(s: &Stmt, arr: &str, write_idx: &Expr) -> bool {
    match s {
        Stmt::VarDecl { init: Some(e), .. } => expr_may_read_arr_at(e, arr, write_idx),
        Stmt::VarDecl { init: None, .. } => false,
        Stmt::Assign { target, rhs, .. } => {
            let t_rd = match target {
                LValue::Index(_, ix) | LValue::FieldIndex(_, _, ix) => expr_may_read_arr_at(ix, arr, write_idx),
                LValue::Var(_) => false,
            };
            t_rd || expr_may_read_arr_at(rhs, arr, write_idx)
        }
        Stmt::Call { args, .. } => args.iter().any(|a| expr_may_read_arr_at(a, arr, write_idx)),
        Stmt::If { cond, then_body, else_body } => {
            expr_may_read_arr_at(cond, arr, write_idx)
                || then_body.iter().any(|st| stmt_may_read_arr_at(st, arr, write_idx))
                || else_body.iter().any(|st| stmt_may_read_arr_at(st, arr, write_idx))
        }
        Stmt::For { init, bound, body, .. } => {
            expr_may_read_arr_at(init, arr, write_idx)
                || expr_may_read_arr_at(bound, arr, write_idx)
                || body.iter().any(|st| stmt_may_read_arr_at(st, arr, write_idx))
        }
        Stmt::Block(b) => b.iter().any(|st| stmt_may_read_arr_at(st, arr, write_idx)),
    }
}

fn is_dead_array_overwrite(stmts: &[Stmt], i: usize, arr: &str, idx: &Expr, ctx: &CompileCtx) -> bool {
    let idx_s = ctx.render_expr(idx);
    for st in &stmts[(i + 1)..] {
        if let Stmt::Assign { target: LValue::Index(a2, ix2), op: AssignOp::Eq, rhs } = st {
            if a2 == arr && ctx.render_expr(ix2) == idx_s {
                return !expr_may_read_arr_at(rhs, arr, idx);
            }
        }
        if stmt_may_read_arr_at(st, arr, idx) {
            return false;
        }
    }
    false
}

fn verify_gfs_rad_reduce(src: &str) -> Result<(), String> {
    // Strip only the exact thread-bounds early return guard inside gfs_rad_reduce before strict AST parsing
    let guard = "if (t >= (size_t)nc * nlev) return;";
    let fn_pos = src.find("void gfs_rad_reduce(")
        .ok_or_else(|| "gfs_rad_reduce not found".to_string())?;
    let fn_tail = &src[fn_pos..];
    if !fn_tail.contains(guard) {
        return Err("gfs_rad_reduce missing thread bounds guard; cannot emit compiled reduce reverse".into());
    }
    let cleaned_tail = fn_tail.replacen(guard, "", 1);
    let toks = tokenize(&cleaned_tail);
    let (b0, b1) = find_func_body(&toks, "gfs_rad_reduce")?;
    let mut cur = Cur::new(&toks, b0, b1);
    let stmts = cur.parse_stmts()?;
    // Validate the COMPLETE reduction structure: unit-weight sum of gflux into bs -> tot -> out & bands_out.
    // Any coefficient scaling (e.g. 2.0 * gflux[...]), extra accumulation, or structural drift is rejected.
    let mut saw_tot_init = false;
    let mut saw_band_loop = false;
    let mut saw_out_assign = false;
    fn unwrap_size_t(e: &Expr) -> &Expr {
        match e {
            Expr::Cast(ty, inner) if ty == "size_t" => inner.as_ref(),
            _ => e,
        }
    }
    fn is_ident(e: &Expr, name: &str) -> bool {
        matches!(unwrap_size_t(e), Expr::Ident(n) if n == name)
    }
    fn is_mul_idents(e: &Expr, a: &str, b: &str) -> bool {
        matches!(
            unwrap_size_t(e),
            Expr::Binary(op, l, r)
                if op == "*" && ((is_ident(l, a) && is_ident(r, b)) || (is_ident(l, b) && is_ident(r, a)))
        )
    }
    fn flatten_adds<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) {
        if let Expr::Binary(op, l, r) = e {
            if op == "+" {
                flatten_adds(l, out);
                flatten_adds(r, out);
                return;
            }
        }
        out.push(e);
    }
    fn is_row_ntot_col0_i(e: &Expr, row_var: &str) -> bool {
        let mut terms = Vec::new();
        flatten_adds(e, &mut terms);
        if terms.len() != 3 {
            return false;
        }
        let (mut has_row, mut has_col0, mut has_i) = (false, false, false);
        for t in terms {
            if !has_row && is_mul_idents(t, row_var, "ntot") {
                has_row = true;
            } else if !has_col0 && is_ident(t, "col0") {
                has_col0 = true;
            } else if !has_i && is_ident(t, "i") {
                has_i = true;
            } else {
                return false;
            }
        }
        has_row && has_col0 && has_i
    }
    fn is_gflux_idx(e: &Expr, idx_var: &str) -> bool {
        let mut outer = Vec::new();
        flatten_adds(e, &mut outer);
        if outer.len() != 2 {
            return false;
        }
        let (mut has_i, mut has_prod) = (false, false);
        for t in outer {
            if !has_i && is_ident(t, "i") {
                has_i = true;
            } else if !has_prod {
                if let Expr::Binary(op, l, r) = unwrap_size_t(t) {
                    if op == "*" {
                        let inner_opt = if is_ident(r, "nc") {
                            Some(l.as_ref())
                        } else if is_ident(l, "nc") {
                            Some(r.as_ref())
                        } else {
                            None
                        };
                        if let Some(inner) = inner_opt {
                            let mut inner_terms = Vec::new();
                            flatten_adds(inner, &mut inner_terms);
                            if inner_terms.len() == 2
                                && ((is_mul_idents(inner_terms[0], "lv", "ng") && is_ident(inner_terms[1], idx_var))
                                    || (is_mul_idents(inner_terms[1], "lv", "ng") && is_ident(inner_terms[0], idx_var)))
                            {
                                has_prod = true;
                                continue;
                            }
                        }
                    }
                }
                return false;
            } else {
                return false;
            }
        }
        has_i && has_prod
    }
    let is_gflux_read = |e: &Expr, idx_var: &str| -> bool {
        match e {
            Expr::Index(base, idx) => {
                matches!(base.as_ref(), Expr::Ident(n) if n == "gflux") && is_gflux_idx(idx, idx_var)
            }
            _ => false,
        }
    };
    for s in &stmts {
        match s {
            Stmt::VarDecl { name, .. } if name == "t" || name == "i" || name == "lv" => {}
            Stmt::VarDecl { name, init: Some(Expr::Num(z)), .. } if name == "tot" && z == "0" => {
                saw_tot_init = true;
            }
            Stmt::For { var, init: Expr::Num(z), cmp, bound: Expr::Ident(nb), step_dir: 1, body }
                if var == "b" && z == "0" && cmp == "<" && nb == "nbnd" =>
            {
                let mut saw_bs_init = false;
                let mut saw_g_loop = false;
                let mut saw_tot_acc = false;
                let mut saw_bands_out = false;
                for bs in body {
                    match bs {
                        Stmt::VarDecl { name, .. } if name == "s" || name == "e" => {}
                        Stmt::VarDecl { name, init: Some(init_e), .. } if name == "bs" => {
                            if !is_gflux_read(&init_e, "s") {
                                return Err("gfs_rad_reduce: bs init is not a unit-weight gflux[...s...] read".into());
                            }
                            saw_bs_init = true;
                        }
                        Stmt::For { var: gv, cmp: gc, bound: Expr::Ident(eb), step_dir: 1, body: gb, .. }
                            if gv == "g" && gc == "<=" && eb == "e" =>
                        {
                            if gb.len() != 1 {
                                return Err("gfs_rad_reduce: unexpected statements in inner g loop".into());
                            }
                            let ok_acc = match &gb[0] {
                                Stmt::Assign { target: LValue::Var(vn), op: AssignOp::Eq, rhs: Expr::Binary(op, lhs, rhs) }
                                    if vn == "bs" && op == "+" =>
                                {
                                    (matches!(lhs.as_ref(), Expr::Ident(a) if a == "bs") && is_gflux_read(rhs, "g"))
                                        || (matches!(rhs.as_ref(), Expr::Ident(a) if a == "bs") && is_gflux_read(lhs, "g"))
                                }
                                Stmt::Assign { target: LValue::Var(vn), op: AssignOp::AddEq, rhs }
                                    if vn == "bs" => is_gflux_read(rhs, "g"),
                                _ => false,
                            };
                            if !ok_acc {
                                return Err("gfs_rad_reduce: inner g loop is not unit-weight bs += gflux[...g...]".into());
                            }
                            saw_g_loop = true;
                        }
                        Stmt::If { cond, then_body, else_body } if !else_body.is_empty() => {
                            let ok_cond = matches!(
                                cond,
                                Expr::Binary(op, a, b) if op == "=="
                                    && matches!(a.as_ref(), Expr::Ident(x) if x == "b")
                                    && matches!(b.as_ref(), Expr::Num(z) if z == "0")
                            );
                            let ok_then = then_body.len() == 1 && matches!(
                                &then_body[0],
                                Stmt::Assign { target: LValue::Var(vn), op: AssignOp::Eq, rhs: Expr::Ident(rv) }
                                    if vn == "tot" && rv == "bs"
                            );
                            let ok_else = else_body.len() == 1 && matches!(
                                &else_body[0],
                                Stmt::Assign { target: LValue::Var(vn), op: AssignOp::Eq, rhs: Expr::Binary(op, a, b) }
                                    if vn == "tot" && op == "+"
                                    && ((matches!(a.as_ref(), Expr::Ident(x) if x == "tot") && matches!(b.as_ref(), Expr::Ident(y) if y == "bs"))
                                        || (matches!(b.as_ref(), Expr::Ident(x) if x == "tot") && matches!(a.as_ref(), Expr::Ident(y) if y == "bs")))
                            );
                            if !ok_cond || !ok_then || !ok_else {
                                return Err("gfs_rad_reduce: tot band accumulation is not exact b == 0 ? bs : tot + bs".into());
                            }
                            saw_tot_acc = true;
                        }
                        Stmt::If { cond, then_body, else_body } if else_body.is_empty() => {
                            let ok_cond = matches!(
                                cond,
                                Expr::Binary(op, lhs, rhs) if op == "&&"
                                    && matches!(lhs.as_ref(), Expr::Ident(x) if x == "bands_out")
                                    && matches!(
                                        rhs.as_ref(),
                                        Expr::Binary(eq, l, r) if eq == "=="
                                            && ((matches!(l.as_ref(), Expr::Ident(a) if a == "lv") && matches!(r.as_ref(), Expr::Ident(b) if b == "band_level"))
                                                || (matches!(r.as_ref(), Expr::Ident(a) if a == "lv") && matches!(l.as_ref(), Expr::Ident(b) if b == "band_level")))
                                    )
                            );
                            let ok_bo = then_body.len() == 1 && matches!(
                                &then_body[0],
                                Stmt::Assign { target: LValue::Index(arr, dst_idx), op: AssignOp::Eq, rhs: Expr::Ident(rv) }
                                    if arr == "bands_out" && rv == "bs"
                                    && is_row_ntot_col0_i(dst_idx, "b")
                            );
                            if !ok_cond || !ok_bo {
                                return Err("gfs_rad_reduce: bands_out predicate or index changed".into());
                            }
                            saw_bands_out = true;
                        }
                        other => {
                            return Err(format!("gfs_rad_reduce: unexpected statement in band loop: {:?}", other));
                        }
                    }
                }
                if !(saw_bs_init && saw_g_loop && saw_tot_acc && saw_bands_out) {
                    return Err("gfs_rad_reduce: incomplete band loop structure".into());
                }
                saw_band_loop = true;
            }
            Stmt::Assign {
                target: LValue::Index(arr, out_idx),
                op: AssignOp::Eq,
                rhs: Expr::Ident(v),
            } if arr == "out" && v == "tot"
                && is_row_ntot_col0_i(out_idx, "lv") => {
                saw_out_assign = true;
            }
            other => {
                return Err(format!("gfs_rad_reduce: unexpected top-level statement: {:?}", other));
            }
        }
    }
    if !(saw_tot_init && saw_band_loop && saw_out_assign) {
        return Err("gfs_rad_reduce structure changed; cannot emit compiled reduce reverse".into());
    }
    Ok(())
}

fn inject_sw_beam_hook(stmts: &mut Vec<Stmt>) -> Result<(), String> {
    let mut injected = 0usize;
    for s in stmts.iter_mut() {
        if let Stmt::For { body, .. } = s {
            let mut pos = None;
            for (idx, bs) in body.iter().enumerate() {
                if let Stmt::Assign {
                    target: LValue::Var(v),
                    op: AssignOp::Eq,
                    rhs: Expr::Call(fn_name, _),
                } = bs
                {
                    if v == "Rdir" && fn_name == "dmax" {
                        pos = Some(idx);
                        break;
                    }
                }
            }
            if let Some(p) = pos {
                let hook = Stmt::Call {
                    name: "gfs_sw_beam".into(),
                    args: vec![
                        Expr::Ident("ts".into()),
                        Expr::Ident("w0".into()),
                        Expr::Ident("gs".into()),
                        Expr::Ident("mu".into()),
                        Expr::Ident("k_mu".into()),
                        Expr::Ident("Rdir".into()),
                        Expr::Ident("Tdir".into()),
                    ],
                };
                body.insert(p, hook);
                injected += 1;
            }
        }
    }
    if injected != 1 {
        return Err(format!("expected 1 Rdir clamp site in sw_2stream, found {}", injected));
    }
    Ok(())
}

fn macro_consts_from_source(src: &str) -> HashMap<String, String> {
    let mut m = HashMap::new();
    for line in src.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("#define R_PI") {
            let cleaned = rest.replace("(R)", "").replace('(', "").replace(')', "");
            let val = cleaned.trim();
            if !val.is_empty() {
                m.insert("R_PI".into(), val.to_string());
            }
        }
    }
    m.insert("R_EPS".into(), "((double)R_EPS)".into());
    m.insert("OP_EPS".into(), "((double)OP_EPS)".into());
    m
}

// ============================================================================
// Public entry point: generate gfs_rad_rev_solvers_gen.cuh from gfs_rrtmgp.cu
// ============================================================================

pub fn generate_rrtmgp_solvers_rev(
    src: &str,
    source_label: &str,
    source_sha256: Option<&str>,
) -> Result<String, String> {
    let macros = macro_consts_from_source(src);
    verify_gfs_rad_reduce(src)?;

    let mut out = String::with_capacity(64 * 1024);
    out.push_str("// SPDX-License-Identifier: Apache-2.0\n");
    out.push_str("// GENERATED FILE -- DO NOT EDIT BY HAND.\n");
    out.push_str("// Emitted by tools/ad/cuda-ad-gen (--compiled-rev-rrtmgp) directly from:\n");
    out.push_str(&format!("//   source: {}\n", source_label));
    if let Some(sha) = source_sha256 {
        out.push_str(&format!("//   sha256: {}\n", sha));
    }
    out.push_str("//\n");
    out.push_str("// Compiled zero-tape binary64 reverse-mode CUDA functions for:\n");
    out.push_str("//   1. lw_sources (longwave linear-in-tau layer sources)\n");
    out.push_str("//   2. gfs_rad_lw clear-sky optimal-angle two-stream solver\n");
    out.push_str("//   3. gfs_rad_lw Tang et al. (2018) layer rescaling & all-sky solver\n");
    out.push_str("//   4. sw_2stream (shortwave two-stream layer optics + adding solver, with gfs_sw_beam)\n");
    out.push_str("//   5. gfs_rad_sw surface albedo band split\n");
    out.push_str("//   6. gfs_rad_reduce g-point/band reverse seed & deterministic fixed-order warp band reduction\n");
    out.push_str("#pragma once\n\n");

    // 1. lw_sources
    {
        let stmts = parse_func_stmts(src, "lw_sources")?;
        let mut ctx = CompileCtx {
            active_scalars: HashSet::new(),
            active_arrays: ["lsrc", "lev", "tl", "tr", "sdn", "sup"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
            output_seeds: HashMap::new(),
            passive_expr_map: HashMap::new(),
            macro_consts: macros.clone(),
            array_sizes: HashMap::new(),
            call_map: HashMap::new(),
            ssa: HashMap::new(),
            arr_snap_override: HashMap::new(),
            tmp_id: 0,
        };
        let (fwd, rev, _snaps, _tasc) = compile_solver_sequence(&stmts, &mut ctx, "  ");
        out.push_str("// --- Compiled forward & reverse of lw_sources (from gfs_rrtmgp.cu) ---\n");
        out.push_str("__device__ __forceinline__ void gad_gen_lw_sources_fwd(\n");
        out.push_str("    int L, const double* lsrc, const double* lev, const double* tl, const double* tr,\n");
        out.push_str("    double* sdn, double* sup) {\n");
        out.push_str(&fwd);
        out.push_str("}\n\n");

        out.push_str("__device__ __forceinline__ void gad_gen_lw_sources_rev(\n");
        out.push_str("    int L, const double* lsrc, const double* lev, const double* tl, const double* tr,\n");
        out.push_str("    double* a_lsrc, double* a_lev, double* a_tl, double* a_tr,\n");
        out.push_str("    double* a_sdn, double* a_sup) {\n");
        out.push_str("  const double thr = ::sqrt(::sqrt(((double)R_EPS)));\n");
        out.push_str(&rev);
        out.push_str("}\n\n");
    }

    // 2. gfs_rad_lw clear-sky optimal-angle solver
    {
        let mut stmts = extract_snippet_stmts(
            src,
            "const R salb = (R)1 - emis;",
            "const R salb = (R)1 - emis;",
        )?;
        let clr_stmts = extract_snippet_stmts(
            src,
            "R tsum = 0;",
            "o.dnc[idx] = R_PI * (R)1 * rdn[k];\n    }",
        )?;
        stmts.extend(clr_stmts);

        let mut passive_map = HashMap::new();
        passive_map.insert("T.opt_angle_fit[((band*2)+0)]".into(), "fit0".into());
        passive_map.insert("T.opt_angle_fit[((band*2)+1)]".into(), "fit1".into());
        let mut out_seeds = HashMap::new();
        out_seeds.insert(("o".into(), "upc".into()), "s_upc".into());
        out_seeds.insert(("o".into(), "dnc".into()), "s_dnc".into());
        let mut call_map = HashMap::new();
        call_map.insert(
            "lw_sources".into(),
            ("gad_gen_lw_sources_fwd".into(), "gad_gen_lw_sources_rev".into()),
        );

        let mut ctx = CompileCtx {
            active_scalars: ["emis", "sfc_src"].iter().map(|s| s.to_string()).collect(),
            active_arrays: ["taucl", "lsrc", "lev", "tl", "tr", "sdn", "sup", "rdn", "rup"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
            output_seeds: out_seeds,
            passive_expr_map: passive_map,
            macro_consts: macros.clone(),
            array_sizes: [
                ("tl", "MAXLAY"),
                ("tr", "MAXLAY"),
                ("sdn", "MAXLAY"),
                ("sup", "MAXLAY"),
                ("rdn", "MAXLAY + 1"),
                ("rup", "MAXLAY + 1"),
            ]
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect(),
            call_map,
            ssa: HashMap::new(),
            arr_snap_override: HashMap::new(),
            tmp_id: 0,
        };
        let (fwd, rev, snaps, tasc) = compile_solver_sequence(&stmts, &mut ctx, "  ");
        out.push_str("// --- Compiled reverse of gfs_rad_lw clear-sky solver (from gfs_rrtmgp.cu) ---\n");
        out.push_str("__device__ __noinline__ void gad_gen_lw_clear_solver_rev(\n");
        out.push_str("    int L, double fit0, double fit1,\n");
        out.push_str("    const double* taucl, const double* lsrc, const double* lev,\n");
        out.push_str("    double emis, double sfc_src,\n");
        out.push_str("    const double* s_upc, const double* s_dnc,\n");
        out.push_str("    double* a_taucl, double* a_lsrc, double* a_lev,\n");
        out.push_str("    double& a_emis, double& a_sfc_src) {\n");
        out.push_str("  double tl[MAXLAY], tr[MAXLAY], sdn[MAXLAY], sup[MAXLAY];\n");
        out.push_str("  double rdn[MAXLAY + 1], rup[MAXLAY + 1];\n");
        for sd in &snaps {
            out.push_str(&format!("  {}\n", sd));
        }
        out.push_str(&fwd);
        out.push_str("  double a_tl[MAXLAY], a_tr[MAXLAY], a_sdn[MAXLAY], a_sup[MAXLAY];\n");
        out.push_str("  double a_rdn[MAXLAY + 1], a_rup[MAXLAY + 1];\n");
        out.push_str("  for (int _k = 0; _k < L; ++_k) { a_tl[_k] = 0.0; a_tr[_k] = 0.0; a_sdn[_k] = 0.0; a_sup[_k] = 0.0; }\n");
        out.push_str("  for (int _k = 0; _k <= L; ++_k) { a_rdn[_k] = 0.0; a_rup[_k] = 0.0; }\n");
        for sname in &tasc {
            if sname != "emis" && sname != "sfc_src" {
                out.push_str(&format!("  double a_{} = 0.0;\n", sname));
            }
        }
        out.push_str(&rev);
        out.push_str("}\n\n");
    }

    // 3a. gfs_rad_lw Tang layer rescaling
    {
        let stmts = extract_snippet_stmts(
            src,
            "const R t12 = tc + taucl[k];",
            "An[k] = ((R)1 - tr[k] * tr[k]);",
        )?;
        let mut ctx = CompileCtx {
            active_scalars: ["tc", "sc", "gc"].iter().map(|s| s.to_string()).collect(),
            active_arrays: ["taucl", "Cn", "tl", "tr", "An"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
            output_seeds: HashMap::new(),
            passive_expr_map: HashMap::new(),
            macro_consts: macros.clone(),
            array_sizes: HashMap::new(),
            call_map: HashMap::new(),
            ssa: HashMap::new(),
            arr_snap_override: HashMap::new(),
            tmp_id: 0,
        };
        let mut vcnt = HashMap::new();
        let mut adj_decls = Vec::new();
        let mut fwd = String::new();
        let non_ssa = HashSet::new();
        let steps = emit_block_fwd_ssa(&stmts, &mut ctx, &non_ssa, &mut vcnt, None, "  ", &mut fwd, &mut adj_decls);
        let mut rev = String::new();
        let mut seen = HashSet::new();
        for dn in &adj_decls {
            if !["tc", "sc", "gc"].contains(&dn.as_str()) && seen.insert(dn.clone()) {
                rev.push_str(&format!("  double a_{} = 0.0;\n", dn));
            }
        }
        emit_recorded_steps_rev(&steps, &mut ctx, "  ", &mut rev);

        out.push_str("// --- Compiled forward & reverse of gfs_rad_lw Tang layer rescaling (from gfs_rrtmgp.cu) ---\n");
        out.push_str("__device__ __forceinline__ void gad_gen_lw_tang_scale_fwd(\n");
        out.push_str("    int k, double D, double tc, double sc, double gc, const double* taucl,\n");
        out.push_str("    double* Cn, double* tl, double* tr, double* An) {\n");
        out.push_str(&fwd);
        out.push_str("}\n\n");

        out.push_str("__device__ __forceinline__ void gad_gen_lw_tang_scale_rev(\n");
        out.push_str("    int k, double D, double tc, double sc, double gc, const double* taucl,\n");
        out.push_str("    double* Cn, double* tl, double* tr, double* An,\n");
        out.push_str("    double* a_Cn, double* a_tl, double* a_tr, double* a_An,\n");
        out.push_str("    double& a_tc, double& a_sc, double& a_gc, double* a_taucl) {\n");
        out.push_str(&fwd);
        out.push_str(&rev);
        out.push_str("}\n\n");
    }

    // 3b. gfs_rad_lw all-sky Tang solver sweeps
    {
        let mut stmts = extract_snippet_stmts(
            src,
            "const R salb = (R)1 - emis;",
            "const R salb = (R)1 - emis;",
        )?;
        let tang_marker = "const R adj = Cn[k] * (An[k] * rdn[k + 1]";
        let tang_pos = src
            .find(tang_marker)
            .ok_or("all-sky Tang solver marker not found in gfs_rrtmgp.cu")?;
        let lw_src_pos = src[..tang_pos]
            .rfind("lw_sources(L, lsrc, lev, tl, tr, sdn, sup);")
            .ok_or("all-sky lw_sources call not found before Tang solver")?;
        let end_pat = "o.dn[idx] = R_PI * (R)1 * rdn[k];\n    }";
        let end_rel = src[lw_src_pos..]
            .find(end_pat)
            .ok_or("all-sky o.dn end marker not found")?;
        let snippet = &src[lw_src_pos..lw_src_pos + end_rel + end_pat.len()];
        let toks = tokenize(snippet);
        let mut cur = Cur::new(&toks, 0, toks.len());
        stmts.extend(cur.parse_stmts()?);

        let mut out_seeds = HashMap::new();
        out_seeds.insert(("o".into(), "up".into()), "s_up".into());
        out_seeds.insert(("o".into(), "dn".into()), "s_dn".into());
        let mut call_map = HashMap::new();
        call_map.insert(
            "lw_sources".into(),
            ("gad_gen_lw_sources_fwd".into(), "gad_gen_lw_sources_rev".into()),
        );

        let mut ctx = CompileCtx {
            active_scalars: ["emis", "sfc_src"].iter().map(|s| s.to_string()).collect(),
            active_arrays: ["lsrc", "lev", "Cn", "tl", "tr", "An", "sdn", "sup", "rdn", "rup"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
            output_seeds: out_seeds,
            passive_expr_map: HashMap::new(),
            macro_consts: macros.clone(),
            array_sizes: [
                ("sdn", "MAXLAY"),
                ("sup", "MAXLAY"),
                ("rdn", "MAXLAY + 1"),
                ("rup", "MAXLAY + 1"),
            ]
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect(),
            call_map,
            ssa: HashMap::new(),
            arr_snap_override: HashMap::new(),
            tmp_id: 0,
        };
        let (fwd, rev, snaps, tasc) = compile_solver_sequence(&stmts, &mut ctx, "  ");
        out.push_str("// --- Compiled reverse of gfs_rad_lw all-sky Tang solver (from gfs_rrtmgp.cu) ---\n");
        out.push_str("__device__ __noinline__ void gad_gen_lw_tang_solver_rev(\n");
        out.push_str("    int L, const double* lsrc, const double* lev,\n");
        out.push_str("    const double* Cn, const double* tl, const double* tr, const double* An,\n");
        out.push_str("    double emis, double sfc_src,\n");
        out.push_str("    const double* s_up, const double* s_dn,\n");
        out.push_str("    double* a_lsrc, double* a_lev,\n");
        out.push_str("    double* a_Cn, double* a_tl, double* a_tr, double* a_An,\n");
        out.push_str("    double& a_emis, double& a_sfc_src) {\n");
        out.push_str("  double sdn[MAXLAY], sup[MAXLAY], rdn[MAXLAY + 1], rup[MAXLAY + 1];\n");
        for sd in &snaps {
            out.push_str(&format!("  {}\n", sd));
        }
        out.push_str(&fwd);
        out.push_str("  double a_sdn[MAXLAY], a_sup[MAXLAY], a_rdn[MAXLAY + 1], a_rup[MAXLAY + 1];\n");
        out.push_str("  for (int _k = 0; _k < L; ++_k) { a_sdn[_k] = 0.0; a_sup[_k] = 0.0; }\n");
        out.push_str("  for (int _k = 0; _k <= L; ++_k) { a_rdn[_k] = 0.0; a_rup[_k] = 0.0; }\n");
        for sname in &tasc {
            if sname != "emis" && sname != "sfc_src" {
                out.push_str(&format!("  double a_{} = 0.0;\n", sname));
            }
        }
        out.push_str(&rev);
        out.push_str("}\n\n");
    }

    // 4. sw_2stream -> gad_sw_2stream_rev
    {
        let mut stmts = parse_func_stmts(src, "sw_2stream")?;
        inject_sw_beam_hook(&mut stmts)?;
        let mut ctx = CompileCtx {
            active_scalars: ["mu0", "adir", "adif"].iter().map(|s| s.to_string()).collect(),
            active_arrays: [
                "tau", "ssa", "g", "up", "dn", "dir", "Rdif", "Tdif", "sdn", "sup", "alb", "src", "den",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect(),
            output_seeds: HashMap::new(),
            passive_expr_map: HashMap::new(),
            macro_consts: macros.clone(),
            array_sizes: [
                ("up", "MAXLAY + 1"),
                ("dn", "MAXLAY + 1"),
                ("dir", "MAXLAY + 1"),
                ("Rdif", "MAXLAY"),
                ("Tdif", "MAXLAY"),
                ("sdn", "MAXLAY"),
                ("sup", "MAXLAY"),
                ("alb", "MAXLAY + 1"),
                ("src", "MAXLAY + 1"),
                ("den", "MAXLAY"),
            ]
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect(),
            call_map: HashMap::new(),
            ssa: HashMap::new(),
            arr_snap_override: HashMap::new(),
            tmp_id: 0,
        };
        let (fwd, rev, snaps, tasc) = compile_solver_sequence(&stmts, &mut ctx, "  ");
        out.push_str("// --- Compiled reverse of sw_2stream (from gfs_rrtmgp.cu, with gfs_sw_beam hook) ---\n");
        out.push_str("__device__ __noinline__ void gad_sw_2stream_rev(\n");
        out.push_str("    int /*t*/, int L,\n");
        out.push_str("    const double* tau, const double* ssa, const double* g,\n");
        out.push_str("    double mu0, double toa, double adir, double adif,\n");
        out.push_str("    const double* s_up, const double* s_dn, const double* s_dir,\n");
        out.push_str("    double* a_tau, double* a_ssa, double* a_g,\n");
        out.push_str("    double& a_mu0, double& a_adir, double& a_adif,\n");
        out.push_str("    int& /*local_maxcnt*/) {\n");
        out.push_str("  double up[MAXLAY + 1], dn[MAXLAY + 1], dir[MAXLAY + 1];\n");
        out.push_str("  double Rdif[MAXLAY], Tdif[MAXLAY], sdn[MAXLAY], sup[MAXLAY];\n");
        out.push_str("  double alb[MAXLAY + 1], src[MAXLAY + 1], den[MAXLAY];\n");
        for sd in &snaps {
            out.push_str(&format!("  {}\n", sd));
        }
        out.push_str(&fwd);
        out.push_str("  double a_up[MAXLAY + 1], a_dn[MAXLAY + 1], a_dir[MAXLAY + 1];\n");
        out.push_str("  double a_Rdif[MAXLAY], a_Tdif[MAXLAY], a_sdn[MAXLAY], a_sup[MAXLAY];\n");
        out.push_str("  double a_alb[MAXLAY + 1], a_src[MAXLAY + 1], a_den[MAXLAY];\n");
        out.push_str("  for (int _k = 0; _k < L; ++_k) {\n");
        out.push_str("    a_Rdif[_k] = 0.0; a_Tdif[_k] = 0.0; a_sdn[_k] = 0.0; a_sup[_k] = 0.0; a_den[_k] = 0.0;\n");
        out.push_str("  }\n");
        out.push_str("  for (int _k = 0; _k <= L; ++_k) {\n");
        out.push_str("    a_up[_k] = s_up[_k]; a_dn[_k] = s_dn[_k]; a_dir[_k] = s_dir[_k];\n");
        out.push_str("    a_alb[_k] = 0.0; a_src[_k] = 0.0;\n");
        out.push_str("  }\n");
        for sname in &tasc {
            if !["mu0", "adir", "adif"].contains(&sname.as_str()) {
                out.push_str(&format!("  double a_{} = 0.0;\n", sname));
            }
        }
        out.push_str(&rev);
        out.push_str("}\n\n");
    }

    // 5. gfs_rad_sw surface albedo band split
    {
        let stmts = extract_snippet_stmts(
            src,
            "if (wn1 < (R)12850)",
            "else { adir = vd; adif = vf; }",
        )?;
        let mut ctx = CompileCtx {
            active_scalars: ["nd", "nf", "vd", "vf", "adir", "adif"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
            active_arrays: HashSet::new(),
            output_seeds: HashMap::new(),
            passive_expr_map: HashMap::new(),
            macro_consts: macros.clone(),
            array_sizes: HashMap::new(),
            call_map: HashMap::new(),
            ssa: HashMap::new(),
            arr_snap_override: HashMap::new(),
            tmp_id: 0,
        };
        let non_ssa: HashSet<String> = ["adir", "adif"].iter().map(|s| s.to_string()).collect();
        let mut vcnt = HashMap::new();
        let mut adj_decls = Vec::new();
        let mut fwd = String::new();
        let steps = emit_block_fwd_ssa(&stmts, &mut ctx, &non_ssa, &mut vcnt, None, "  ", &mut fwd, &mut adj_decls);
        let mut rev = String::new();
        emit_recorded_steps_rev(&steps, &mut ctx, "  ", &mut rev);

        out.push_str("// --- Compiled forward & reverse of gfs_rad_sw albedo band split (from gfs_rrtmgp.cu) ---\n");
        out.push_str("__device__ __forceinline__ void gad_gen_sw_alb_fwd(\n");
        out.push_str("    double wn1, double nd, double nf, double vd, double vf,\n");
        out.push_str("    double& adir, double& adif) {\n");
        out.push_str(&fwd);
        out.push_str("}\n\n");

        out.push_str("__device__ __forceinline__ void gad_gen_sw_alb_rev(\n");
        out.push_str("    double wn1, double a_adir, double a_adif,\n");
        out.push_str("    double& a_nd, double& a_nf, double& a_vd, double& a_vf) {\n");
        out.push_str(&rev);
        out.push_str("}\n\n");
    }

    // 6. gfs_rad_reduce reverse seed & deterministic fixed-order warp band reduction
    out.push_str("// --- Compiled reverse of gfs_rad_reduce (from gfs_rrtmgp.cu) ---\n");
    out.push_str("// Forward gfs_rad_reduce computes:\n");
    out.push_str("//   bs(b) = sum_{g=s(b)..e(b)} gflux[lv, g, i]\n");
    out.push_str("//   out[lv, col0 + i] = sum_{b=0..nbnd-1} bs(b)\n");
    out.push_str("//   if (bands_out && lv == band_level) bands_out[b, col0 + i] = bs(b)\n");
    out.push_str("// Exact transpose scatter into g-point (lv, g) belonging to band `band`:\n");
    out.push_str("__device__ __forceinline__ double gad_gen_reduce_rev_seed(\n");
    out.push_str("    int lv, int band, int band_level, double a_out,\n");
    out.push_str("    const double* a_bands_out, int nc, int i) {\n");
    out.push_str("  double s = a_out;\n");
    out.push_str("  if (a_bands_out && lv == band_level) {\n");
    out.push_str("    s += a_bands_out[(size_t)band * nc + i];\n");
    out.push_str("  }\n");
    out.push_str("  return s;\n");
    out.push_str("}\n\n");

    out.push_str("// --- Deterministic fixed-order warp band reduction (ZERO floating-point atomicAdd) ---\n");
    out.push_str("// One warp owns column `i` exclusively and sweeps g-points in ascending chunk order.\n");
    out.push_str("// Within each 32-lane warp chunk, lane 0 accumulates lanes l = 0..31 in strict ascending\n");
    out.push_str("// g-point order and flushes each contiguous band run once to `adj_band[b * stride_b + off]`.\n");
    out.push_str("__device__ __forceinline__ void gad_gen_warp_band_add(\n");
    out.push_str("    int lane, bool active, int band, double val,\n");
    out.push_str("    double* adj_band, size_t stride_b, size_t off) {\n");
    out.push_str("  if (!adj_band) return;\n");
    out.push_str("  const int my_b = active ? band : -1;\n");
    out.push_str("  const double my_v = active ? val : 0.0;\n");
    out.push_str("  int cur_b = -1;\n");
    out.push_str("  double acc = 0.0;\n");
    out.push_str("  for (int l = 0; l < 32; ++l) {\n");
    out.push_str("    const int b_l = __shfl_sync(0xffffffffu, my_b, l);\n");
    out.push_str("    const double v_l = __shfl_sync(0xffffffffu, my_v, l);\n");
    out.push_str("    if (lane == 0 && b_l >= 0) {\n");
    out.push_str("      if (b_l != cur_b) {\n");
    out.push_str("        if (cur_b >= 0 && acc != 0.0) {\n");
    out.push_str("          adj_band[(size_t)cur_b * stride_b + off] += acc;\n");
    out.push_str("        }\n");
    out.push_str("        cur_b = b_l;\n");
    out.push_str("        acc = v_l;\n");
    out.push_str("      } else {\n");
    out.push_str("        acc += v_l;\n");
    out.push_str("      }\n");
    out.push_str("    }\n");
    out.push_str("  }\n");
    out.push_str("  if (lane == 0 && cur_b >= 0 && acc != 0.0) {\n");
    out.push_str("    adj_band[(size_t)cur_b * stride_b + off] += acc;\n");
    out.push_str("  }\n");
    out.push_str("}\n");

    Ok(out)
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn differentiates_synthetic_solver_with_overwrite_and_branch() {
        let toy = r#"
__device__ void toy_solver(int L, const R* x, R* y) {
  y[L] = (R)0;
  for (int k = L - 1; k >= 0; --k) {
    const R v = x[k];
    R f;
    if (v > (R)0.5) f = exp(-v) / v;
    else f = v * v;
    y[k] = f * y[k + 1] + v;
  }
  for (int k = 0; k <= L; ++k) y[k] = y[k] + x[k];
}
"#;
        let stmts = parse_func_stmts(toy, "toy_solver").expect("parse toy_solver");
        let mut ctx = CompileCtx {
            active_scalars: HashSet::new(),
            active_arrays: ["x", "y"].iter().map(|v| v.to_string()).collect(),
            output_seeds: HashMap::new(),
            passive_expr_map: HashMap::new(),
            macro_consts: HashMap::new(),
            array_sizes: [("y".to_string(), "MAXLAY + 1".to_string())].into_iter().collect(),
            call_map: HashMap::new(),
            ssa: HashMap::new(),
            arr_snap_override: HashMap::new(),
            tmp_id: 0,
        };
        let (fwd, rev, snaps, _) = compile_solver_sequence(&stmts, &mut ctx, "  ");
        assert!(snaps.iter().any(|d| d.contains("y__s0")), "expected overwrite snapshot: {:?}", snaps);
        assert!(fwd.contains("y__s0[_si] = y[_si]"), "expected snapshot copy in fwd");
        assert!(rev.contains("::exp"), "expected exp derivative in rev");
        assert!(rev.contains("y__s0[(k + 1)]"), "expected pre-overwrite snapshot read in rev");
    }

    #[test]
    fn generates_rrtmgp_solvers_with_zero_float_atomics_and_beam_hook() {
        let fwd_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../woof/core/kernels/gfs_rrtmgp.cu");
        let src = std::fs::read_to_string(&fwd_path).expect("read gfs_rrtmgp.cu");
        let out = generate_rrtmgp_solvers_rev(&src, "gpuwm/core/kernels/gfs_rrtmgp.cu", None)
            .expect("generate_rrtmgp_solvers_rev");
        assert!(out.contains("gad_gen_lw_sources_rev"));
        assert!(out.contains("gad_gen_lw_clear_solver_rev"));
        assert!(out.contains("gad_gen_lw_tang_scale_rev"));
        assert!(out.contains("gad_gen_lw_tang_solver_rev"));
        assert!(out.contains("gad_sw_2stream_rev"));
        assert!(out.contains("gad_gen_sw_alb_rev"));
        assert!(out.contains("gad_gen_reduce_rev_seed"));
        assert!(out.contains("gad_gen_warp_band_add"));
        assert_eq!(out.matches("gsb::beam(ts, w0, gs, mu, jr, jt);").count(), 1);
        assert!(!out.contains("atomicAdd("), "must contain zero atomicAdd calls");
        assert!(!out.contains("for (int _si = 0; _si < (MAXLAY + 1)"), "snapshot copy must use live extent L + 1");
        assert!(out.contains("for (int _si = 0; _si < (L + 1); ++_si) rdn__s0[_si] = rdn[_si];"));
        assert!(out.contains("for (int _si = 0; _si < (L + 1); ++_si) dn__s0[_si] = dn[_si];"));
        // Verify redundant Tang rup[k+1] store was eliminated
        let tang_sec = out.split("gad_gen_lw_tang_solver_rev").nth(1).unwrap();
        let tang_fwd = tang_sec.split("double a_sdn").next().unwrap();
        assert_eq!(tang_fwd.matches("rup[(k + 1)] =").count(), 1, "dead rup[k+1] store must be eliminated");
    }

    #[test]
    fn rejects_mutated_reduce_coefficient() {
        let fwd_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../woof/core/kernels/gfs_rrtmgp.cu");
        let src = std::fs::read_to_string(&fwd_path).expect("read gfs_rrtmgp.cu");
        let mutated = src.replace(
            "bs = bs + gflux[((size_t)lv * ng + g) * nc + i];",
            "bs = bs + (R)2.0 * gflux[((size_t)lv * ng + g) * nc + i];",
        );
        assert_ne!(src, mutated);
        let err = generate_rrtmgp_solvers_rev(&mutated, "gpuwm/core/kernels/gfs_rrtmgp.cu", None)
            .expect_err("mutated reduce coefficient must be rejected");
        assert!(err.contains("gfs_rad_reduce"), "unexpected err: {}", err);

        let pred_mut = src.replace("lv == band_level", "lv != band_level");
        assert_ne!(src, pred_mut);
        let err2 = generate_rrtmgp_solvers_rev(&pred_mut, "gpuwm/core/kernels/gfs_rrtmgp.cu", None)
            .expect_err("mutated bands_out predicate must be rejected");
        assert!(err2.contains("gfs_rad_reduce"), "unexpected err2: {}", err2);

        let bo_idx_mut = src.replace(
            "bands_out[(size_t)b * ntot + col0 + i] = bs;",
            "bands_out[(size_t)b * ntot + col0 + 0 * i] = bs;",
        );
        assert_ne!(src, bo_idx_mut);
        let err3 = generate_rrtmgp_solvers_rev(&bo_idx_mut, "gpuwm/core/kernels/gfs_rrtmgp.cu", None)
            .expect_err("mutated bands_out index (+ 0 * i) must be rejected");
        assert!(err3.contains("gfs_rad_reduce"), "unexpected err3: {}", err3);

        let out_idx_mut = src.replace(
            "out[(size_t)lv * ntot + col0 + i] = tot;",
            "out[(size_t)lv * ntot + col0 + 0 * i] = tot;",
        );
        assert_ne!(src, out_idx_mut);
        let err4 = generate_rrtmgp_solvers_rev(&out_idx_mut, "gpuwm/core/kernels/gfs_rrtmgp.cu", None)
            .expect_err("mutated out index (+ 0 * i) must be rejected");
        assert!(err4.contains("gfs_rad_reduce"), "unexpected err4: {}", err4);

        let gflux_idx_mut = src.replace(
            "gflux[((size_t)lv * ng + g) * nc + i]",
            "gflux[((size_t)lv * ng + g) * nc + 0 * i]",
        );
        assert_ne!(src, gflux_idx_mut);
        let err5 = generate_rrtmgp_solvers_rev(&gflux_idx_mut, "gpuwm/core/kernels/gfs_rrtmgp.cu", None)
            .expect_err("mutated gflux index (+ 0 * i) must be rejected");
        assert!(err5.contains("gfs_rad_reduce"), "unexpected err5: {}", err5);
    }

    #[test]
    fn rejects_return_and_non_unit_loop_stride() {
        let with_return = "for (int k = 0; k < L; ++k) { if (k == 0) return; y[k] = x[k]; }";
        let t1 = tokenize(with_return);
        let mut p1 = Cur::new(&t1, 0, t1.len());
        let e1 = p1.parse_stmts().expect_err("return must be rejected");
        assert!(e1.contains("return"), "unexpected err: {}", e1);

        let with_stride2 = "for (int k = 0; k < L; k += 2) { y[k] = x[k]; }";
        let t2 = tokenize(with_stride2);
        let mut p2 = Cur::new(&t2, 0, t2.len());
        let e2 = p2.parse_stmts().expect_err("stride 2 must be rejected");
        assert!(e2.contains("non-unit loop stride"), "unexpected err: {}", e2);
    }

    #[test]
    fn differentiates_top_level_scalar_compound_assignment() {
        let code = r#"
            double s = x[0];
            s += 2.0 * x[1];
            s -= 3.0 * x[2];
            y[0] = s * s;
        "#;
        let tc = tokenize(code);
        let mut p = Cur::new(&tc, 0, tc.len());
        let stmts = p.parse_stmts().expect("parse compound");
        let mut ctx = CompileCtx {
            active_scalars: ["s"].iter().map(|s| s.to_string()).collect(),
            active_arrays: ["x", "y"].iter().map(|s| s.to_string()).collect(),
            output_seeds: HashMap::new(),
            passive_expr_map: HashMap::new(),
            macro_consts: HashMap::new(),
            array_sizes: HashMap::new(),
            call_map: HashMap::new(),
            ssa: HashMap::new(),
            arr_snap_override: HashMap::new(),
            tmp_id: 0,
        };
        let (fwd, rev, _, _) = compile_solver_sequence(&stmts, &mut ctx, "  ");
        assert!(!fwd.contains("const double s"), "mutable scalar s must not be const: {}", fwd);
        assert!(fwd.contains("double s = x[0];"), "expected mutable double s decl: {}", fwd);
        assert!(fwd.contains("s += (2.0 * x[1]);"), "fwd missing +=: {}", fwd);
        assert!(fwd.contains("s -= (3.0 * x[2]);"), "fwd missing -=: {}", fwd);
        assert!(rev.contains("-a_s"), "rev missing negation for -=: {}", rev);

        // Verify conservative DSE preserves aliased reads like a[k + 0] before overwrite
        let alias_code = r#"
            for (int k = 0; k < L; ++k) {
                a[k] = x[k];
                y[k] = a[k + 0];
                a[k] = z[k];
            }
        "#;
        let ta = tokenize(alias_code);
        let mut pa = Cur::new(&ta, 0, ta.len());
        let astmts = pa.parse_stmts().expect("parse alias");
        let mut actx = CompileCtx {
            active_scalars: HashSet::new(),
            active_arrays: ["a", "x", "y", "z"].iter().map(|s| s.to_string()).collect(),
            output_seeds: HashMap::new(),
            passive_expr_map: HashMap::new(),
            macro_consts: HashMap::new(),
            array_sizes: HashMap::new(),
            call_map: HashMap::new(),
            ssa: HashMap::new(),
            arr_snap_override: HashMap::new(),
            tmp_id: 0,
        };
        let (afwd, _, _, _) = compile_solver_sequence(&astmts, &mut actx, "  ");
        assert_eq!(afwd.matches("a[k] =").count(), 2, "must not delete store read via a[k + 0]: {}", afwd);
    }
}
