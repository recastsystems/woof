// SPDX-License-Identifier: Apache-2.0
// Minimal JSON parser for cuda-ad-gen --spec files.
#![allow(dead_code)]
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    pub fn as_obj(&self) -> Option<&BTreeMap<String, JsonVal>> {
        match self {
            JsonVal::Obj(m) => Some(m),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

pub fn parse_json(src: &str) -> Result<JsonVal, String> {
    let bytes = src.as_bytes();
    let mut pos = 0usize;
    let val = parse_value(bytes, &mut pos)?;
    skip_ws(bytes, &mut pos);
    if pos != bytes.len() {
        return Err(format!("trailing JSON bytes at offset {}", pos));
    }
    Ok(val)
}

fn skip_ws(b: &[u8], p: &mut usize) {
    while *p < b.len() && matches!(b[*p], b' ' | b'\t' | b'\r' | b'\n') {
        *p += 1;
    }
}

fn parse_value(b: &[u8], p: &mut usize) -> Result<JsonVal, String> {
    skip_ws(b, p);
    if *p >= b.len() {
        return Err("unexpected EOF in JSON".into());
    }
    match b[*p] {
        b'{' => parse_obj(b, p),
        b'[' => parse_arr(b, p),
        b'"' => Ok(JsonVal::Str(parse_str(b, p)?)),
        b't' => {
            if b[*p..].starts_with(b"true") {
                *p += 4;
                Ok(JsonVal::Bool(true))
            } else {
                Err(format!("invalid token at {}", *p))
            }
        }
        b'f' => {
            if b[*p..].starts_with(b"false") {
                *p += 5;
                Ok(JsonVal::Bool(false))
            } else {
                Err(format!("invalid token at {}", *p))
            }
        }
        b'n' => {
            if b[*p..].starts_with(b"null") {
                *p += 4;
                Ok(JsonVal::Null)
            } else {
                Err(format!("invalid token at {}", *p))
            }
        }
        b'-' | b'0'..=b'9' => parse_num(b, p),
        c => Err(format!("unexpected byte '{}' at {}", c as char, *p)),
    }
}

fn parse_obj(b: &[u8], p: &mut usize) -> Result<JsonVal, String> {
    *p += 1;
    let mut map = BTreeMap::new();
    skip_ws(b, p);
    if *p < b.len() && b[*p] == b'}' {
        *p += 1;
        return Ok(JsonVal::Obj(map));
    }
    loop {
        skip_ws(b, p);
        let key = parse_str(b, p)?;
        skip_ws(b, p);
        if *p >= b.len() || b[*p] != b':' {
            return Err(format!("expected ':' at {}", *p));
        }
        *p += 1;
        let val = parse_value(b, p)?;
        map.insert(key, val);
        skip_ws(b, p);
        if *p >= b.len() {
            return Err("unterminated JSON object".into());
        }
        match b[*p] {
            b',' => *p += 1,
            b'}' => {
                *p += 1;
                return Ok(JsonVal::Obj(map));
            }
            c => return Err(format!("unexpected '{}' in JSON object at {}", c as char, *p)),
        }
    }
}

fn parse_arr(b: &[u8], p: &mut usize) -> Result<JsonVal, String> {
    *p += 1;
    let mut out = Vec::new();
    skip_ws(b, p);
    if *p < b.len() && b[*p] == b']' {
        *p += 1;
        return Ok(JsonVal::Arr(out));
    }
    loop {
        out.push(parse_value(b, p)?);
        skip_ws(b, p);
        if *p >= b.len() {
            return Err("unterminated JSON array".into());
        }
        match b[*p] {
            b',' => *p += 1,
            b']' => {
                *p += 1;
                return Ok(JsonVal::Arr(out));
            }
            c => return Err(format!("unexpected '{}' in JSON array at {}", c as char, *p)),
        }
    }
}

fn parse_str(b: &[u8], p: &mut usize) -> Result<String, String> {
    if *p >= b.len() || b[*p] != b'"' {
        return Err(format!("expected '\"' at {}", *p));
    }
    *p += 1;
    let mut s = String::new();
    while *p < b.len() {
        let c = b[*p];
        *p += 1;
        if c == b'"' {
            return Ok(s);
        }
        if c == b'\\' {
            if *p >= b.len() {
                return Err("unterminated escape".into());
            }
            let e = b[*p];
            *p += 1;
            match e {
                b'"' => s.push('"'),
                b'\\' => s.push('\\'),
                b'/' => s.push('/'),
                b'n' => s.push('\n'),
                b'r' => s.push('\r'),
                b't' => s.push('\t'),
                _ => {
                    s.push('\\');
                    s.push(e as char);
                }
            }
        } else {
            s.push(c as char);
        }
    }
    Err("unterminated JSON string".into())
}

fn parse_num(b: &[u8], p: &mut usize) -> Result<JsonVal, String> {
    let start = *p;
    if *p < b.len() && b[*p] == b'-' {
        *p += 1;
    }
    while *p < b.len() && matches!(b[*p], b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-') {
        *p += 1;
    }
    let s = std::str::from_utf8(&b[start..*p]).map_err(|e| e.to_string())?;
    let v: f64 = s.parse().map_err(|e| format!("bad number '{}': {}", s, e))?;
    Ok(JsonVal::Num(v))
}
