// SPDX-License-Identifier: Apache-2.0
// CUDA C++ lexer that keeps whitespace, comments and preprocessor lines.
#![allow(dead_code)]

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokKind {
    Whitespace,
    Comment,
    Preprocessor,
    Ident,
    Number,
    StringLit,
    CharLit,
    Punct,
}

#[derive(Debug, Clone)]
pub struct Token {
    pub kind: TokKind,
    pub text: String,
    pub line: usize,
}

impl Token {
    pub fn is_trivia(&self) -> bool {
        matches!(self.kind, TokKind::Whitespace | TokKind::Comment)
    }
    pub fn is_code(&self) -> bool {
        !matches!(self.kind, TokKind::Whitespace | TokKind::Comment | TokKind::Preprocessor)
    }
    pub fn is_ident(&self, s: &str) -> bool {
        self.kind == TokKind::Ident && self.text == s
    }
    pub fn is_punct(&self, s: &str) -> bool {
        self.kind == TokKind::Punct && self.text == s
    }
}

pub fn tokenize(src: &str) -> Vec<Token> {
    let b = src.as_bytes();
    let n = b.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut at_line_start = true;
    let mut out = Vec::with_capacity(n / 4);

    while i < n {
        let c = b[i];

        // Whitespace
        if matches!(c, b' ' | b'\t' | b'\r' | b'\n') {
            let start = i;
            let start_line = line;
            while i < n && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
                if b[i] == b'\n' {
                    line += 1;
                    at_line_start = true;
                }
                i += 1;
            }
            out.push(Token {
                kind: TokKind::Whitespace,
                text: src[start..i].to_string(),
                line: start_line,
            });
            continue;
        }

        // Preprocessor directive at start of line
        if c == b'#' && at_line_start {
            let start = i;
            let start_line = line;
            while i < n {
                if b[i] == b'\\' && i + 1 < n && b[i + 1] == b'\n' {
                    i += 2;
                    line += 1;
                    continue;
                }
                if b[i] == b'\\' && i + 2 < n && b[i + 1] == b'\r' && b[i + 2] == b'\n' {
                    i += 3;
                    line += 1;
                    continue;
                }
                if b[i] == b'\n' {
                    break;
                }
                i += 1;
            }
            out.push(Token {
                kind: TokKind::Preprocessor,
                text: src[start..i].to_string(),
                line: start_line,
            });
            at_line_start = false;
            continue;
        }

        // Line comment
        if c == b'/' && i + 1 < n && b[i + 1] == b'/' {
            let start = i;
            let start_line = line;
            i += 2;
            while i < n && b[i] != b'\n' {
                i += 1;
            }
            out.push(Token {
                kind: TokKind::Comment,
                text: src[start..i].to_string(),
                line: start_line,
            });
            continue;
        }

        // Block comment
        if c == b'/' && i + 1 < n && b[i + 1] == b'*' {
            let start = i;
            let start_line = line;
            i += 2;
            while i + 1 < n && !(b[i] == b'*' && b[i + 1] == b'/') {
                if b[i] == b'\n' {
                    line += 1;
                }
                i += 1;
            }
            if i + 1 < n {
                i += 2;
            }
            out.push(Token {
                kind: TokKind::Comment,
                text: src[start..i].to_string(),
                line: start_line,
            });
            continue;
        }

        at_line_start = false;

        // String literal
        if c == b'"' {
            let start = i;
            let start_line = line;
            i += 1;
            while i < n {
                if b[i] == b'\\' && i + 1 < n {
                    if b[i + 1] == b'\n' {
                        line += 1;
                    }
                    i += 2;
                    continue;
                }
                if b[i] == b'"' {
                    i += 1;
                    break;
                }
                if b[i] == b'\n' {
                    line += 1;
                }
                i += 1;
            }
            out.push(Token {
                kind: TokKind::StringLit,
                text: src[start..i].to_string(),
                line: start_line,
            });
            continue;
        }

        // Char literal
        if c == b'\'' {
            let start = i;
            let start_line = line;
            i += 1;
            while i < n {
                if b[i] == b'\\' && i + 1 < n {
                    i += 2;
                    continue;
                }
                if b[i] == b'\'' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            out.push(Token {
                kind: TokKind::CharLit,
                text: src[start..i].to_string(),
                line: start_line,
            });
            continue;
        }

        // Identifier
        if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            let start_line = line;
            while i < n && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            out.push(Token {
                kind: TokKind::Ident,
                text: src[start..i].to_string(),
                line: start_line,
            });
            continue;
        }

        // Number literal (hex, float, scientific, hex-float 0x1p-149, suffixes f/u/ul/ll)
        if c.is_ascii_digit() || (c == b'.' && i + 1 < n && b[i + 1].is_ascii_digit()) {
            let start = i;
            let start_line = line;
            while i < n {
                let ch = b[i];
                if ch.is_ascii_alphanumeric() || ch == b'.' || ch == b'_' {
                    if matches!(ch, b'e' | b'E' | b'p' | b'P')
                        && i + 1 < n
                        && matches!(b[i + 1], b'+' | b'-')
                    {
                        i += 2;
                        continue;
                    }
                    i += 1;
                } else {
                    break;
                }
            }
            out.push(Token {
                kind: TokKind::Number,
                text: src[start..i].to_string(),
                line: start_line,
            });
            continue;
        }

        // Multi-char punctuation
        let start_line = line;
        if i + 2 < n {
            let s3 = &src[i..i + 3];
            if matches!(s3, "<<=" | ">>=" | "...") {
                out.push(Token {
                    kind: TokKind::Punct,
                    text: s3.to_string(),
                    line: start_line,
                });
                i += 3;
                continue;
            }
        }
        if i + 1 < n {
            let s2 = &src[i..i + 2];
            if matches!(
                s2,
                "::" | "->" | "<=" | ">=" | "==" | "!=" | "&&" | "||"
                    | "+=" | "-=" | "*=" | "/=" | "%=" | "&=" | "|=" | "^="
                    | "++" | "--" | "<<" | ">>"
            ) {
                out.push(Token {
                    kind: TokKind::Punct,
                    text: s2.to_string(),
                    line: start_line,
                });
                i += 2;
                continue;
            }
        }

        // Single-char punctuation
        let ch_len = src[i..].chars().next().map(|ch| ch.len_utf8()).unwrap_or(1);
        out.push(Token {
            kind: TokKind::Punct,
            text: src[i..i + ch_len].to_string(),
            line: start_line,
        });
        i += ch_len;
    }

    out
}
