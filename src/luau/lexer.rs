use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    // Keywords
    And,
    Break,
    Do,
    Else,
    ElseIf,
    End,
    False,
    For,
    Function,
    If,
    In,
    Local,
    Nil,
    Not,
    Or,
    Repeat,
    Return,
    Then,
    True,
    Until,
    While,

    // Literals & Identifiers
    Ident(String),
    Num(f64),
    Str(Vec<u8>),

    // Operators
    Plus,
    Minus,
    Star,
    Slash,
    FloorDiv,
    Percent,
    Caret,
    Hash,
    EqEq,
    TildeEq,
    LtEq,
    GtEq,
    Lt,
    Gt,
    Eq,

    // Compound assignment
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    FloorDivEq,
    PercentEq,
    CaretEq,
    DotDotEq,

    // Punctuation
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Semi,
    Colon,
    Comma,
    Dot,
    DotDot,
    DotDotDot,

    Eof,
}

#[derive(Debug, Clone)]
pub struct Token {
    pub kind: TokenKind,
    pub pos: usize,
}

#[derive(Debug, Clone)]
pub struct LexError {
    pub msg: String,
    pub pos: usize,
}

impl fmt::Display for LexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "lex error at byte {}: {}", self.pos, self.msg)
    }
}

impl std::error::Error for LexError {}

pub struct Lexer<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> Lexer<'a> {
    pub fn new(src: &'a [u8]) -> Self {
        let mut pos = 0;
        // Skip UTF-8 BOM if present
        if src.starts_with(&[0xEF, 0xBB, 0xBF]) {
            pos = 3;
        }
        // Skip shebang if present
        if pos < src.len() && src[pos] == b'#' {
            while pos < src.len() && src[pos] != b'\n' {
                pos += 1;
            }
        }
        Self { src, pos }
    }

    pub fn tokenize_all(mut self) -> Result<Vec<Token>, LexError> {
        let mut tokens = Vec::with_capacity(self.src.len() / 4);
        loop {
            let tok = self.next_token()?;
            let is_eof = tok.kind == TokenKind::Eof;
            tokens.push(tok);
            if is_eof {
                break;
            }
        }
        Ok(tokens)
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    #[inline]
    fn peek_at(&self, offset: usize) -> Option<u8> {
        self.src.get(self.pos + offset).copied()
    }

    fn skip_ws_and_comments(&mut self) -> Result<(), LexError> {
        loop {
            while let Some(b) = self.peek() {
                if b == b' ' || b == b'\t' || b == b'\r' || b == b'\n' || b == 0x0B || b == 0x0C {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.peek() == Some(b'-') && self.peek_at(1) == Some(b'-') {
                self.pos += 2;
                if self.peek() == Some(b'[') {
                    if let Some(level) = self.check_long_bracket() {
                        let _ = self.read_long_bracket(level)?;
                        continue;
                    }
                }
                while let Some(b) = self.peek() {
                    if b == b'\n' {
                        self.pos += 1;
                        break;
                    }
                    self.pos += 1;
                }
                continue;
            }
            break;
        }
        Ok(())
    }

    fn check_long_bracket(&self) -> Option<usize> {
        if self.peek() != Some(b'[') {
            return None;
        }
        let mut p = self.pos + 1;
        while p < self.src.len() && self.src[p] == b'=' {
            p += 1;
        }
        if p < self.src.len() && self.src[p] == b'[' {
            Some(p - self.pos - 1)
        } else {
            None
        }
    }

    fn read_long_bracket(&mut self, level: usize) -> Result<Vec<u8>, LexError> {
        let start_pos = self.pos;
        self.pos += 2 + level; // skip `[` + `=`*level + `[`
        // Skip first newline immediately after opening bracket
        if self.peek() == Some(b'\r') {
            self.pos += 1;
            if self.peek() == Some(b'\n') {
                self.pos += 1;
            }
        } else if self.peek() == Some(b'\n') {
            self.pos += 1;
        }

        let content_start = self.pos;
        // Fast scan: check if any '\r' exists so we can copy directly in the common case
        let mut has_cr = false;
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b == b']' {
                let mut eq = 0;
                while eq < level && self.pos + 1 + eq < self.src.len() && self.src[self.pos + 1 + eq] == b'=' {
                    eq += 1;
                }
                if eq == level && self.pos + 1 + level < self.src.len() && self.src[self.pos + 1 + level] == b']' {
                    let content_end = self.pos;
                    self.pos += 2 + level;
                    if !has_cr {
                        return Ok(self.src[content_start..content_end].to_vec());
                    } else {
                        let mut out = Vec::with_capacity(content_end - content_start);
                        let mut i = content_start;
                        while i < content_end {
                            if self.src[i] == b'\r' {
                                out.push(b'\n');
                                if i + 1 < content_end && self.src[i + 1] == b'\n' {
                                    i += 1;
                                }
                            } else {
                                out.push(self.src[i]);
                            }
                            i += 1;
                        }
                        return Ok(out);
                    }
                }
            } else if b == b'\r' {
                has_cr = true;
            }
            self.pos += 1;
        }
        Err(LexError {
            msg: "unterminated long bracket".into(),
            pos: start_pos,
        })
    }

    fn read_quoted_string(&mut self, quote: u8) -> Result<Vec<u8>, LexError> {
        let start_pos = self.pos;
        self.pos += 1; // skip opening quote
        let mut out = Vec::new();
        let src = self.src;
        while self.pos < src.len() {
            let chunk_start = self.pos;
            while self.pos < src.len() {
                let b = src[self.pos];
                if b == quote || b == b'\\' || b == b'\n' || b == b'\r' {
                    break;
                }
                self.pos += 1;
            }
            if self.pos > chunk_start {
                out.extend_from_slice(&src[chunk_start..self.pos]);
            }
            if self.pos >= src.len() {
                break;
            }
            let b = src[self.pos];
            self.pos += 1;
            if b == quote {
                return Ok(out);
            }
            if b == b'\\' {
                if self.pos >= self.src.len() {
                    return Err(LexError {
                        msg: "unterminated escape sequence".into(),
                        pos: start_pos,
                    });
                }
                let esc = self.src[self.pos];
                self.pos += 1;
                match esc {
                    b'a' => out.push(0x07),
                    b'b' => out.push(0x08),
                    b'f' => out.push(0x0C),
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    b'v' => out.push(0x0B),
                    b'\\' => out.push(b'\\'),
                    b'"' => out.push(b'"'),
                    b'\'' => out.push(b'\''),
                    b'\n' => out.push(b'\n'),
                    b'\r' => {
                        if self.peek() == Some(b'\n') {
                            self.pos += 1;
                        }
                        out.push(b'\n');
                    }
                    b'z' => {
                        while let Some(wb) = self.peek() {
                            if wb == b' ' || wb == b'\t' || wb == b'\r' || wb == b'\n' || wb == 0x0B || wb == 0x0C {
                                self.pos += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    b'x' => {
                        let h1 = self.peek().and_then(hex_val);
                        let h2 = self.peek_at(1).and_then(hex_val);
                        match (h1, h2) {
                            (Some(a), Some(b)) => {
                                self.pos += 2;
                                out.push((a << 4) | b);
                            }
                            _ => {
                                return Err(LexError {
                                    msg: "invalid \\x escape".into(),
                                    pos: self.pos,
                                });
                            }
                        }
                    }
                    b'u' => {
                        if self.peek() != Some(b'{') {
                            return Err(LexError {
                                msg: "expected '{' after \\u".into(),
                                pos: self.pos,
                            });
                        }
                        self.pos += 1;
                        let mut cp: u32 = 0;
                        let mut digits = 0;
                        while let Some(c) = self.peek() {
                            if c == b'}' {
                                self.pos += 1;
                                break;
                            }
                            if let Some(v) = hex_val(c) {
                                cp = cp.wrapping_mul(16).wrapping_add(v as u32);
                                digits += 1;
                                self.pos += 1;
                            } else {
                                return Err(LexError {
                                    msg: "invalid hex digit in \\u{...}".into(),
                                    pos: self.pos,
                                });
                            }
                        }
                        if digits == 0 {
                            return Err(LexError {
                                msg: "empty \\u{}".into(),
                                pos: self.pos,
                            });
                        }
                        if let Some(ch) = char::from_u32(cp) {
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        } else {
                            return Err(LexError {
                                msg: format!("invalid unicode codepoint {:x}", cp),
                                pos: self.pos,
                            });
                        }
                    }
                    b'0'..=b'9' => {
                        let mut val: u32 = (esc - b'0') as u32;
                        for _ in 0..2 {
                            if let Some(d @ b'0'..=b'9') = self.peek() {
                                val = val * 10 + (d - b'0') as u32;
                                self.pos += 1;
                            } else {
                                break;
                            }
                        }
                        if val > 255 {
                            return Err(LexError {
                                msg: format!("decimal escape out of range: \\{}", val),
                                pos: self.pos,
                            });
                        }
                        out.push(val as u8);
                    }
                    other => {
                        // Luau tolerates unknown escapes or preserves literal char in some contexts
                        out.push(other);
                    }
                }
            } else if b == b'\n' || b == b'\r' {
                return Err(LexError {
                    msg: "unterminated string literal".into(),
                    pos: start_pos,
                });
            } else {
                out.push(b);
            }
        }
        Err(LexError {
            msg: "unterminated string literal".into(),
            pos: start_pos,
        })
    }

    fn read_number(&mut self) -> Result<f64, LexError> {
        let start = self.pos;
        if self.peek() == Some(b'0') {
            if let Some(b'x' | b'X') = self.peek_at(1) {
                self.pos += 2;
                let mut val: f64 = 0.0;
                let mut digits = 0usize;
                while let Some(c) = self.peek() {
                    if c == b'_' {
                        self.pos += 1;
                        continue;
                    }
                    if let Some(v) = hex_val(c) {
                        val = val * 16.0 + (v as f64);
                        digits += 1;
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                if self.peek() == Some(b'.') {
                    self.pos += 1;
                    let mut frac = 1.0 / 16.0;
                    while let Some(c) = self.peek() {
                        if c == b'_' {
                            self.pos += 1;
                            continue;
                        }
                        if let Some(v) = hex_val(c) {
                            val += (v as f64) * frac;
                            frac /= 16.0;
                            digits += 1;
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                }
                if let Some(b'p' | b'P') = self.peek() {
                    self.pos += 1;
                    let neg = match self.peek() {
                        Some(b'-') => {
                            self.pos += 1;
                            true
                        }
                        Some(b'+') => {
                            self.pos += 1;
                            false
                        }
                        _ => false,
                    };
                    let mut exp: i32 = 0;
                    while let Some(c @ b'0'..=b'9') = self.peek() {
                        exp = exp.saturating_mul(10).saturating_add((c - b'0') as i32);
                        self.pos += 1;
                    }
                    if neg {
                        exp = -exp;
                    }
                    val *= (2.0f64).powi(exp);
                }
                if digits == 0 {
                    return Err(LexError {
                        msg: "invalid hex literal".into(),
                        pos: start,
                    });
                }
                return Ok(val);
            } else if let Some(b'b' | b'B') = self.peek_at(1) {
                self.pos += 2;
                let mut val: f64 = 0.0;
                let mut digits = 0usize;
                while let Some(c) = self.peek() {
                    if c == b'_' {
                        self.pos += 1;
                        continue;
                    }
                    if c == b'0' || c == b'1' {
                        val = val * 2.0 + ((c - b'0') as f64);
                        digits += 1;
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                if digits == 0 {
                    return Err(LexError {
                        msg: "invalid binary literal".into(),
                        pos: start,
                    });
                }
                return Ok(val);
            }
        }

        let mut buf = String::with_capacity(24);
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                buf.push(c as char);
                self.pos += 1;
            } else if c == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.peek() == Some(b'.') && self.peek_at(1) != Some(b'.') {
            buf.push('.');
            self.pos += 1;
            while let Some(c) = self.peek() {
                if c.is_ascii_digit() {
                    buf.push(c as char);
                    self.pos += 1;
                } else if c == b'_' {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        if let Some(b'e' | b'E') = self.peek() {
            buf.push('e');
            self.pos += 1;
            if let Some(s @ (b'+' | b'-')) = self.peek() {
                buf.push(s as char);
                self.pos += 1;
            }
            while let Some(c) = self.peek() {
                if c.is_ascii_digit() {
                    buf.push(c as char);
                    self.pos += 1;
                } else if c == b'_' {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        buf.parse::<f64>().map_err(|_| LexError {
            msg: format!("invalid number literal '{}'", buf),
            pos: start,
        })
    }

    fn next_token(&mut self) -> Result<Token, LexError> {
        self.skip_ws_and_comments()?;
        let pos = self.pos;
        let b = match self.peek() {
            Some(b) => b,
            None => {
                return Ok(Token {
                    kind: TokenKind::Eof,
                    pos,
                });
            }
        };

        // Identifiers & keywords
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = self.pos;
            self.pos += 1;
            while let Some(c) = self.peek() {
                if c.is_ascii_alphanumeric() || c == b'_' {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            let s = std::str::from_utf8(&self.src[start..self.pos]).unwrap();
            let kind = match s {
                "and" => TokenKind::And,
                "break" => TokenKind::Break,
                "do" => TokenKind::Do,
                "else" => TokenKind::Else,
                "elseif" => TokenKind::ElseIf,
                "end" => TokenKind::End,
                "false" => TokenKind::False,
                "for" => TokenKind::For,
                "function" => TokenKind::Function,
                "if" => TokenKind::If,
                "in" => TokenKind::In,
                "local" => TokenKind::Local,
                "nil" => TokenKind::Nil,
                "not" => TokenKind::Not,
                "or" => TokenKind::Or,
                "repeat" => TokenKind::Repeat,
                "return" => TokenKind::Return,
                "then" => TokenKind::Then,
                "true" => TokenKind::True,
                "until" => TokenKind::Until,
                "while" => TokenKind::While,
                _ => TokenKind::Ident(s.to_owned()),
            };
            return Ok(Token { kind, pos });
        }

        // Numbers
        if b.is_ascii_digit() || (b == b'.' && self.peek_at(1).is_some_and(|c| c.is_ascii_digit())) {
            let n = self.read_number()?;
            return Ok(Token {
                kind: TokenKind::Num(n),
                pos,
            });
        }

        // Strings
        if b == b'"' || b == b'\'' {
            let bytes = self.read_quoted_string(b)?;
            return Ok(Token {
                kind: TokenKind::Str(bytes),
                pos,
            });
        }
        if b == b'[' {
            if let Some(level) = self.check_long_bracket() {
                let bytes = self.read_long_bracket(level)?;
                return Ok(Token {
                    kind: TokenKind::Str(bytes),
                    pos,
                });
            }
            self.pos += 1;
            return Ok(Token {
                kind: TokenKind::LBracket,
                pos,
            });
        }

        // Operators and punctuation
        self.pos += 1;
        let kind = match b {
            b'+' => {
                if self.peek() == Some(b'=') {
                    self.pos += 1;
                    TokenKind::PlusEq
                } else {
                    TokenKind::Plus
                }
            }
            b'-' => {
                if self.peek() == Some(b'=') {
                    self.pos += 1;
                    TokenKind::MinusEq
                } else {
                    TokenKind::Minus
                }
            }
            b'*' => {
                if self.peek() == Some(b'=') {
                    self.pos += 1;
                    TokenKind::StarEq
                } else {
                    TokenKind::Star
                }
            }
            b'/' => {
                if self.peek() == Some(b'/') {
                    self.pos += 1;
                    if self.peek() == Some(b'=') {
                        self.pos += 1;
                        TokenKind::FloorDivEq
                    } else {
                        TokenKind::FloorDiv
                    }
                } else if self.peek() == Some(b'=') {
                    self.pos += 1;
                    TokenKind::SlashEq
                } else {
                    TokenKind::Slash
                }
            }
            b'%' => {
                if self.peek() == Some(b'=') {
                    self.pos += 1;
                    TokenKind::PercentEq
                } else {
                    TokenKind::Percent
                }
            }
            b'^' => {
                if self.peek() == Some(b'=') {
                    self.pos += 1;
                    TokenKind::CaretEq
                } else {
                    TokenKind::Caret
                }
            }
            b'#' => TokenKind::Hash,
            b'=' => {
                if self.peek() == Some(b'=') {
                    self.pos += 1;
                    TokenKind::EqEq
                } else {
                    TokenKind::Eq
                }
            }
            b'~' => {
                if self.peek() == Some(b'=') {
                    self.pos += 1;
                    TokenKind::TildeEq
                } else {
                    return Err(LexError {
                        msg: "unexpected '~'".into(),
                        pos,
                    });
                }
            }
            b'<' => {
                if self.peek() == Some(b'=') {
                    self.pos += 1;
                    TokenKind::LtEq
                } else {
                    TokenKind::Lt
                }
            }
            b'>' => {
                if self.peek() == Some(b'=') {
                    self.pos += 1;
                    TokenKind::GtEq
                } else {
                    TokenKind::Gt
                }
            }
            b'(' => TokenKind::LParen,
            b')' => TokenKind::RParen,
            b'{' => TokenKind::LBrace,
            b'}' => TokenKind::RBrace,
            b']' => TokenKind::RBracket,
            b';' => TokenKind::Semi,
            b':' => TokenKind::Colon,
            b',' => TokenKind::Comma,
            b'.' => {
                if self.peek() == Some(b'.') {
                    self.pos += 1;
                    if self.peek() == Some(b'.') {
                        self.pos += 1;
                        TokenKind::DotDotDot
                    } else if self.peek() == Some(b'=') {
                        self.pos += 1;
                        TokenKind::DotDotEq
                    } else {
                        TokenKind::DotDot
                    }
                } else {
                    TokenKind::Dot
                }
            }
            other => {
                return Err(LexError {
                    msg: format!("unexpected byte 0x{:02x} ('{}')", other, other as char),
                    pos,
                });
            }
        };
        Ok(Token { kind, pos })
    }
}

#[inline]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}
