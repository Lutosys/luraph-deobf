use std::fmt;

use std::rc::Rc;

use super::ast::*;
use super::lexer::{LexError, Lexer, Token, TokenKind};

#[derive(Debug, Clone)]
pub struct ParseError {
    pub msg: String,
    pub pos: usize,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "parse error at byte {}: {}", self.pos, self.msg)
    }
}

impl std::error::Error for ParseError {}

impl From<LexError> for ParseError {
    fn from(e: LexError) -> Self {
        ParseError {
            msg: e.msg,
            pos: e.pos,
        }
    }
}

pub fn parse(src: &[u8]) -> Result<Chunk, ParseError> {
    let tokens = Lexer::new(src).tokenize_all()?;
    let mut parser = Parser { tokens, idx: 0 };
    let stmts = parser.parse_block()?;
    if parser.peek_kind() != &TokenKind::Eof {
        return Err(parser.err(format!("unexpected token {:?} at top level", parser.peek_kind())));
    }
    Ok(Chunk { stmts })
}

struct Parser {
    tokens: Vec<Token>,
    idx: usize,
}

impl Parser {
    #[inline]
    fn peek(&self) -> &Token {
        &self.tokens[self.idx]
    }

    #[inline]
    fn peek_kind(&self) -> &TokenKind {
        &self.tokens[self.idx].kind
    }

    #[inline]
    fn peek_at(&self, offset: usize) -> &TokenKind {
        self.tokens
            .get(self.idx + offset)
            .map(|t| &t.kind)
            .unwrap_or(&TokenKind::Eof)
    }

    #[inline]
    fn advance(&mut self) -> Token {
        let tok = self.tokens[self.idx].clone();
        if self.idx + 1 < self.tokens.len() {
            self.idx += 1;
        }
        tok
    }

    fn err(&self, msg: impl Into<String>) -> ParseError {
        ParseError {
            msg: msg.into(),
            pos: self.peek().pos,
        }
    }

    fn expect(&mut self, expected: &TokenKind) -> Result<(), ParseError> {
        if self.peek_kind() == expected {
            self.advance();
            Ok(())
        } else {
            Err(self.err(format!("expected {:?}, got {:?}", expected, self.peek_kind())))
        }
    }

    fn expect_ident(&mut self) -> Result<String, ParseError> {
        match self.peek_kind().clone() {
            TokenKind::Ident(s) => {
                self.advance();
                Ok(s)
            }
            other => Err(self.err(format!("expected identifier, got {:?}", other))),
        }
    }

    fn is_block_follow(&self) -> bool {
        matches!(
            self.peek_kind(),
            TokenKind::Else | TokenKind::ElseIf | TokenKind::End | TokenKind::Until | TokenKind::Eof
        )
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, ParseError> {
        let mut stmts = Vec::new();
        while !self.is_block_follow() {
            while self.peek_kind() == &TokenKind::Semi {
                self.advance();
            }
            if self.is_block_follow() {
                break;
            }
            let stmt = self.parse_stmt()?;
            let is_last = matches!(stmt, Stmt::Return(_));
            stmts.push(stmt);
            while self.peek_kind() == &TokenKind::Semi {
                self.advance();
            }
            if is_last {
                break;
            }
        }
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, ParseError> {
        match self.peek_kind() {
            TokenKind::Local => self.parse_local(),
            TokenKind::Function => self.parse_func_decl(),
            TokenKind::Do => {
                self.advance();
                let body = self.parse_block()?;
                self.expect(&TokenKind::End)?;
                Ok(Stmt::Do(body))
            }
            TokenKind::While => {
                self.advance();
                let cond = self.parse_expr()?;
                self.expect(&TokenKind::Do)?;
                let body = self.parse_block()?;
                self.expect(&TokenKind::End)?;
                Ok(Stmt::While { cond, body })
            }
            TokenKind::Repeat => {
                self.advance();
                let body = self.parse_block()?;
                self.expect(&TokenKind::Until)?;
                let cond = self.parse_expr()?;
                Ok(Stmt::Repeat { body, cond })
            }
            TokenKind::If => self.parse_if_stmt(),
            TokenKind::For => self.parse_for(),
            TokenKind::Return => self.parse_return(),
            TokenKind::Break => {
                self.advance();
                Ok(Stmt::Break)
            }
            TokenKind::Ident(s) if s == "continue" && self.is_continue_stmt() => {
                self.advance();
                Ok(Stmt::Continue)
            }
            _ => self.parse_expr_or_assign_stmt(),
        }
    }

    fn is_continue_stmt(&self) -> bool {
        matches!(
            self.peek_at(1),
            TokenKind::Semi
                | TokenKind::Else
                | TokenKind::ElseIf
                | TokenKind::End
                | TokenKind::Until
                | TokenKind::Eof
        )
    }

    fn parse_local(&mut self) -> Result<Stmt, ParseError> {
        self.advance(); // local
        if self.peek_kind() == &TokenKind::Function {
            self.advance();
            let name = self.expect_ident()?;
            let body = Rc::new(self.parse_func_body()?);
            return Ok(Stmt::LocalFunc { name, body });
        }
        let mut names = vec![self.expect_ident()?];
        while self.peek_kind() == &TokenKind::Comma {
            self.advance();
            names.push(self.expect_ident()?);
        }
        let values = if self.peek_kind() == &TokenKind::Eq {
            self.advance();
            self.parse_expr_list()?
        } else {
            Vec::new()
        };
        Ok(Stmt::Local { names, values })
    }

    fn parse_func_decl(&mut self) -> Result<Stmt, ParseError> {
        self.advance(); // function
        let mut name = vec![self.expect_ident()?];
        while self.peek_kind() == &TokenKind::Dot {
            self.advance();
            name.push(self.expect_ident()?);
        }
        let method = if self.peek_kind() == &TokenKind::Colon {
            self.advance();
            Some(self.expect_ident()?)
        } else {
            None
        };
        let body = Rc::new(self.parse_func_body()?);
        Ok(Stmt::FuncDecl { name, method, body })
    }

    fn parse_func_body(&mut self) -> Result<FuncBody, ParseError> {
        self.expect(&TokenKind::LParen)?;
        let mut params = Vec::new();
        let mut is_vararg = false;
        if self.peek_kind() != &TokenKind::RParen {
            loop {
                match self.peek_kind().clone() {
                    TokenKind::DotDotDot => {
                        self.advance();
                        is_vararg = true;
                        break;
                    }
                    TokenKind::Ident(s) => {
                        self.advance();
                        params.push(s);
                        if self.peek_kind() == &TokenKind::Comma {
                            self.advance();
                        } else {
                            break;
                        }
                    }
                    other => {
                        return Err(self.err(format!("unexpected token {:?} in parameter list", other)));
                    }
                }
            }
        }
        self.expect(&TokenKind::RParen)?;
        let body = self.parse_block()?;
        self.expect(&TokenKind::End)?;
        Ok(FuncBody {
            params,
            is_vararg,
            body,
        })
    }

    fn parse_if_stmt(&mut self) -> Result<Stmt, ParseError> {
        self.advance(); // if
        let cond = self.parse_expr()?;
        self.expect(&TokenKind::Then)?;
        let then_body = self.parse_block()?;
        let mut elseifs = Vec::new();
        while self.peek_kind() == &TokenKind::ElseIf {
            self.advance();
            let c = self.parse_expr()?;
            self.expect(&TokenKind::Then)?;
            let b = self.parse_block()?;
            elseifs.push((c, b));
        }
        let else_body = if self.peek_kind() == &TokenKind::Else {
            self.advance();
            Some(self.parse_block()?)
        } else {
            None
        };
        self.expect(&TokenKind::End)?;
        Ok(Stmt::If {
            cond,
            then_body,
            elseifs,
            else_body,
        })
    }

    fn parse_for(&mut self) -> Result<Stmt, ParseError> {
        self.advance(); // for
        let first = self.expect_ident()?;
        if self.peek_kind() == &TokenKind::Eq {
            self.advance();
            let start = self.parse_expr()?;
            self.expect(&TokenKind::Comma)?;
            let end = self.parse_expr()?;
            let step = if self.peek_kind() == &TokenKind::Comma {
                self.advance();
                Some(self.parse_expr()?)
            } else {
                None
            };
            self.expect(&TokenKind::Do)?;
            let body = self.parse_block()?;
            self.expect(&TokenKind::End)?;
            Ok(Stmt::ForNum {
                var: first,
                start,
                end,
                step,
                body,
            })
        } else {
            let mut vars = vec![first];
            while self.peek_kind() == &TokenKind::Comma {
                self.advance();
                vars.push(self.expect_ident()?);
            }
            self.expect(&TokenKind::In)?;
            let iters = self.parse_expr_list()?;
            self.expect(&TokenKind::Do)?;
            let body = self.parse_block()?;
            self.expect(&TokenKind::End)?;
            Ok(Stmt::ForGen { vars, iters, body })
        }
    }

    fn parse_return(&mut self) -> Result<Stmt, ParseError> {
        self.advance(); // return
        if self.is_block_follow() || self.peek_kind() == &TokenKind::Semi {
            return Ok(Stmt::Return(Vec::new()));
        }
        let values = self.parse_expr_list()?;
        Ok(Stmt::Return(values))
    }

    fn parse_expr_or_assign_stmt(&mut self) -> Result<Stmt, ParseError> {
        let first = self.parse_suffixed_expr()?;

        // Check compound assignment
        if let Some(cop) = self.match_compound_op() {
            if !is_lvalue(&first) {
                return Err(self.err("invalid target for compound assignment"));
            }
            let value = self.parse_expr()?;
            return Ok(Stmt::CompoundAssign {
                target: first,
                op: cop,
                value,
            });
        }

        // Check regular assignment (single or multi-target)
        if matches!(self.peek_kind(), TokenKind::Comma | TokenKind::Eq) {
            let mut targets = vec![first];
            while self.peek_kind() == &TokenKind::Comma {
                self.advance();
                targets.push(self.parse_suffixed_expr()?);
            }
            for t in &targets {
                if !is_lvalue(t) {
                    return Err(self.err("invalid assignment target"));
                }
            }
            self.expect(&TokenKind::Eq)?;
            let values = self.parse_expr_list()?;
            return Ok(Stmt::Assign { targets, values });
        }

        // Must be a function/method call
        if matches!(first, Expr::Call { .. } | Expr::MethodCall { .. }) {
            Ok(Stmt::Call(first))
        } else {
            Err(self.err(format!("unexpected expression statement starting before {:?}", self.peek_kind())))
        }
    }

    fn match_compound_op(&mut self) -> Option<CompoundOp> {
        let op = match self.peek_kind() {
            TokenKind::PlusEq => CompoundOp::Add,
            TokenKind::MinusEq => CompoundOp::Sub,
            TokenKind::StarEq => CompoundOp::Mul,
            TokenKind::SlashEq => CompoundOp::Div,
            TokenKind::FloorDivEq => CompoundOp::FloorDiv,
            TokenKind::PercentEq => CompoundOp::Mod,
            TokenKind::CaretEq => CompoundOp::Pow,
            TokenKind::DotDotEq => CompoundOp::Concat,
            _ => return None,
        };
        self.advance();
        Some(op)
    }

    fn parse_expr_list(&mut self) -> Result<Vec<Expr>, ParseError> {
        let mut exprs = vec![self.parse_expr()?];
        while self.peek_kind() == &TokenKind::Comma {
            self.advance();
            exprs.push(self.parse_expr()?);
        }
        Ok(exprs)
    }

    fn parse_expr(&mut self) -> Result<Expr, ParseError> {
        self.parse_subexpr(0)
    }

    fn parse_subexpr(&mut self, min_prec: u8) -> Result<Expr, ParseError> {
        let mut lhs = match self.peek_kind() {
            TokenKind::Minus => {
                self.advance();
                let e = self.parse_subexpr(11)?;
                Expr::UnOp {
                    op: UnOp::Neg,
                    expr: Box::new(e),
                }
            }
            TokenKind::Not => {
                self.advance();
                let e = self.parse_subexpr(11)?;
                Expr::UnOp {
                    op: UnOp::Not,
                    expr: Box::new(e),
                }
            }
            TokenKind::Hash => {
                self.advance();
                let e = self.parse_subexpr(11)?;
                Expr::UnOp {
                    op: UnOp::Len,
                    expr: Box::new(e),
                }
            }
            _ => self.parse_simple_expr()?,
        };

        while let Some((op, l_prec, r_prec)) = binop_info(self.peek_kind()) {
            if l_prec < min_prec {
                break;
            }
            self.advance();
            let rhs = self.parse_subexpr(r_prec)?;
            lhs = Expr::BinOp {
                op,
                left: Box::new(lhs),
                right: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_simple_expr(&mut self) -> Result<Expr, ParseError> {
        match self.peek_kind().clone() {
            TokenKind::Nil => {
                self.advance();
                Ok(Expr::Nil)
            }
            TokenKind::True => {
                self.advance();
                Ok(Expr::Bool(true))
            }
            TokenKind::False => {
                self.advance();
                Ok(Expr::Bool(false))
            }
            TokenKind::Num(n) => {
                self.advance();
                Ok(Expr::Num(n))
            }
            TokenKind::Str(s) => {
                self.advance();
                Ok(Expr::Str(s))
            }
            TokenKind::DotDotDot => {
                self.advance();
                Ok(Expr::Vararg)
            }
            TokenKind::LBrace => self.parse_table_ctor(),
            TokenKind::Function => {
                self.advance();
                let body = Rc::new(self.parse_func_body()?);
                Ok(Expr::Func(body))
            }
            TokenKind::If => self.parse_if_expr(),
            _ => self.parse_suffixed_expr(),
        }
    }

    fn parse_if_expr(&mut self) -> Result<Expr, ParseError> {
        self.advance(); // if
        let cond = self.parse_expr()?;
        self.expect(&TokenKind::Then)?;
        let then_expr = self.parse_expr()?;
        let mut elseifs = Vec::new();
        while self.peek_kind() == &TokenKind::ElseIf {
            self.advance();
            let c = self.parse_expr()?;
            self.expect(&TokenKind::Then)?;
            let e = self.parse_expr()?;
            elseifs.push((c, e));
        }
        self.expect(&TokenKind::Else)?;
        let else_expr = self.parse_expr()?;
        Ok(Expr::IfExpr {
            cond: Box::new(cond),
            then_expr: Box::new(then_expr),
            elseifs,
            else_expr: Box::new(else_expr),
        })
    }

    fn parse_suffixed_expr(&mut self) -> Result<Expr, ParseError> {
        let mut expr = match self.peek_kind().clone() {
            TokenKind::Ident(s) => {
                self.advance();
                Expr::Ident(s)
            }
            TokenKind::LParen => {
                self.advance();
                let inner = self.parse_expr()?;
                self.expect(&TokenKind::RParen)?;
                Expr::Paren(Box::new(inner))
            }
            other => {
                return Err(self.err(format!("expected expression, got {:?}", other)));
            }
        };

        loop {
            match self.peek_kind() {
                TokenKind::Dot => {
                    self.advance();
                    let field = self.expect_ident()?;
                    expr = Expr::Field {
                        base: Box::new(expr),
                        field,
                    };
                }
                TokenKind::LBracket => {
                    self.advance();
                    let key = self.parse_expr()?;
                    self.expect(&TokenKind::RBracket)?;
                    expr = Expr::Index {
                        base: Box::new(expr),
                        key: Box::new(key),
                    };
                }
                TokenKind::Colon => {
                    self.advance();
                    let method = self.expect_ident()?;
                    let args = self.parse_call_args()?;
                    expr = Expr::MethodCall {
                        base: Box::new(expr),
                        method,
                        args,
                    };
                }
                TokenKind::LParen | TokenKind::LBrace | TokenKind::Str(_) => {
                    let args = self.parse_call_args()?;
                    expr = Expr::Call {
                        func: Box::new(expr),
                        args,
                    };
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_call_args(&mut self) -> Result<Vec<Expr>, ParseError> {
        match self.peek_kind().clone() {
            TokenKind::LParen => {
                self.advance();
                let args = if self.peek_kind() == &TokenKind::RParen {
                    Vec::new()
                } else {
                    self.parse_expr_list()?
                };
                self.expect(&TokenKind::RParen)?;
                Ok(args)
            }
            TokenKind::LBrace => {
                let tbl = self.parse_table_ctor()?;
                Ok(vec![tbl])
            }
            TokenKind::Str(s) => {
                self.advance();
                Ok(vec![Expr::Str(s)])
            }
            other => Err(self.err(format!("expected call arguments, got {:?}", other))),
        }
    }

    fn parse_table_ctor(&mut self) -> Result<Expr, ParseError> {
        self.expect(&TokenKind::LBrace)?;
        let mut fields = Vec::new();
        while self.peek_kind() != &TokenKind::RBrace {
            if self.peek_kind() == &TokenKind::LBracket {
                self.advance();
                let key = self.parse_expr()?;
                self.expect(&TokenKind::RBracket)?;
                self.expect(&TokenKind::Eq)?;
                let val = self.parse_expr()?;
                fields.push(TableField::KeyVal(key, val));
            } else if matches!(self.peek_kind(), TokenKind::Ident(_))
                && self.peek_at(1) == &TokenKind::Eq
            {
                let name = self.expect_ident()?;
                self.expect(&TokenKind::Eq)?;
                let val = self.parse_expr()?;
                fields.push(TableField::NameVal(name, val));
            } else {
                let val = self.parse_expr()?;
                fields.push(TableField::ArrayVal(val));
            }
            if matches!(self.peek_kind(), TokenKind::Comma | TokenKind::Semi) {
                self.advance();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(Expr::Table(fields))
    }
}

fn is_lvalue(expr: &Expr) -> bool {
    matches!(expr, Expr::Ident(_) | Expr::Index { .. } | Expr::Field { .. })
}

// Precedence table matching Lua 5.1 / Luau:
// 1: or (L)
// 2: and (L)
// 3: < > <= >= ~= == (L)
// 8: .. (R)
// 9: + - (L)
// 10: * / // % (L)
// 11: unary (- not #)
// 12: ^ (R)
fn binop_info(kind: &TokenKind) -> Option<(BinOp, u8, u8)> {
    match kind {
        TokenKind::Or => Some((BinOp::Or, 1, 2)),
        TokenKind::And => Some((BinOp::And, 3, 4)),
        TokenKind::Lt => Some((BinOp::Lt, 5, 6)),
        TokenKind::Gt => Some((BinOp::Gt, 5, 6)),
        TokenKind::LtEq => Some((BinOp::Le, 5, 6)),
        TokenKind::GtEq => Some((BinOp::Ge, 5, 6)),
        TokenKind::TildeEq => Some((BinOp::Ne, 5, 6)),
        TokenKind::EqEq => Some((BinOp::Eq, 5, 6)),
        TokenKind::DotDot => Some((BinOp::Concat, 8, 8)),
        TokenKind::Plus => Some((BinOp::Add, 9, 10)),
        TokenKind::Minus => Some((BinOp::Sub, 9, 10)),
        TokenKind::Star => Some((BinOp::Mul, 10, 11)),
        TokenKind::Slash => Some((BinOp::Div, 10, 11)),
        TokenKind::FloorDiv => Some((BinOp::FloorDiv, 10, 11)),
        TokenKind::Percent => Some((BinOp::Mod, 10, 11)),
        TokenKind::Caret => Some((BinOp::Pow, 12, 12)),
        _ => None,
    }
}
