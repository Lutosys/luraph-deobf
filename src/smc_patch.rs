use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::codegen::emit_luau_string;
use crate::deser::eval::{EvalError, EvalHost, Evaluator};
use crate::deser::value::{BuiltinId, Closure, LuaTable, ProtoId, RobloxConst, Val};
use crate::luau::ast::{BinOp, CompoundOp, Expr, FuncBody, Stmt, TableField, UnOp};
use crate::luau::lexer::{Lexer, Token, TokenKind};
use crate::luau::parse;

/// Result of Junkie v3 offloaded-SMC handler decoding and call-site inlining.
#[derive(Debug, Clone)]
pub struct SmcPatchResult {
    pub patched_source: Vec<u8>,
    pub had_smc: bool,
    pub handler_var: Option<String>,
    pub smc_var: Option<String>,
    pub handler_count: usize,
    pub aliases: Vec<String>,
    pub calls_patched: usize,
    pub decoded_handler_bytes: usize,
}

/// Minimal sandbox host for executing the pure-Lua Junkie v3 handler decoder and
/// `smc` table shuffle loop without any external `luau` binary or network access.
struct SmcPatchHost {
    globals: HashMap<String, Val>,
    written_globals: Vec<String>,
    captured_loadstrings: Vec<Vec<u8>>,
    native_depth: usize,
    c_depth: usize,
    dbg: bool,
}

impl SmcPatchHost {
    fn new() -> Self {
        Self {
            globals: HashMap::new(),
            written_globals: Vec::new(),
            captured_loadstrings: Vec::new(),
            native_depth: 0,
            c_depth: 0,
            dbg: std::env::var_os("LURAPH_DBG_SMC").is_some(),
        }
    }
}

impl EvalHost for SmcPatchHost {
    fn call_vm_proto(
        &mut self,
        _ev: &mut Evaluator,
        _closure: Rc<Closure>,
        pid: ProtoId,
        _args: Vec<Val>,
    ) -> Result<Vec<Val>, EvalError> {
        Err(EvalError::Runtime(format!(
            "unexpected VM proto call #{} during SMC handler decode",
            pid
        )))
    }

    fn call_host_fn(
        &mut self,
        _ev: &mut Evaluator,
        _id: u64,
        name: &'static str,
        _args: Vec<Val>,
    ) -> Result<Vec<Val>, EvalError> {
        Err(EvalError::Runtime(format!(
            "unexpected host fn '{}' during SMC handler decode",
            name
        )))
    }

    fn call_thread(
        &mut self,
        _ev: &mut Evaluator,
        _id: u64,
        _args: Vec<Val>,
    ) -> Result<Vec<Val>, EvalError> {
        Err(EvalError::Runtime(
            "unexpected thread call during SMC handler decode".into(),
        ))
    }

    fn call_builtin_hook(
        &mut self,
        _ev: &mut Evaluator,
        _bid: BuiltinId,
        _args: Vec<Val>,
    ) -> Option<Result<Vec<Val>, EvalError>> {
        None
    }

    fn index_userdata(
        &mut self,
        _ev: &mut Evaluator,
        _id: u64,
        ty: &'static str,
        _tbl: Rc<RefCell<LuaTable>>,
        _key: Val,
    ) -> Result<Val, EvalError> {
        Err(EvalError::Runtime(format!(
            "unexpected userdata index on '{}' during SMC handler decode",
            ty
        )))
    }

    fn newindex_userdata(
        &mut self,
        _ev: &mut Evaluator,
        _id: u64,
        ty: &'static str,
        _tbl: Rc<RefCell<LuaTable>>,
        _key: Val,
        _val: Val,
    ) -> Result<(), EvalError> {
        Err(EvalError::Runtime(format!(
            "unexpected userdata write on '{}' during SMC handler decode",
            ty
        )))
    }

    fn index_roblox(
        &mut self,
        _ev: &mut Evaluator,
        _r: &RobloxConst,
        _key: Val,
    ) -> Result<Val, EvalError> {
        Err(EvalError::Runtime(
            "unexpected Roblox index during SMC handler decode".into(),
        ))
    }

    fn binop_roblox(
        &mut self,
        _ev: &mut Evaluator,
        _op: BinOp,
        _l: &Val,
        _r: &Val,
    ) -> Option<Result<Val, EvalError>> {
        None
    }

    fn get_global(&mut self, _ev: &mut Evaluator, name: &str) -> Option<Val> {
        let v = self.globals.get(name).cloned().or(Some(Val::Nil));
        if self.dbg {
            eprintln!("[DBG SMC] get_global({:?}) -> {:?}", name, v.as_ref().map(|x| x.type_name()));
        }
        v
    }

    fn set_global(&mut self, _ev: &mut Evaluator, name: &str, val: Val) -> bool {
        if matches!(val, Val::Nil) {
            self.globals.remove(name);
        } else {
            self.globals.insert(name.to_string(), val);
            self.written_globals.push(name.to_string());
        }
        true
    }

    fn allow_loadstring(&self) -> bool {
        true
    }

    fn on_loadstring(&mut self, src: &[u8]) {
        self.captured_loadstrings.push(src.to_vec());
    }

    fn env_index_get(&mut self, ev: &mut Evaluator, key: Val) -> Option<Result<Val, EvalError>> {
        let Val::Str(bs) = key else {
            if self.dbg {
                eprintln!("[DBG SMC] env_index_get(non-str {:?}) -> nil", key);
            }
            return Some(Ok(Val::Nil));
        };
        let Ok(name) = std::str::from_utf8(&bs) else {
            return Some(Ok(Val::Nil));
        };
        if let Some(v) = self.globals.get(name) {
            if self.dbg {
                eprintln!("[DBG SMC] env_index_get({:?}) -> host {}", name, v.type_name());
            }
            return Some(Ok(v.clone()));
        }
        if let Some(v) = ev.get_builtin_global(name) {
            if self.dbg {
                eprintln!("[DBG SMC] env_index_get({:?}) -> builtin {}", name, v.type_name());
            }
            return Some(Ok(v));
        }
        if self.dbg {
            eprintln!("[DBG SMC] env_index_get({:?}) -> nil", name);
        }
        Some(Ok(Val::Nil))
    }

    fn env_index_set(
        &mut self,
        _ev: &mut Evaluator,
        key: Val,
        val: Val,
    ) -> Option<Result<(), EvalError>> {
        if let Val::Str(bs) = key {
            if let Ok(name) = std::str::from_utf8(&bs) {
                self.set_global(_ev, name, val);
                return Some(Ok(()));
            }
        }
        Some(Ok(()))
    }

    fn push_native_frame(&mut self, _callee: Val) -> Result<(), EvalError> {
        if self.native_depth >= 512 {
            return Err(EvalError::StackOverflow);
        }
        self.native_depth += 1;
        Ok(())
    }

    fn pop_native_frame(&mut self) {
        self.native_depth = self.native_depth.saturating_sub(1);
    }

    fn enter_c_call(&mut self) -> Result<(), EvalError> {
        if self.c_depth >= 512 {
            return Err(EvalError::StackOverflow);
        }
        self.c_depth += 1;
        Ok(())
    }

    fn leave_c_call(&mut self) {
        self.c_depth = self.c_depth.saturating_sub(1);
    }
}

fn exec_luau_chunk(
    ev: &mut Evaluator,
    host: &mut SmcPatchHost,
    src: &[u8],
) -> Result<Vec<Val>, String> {
    let chunk = parse(src).map_err(|e| format!("parse error: {}", e))?;
    let closure = Closure {
        id: ev.next_id(),
        body: Rc::new(FuncBody {
            params: Vec::new(),
            is_vararg: true,
            body: chunk.stmts,
        }),
        upvals: Vec::new(),
        tag: None,
    };
    ev.exec_closure_body_hosted(&closure, Vec::new(), Some(host))
        .map_err(|e| format!("eval error: {}", e))
}

#[derive(Debug, Clone, Copy)]
struct TopStmtSpan {
    start_tok: usize,
    start_byte: usize,
    end_byte: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockKind {
    EndBlock,
    LoopHeader, // while/for waiting for `do`
    RepeatBlock,
}

fn scan_top_stmt_spans(src: &[u8], tokens: &[Token], max_stmts: usize) -> Vec<TopStmtSpan> {
    let mut spans = Vec::new();
    let n = tokens.len();
    let mut i = 0usize;

    while i < n && spans.len() < max_stmts {
        while i < n && matches!(tokens[i].kind, TokenKind::Semi) {
            i += 1;
        }
        if i >= n || matches!(tokens[i].kind, TokenKind::Eof) {
            break;
        }

        let start_tok = i;
        let start_byte = tokens[i].pos;
        let mut blk_stack: Vec<BlockKind> = Vec::new();
        let mut paren_depth = 0usize;
        let mut brace_depth = 0usize;
        let mut bracket_depth = 0usize;
        let mut started_with_block = false;
        let mut end_tok = i + 1;

        while i < n && !matches!(tokens[i].kind, TokenKind::Eof) {
            let at_top =
                blk_stack.is_empty() && paren_depth == 0 && brace_depth == 0 && bracket_depth == 0;
            let k = &tokens[i].kind;

            // If we already finished a top-level block statement (e.g. `do ... end`) or hit `;`
            // or a new statement starter at top level after the first token, stop before this token.
            if i > start_tok && at_top {
                if started_with_block {
                    if matches!(k, TokenKind::Semi) {
                        i += 1;
                    }
                    end_tok = i;
                    break;
                }
                if matches!(k, TokenKind::Semi) {
                    i += 1;
                    end_tok = i;
                    break;
                }
                if matches!(
                    k,
                    TokenKind::Local
                        | TokenKind::Do
                        | TokenKind::If
                        | TokenKind::While
                        | TokenKind::For
                        | TokenKind::Repeat
                        | TokenKind::Return
                        | TokenKind::Break
                ) {
                    end_tok = i;
                    break;
                }
                // Check for a fresh assignment statement `<ident> =` or `<ident>,` at top level
                // after a complete expression without `;` separator.
                if matches!(k, TokenKind::Ident(_))
                    && i + 1 < n
                    && matches!(tokens[i + 1].kind, TokenKind::Eq | TokenKind::Comma)
                {
                    let prev_k = &tokens[i - 1].kind;
                    let prev_ends_expr = matches!(
                        prev_k,
                        TokenKind::RParen
                            | TokenKind::RBrace
                            | TokenKind::RBracket
                            | TokenKind::End
                            | TokenKind::Ident(_)
                            | TokenKind::Num(_)
                            | TokenKind::Str(_)
                            | TokenKind::Nil
                            | TokenKind::True
                            | TokenKind::False
                    );
                    if prev_ends_expr {
                        end_tok = i;
                        break;
                    }
                }
            }

            match k {
                TokenKind::LParen => paren_depth += 1,
                TokenKind::RParen => paren_depth = paren_depth.saturating_sub(1),
                TokenKind::LBrace => brace_depth += 1,
                TokenKind::RBrace => brace_depth = brace_depth.saturating_sub(1),
                TokenKind::LBracket => bracket_depth += 1,
                TokenKind::RBracket => bracket_depth = bracket_depth.saturating_sub(1),
                TokenKind::Function | TokenKind::If => {
                    if i == start_tok {
                        started_with_block = true;
                    }
                    blk_stack.push(BlockKind::EndBlock);
                }
                TokenKind::While | TokenKind::For => {
                    if i == start_tok {
                        started_with_block = true;
                    }
                    blk_stack.push(BlockKind::LoopHeader);
                }
                TokenKind::Do => {
                    if matches!(blk_stack.last(), Some(BlockKind::LoopHeader)) {
                        if let Some(top) = blk_stack.last_mut() {
                            *top = BlockKind::EndBlock;
                        }
                    } else {
                        if i == start_tok {
                            started_with_block = true;
                        }
                        blk_stack.push(BlockKind::EndBlock);
                    }
                }
                TokenKind::Repeat => {
                    if i == start_tok {
                        started_with_block = true;
                    }
                    blk_stack.push(BlockKind::RepeatBlock);
                }
                TokenKind::Until => {
                    if matches!(blk_stack.last(), Some(BlockKind::RepeatBlock)) {
                        blk_stack.pop();
                    }
                }
                TokenKind::End => {
                    if matches!(blk_stack.last(), Some(BlockKind::EndBlock)) {
                        blk_stack.pop();
                    }
                }
                _ => {}
            }

            i += 1;
            end_tok = i;
        }

        let end_byte = if end_tok < n {
            tokens[end_tok].pos.min(src.len())
        } else {
            src.len()
        };
        spans.push(TopStmtSpan {
            start_tok,
            start_byte,
            end_byte,
        });
    }

    spans
}

struct SmcHeaderMatch {
    inline_handler_span: Option<(usize, usize)>,
    decoder_span: Option<(usize, usize)>,
    smc_init_span: (usize, usize),
    tail_start_byte: usize,
    smc_var: String,
    handler_var_hint: Option<String>,
}

/// Detect the Junkie v3 SMC header at the top of `payload_src`:
///   [optional `<H> = { ... }`]
///   [optional `do local t = <H>; ... end`]
///   `local <smc> = {}`
///   `do local il, L = <H>, { ... }; ... <smc>[...] = il[...] end`
fn detect_smc_header(src: &[u8], tokens: &[Token]) -> Option<SmcHeaderMatch> {
    let spans = scan_top_stmt_spans(src, tokens, 8);
    if spans.len() < 2 {
        return None;
    }

    for idx in 0..spans.len().saturating_sub(1) {
        let s_decl = spans[idx];
        let s_init = spans[idx + 1];

        // Check `local <smc_var> = {}`
        let decl_slice = &src[s_decl.start_byte..s_decl.end_byte];
        let Ok(decl_chunk) = parse(decl_slice) else {
            continue;
        };
        if decl_chunk.stmts.len() != 1 {
            continue;
        }
        let Stmt::Local { names, values } = &decl_chunk.stmts[0] else {
            continue;
        };
        if names.len() != 1 || values.len() != 1 {
            continue;
        }
        let Expr::Table(fields) = values[0].strip_parens() else {
            continue;
        };
        if !fields.is_empty() {
            continue;
        }
        let smc_var = names[0].clone();

        // Check `do ... <smc_var>[...] = ... end`
        let init_slice = &src[s_init.start_byte..s_init.end_byte];
        let Ok(init_chunk) = parse(init_slice) else {
            continue;
        };
        if init_chunk.stmts.len() != 1 {
            continue;
        }
        let Stmt::Do(do_stmts) = &init_chunk.stmts[0] else {
            continue;
        };
        if !stmts_assign_table_var(do_stmts, &smc_var) {
            continue;
        }

        // Extract global handler table name from `do_stmts` (e.g. `local il, L = cQQtSIIq, {...}`
        // or `cQQtSIIq = nil`).
        let handler_var_hint = find_handler_var_in_init(do_stmts, &smc_var);

        // Classify any statements preceding `local <smc_var> = {}`.
        let mut inline_handler_span: Option<(usize, usize)> = None;
        let mut decoder_span: Option<(usize, usize)> = None;
        for prev in &spans[..idx] {
            let prev_tok = &tokens[prev.start_tok].kind;
            if matches!(prev_tok, TokenKind::Ident(_))
                && prev.start_tok + 1 < tokens.len()
                && matches!(tokens[prev.start_tok + 1].kind, TokenKind::Eq)
            {
                inline_handler_span = Some((prev.start_byte, prev.end_byte));
            } else if matches!(prev_tok, TokenKind::Do) {
                decoder_span = match decoder_span {
                    None => Some((prev.start_byte, prev.end_byte)),
                    Some((s, _)) => Some((s, prev.end_byte)),
                };
            }
        }

        return Some(SmcHeaderMatch {
            inline_handler_span,
            decoder_span,
            smc_init_span: (s_decl.start_byte, s_init.end_byte),
            tail_start_byte: s_init.end_byte,
            smc_var,
            handler_var_hint,
        });
    }

    None
}

fn stmts_assign_table_var(stmts: &[Stmt], tbl_var: &str) -> bool {
    for s in stmts {
        match s {
            Stmt::Assign { targets, .. } => {
                for t in targets {
                    if let Expr::Index { base, .. } = t.strip_parens() {
                        if base.as_ident() == Some(tbl_var) {
                            return true;
                        }
                    }
                }
            }
            Stmt::Do(b) | Stmt::While { body: b, .. } | Stmt::Repeat { body: b, .. }
            | Stmt::ForNum { body: b, .. } | Stmt::ForGen { body: b, .. } => {
                if stmts_assign_table_var(b, tbl_var) {
                    return true;
                }
            }
            Stmt::If {
                then_body,
                elseifs,
                else_body,
                ..
            } => {
                if stmts_assign_table_var(then_body, tbl_var) {
                    return true;
                }
                for (_, eb) in elseifs {
                    if stmts_assign_table_var(eb, tbl_var) {
                        return true;
                    }
                }
                if let Some(eb) = else_body {
                    if stmts_assign_table_var(eb, tbl_var) {
                        return true;
                    }
                }
            }
            _ => {}
        }
    }
    false
}

fn find_handler_var_in_init(stmts: &[Stmt], smc_var: &str) -> Option<String> {
    let mut locals: HashSet<&str> = HashSet::new();
    locals.insert(smc_var);
    for s in stmts {
        match s {
            Stmt::Local { names, values } => {
                for v in values {
                    if let Some(id) = v.as_ident() {
                        if !locals.contains(id) && !is_std_global(id) {
                            return Some(id.to_string());
                        }
                    }
                }
                for n in names {
                    locals.insert(n.as_str());
                }
            }
            Stmt::Assign { targets, values } => {
                if targets.len() == 1 && values.len() == 1 {
                    if let (Some(id), Expr::Nil) = (targets[0].as_ident(), values[0].strip_parens())
                    {
                        if !locals.contains(id) {
                            return Some(id.to_string());
                        }
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn is_std_global(name: &str) -> bool {
    matches!(
        name,
        "bit32"
            | "string"
            | "table"
            | "math"
            | "buffer"
            | "utf8"
            | "coroutine"
            | "os"
            | "debug"
            | "pairs"
            | "ipairs"
            | "next"
            | "select"
            | "unpack"
            | "type"
            | "typeof"
            | "tonumber"
            | "tostring"
            | "pcall"
            | "xpcall"
            | "setmetatable"
            | "getmetatable"
            | "getfenv"
            | "setfenv"
            | "loadstring"
            | "rawget"
            | "rawset"
            | "rawequal"
            | "rawlen"
            | "error"
            | "assert"
            | "_G"
            | "_VERSION"
    )
}

/// Extract `handler_index (1-based) -> Rc<FuncBody>` from decoded handler source
/// (e.g. `cQQtSIIq={[0]=40225, function(...)...end, ...}` or `return { ... }`).
fn extract_handler_funcs(decoded_src: &[u8]) -> Result<(Option<String>, HashMap<i64, Rc<FuncBody>>), String> {
    let chunk = parse(decoded_src).map_err(|e| format!("failed to parse decoded handler: {}", e))?;
    let mut table_expr: Option<(Option<String>, &Vec<TableField>)> = None;

    for stmt in &chunk.stmts {
        match stmt {
            Stmt::Assign { targets, values } if targets.len() == 1 && values.len() == 1 => {
                if let Expr::Table(fields) = values[0].strip_parens() {
                    let var = targets[0].as_ident().map(str::to_string);
                    table_expr = Some((var, fields));
                    break;
                }
            }
            Stmt::Local { names, values } if names.len() == 1 && values.len() == 1 => {
                if let Expr::Table(fields) = values[0].strip_parens() {
                    table_expr = Some((Some(names[0].clone()), fields));
                    break;
                }
            }
            Stmt::Return(vals) if vals.len() == 1 => {
                if let Expr::Table(fields) = vals[0].strip_parens() {
                    table_expr = Some((None, fields));
                    break;
                }
            }
            _ => {}
        }
    }

    let Some((var_name, fields)) = table_expr else {
        return Err("decoded handler source does not contain a handler table".into());
    };

    let mut fns: HashMap<i64, Rc<FuncBody>> = HashMap::new();
    let mut next_arr_idx: i64 = 1;
    for field in fields {
        match field {
            TableField::ArrayVal(expr) => {
                if let Expr::Func(fb) = expr.strip_parens() {
                    fns.insert(next_arr_idx, fb.clone());
                }
                next_arr_idx += 1;
            }
            TableField::KeyVal(k, v) => {
                if let (Some(ki), Expr::Func(fb)) = (k.as_i64(), v.strip_parens()) {
                    if ki >= 1 {
                        fns.insert(ki, fb.clone());
                    }
                }
            }
            TableField::NameVal(_, _) => {}
        }
    }

    if fns.is_empty() {
        return Err("decoded handler table contained zero handler functions".into());
    }
    Ok((var_name, fns))
}

#[derive(Debug, Clone)]
struct SmcCallSite {
    start_byte: usize,
    end_byte: usize,
    lhs_vars: Vec<String>,
    alias_name: String,
    smc_key: i64,
    args_src: String,
}

fn can_precede_assign_stmt(tokens: &[Token], idx: usize) -> bool {
    if idx == 0 {
        return true;
    }
    !matches!(
        tokens[idx - 1].kind,
        TokenKind::Local
            | TokenKind::Return
            | TokenKind::Comma
            | TokenKind::Dot
            | TokenKind::Colon
            | TokenKind::Eq
            | TokenKind::PlusEq
            | TokenKind::MinusEq
            | TokenKind::StarEq
            | TokenKind::SlashEq
            | TokenKind::FloorDivEq
            | TokenKind::PercentEq
            | TokenKind::CaretEq
            | TokenKind::DotDotEq
            | TokenKind::LParen
            | TokenKind::LBracket
            | TokenKind::LBrace
            | TokenKind::Plus
            | TokenKind::Minus
            | TokenKind::Star
            | TokenKind::Slash
            | TokenKind::FloorDiv
            | TokenKind::Percent
            | TokenKind::Caret
            | TokenKind::Hash
            | TokenKind::DotDot
            | TokenKind::And
            | TokenKind::Or
            | TokenKind::Not
            | TokenKind::EqEq
            | TokenKind::TildeEq
            | TokenKind::Lt
            | TokenKind::LtEq
            | TokenKind::Gt
            | TokenKind::GtEq
            | TokenKind::If
            | TokenKind::ElseIf
            | TokenKind::While
            | TokenKind::Until
            | TokenKind::For
            | TokenKind::In
            | TokenKind::Function
    )
}

/// Find all `local <alias> = <smc_var>[;]` declarations and all `[lhs =] <alias>[k](args...)`
/// call sites in `tail_src`.
fn find_aliases_and_calls(
    tail_src: &[u8],
    smc_var: &str,
) -> Result<(Vec<String>, Vec<(usize, usize)>, Vec<SmcCallSite>), String> {
    let tokens = Lexer::new(tail_src)
        .tokenize_all()
        .map_err(|e| format!("lex error on payload tail: {}", e))?;

    let mut alias_set: HashSet<String> = HashSet::new();
    let mut alias_order: Vec<String> = Vec::new();
    let mut alias_decl_spans: Vec<(usize, usize)> = Vec::new();
    alias_set.insert(smc_var.to_string());

    let n = tokens.len();
    for i in 0..n {
        if matches!(tokens[i].kind, TokenKind::Local) && i + 3 < n {
            if let (
                TokenKind::Ident(alias),
                TokenKind::Eq,
                TokenKind::Ident(rhs),
            ) = (&tokens[i + 1].kind, &tokens[i + 2].kind, &tokens[i + 3].kind)
            {
                if rhs == smc_var {
                    // Confirm this is a plain alias (`local A = smc` not followed by an expression
                    // continuation token like `[`, `.`, `:`, `(`, `{`, `,`, or a binary operator).
                    let after_k = tokens.get(i + 4).map(|t| &t.kind);
                    let ends_here = !matches!(
                        after_k,
                        Some(
                            TokenKind::LBracket
                                | TokenKind::Dot
                                | TokenKind::Colon
                                | TokenKind::LParen
                                | TokenKind::LBrace
                                | TokenKind::Str(_)
                                | TokenKind::Comma
                                | TokenKind::Plus
                                | TokenKind::Minus
                                | TokenKind::Star
                                | TokenKind::Slash
                                | TokenKind::FloorDiv
                                | TokenKind::Percent
                                | TokenKind::Caret
                                | TokenKind::DotDot
                                | TokenKind::And
                                | TokenKind::Or
                                | TokenKind::EqEq
                                | TokenKind::TildeEq
                                | TokenKind::Lt
                                | TokenKind::LtEq
                                | TokenKind::Gt
                                | TokenKind::GtEq
                        )
                    );
                    if ends_here {
                        if alias_set.insert(alias.clone()) {
                            alias_order.push(alias.clone());
                        }
                        let end_tok = if matches!(after_k, Some(TokenKind::Semi)) {
                            i + 5
                        } else {
                            i + 4
                        };
                        let end_byte = if end_tok < n {
                            tokens[end_tok].pos.min(tail_src.len())
                        } else {
                            tail_src.len()
                        };
                        alias_decl_spans.push((tokens[i].pos, end_byte));
                    }
                }
            }
        }
    }

    let mut calls: Vec<SmcCallSite> = Vec::new();
    let mut i = 0usize;
    while i < n {
        let TokenKind::Ident(ref alias_name) = tokens[i].kind else {
            i += 1;
            continue;
        };
        if !alias_set.contains(alias_name) {
            i += 1;
            continue;
        }
        // Check `<alias>[<int>](`
        if i + 4 >= n
            || !matches!(tokens[i + 1].kind, TokenKind::LBracket)
            || !matches!(tokens[i + 3].kind, TokenKind::RBracket)
            || !matches!(tokens[i + 4].kind, TokenKind::LParen)
        {
            i += 1;
            continue;
        }
        let TokenKind::Num(key_num) = tokens[i + 2].kind else {
            i += 1;
            continue;
        };
        if !key_num.is_finite() || key_num.fract() != 0.0 {
            i += 1;
            continue;
        }
        let smc_key = key_num as i64;

        // Match closing `)` for `tokens[i + 4]`.
        let lparen_idx = i + 4;
        let mut depth = 0usize;
        let mut rparen_idx: Option<usize> = None;
        for (j, tok) in tokens.iter().enumerate().skip(lparen_idx) {
            match tok.kind {
                TokenKind::LParen => depth += 1,
                TokenKind::RParen => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        rparen_idx = Some(j);
                        break;
                    }
                }
                TokenKind::Eof => break,
                _ => {}
            }
        }
        let Some(rp_idx) = rparen_idx else {
            return Err(format!(
                "unclosed '(' in SMC call {}[{}] at byte {}",
                alias_name, smc_key, tokens[i].pos
            ));
        };

        // Check for preceding LHS `a, b = `
        let mut start_tok = i;
        let mut lhs_vars: Vec<String> = Vec::new();
        if i >= 2 && matches!(tokens[i - 1].kind, TokenKind::Eq) {
            let mut k = i - 2;
            let mut rev_lhs: Vec<String> = Vec::new();
            let mut ok_lhs = false;
            loop {
                let TokenKind::Ident(ref v) = tokens[k].kind else {
                    break;
                };
                rev_lhs.push(v.clone());
                if k >= 2 && matches!(tokens[k - 1].kind, TokenKind::Comma) {
                    k -= 2;
                } else {
                    if can_precede_assign_stmt(&tokens, k) {
                        ok_lhs = true;
                        start_tok = k;
                    }
                    break;
                }
            }
            if ok_lhs {
                rev_lhs.reverse();
                lhs_vars = rev_lhs;
            }
        }

        let start_byte = tokens[start_tok].pos;
        let end_byte = (tokens[rp_idx].pos + 1).min(tail_src.len());
        let args_start = (tokens[lparen_idx].pos + 1).min(tail_src.len());
        let args_end = tokens[rp_idx].pos.min(tail_src.len());
        let args_src = String::from_utf8_lossy(&tail_src[args_start..args_end]).into_owned();

        calls.push(SmcCallSite {
            start_byte,
            end_byte,
            lhs_vars,
            alias_name: alias_name.clone(),
            smc_key,
            args_src,
        });
        i = rp_idx + 1;
    }

    Ok((alias_order, alias_decl_spans, calls))
}

fn eval_state_cmp(op: BinOp, lhs: i64, rhs: i64) -> Option<bool> {
    match op {
        BinOp::Lt => Some(lhs < rhs),
        BinOp::Le => Some(lhs <= rhs),
        BinOp::Gt => Some(lhs > rhs),
        BinOp::Ge => Some(lhs >= rhs),
        BinOp::Eq => Some(lhs == rhs),
        BinOp::Ne => Some(lhs != rhs),
        _ => None,
    }
}

fn eval_state_cond(cond: &Expr, state_param: &str, cur_state: i64) -> Option<bool> {
    match cond.strip_parens() {
        Expr::UnOp {
            op: UnOp::Not,
            expr,
        } => eval_state_cond(expr, state_param, cur_state).map(|b| !b),
        Expr::BinOp { op, left, right } => {
            if matches!(op, BinOp::And) {
                let l = eval_state_cond(left, state_param, cur_state)?;
                let r = eval_state_cond(right, state_param, cur_state)?;
                return Some(l && r);
            }
            if matches!(op, BinOp::Or) {
                let l = eval_state_cond(left, state_param, cur_state)?;
                let r = eval_state_cond(right, state_param, cur_state)?;
                return Some(l || r);
            }
            if left.as_ident() == Some(state_param) {
                let rv = right.as_i64()?;
                return eval_state_cmp(*op, cur_state, rv);
            }
            if right.as_ident() == Some(state_param) {
                let lv = left.as_i64()?;
                return eval_state_cmp(*op, lv, cur_state);
            }
            None
        }
        Expr::Bool(b) => Some(*b),
        _ => None,
    }
}

fn find_state_param_in_expr(cond: &Expr, params: &[String]) -> Option<String> {
    match cond.strip_parens() {
        Expr::UnOp {
            op: UnOp::Not,
            expr,
        } => find_state_param_in_expr(expr, params),
        Expr::BinOp { op, left, right } => {
            if matches!(op, BinOp::And | BinOp::Or) {
                return find_state_param_in_expr(left, params)
                    .or_else(|| find_state_param_in_expr(right, params));
            }
            if let Some(id) = left.as_ident() {
                if right.as_i64().is_some() && params.iter().any(|p| p == id) {
                    return Some(id.to_string());
                }
            }
            if let Some(id) = right.as_ident() {
                if left.as_i64().is_some() && params.iter().any(|p| p == id) {
                    return Some(id.to_string());
                }
            }
            None
        }
        _ => None,
    }
}

fn eval_const_state_expr(expr: &Expr, state_param: &str, cur_state: i64) -> Option<i64> {
    match expr.strip_parens() {
        Expr::Ident(s) if s == state_param => Some(cur_state),
        Expr::Num(_) | Expr::UnOp { op: UnOp::Neg, .. } => expr.as_i64(),
        Expr::BinOp { op, left, right } => {
            let l = eval_const_state_expr(left, state_param, cur_state)?;
            let r = eval_const_state_expr(right, state_param, cur_state)?;
            match op {
                BinOp::Add => l.checked_add(r),
                BinOp::Sub => l.checked_sub(r),
                BinOp::Mul => l.checked_mul(r),
                _ => None,
            }
        }
        _ => None,
    }
}

fn trace_state_machine(
    fb: &FuncBody,
    call_args: &[Expr],
) -> Result<(Option<String>, Vec<Stmt>, Vec<Expr>), String> {
    let while_stmt = fb.body.iter().find_map(|s| match s {
        Stmt::While { cond, body } if matches!(cond.strip_parens(), Expr::Bool(true)) => Some(body),
        _ => None,
    });

    let Some(loop_body) = while_stmt else {
        // Non-state-machine straight-line handler fallback
        let mut linear = Vec::new();
        let mut ret_exprs = Vec::new();
        for s in &fb.body {
            match s {
                Stmt::Local { values, .. } if values.is_empty() => {}
                Stmt::Return(vs) => {
                    ret_exprs = vs.clone();
                    break;
                }
                other => linear.push(other.clone()),
            }
        }
        return Ok((None, linear, ret_exprs));
    };

    let root_if = loop_body.iter().find_map(|s| match s {
        Stmt::If { cond, .. } => Some(cond),
        _ => None,
    });
    let Some(root_cond) = root_if else {
        return Err("SMC handler while-loop missing dispatch if-tree".into());
    };
    let Some(state_param) = find_state_param_in_expr(root_cond, &fb.params) else {
        return Err("could not identify state parameter in SMC handler".into());
    };
    let Some(state_idx) = fb.params.iter().position(|p| p == &state_param) else {
        return Err(format!("state param '{}' not in param list", state_param));
    };
    let Some(mut cur_state) = call_args.get(state_idx).and_then(Expr::as_i64) else {
        return Err(format!(
            "call argument #{} for state param '{}' is not an integer literal",
            state_idx + 1,
            state_param
        ));
    };

    let mut linear: Vec<Stmt> = Vec::new();
    for _step in 0..256 {
        let mut cur_slice: &[Stmt] = loop_body.as_slice();
        let mut returned: Option<Vec<Expr>> = None;
        let mut transitioned = false;

        'walk: loop {
            for stmt in cur_slice {
                match stmt {
                    Stmt::If {
                        cond,
                        then_body,
                        elseifs,
                        else_body,
                    } => {
                        let taken = eval_state_cond(cond, &state_param, cur_state).ok_or_else(
                            || {
                                format!(
                                    "non-state branch condition inside SMC handler (state={})",
                                    cur_state
                                )
                            },
                        )?;
                        if taken {
                            cur_slice = then_body.as_slice();
                            continue 'walk;
                        }
                        let mut matched_elseif = false;
                        for (ec, eb) in elseifs {
                            let etaken = eval_state_cond(ec, &state_param, cur_state).ok_or_else(
                                || {
                                    format!(
                                        "non-state elseif condition inside SMC handler (state={})",
                                        cur_state
                                    )
                                },
                            )?;
                            if etaken {
                                cur_slice = eb.as_slice();
                                matched_elseif = true;
                                break;
                            }
                        }
                        if matched_elseif {
                            continue 'walk;
                        }
                        if let Some(eb) = else_body {
                            cur_slice = eb.as_slice();
                            continue 'walk;
                        }
                        break 'walk;
                    }
                    Stmt::Assign { targets, values }
                        if targets.len() == 1
                            && values.len() == 1
                            && targets[0].as_ident() == Some(state_param.as_str()) =>
                    {
                        let next_st = eval_const_state_expr(&values[0], &state_param, cur_state)
                            .ok_or_else(|| {
                                format!(
                                    "non-constant state update for '{}' at state={}",
                                    state_param, cur_state
                                )
                            })?;
                        cur_state = next_st;
                        transitioned = true;
                    }
                    Stmt::CompoundAssign { target, op, value }
                        if target.as_ident() == Some(state_param.as_str()) =>
                    {
                        let rhs = eval_const_state_expr(value, &state_param, cur_state)
                            .ok_or_else(|| {
                                format!(
                                    "non-constant compound state update for '{}' at state={}",
                                    state_param, cur_state
                                )
                            })?;
                        cur_state = match op {
                            CompoundOp::Add => cur_state.wrapping_add(rhs),
                            CompoundOp::Sub => cur_state.wrapping_sub(rhs),
                            _ => {
                                return Err(format!(
                                    "unsupported compound state op {:?}",
                                    op
                                ))
                            }
                        };
                        transitioned = true;
                    }
                    Stmt::Return(vs) => {
                        returned = Some(vs.clone());
                        break 'walk;
                    }
                    other => {
                        linear.push(other.clone());
                    }
                }
            }
            break 'walk;
        }

        if let Some(ret_exprs) = returned {
            return Ok((Some(state_param), linear, ret_exprs));
        }
        if !transitioned {
            return Err(format!(
                "SMC handler stopped without return or state transition (state={})",
                cur_state
            ));
        }
    }

    Err("SMC handler exceeded 256 state-machine steps".into())
}

fn compound_to_binop(op: CompoundOp) -> BinOp {
    match op {
        CompoundOp::Add => BinOp::Add,
        CompoundOp::Sub => BinOp::Sub,
        CompoundOp::Mul => BinOp::Mul,
        CompoundOp::Div => BinOp::Div,
        CompoundOp::FloorDiv => BinOp::FloorDiv,
        CompoundOp::Mod => BinOp::Mod,
        CompoundOp::Pow => BinOp::Pow,
        CompoundOp::Concat => BinOp::Concat,
    }
}

fn expr_uses_ident(expr: &Expr, ident: &str) -> bool {
    match expr {
        Expr::Ident(s) => s == ident,
        Expr::Paren(inner) | Expr::UnOp { expr: inner, .. } => expr_uses_ident(inner, ident),
        Expr::BinOp { left, right, .. } => {
            expr_uses_ident(left, ident) || expr_uses_ident(right, ident)
        }
        Expr::Index { base, key } => expr_uses_ident(base, ident) || expr_uses_ident(key, ident),
        Expr::Field { base, .. } => expr_uses_ident(base, ident),
        Expr::Call { func, args } => {
            expr_uses_ident(func, ident) || args.iter().any(|a| expr_uses_ident(a, ident))
        }
        Expr::MethodCall { base, args, .. } => {
            expr_uses_ident(base, ident) || args.iter().any(|a| expr_uses_ident(a, ident))
        }
        Expr::Table(fs) => fs.iter().any(|f| match f {
            TableField::KeyVal(k, v) => expr_uses_ident(k, ident) || expr_uses_ident(v, ident),
            TableField::NameVal(_, v) | TableField::ArrayVal(v) => expr_uses_ident(v, ident),
        }),
        Expr::IfExpr {
            cond,
            then_expr,
            elseifs,
            else_expr,
        } => {
            expr_uses_ident(cond, ident)
                || expr_uses_ident(then_expr, ident)
                || elseifs
                    .iter()
                    .any(|(c, e)| expr_uses_ident(c, ident) || expr_uses_ident(e, ident))
                || expr_uses_ident(else_expr, ident)
        }
        _ => false,
    }
}

fn expr_has_mem_or_call(expr: &Expr) -> bool {
    match expr {
        Expr::Index { .. } | Expr::Field { .. } | Expr::Call { .. } | Expr::MethodCall { .. } => {
            true
        }
        Expr::Paren(inner) | Expr::UnOp { expr: inner, .. } => expr_has_mem_or_call(inner),
        Expr::BinOp { left, right, .. } => {
            expr_has_mem_or_call(left) || expr_has_mem_or_call(right)
        }
        Expr::Table(fs) => fs.iter().any(|f| match f {
            TableField::KeyVal(k, v) => expr_has_mem_or_call(k) || expr_has_mem_or_call(v),
            TableField::NameVal(_, v) | TableField::ArrayVal(v) => expr_has_mem_or_call(v),
        }),
        _ => false,
    }
}

fn is_pure_atom(expr: &Expr) -> bool {
    matches!(
        expr.strip_parens(),
        Expr::Ident(_) | Expr::Num(_) | Expr::Str(_) | Expr::Bool(_) | Expr::Nil
    )
}

fn stmt_writes_ident(stmt: &Stmt, ident: &str) -> bool {
    match stmt {
        Stmt::Assign { targets, .. } => targets.iter().any(|t| t.as_ident() == Some(ident)),
        Stmt::CompoundAssign { target, .. } => target.as_ident() == Some(ident),
        _ => false,
    }
}

fn stmt_reads_ident(stmt: &Stmt, ident: &str) -> bool {
    match stmt {
        Stmt::Assign { targets, values } => {
            values.iter().any(|v| expr_uses_ident(v, ident))
                || targets.iter().any(|t| match t.strip_parens() {
                    Expr::Ident(_) => false,
                    Expr::Index { base, key } => {
                        expr_uses_ident(base, ident) || expr_uses_ident(key, ident)
                    }
                    Expr::Field { base, .. } => expr_uses_ident(base, ident),
                    other => expr_uses_ident(other, ident),
                })
        }
        Stmt::CompoundAssign { target, value, .. } => {
            expr_uses_ident(target, ident) || expr_uses_ident(value, ident)
        }
        Stmt::Call(e) => expr_uses_ident(e, ident),
        Stmt::Return(vs) => vs.iter().any(|v| expr_uses_ident(v, ident)),
        _ => true,
    }
}

fn var_read_later(var: &str, rem_stmts: &[Stmt], ret_exprs: &[Expr]) -> bool {
    for s in rem_stmts {
        if stmt_reads_ident(s, var) {
            return true;
        }
        // Unconditional plain overwrite `var = ...` kills liveness after its RHS was checked above.
        if let Stmt::Assign { targets, .. } = s {
            if targets.iter().any(|t| t.as_ident() == Some(var)) {
                return false;
            }
        }
    }
    ret_exprs.iter().any(|e| expr_uses_ident(e, var))
}

fn subst_expr(expr: &Expr, sym: &HashMap<String, Expr>) -> Expr {
    match expr {
        Expr::Ident(name) => sym
            .get(name)
            .cloned()
            .unwrap_or_else(|| Expr::Ident(name.clone())),
        Expr::Paren(inner) => subst_expr(inner, sym),
        Expr::UnOp { op, expr: inner } => Expr::UnOp {
            op: *op,
            expr: Box::new(subst_expr(inner, sym)),
        },
        Expr::BinOp { op, left, right } => Expr::BinOp {
            op: *op,
            left: Box::new(subst_expr(left, sym)),
            right: Box::new(subst_expr(right, sym)),
        },
        Expr::Index { base, key } => Expr::Index {
            base: Box::new(subst_expr(base, sym)),
            key: Box::new(subst_expr(key, sym)),
        },
        Expr::Field { base, field } => Expr::Field {
            base: Box::new(subst_expr(base, sym)),
            field: field.clone(),
        },
        Expr::Call { func, args } => Expr::Call {
            func: Box::new(subst_expr(func, sym)),
            args: args.iter().map(|a| subst_expr(a, sym)).collect(),
        },
        Expr::MethodCall { base, method, args } => Expr::MethodCall {
            base: Box::new(subst_expr(base, sym)),
            method: method.clone(),
            args: args.iter().map(|a| subst_expr(a, sym)).collect(),
        },
        Expr::Table(fs) => Expr::Table(
            fs.iter()
                .map(|f| match f {
                    TableField::KeyVal(k, v) => {
                        TableField::KeyVal(subst_expr(k, sym), subst_expr(v, sym))
                    }
                    TableField::NameVal(n, v) => TableField::NameVal(n.clone(), subst_expr(v, sym)),
                    TableField::ArrayVal(v) => TableField::ArrayVal(subst_expr(v, sym)),
                })
                .collect(),
        ),
        other => other.clone(),
    }
}

fn binop_prec(op: BinOp) -> (u8, bool) {
    // Returns (precedence, is_right_assoc)
    match op {
        BinOp::Or => (1, false),
        BinOp::And => (2, false),
        BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge | BinOp::Ne | BinOp::Eq => (3, false),
        BinOp::Concat => (4, true),
        BinOp::Add | BinOp::Sub => (5, false),
        BinOp::Mul | BinOp::Div | BinOp::FloorDiv | BinOp::Mod => (6, false),
        BinOp::Pow => (8, true),
    }
}

fn binop_str(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Div => "/",
        BinOp::FloorDiv => "//",
        BinOp::Mod => "%",
        BinOp::Pow => "^",
        BinOp::Concat => "..",
        BinOp::Eq => "==",
        BinOp::Ne => "~=",
        BinOp::Lt => "<",
        BinOp::Le => "<=",
        BinOp::Gt => ">",
        BinOp::Ge => ">=",
        BinOp::And => " and ",
        BinOp::Or => " or ",
    }
}

fn compound_op_str(op: CompoundOp) -> &'static str {
    match op {
        CompoundOp::Add => "+=",
        CompoundOp::Sub => "-=",
        CompoundOp::Mul => "*=",
        CompoundOp::Div => "/=",
        CompoundOp::FloorDiv => "//=",
        CompoundOp::Mod => "%=",
        CompoundOp::Pow => "^=",
        CompoundOp::Concat => "..=",
    }
}

fn format_luau_num(n: f64) -> String {
    if n.is_nan() {
        "(0/0)".into()
    } else if n.is_infinite() {
        if n.is_sign_negative() {
            "(-math.huge)".into()
        } else {
            "math.huge".into()
        }
    } else if n == 0.0 {
        if n.is_sign_negative() {
            "-0".into()
        } else {
            "0".into()
        }
    } else if n.fract() == 0.0 && n.abs() < 9_007_199_254_740_992.0 {
        format!("{}", n as i64)
    } else {
        format!("{}", n)
    }
}

fn emit_expr_prec(expr: &Expr, parent_prec: u8, is_right_child: bool, out: &mut String) {
    match expr {
        Expr::Paren(inner) => emit_expr_prec(inner, parent_prec, is_right_child, out),
        Expr::Nil => out.push_str("nil"),
        Expr::Bool(true) => out.push_str("true"),
        Expr::Bool(false) => out.push_str("false"),
        Expr::Num(n) => {
            let need_parens = *n < 0.0 && parent_prec > 7;
            if need_parens {
                out.push('(');
            }
            out.push_str(&format_luau_num(*n));
            if need_parens {
                out.push(')');
            }
        }
        Expr::Str(bs) => emit_luau_string(out, bs),
        Expr::Vararg => out.push_str("..."),
        Expr::Ident(s) => out.push_str(s),
        Expr::UnOp { op, expr: inner } => {
            let my_prec = 7u8;
            let need_parens = my_prec < parent_prec || (is_right_child && parent_prec == 8);
            if need_parens {
                out.push('(');
            }
            match op {
                UnOp::Not => out.push_str("not "),
                UnOp::Neg => out.push('-'),
                UnOp::Len => out.push('#'),
            }
            if matches!(op, UnOp::Neg)
                && (matches!(inner.strip_parens(), Expr::UnOp { op: UnOp::Neg, .. })
                    || matches!(inner.strip_parens(), Expr::Num(n) if *n < 0.0))
            {
                out.push('(');
                emit_expr_prec(inner, 0, false, out);
                out.push(')');
            } else {
                emit_expr_prec(inner, my_prec, true, out);
            }
            if need_parens {
                out.push(')');
            }
        }
        Expr::BinOp { op, left, right } => {
            let (my_prec, right_assoc) = binop_prec(*op);
            let need_parens = my_prec < parent_prec
                || (my_prec == parent_prec
                    && ((is_right_child && !right_assoc) || (!is_right_child && right_assoc)));
            if need_parens {
                out.push('(');
            }
            emit_expr_prec(left, my_prec, false, out);
            if matches!(op, BinOp::Concat)
                && matches!(left.strip_parens(), Expr::Num(_))
            {
                out.push(' ');
            }
            out.push_str(binop_str(*op));
            if matches!(op, BinOp::Sub)
                && (matches!(right.strip_parens(), Expr::UnOp { op: UnOp::Neg, .. })
                    || matches!(right.strip_parens(), Expr::Num(n) if *n < 0.0))
            {
                out.push(' ');
            }
            emit_expr_prec(right, my_prec, true, out);
            if need_parens {
                out.push(')');
            }
        }
        Expr::Index { base, key } => {
            emit_prefix_expr(base, out);
            out.push('[');
            emit_expr_prec(key, 0, false, out);
            out.push(']');
        }
        Expr::Field { base, field } => {
            emit_prefix_expr(base, out);
            out.push('.');
            out.push_str(field);
        }
        Expr::Call { func, args } => {
            emit_prefix_expr(func, out);
            out.push('(');
            for (idx, a) in args.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                emit_expr_prec(a, 0, false, out);
            }
            out.push(')');
        }
        Expr::MethodCall { base, method, args } => {
            emit_prefix_expr(base, out);
            out.push(':');
            out.push_str(method);
            out.push('(');
            for (idx, a) in args.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                emit_expr_prec(a, 0, false, out);
            }
            out.push(')');
        }
        Expr::Table(fs) => {
            out.push('{');
            for (idx, f) in fs.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                match f {
                    TableField::KeyVal(k, v) => {
                        out.push('[');
                        emit_expr_prec(k, 0, false, out);
                        out.push_str("]=");
                        emit_expr_prec(v, 0, false, out);
                    }
                    TableField::NameVal(n, v) => {
                        out.push_str(n);
                        out.push('=');
                        emit_expr_prec(v, 0, false, out);
                    }
                    TableField::ArrayVal(v) => emit_expr_prec(v, 0, false, out),
                }
            }
            out.push('}');
        }
        _ => out.push_str("nil"),
    }
}

fn emit_prefix_expr(expr: &Expr, out: &mut String) {
    match expr.strip_parens() {
        Expr::Ident(_) | Expr::Index { .. } | Expr::Field { .. } | Expr::Call { .. }
        | Expr::MethodCall { .. } => {
            emit_expr_prec(expr, 9, false, out);
        }
        _ => {
            out.push('(');
            emit_expr_prec(expr, 0, false, out);
            out.push(')');
        }
    }
}

fn emit_expr(expr: &Expr) -> String {
    let mut s = String::new();
    emit_expr_prec(expr, 0, false, &mut s);
    s
}

/// Unroll a single `[lhs =] alias[smc_key](args...)` call site into inline Luau statements.
fn unroll_smc_call(
    fb: &FuncBody,
    lhs_vars: &[String],
    call_args: &[Expr],
    call_idx: usize,
) -> Result<String, String> {
    let (state_param, linear_stmts, ret_exprs) = trace_state_machine(fb, call_args)?;

    // Determine safe in-place LHS aliases:
    // A parameter `p` is an in-place alias for `caller_var` iff:
    //  1) `call_args[p_idx]` is `Ident(caller_var)`
    //  2) `caller_var` appears once in `lhs_vars` at `lhs_pos`
    //  3) `ret_exprs[lhs_pos]` is `Ident(p)`
    //  4) No other parameter's call argument mentions `caller_var`
    //  5) `p` is written by at least one statement in `linear_stmts`
    let mut inplace_map: HashMap<String, String> = HashMap::new();
    for (p_idx, p_name) in fb.params.iter().enumerate() {
        if state_param.as_deref() == Some(p_name.as_str()) {
            continue;
        }
        let Some(caller_var) = call_args.get(p_idx).and_then(Expr::as_ident) else {
            continue;
        };
        let lhs_positions: Vec<usize> = lhs_vars
            .iter()
            .enumerate()
            .filter_map(|(li, lv)| if lv == caller_var { Some(li) } else { None })
            .collect();
        if lhs_positions.len() != 1 {
            continue;
        }
        let lhs_pos = lhs_positions[0];
        if ret_exprs.get(lhs_pos).and_then(Expr::as_ident) != Some(p_name.as_str()) {
            continue;
        }
        let other_uses_caller = call_args
            .iter()
            .enumerate()
            .any(|(j, a)| j != p_idx && expr_uses_ident(a, caller_var));
        if other_uses_caller {
            continue;
        }
        if linear_stmts.iter().any(|s| stmt_writes_ident(s, p_name)) {
            inplace_map.insert(p_name.clone(), caller_var.to_string());
        }
    }

    // Initialize symbolic bindings for all handler params and locals.
    let mut sym: HashMap<String, Expr> = HashMap::new();
    for (p_idx, p_name) in fb.params.iter().enumerate() {
        if state_param.as_deref() == Some(p_name.as_str()) {
            continue;
        }
        let arg = call_args.get(p_idx).cloned().unwrap_or(Expr::Nil);
        sym.insert(p_name.clone(), arg);
    }
    for s in &fb.body {
        if let Stmt::Local { names, values } = s {
            for (li, ln) in names.iter().enumerate() {
                let v = values
                    .get(li)
                    .map(|e| subst_expr(e, &sym))
                    .unwrap_or(Expr::Nil);
                sym.insert(ln.clone(), v);
            }
        }
    }

    let mut out_stmts: Vec<String> = Vec::new();
    let mut tmp_counter = 0usize;

    let materialize_if_needed = |rem_stmts: &[Stmt],
                                 skip_var: Option<&str>,
                                 written_scalar: Option<&str>,
                                 table_write: bool,
                                 sym: &mut HashMap<String, Expr>,
                                 out_stmts: &mut Vec<String>,
                                 tmp_counter: &mut usize| {
        let mut to_mat: Vec<String> = Vec::new();
        for (var, expr) in sym.iter() {
            if skip_var == Some(var.as_str()) {
                continue;
            }
            if inplace_map.contains_key(var) {
                continue;
            }
            let affected = written_scalar.map_or(false, |ws| expr_uses_ident(expr, ws))
                || (table_write && expr_has_mem_or_call(expr));
            if affected && var_read_later(var, rem_stmts, &ret_exprs) {
                to_mat.push(var.clone());
            }
        }
        to_mat.sort();
        for var in to_mat {
            if let Some(expr) = sym.get(&var).cloned() {
                let tname = format!("__smc_{}_{}", call_idx, *tmp_counter);
                *tmp_counter += 1;
                out_stmts.push(format!("local {}={}", tname, emit_expr(&expr)));
                sym.insert(var, Expr::Ident(tname));
            }
        }
    };

    for (si, stmt) in linear_stmts.iter().enumerate() {
        let rem = &linear_stmts[si + 1..];
        match stmt {
            Stmt::Assign { targets, values } if targets.len() == 1 && values.len() == 1 => {
                let rhs = subst_expr(&values[0], &sym);
                match targets[0].strip_parens() {
                    Expr::Ident(v) => {
                        if let Some(caller_var) = inplace_map.get(v).cloned() {
                            materialize_if_needed(
                                rem,
                                Some(v.as_str()),
                                Some(caller_var.as_str()),
                                false,
                                &mut sym,
                                &mut out_stmts,
                                &mut tmp_counter,
                            );
                            out_stmts.push(format!("{}={}", caller_var, emit_expr(&rhs)));
                            sym.insert(v.clone(), Expr::Ident(caller_var));
                        } else {
                            sym.insert(v.clone(), rhs);
                        }
                    }
                    Expr::Index { base, key } => {
                        let bs = subst_expr(base, &sym);
                        let ks = subst_expr(key, &sym);
                        materialize_if_needed(
                            rem,
                            None,
                            None,
                            true,
                            &mut sym,
                            &mut out_stmts,
                            &mut tmp_counter,
                        );
                        out_stmts.push(format!(
                            "{}[{}]={}",
                            emit_expr(&bs),
                            emit_expr(&ks),
                            emit_expr(&rhs)
                        ));
                    }
                    Expr::Field { base, field } => {
                        let bs = subst_expr(base, &sym);
                        materialize_if_needed(
                            rem,
                            None,
                            None,
                            true,
                            &mut sym,
                            &mut out_stmts,
                            &mut tmp_counter,
                        );
                        out_stmts.push(format!(
                            "{}.{}={}",
                            emit_expr(&bs),
                            field,
                            emit_expr(&rhs)
                        ));
                    }
                    _ => {
                        return Err(format!("unsupported assign target in SMC handler: {:?}", targets[0]));
                    }
                }
            }
            Stmt::CompoundAssign { target, op, value } => {
                let rhs = subst_expr(value, &sym);
                let binop = compound_to_binop(*op);
                match target.strip_parens() {
                    Expr::Ident(v) => {
                        let cur = sym
                            .get(v)
                            .cloned()
                            .unwrap_or_else(|| Expr::Ident(v.clone()));
                        let new_expr = Expr::BinOp {
                            op: binop,
                            left: Box::new(cur),
                            right: Box::new(rhs),
                        };
                        if let Some(caller_var) = inplace_map.get(v).cloned() {
                            materialize_if_needed(
                                rem,
                                Some(v.as_str()),
                                Some(caller_var.as_str()),
                                false,
                                &mut sym,
                                &mut out_stmts,
                                &mut tmp_counter,
                            );
                            out_stmts.push(format!("{}={}", caller_var, emit_expr(&new_expr)));
                            sym.insert(v.clone(), Expr::Ident(caller_var));
                        } else {
                            sym.insert(v.clone(), new_expr);
                        }
                    }
                    Expr::Index { base, key } => {
                        let bs = subst_expr(base, &sym);
                        let ks = subst_expr(key, &sym);
                        materialize_if_needed(
                            rem,
                            None,
                            None,
                            true,
                            &mut sym,
                            &mut out_stmts,
                            &mut tmp_counter,
                        );
                        if is_pure_atom(&bs) && is_pure_atom(&ks) {
                            let expanded = Expr::BinOp {
                                op: binop,
                                left: Box::new(Expr::Index {
                                    base: Box::new(bs.clone()),
                                    key: Box::new(ks.clone()),
                                }),
                                right: Box::new(rhs),
                            };
                            out_stmts.push(format!(
                                "{}[{}]={}",
                                emit_expr(&bs),
                                emit_expr(&ks),
                                emit_expr(&expanded)
                            ));
                        } else {
                            out_stmts.push(format!(
                                "{}[{}]{}{}",
                                emit_expr(&bs),
                                emit_expr(&ks),
                                compound_op_str(*op),
                                emit_expr(&rhs)
                            ));
                        }
                    }
                    Expr::Field { base, field } => {
                        let bs = subst_expr(base, &sym);
                        materialize_if_needed(
                            rem,
                            None,
                            None,
                            true,
                            &mut sym,
                            &mut out_stmts,
                            &mut tmp_counter,
                        );
                        if is_pure_atom(&bs) {
                            let expanded = Expr::BinOp {
                                op: binop,
                                left: Box::new(Expr::Field {
                                    base: Box::new(bs.clone()),
                                    field: field.clone(),
                                }),
                                right: Box::new(rhs),
                            };
                            out_stmts.push(format!(
                                "{}.{}={}",
                                emit_expr(&bs),
                                field,
                                emit_expr(&expanded)
                            ));
                        } else {
                            out_stmts.push(format!(
                                "{}.{}{}{}",
                                emit_expr(&bs),
                                field,
                                compound_op_str(*op),
                                emit_expr(&rhs)
                            ));
                        }
                    }
                    _ => {
                        return Err(format!(
                            "unsupported compound target in SMC handler: {:?}",
                            target
                        ));
                    }
                }
            }
            Stmt::Call(call_expr) => {
                let cs = subst_expr(call_expr, &sym);
                materialize_if_needed(
                    rem,
                    None,
                    None,
                    true,
                    &mut sym,
                    &mut out_stmts,
                    &mut tmp_counter,
                );
                out_stmts.push(emit_expr(&cs));
            }
            Stmt::Local { names, values } => {
                for (li, ln) in names.iter().enumerate() {
                    let v = values
                        .get(li)
                        .map(|e| subst_expr(e, &sym))
                        .unwrap_or(Expr::Nil);
                    sym.insert(ln.clone(), v);
                }
            }
            other => {
                return Err(format!(
                    "unsupported statement inside SMC handler trace: {:?}",
                    other
                ));
            }
        }
    }

    // Emit final return-value assignments for any LHS variables not already in place.
    let mut final_lhs: Vec<&str> = Vec::new();
    let mut final_rhs: Vec<String> = Vec::new();
    for (li, lv) in lhs_vars.iter().enumerate() {
        let rv = ret_exprs
            .get(li)
            .map(|e| subst_expr(e, &sym))
            .unwrap_or(Expr::Nil);
        if rv.as_ident() == Some(lv.as_str()) {
            continue;
        }
        final_lhs.push(lv.as_str());
        final_rhs.push(emit_expr(&rv));
    }
    if !final_lhs.is_empty() {
        out_stmts.push(format!("{}={}", final_lhs.join(","), final_rhs.join(",")));
    }

    if out_stmts.is_empty() {
        Ok("do end".into())
    } else {
        Ok(out_stmts.join(";"))
    }
}

/// Decode a Junkie v3 offloaded SMC handler table (if present) and inline all offloaded
/// `smc[k](...)` calls back into the Luraph v15.2 payload, returning clean standalone Luau.
///
/// Supports:
/// - Separate `handler_src` (Caesar-decoded `handler.lua` from Junkie `h` endpoint) + `payload_src` (`code.lua` from `u`)
/// - Already-combined `payload_src` (`handler.lua` prepended to `code.lua`) with `handler_src = None`
/// - Already-decoded handler tables (`handler_decoded_true.lua`)
/// - Plain non-SMC payloads (returned untouched with `had_smc = false`)
pub fn patch_junkie_smc(
    payload_src: &[u8],
    handler_src: Option<&[u8]>,
) -> Result<SmcPatchResult, String> {
    let tokens = Lexer::new(payload_src)
        .tokenize_all()
        .map_err(|e| format!("lex error: {}", e))?;

    let Some(hdr) = detect_smc_header(payload_src, &tokens) else {
        return Ok(SmcPatchResult {
            patched_source: payload_src.to_vec(),
            had_smc: false,
            handler_var: None,
            smc_var: None,
            handler_count: 0,
            aliases: Vec::new(),
            calls_patched: 0,
            decoded_handler_bytes: 0,
        });
    };

    let mut ev = Evaluator::new(80_000_000);
    let mut host = SmcPatchHost::new();

    // 1. Load initial handler table (`cQQtSIIq = { seed, ciphertext }` or already-decoded table).
    let effective_handler_bytes: &[u8] = if let Some(h) = handler_src {
        h
    } else if let Some((hs, he)) = hdr.inline_handler_span {
        &payload_src[hs..he]
    } else {
        return Err(
            "payload contains Junkie v3 SMC header but no handler source was provided or embedded"
                .into(),
        );
    };
    exec_luau_chunk(&mut ev, &mut host, effective_handler_bytes)
        .map_err(|e| format!("handler chunk exec failed: {}", e))?;

    let handler_var = hdr
        .handler_var_hint
        .clone()
        .or_else(|| host.written_globals.last().cloned())
        .ok_or_else(|| "could not identify Junkie SMC handler global variable".to_string())?;

    // 2. Decode handler table via line-1 decoder prelude if `H[2]` is still an encoded string.
    let needs_decode = matches!(
        host.globals.get(&handler_var),
        Some(Val::Table(t)) if matches!(t.borrow().raw_get_int(2), Val::Str(_))
    );
    let decoded_handler_src: Vec<u8> = if needs_decode {
        let Some((ds, de)) = hdr.decoder_span else {
            return Err("handler table is encoded but payload has no decoder prelude".into());
        };
        exec_luau_chunk(&mut ev, &mut host, &payload_src[ds..de])
            .map_err(|e| format!("SMC handler decoder prelude failed: {}", e))?;
        host.captured_loadstrings
            .iter()
            .rev()
            .find(|src| extract_handler_funcs(src).is_ok())
            .cloned()
            .ok_or_else(|| {
                "SMC handler decoder finished without emitting a parseable handler table".to_string()
            })?
    } else {
        effective_handler_bytes.to_vec()
    };

    let (_parsed_hvar, handler_fns) = extract_handler_funcs(&decoded_handler_src)?;

    // 3. Recover exact `smc_key -> handler_idx` mapping by executing `smc_init` with integer markers.
    let Some(Val::Table(h_tbl_rc)) = host.globals.get(&handler_var).cloned() else {
        return Err(format!(
            "decoded handler global '{}' is not a table",
            handler_var
        ));
    };
    let marker_id = ev.next_id();
    let mut marker_tbl = LuaTable::new(marker_id);
    {
        let orig = h_tbl_rc.borrow();
        let seed_val = orig.raw_get_int(0);
        if !matches!(seed_val, Val::Nil) {
            marker_tbl.raw_set_int(0, seed_val);
        }
    }
    for &idx in handler_fns.keys() {
        marker_tbl.raw_set_int(idx, Val::Num(idx as f64));
    }
    host.globals
        .insert(handler_var.clone(), Val::Table(Rc::new(RefCell::new(marker_tbl))));

    let mut init_probe = Vec::with_capacity(
        (hdr.smc_init_span.1 - hdr.smc_init_span.0) + hdr.smc_var.len() + 16,
    );
    init_probe.extend_from_slice(&payload_src[hdr.smc_init_span.0..hdr.smc_init_span.1]);
    init_probe.extend_from_slice(b"\nreturn ");
    init_probe.extend_from_slice(hdr.smc_var.as_bytes());
    let init_rets = exec_luau_chunk(&mut ev, &mut host, &init_probe)
        .map_err(|e| format!("SMC table init execution failed: {}", e))?;
    let Some(Val::Table(smc_tbl_rc)) = init_rets.first() else {
        return Err(format!("SMC init did not return table '{}'", hdr.smc_var));
    };

    let mut smc_key_to_fn: HashMap<i64, Rc<FuncBody>> = HashMap::new();
    {
        let st = smc_tbl_rc.borrow();
        for (i, v) in st.array.iter().enumerate() {
            if let Some(h_idx) = v.as_i64() {
                if let Some(fb) = handler_fns.get(&h_idx) {
                    smc_key_to_fn.insert((i + 1) as i64, fb.clone());
                }
            }
        }
        for (_, k, v) in &st.entries {
            if let (Some(sk), Some(h_idx)) = (k.as_i64(), v.as_i64()) {
                if let Some(fb) = handler_fns.get(&h_idx) {
                    smc_key_to_fn.insert(sk, fb.clone());
                }
            }
        }
    }
    if smc_key_to_fn.is_empty() {
        return Err("SMC table init mapped zero handler entries".into());
    }

    // 4. Find all aliases (`local A = smc;`) and call sites (`[lhs =] A[k](args...)`) in tail.
    let tail_src = &payload_src[hdr.tail_start_byte..];
    let (aliases, alias_decl_spans, calls) = find_aliases_and_calls(tail_src, &hdr.smc_var)?;

    // 5. Build non-overlapping byte-range edits (call replacements + alias decl removals).
    let mut edits: Vec<(usize, usize, String)> =
        Vec::with_capacity(calls.len() + alias_decl_spans.len());
    for (ci, call) in calls.iter().enumerate() {
        let Some(fb) = smc_key_to_fn.get(&call.smc_key) else {
            return Err(format!(
                "missing SMC handler for {}[{}] at tail byte {}",
                call.alias_name, call.smc_key, call.start_byte
            ));
        };
        let args_chunk_src = format!("return {}", call.args_src);
        let args_chunk = parse(args_chunk_src.as_bytes()).map_err(|e| {
            format!(
                "failed to parse args for {}[{}] ({}): {}",
                call.alias_name, call.smc_key, call.args_src, e
            )
        })?;
        let call_args = match args_chunk.stmts.first() {
            Some(Stmt::Return(vs)) => vs.clone(),
            _ => Vec::new(),
        };
        let repl = unroll_smc_call(fb, &call.lhs_vars, &call_args, ci).map_err(|e| {
            format!(
                "failed to unroll {}[{}]({}): {}",
                call.alias_name, call.smc_key, call.args_src, e
            )
        })?;
        edits.push((call.start_byte, call.end_byte, repl));
    }
    for (ds, de) in alias_decl_spans {
        edits.push((ds, de, String::new()));
    }

    edits.sort_by_key(|(s, e, _)| (*s, *e));
    for w in edits.windows(2) {
        if w[0].1 > w[1].0 {
            return Err(format!(
                "overlapping SMC patch edits at bytes {}..{} and {}..{}",
                w[0].0, w[0].1, w[1].0, w[1].1
            ));
        }
    }

    let mut out = Vec::with_capacity(tail_src.len() + calls.len() * 32);
    let mut cursor = 0usize;
    for (s, e, repl) in edits {
        if s > cursor {
            out.extend_from_slice(&tail_src[cursor..s]);
        }
        out.extend_from_slice(repl.as_bytes());
        cursor = e;
    }
    if cursor < tail_src.len() {
        out.extend_from_slice(&tail_src[cursor..]);
    }

    // Trim leading whitespace/newlines left between header and Luraph VM tail.
    let trim_start = out
        .iter()
        .position(|b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
        .unwrap_or(0);
    if trim_start > 0 {
        out.drain(..trim_start);
    }

    // Verify patched Luau parses cleanly!
    parse(&out).map_err(|e| format!("SMC-patched output failed Luau reparse: {}", e))?;

    Ok(SmcPatchResult {
        patched_source: out,
        had_smc: true,
        handler_var: Some(handler_var),
        smc_var: Some(hdr.smc_var),
        handler_count: smc_key_to_fn.len(),
        aliases,
        calls_patched: calls.len(),
        decoded_handler_bytes: decoded_handler_src.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smc_patch_unrolls_stack_register_and_bit_handlers_generically() {
        let handler = br#"
MY_H = {
    [0] = 100,
    function(st, val, tbl, sp)
        local tmp
        while true do
            if st < 50 then
                tmp = tbl[sp]
                tbl[sp] = tmp + val
                return val, sp
            else
                val = tbl[sp]
                sp -= 1
                st = 10
            end
        end
    end,
    function(a, b, st, c, d)
        while true do
            if st >= 200 then
                d[a[b]] = not d[c[b]]
                return
            end
        end
    end,
    function(st, pc, col1, key, sp, stack, col2, bx, ba)
        local x, y
        while true do
            if st >= 500 then
                sp += 1
                st = 300
            elseif st >= 200 then
                x = col1[pc]
                y = ba(bx(87, col2[pc], key), 127)
                st = 100
            else
                stack[sp] = bx(x, y)
                return sp
            end
        end
    end
}
"#;
        let payload = br#"
local smc = {}
do
    local il, L = MY_H, { 11, 22, 33 }
    MY_H = nil
    local s = il[0]
    for i = 1, #L do
        s = (s * 3 + 7) % 256
        smc[bit32.bxor(L[i], s)] = il[i]
    end
end
local function vm()
    local kpz = smc
    local ckV = smc
    local t, Q, C = { 10, 20 }, 2, 0
    C, Q = kpz[62](99, C, t, Q)
    ckV[103](O, pc, 250, src, regs)
    Q = kpz[152](800, pc, col1, u, Q, t, col2, bxor, band)
    return t, Q, C
end
"#;
        // Verify exact shuffle keys:
        // i=1: s = (100*3+7)%256 = 51; bxor(11, 51) = 56 -> let's compute them cleanly
        let s1 = (100 * 3 + 7) % 256;
        let k1 = 11 ^ s1;
        let s2 = (s1 * 3 + 7) % 256;
        let k2 = 22 ^ s2;
        let s3 = (s2 * 3 + 7) % 256;
        let k3 = 33 ^ s3;
        let payload_str = String::from_utf8_lossy(payload)
            .replace("kpz[62]", &format!("kpz[{}]", k1))
            .replace("ckV[103]", &format!("ckV[{}]", k2))
            .replace("kpz[152]", &format!("kpz[{}]", k3));

        let res = patch_junkie_smc(payload_str.as_bytes(), Some(handler))
            .expect("patch_junkie_smc should succeed");
        assert!(res.had_smc);
        assert_eq!(res.handler_count, 3);
        assert_eq!(res.calls_patched, 3);
        let out = String::from_utf8(res.patched_source).expect("utf8");
        assert!(!out.contains("smc"), "smc leaked:\n{}", out);
        assert!(!out.contains("kpz"), "kpz leaked:\n{}", out);
        assert!(!out.contains("ckV"), "ckV leaked:\n{}", out);
        assert!(out.contains("C=t[Q];Q=Q-1;t[Q]=t[Q]+C"), "stack add:\n{}", out);
        assert!(out.contains("regs[O[pc]]=not regs[src[pc]]"), "reg not:\n{}", out);
        assert!(
            out.contains("Q=Q+1;t[Q]=bxor(col1[pc],band(bxor(87,col2[pc],u),127))"),
            "bit push:\n{}",
            out
        );
    }

    #[test]
    fn smc_patch_passes_through_non_smc_scripts() {
        let plain = b"local x = 1 + 2\nreturn x\n";
        let res = patch_junkie_smc(plain, None).expect("passthrough");
        assert!(!res.had_smc);
        assert_eq!(res.calls_patched, 0);
        assert_eq!(res.patched_source, plain);
    }

    #[test]
    fn smc_patch_handles_combined_inline_handler_and_gsub_adjacent_matches() {
        // Verify `string.gsub` handles adjacent non-empty matches (`"....."`) and zero-length
        // suppression (`"a*"`), matching Lua/Luau `str_gsub`.
        let mut ev = Evaluator::new(100_000);
        let mut host = SmcPatchHost::new();
        let rets = exec_luau_chunk(
            &mut ev,
            &mut host,
            br#"
local a = string.gsub("1234567890", ".....", function(s) return "[" .. s .. "]" end)
local b = string.gsub("ab", "a*", "X")
return a, b
"#,
        )
        .expect("gsub eval");
        assert!(matches!(&rets[0], Val::Str(s) if s.as_slice() == b"[12345][67890]"));
        assert!(matches!(&rets[1], Val::Str(s) if s.as_slice() == b"XbX"));

        // Verify combined single-file mode (inline handler + decoder + smc init, handler_src=None)
        let s1 = (42 * 5 + 3) % 256;
        let k1 = 99 ^ s1;
        let combined = format!(
            r#"
H_COMB = {{
    "key",
    "H_COMB = {{ [0] = 42, function(st, v, tbl, sp) local x while true do if st < 10 then x = tbl[sp]; tbl[sp] = x - v; return v, sp else v = tbl[sp]; sp -= 1; st = 5 end end end }}"
}}
do
    local t = H_COMB
    if type(t[2]) == "string" then
        getfenv()["loadstring"](t[2])()
    end
end
local smc = {{}}
do
    local il, L = H_COMB, {{ 99 }}
    H_COMB = nil
    local s = il[0]
    for i = 1, #L do
        s = (s * 5 + 3) % 256
        smc[bit32.bxor(L[i], s)] = il[i]
    end
end
local function run(t, Q, C)
    local ali = smc
    C, Q = ali[{k1}](20, C, t, Q)
    return C, Q
end
"#
        );
        let res = patch_junkie_smc(combined.as_bytes(), None).expect("combined smc patch");
        assert!(res.had_smc);
        assert_eq!(res.handler_count, 1);
        assert_eq!(res.calls_patched, 1);
        let out = String::from_utf8(res.patched_source).expect("utf8");
        assert!(out.contains("C=t[Q];Q=Q-1;t[Q]=t[Q]-C"), "unexpected:\n{}", out);
        assert!(!out.contains("H_COMB"));
        assert!(!out.contains("ali"));
    }
}
