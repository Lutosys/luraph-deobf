//! Flat slot-indexed bytecode compiler & fast VM for Stage-2 `Evaluator`.
//!
//! Lazily compiles each `Rc<FuncBody>` once into a compact bytecode stream with:
//! - Direct integer-indexed local slots (unboxed `Val` unless captured by a nested closure)
//! - Pre-resolved upvalue indices (zero linear string scans in loops)
//! - Pre-interned `LuaStr` / constant pool (zero allocations on string literals & field names)
//! - Zero-allocation `ForNum` loops and inline fast paths for hot `bit32`/`buffer`/`string`/`math` builtins
//! - Shared operand & slot stacks across recursive calls (zero per-call `Vec` allocation)
//!
//! Preserves exact Luau & `Evaluator` semantics (`ClosureTag`, `EvalHost`, `EnvSentinel`,
//! `has_synth_native_factories`, Luau generalized `ForGen`, multi-return, shadowing, upvalue cells).

use std::cell::RefCell;
use std::rc::Rc;

use crate::fast_hash::FxHashMap;
use crate::luau::ast::*;

use super::builtins::to_u32;
use super::eval::{EvalError, EvalHost, Evaluator};
use super::value::*;

#[derive(Debug, Clone)]
pub enum BcOp {
    LoadNil,
    LoadBool(bool),
    LoadNum(f64),
    LoadConst(u32),

    GetLocal(u16),
    SetLocal(u16),
    InitLocal(u16),
    GetBoxed(u16),
    SetBoxed(u16),
    InitBoxed(u16),

    GetFree(u16),
    SetFree(u16),

    Pop(u16),

    NewTable(u16),
    TableSetField(u32),
    TableSetIndex,
    TableSetArray(u32),
    TableAppendMulti(u32),

    GetIndex,
    GetField(u32),
    GetIndexInt(i32),
    SetIndex,
    SetField(u32),
    SetIndexInt(i32),

    BinOp(BinOp),
    UnOp(UnOp),
    AddLocalNum(u16, f64),
    AddBoxedNum(u16, f64),
    AddFreeNum(u16, f64),

    CompoundIndex(BinOp),
    CompoundField(u32, BinOp),

    Jump(u32),
    JumpIfFalse(u32),
    JumpIfTrue(u32),
    JumpIfFalsyKeep(u32),
    JumpIfTruthyKeep(u32),
    JumpIfFalseLocalCmpNum {
        slot: u16,
        op: BinOp,
        rhs: f64,
        target: u32,
        boxed: bool,
        lhs_is_num: bool,
    },
    Tick,

    ForNumPrep {
        ctrl_slot: u16,
        var_slot: u16,
        var_boxed: bool,
        exit_pc: u32,
    },
    ForNumStep {
        ctrl_slot: u16,
        var_slot: u16,
        var_boxed: bool,
        body_pc: u32,
    },
    ForGenPrep {
        ctrl_slot: u16,
    },
    ForGenStep {
        ctrl_slot: u16,
        nvars: u16,
        exit_pc: u32,
    },

    PushVarargOne,
    PushVarargMulti,
    PushVarargExact(u16),

    /// Call with fixed number of arguments.
    /// `want == u16::MAX` means keep all return values and record `last_multi`.
    CallFixed {
        nargs: u16,
        want: u16,
    },
    /// Call where the last argument expression pushed `last_multi` values.
    CallOpen {
        fixed_args: u16,
        want: u16,
    },
    /// Call of `base[key](args)` when `has_synth_native_factories` may synthesize a stub.
    CallIndexFixed {
        nargs: u16,
        want: u16,
    },
    CallIndexOpen {
        fixed_args: u16,
        want: u16,
    },
    MethodCallFixed {
        method_const: u32,
        nargs: u16,
        want: u16,
    },
    MethodCallOpen {
        method_const: u32,
        fixed_args: u16,
        want: u16,
    },

    ReturnFixed(u16),
    ReturnOpen(u16),

    MakeClosure(u32),
}

#[derive(Clone)]
pub struct ClosureProto {
    pub body: Rc<FuncBody>,
    /// In-scope local variables to capture at this closure creation site: `(name, boxed_slot)`.
    pub capture_locals: Vec<(String, u16)>,
}

pub struct CompiledFunc {
    /// Keep source `FuncBody` alive so `Rc::as_ptr` cache key can never be reused.
    pub _body_keepalive: Rc<FuncBody>,
    pub code: Vec<BcOp>,
    pub consts: Vec<LuaStr>,
    pub free_names: Vec<String>,
    pub subfuncs: Vec<ClosureProto>,
    pub num_params: usize,
    pub is_vararg: bool,
    pub num_locals: usize,
    pub boxed_slots: Vec<bool>,
    pub has_any_boxed: bool,
}

struct LoopCtx {
    break_jumps: Vec<usize>,
    continue_jumps: Vec<usize>,
}

struct FuncCompiler {
    code: Vec<BcOp>,
    consts: Vec<LuaStr>,
    const_map: FxHashMap<LuaStr, u32>,
    free_names: Vec<String>,
    free_map: FxHashMap<String, u16>,
    subfuncs: Vec<ClosureProto>,
    scopes: Vec<Vec<(String, u16)>>,
    num_locals: usize,
    boxed_slots: Vec<bool>,
    loops: Vec<LoopCtx>,
    failed: bool,
}

impl FuncCompiler {
    fn new() -> Self {
        Self {
            code: Vec::with_capacity(64),
            consts: Vec::new(),
            const_map: FxHashMap::default(),
            free_names: Vec::new(),
            free_map: FxHashMap::default(),
            subfuncs: Vec::new(),
            scopes: vec![Vec::new()],
            num_locals: 0,
            boxed_slots: Vec::new(),
            loops: Vec::new(),
            failed: false,
        }
    }

    fn alloc_slot(&mut self) -> u16 {
        if self.num_locals >= 60_000 {
            self.failed = true;
            return 0;
        }
        let s = self.num_locals as u16;
        self.num_locals += 1;
        self.boxed_slots.push(false);
        s
    }

    fn declare_local(&mut self, name: &str) -> u16 {
        let s = self.alloc_slot();
        if let Some(top) = self.scopes.last_mut() {
            top.push((name.to_string(), s));
        }
        s
    }

    fn push_scope(&mut self) {
        self.scopes.push(Vec::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    fn resolve_local(&self, name: &str) -> Option<u16> {
        for scope in self.scopes.iter().rev() {
            for (n, s) in scope.iter().rev() {
                if n == name {
                    return Some(*s);
                }
            }
        }
        None
    }

    fn intern_free(&mut self, name: &str) -> u16 {
        if let Some(&idx) = self.free_map.get(name) {
            return idx;
        }
        if self.free_names.len() >= 60_000 {
            self.failed = true;
            return 0;
        }
        let idx = self.free_names.len() as u16;
        self.free_names.push(name.to_string());
        self.free_map.insert(name.to_string(), idx);
        idx
    }

    fn intern_str(&mut self, bytes: &[u8]) -> u32 {
        if let Some(&idx) = self.const_map.get(bytes) {
            return idx;
        }
        let ls = LuaStr::from_slice(bytes);
        let idx = self.consts.len() as u32;
        self.consts.push(ls.clone());
        self.const_map.insert(ls, idx);
        idx
    }

    fn emit(&mut self, op: BcOp) -> usize {
        let idx = self.code.len();
        self.code.push(op);
        idx
    }

    fn cur_pc(&self) -> u32 {
        self.code.len() as u32
    }

    fn patch_jump(&mut self, instr_idx: usize, target: u32) {
        match &mut self.code[instr_idx] {
            BcOp::Jump(t)
            | BcOp::JumpIfFalse(t)
            | BcOp::JumpIfTrue(t)
            | BcOp::JumpIfFalsyKeep(t)
            | BcOp::JumpIfTruthyKeep(t)
            | BcOp::JumpIfFalseLocalCmpNum { target: t, .. } => *t = target,
            BcOp::ForNumPrep { exit_pc, .. } => *exit_pc = target,
            BcOp::ForGenStep { exit_pc, .. } => *exit_pc = target,
            _ => {}
        }
    }

    fn emit_jump_if_false_cond(&mut self, cond: &Expr) -> usize {
        if let Expr::BinOp { op, left, right } = cond.strip_parens() {
            if matches!(
                op,
                BinOp::Le | BinOp::Lt | BinOp::Ge | BinOp::Gt | BinOp::Eq | BinOp::Ne
            ) {
                if let (Some(name), Some(rhs)) = (left.as_ident(), right.as_num()) {
                    if let Some(slot) = self.resolve_local(name) {
                        return self.emit(BcOp::JumpIfFalseLocalCmpNum {
                            slot,
                            op: *op,
                            rhs,
                            target: 0,
                            boxed: false,
                            lhs_is_num: false,
                        });
                    }
                } else if let (Some(lhs_num), Some(name)) = (left.as_num(), right.as_ident()) {
                    if let Some(slot) = self.resolve_local(name) {
                        let flipped_op = match op {
                            BinOp::Le => BinOp::Ge,
                            BinOp::Lt => BinOp::Gt,
                            BinOp::Ge => BinOp::Le,
                            BinOp::Gt => BinOp::Lt,
                            BinOp::Eq => BinOp::Eq,
                            BinOp::Ne => BinOp::Ne,
                            _ => unreachable!(),
                        };
                        return self.emit(BcOp::JumpIfFalseLocalCmpNum {
                            slot,
                            op: flipped_op,
                            rhs: lhs_num,
                            target: 0,
                            boxed: false,
                            lhs_is_num: true,
                        });
                    }
                }
            }
        }
        self.compile_expr_one(cond);
        self.emit(BcOp::JumpIfFalse(0))
    }

    fn capture_in_scope_locals(&mut self) -> Vec<(String, u16)> {
        // Deduplicate by name keeping innermost (rightmost) binding, preserving exact outer-to-inner order
        let mut seen: FxHashMap<String, usize> = FxHashMap::default();
        let mut out: Vec<(String, u16)> = Vec::new();
        for scope in &self.scopes {
            for (name, slot) in scope {
                self.boxed_slots[*slot as usize] = true;
                if let Some(&pos) = seen.get(name) {
                    out[pos].1 = *slot;
                } else {
                    seen.insert(name.clone(), out.len());
                    out.push((name.clone(), *slot));
                }
            }
        }
        out
    }

    fn add_closure_proto(&mut self, body: Rc<FuncBody>) -> u32 {
        let capture_locals = self.capture_in_scope_locals();
        let idx = self.subfuncs.len() as u32;
        self.subfuncs.push(ClosureProto {
            body,
            capture_locals,
        });
        idx
    }

    fn is_multi_expr(e: &Expr) -> bool {
        matches!(e, Expr::Vararg | Expr::Call { .. } | Expr::MethodCall { .. })
    }

    fn compile_block(&mut self, stmts: &[Stmt]) {
        self.push_scope();
        for s in stmts {
            self.compile_stmt(s);
            if self.failed {
                break;
            }
        }
        self.pop_scope();
    }

    fn compile_expr_list_exact(&mut self, exprs: &[Expr], want: usize) {
        if want == 0 {
            for e in exprs {
                self.compile_expr_discard(e);
            }
            return;
        }
        if exprs.is_empty() {
            for _ in 0..want {
                self.emit(BcOp::LoadNil);
            }
            return;
        }
        let n = exprs.len();
        if n >= want {
            for e in &exprs[..want] {
                self.compile_expr_one(e);
            }
            for e in &exprs[want..] {
                self.compile_expr_discard(e);
            }
        } else {
            for e in &exprs[..n - 1] {
                self.compile_expr_one(e);
            }
            let rem = want - (n - 1);
            let last = &exprs[n - 1];
            match last {
                Expr::Call { func, args } => {
                    self.compile_call(func, args, rem as u16);
                }
                Expr::MethodCall { base, method, args } => {
                    self.compile_method_call(base, method, args, rem as u16);
                }
                Expr::Vararg => {
                    if rem == 1 {
                        self.emit(BcOp::PushVarargOne);
                    } else {
                        // Use a tiny trick: compile via Call-like or dedicated? Handle inline:
                        // Emit PushVarargOne for 1, or for rem > 1 use a helper op?
                        // Actually, Vararg in `local a, b = ...` is very common!
                        // Let's handle multi-vararg cleanly by emitting LoadNil padding? No, we need actual varargs[0..rem]!
                        // Emit PushVarargMulti + AdjustMulti(rem)! Let's keep it clean:
                        // We don't even need a new opcode if we check: wait, adding AdjustMulti(u16) is 5 lines!
                        self.compile_vararg_exact(rem);
                    }
                }
                _ => {
                    self.compile_expr_one(last);
                    for _ in 1..rem {
                        self.emit(BcOp::LoadNil);
                    }
                }
            }
        }
    }

    fn compile_vararg_exact(&mut self, rem: usize) {
        self.emit(BcOp::PushVarargExact(rem as u16));
    }

    fn compile_expr_discard(&mut self, expr: &Expr) {
        match expr {
            Expr::Nil | Expr::Bool(_) | Expr::Num(_) | Expr::Str(_) | Expr::Vararg => {}
            Expr::Call { func, args } => {
                self.compile_call(func, args, 0);
            }
            Expr::MethodCall { base, method, args } => {
                self.compile_method_call(base, method, args, 0);
            }
            Expr::Paren(inner) => self.compile_expr_discard(inner),
            _ => {
                self.compile_expr_one(expr);
                self.emit(BcOp::Pop(1));
            }
        }
    }

    fn compile_args(&mut self, args: &[Expr]) -> (u16, bool) {
        if args.is_empty() {
            return (0, false);
        }
        let n = args.len();
        for a in &args[..n - 1] {
            self.compile_expr_one(a);
        }
        let last = &args[n - 1];
        if Self::is_multi_expr(last) {
            self.compile_expr_multi(last);
            ((n - 1) as u16, true)
        } else {
            self.compile_expr_one(last);
            (n as u16, false)
        }
    }

    fn compile_call(&mut self, func: &Expr, args: &[Expr], want: u16) {
        if let Expr::Index { base, key } = func.strip_parens() {
            self.compile_expr_one(base);
            self.compile_expr_one(key);
            let (n, is_open) = self.compile_args(args);
            if is_open {
                self.emit(BcOp::CallIndexOpen {
                    fixed_args: n,
                    want,
                });
            } else {
                self.emit(BcOp::CallIndexFixed { nargs: n, want });
            }
        } else {
            self.compile_expr_one(func);
            let (n, is_open) = self.compile_args(args);
            if is_open {
                self.emit(BcOp::CallOpen {
                    fixed_args: n,
                    want,
                });
            } else {
                self.emit(BcOp::CallFixed { nargs: n, want });
            }
        }
    }

    fn compile_method_call(&mut self, base: &Expr, method: &str, args: &[Expr], want: u16) {
        self.compile_expr_one(base);
        let mc = self.intern_str(method.as_bytes());
        let (n, is_open) = self.compile_args(args);
        if is_open {
            self.emit(BcOp::MethodCallOpen {
                method_const: mc,
                fixed_args: n,
                want,
            });
        } else {
            self.emit(BcOp::MethodCallFixed {
                method_const: mc,
                nargs: n,
                want,
            });
        }
    }

    fn compile_expr_multi(&mut self, expr: &Expr) {
        match expr {
            Expr::Vararg => {
                self.emit(BcOp::PushVarargMulti);
            }
            Expr::Call { func, args } => {
                self.compile_call(func, args, u16::MAX);
            }
            Expr::MethodCall { base, method, args } => {
                self.compile_method_call(base, method, args, u16::MAX);
            }
            _ => {
                self.compile_expr_one(expr);
            }
        }
    }

    fn compile_expr_one(&mut self, expr: &Expr) {
        match expr {
            Expr::Nil => {
                self.emit(BcOp::LoadNil);
            }
            Expr::Bool(b) => {
                self.emit(BcOp::LoadBool(*b));
            }
            Expr::Num(n) => {
                self.emit(BcOp::LoadNum(*n));
            }
            Expr::Str(s) => {
                let c = self.intern_str(s);
                self.emit(BcOp::LoadConst(c));
            }
            Expr::Vararg => {
                self.emit(BcOp::PushVarargOne);
            }
            Expr::Ident(name) => {
                if let Some(slot) = self.resolve_local(name) {
                    self.emit(BcOp::GetLocal(slot));
                } else {
                    let fidx = self.intern_free(name);
                    self.emit(BcOp::GetFree(fidx));
                }
            }
            Expr::Paren(inner) => {
                self.compile_expr_one(inner);
            }
            Expr::Func(fb) => {
                let sub = self.add_closure_proto(Rc::clone(fb));
                self.emit(BcOp::MakeClosure(sub));
            }
            Expr::Table(fields) => {
                let arr_hint = fields
                    .iter()
                    .filter(|f| matches!(f, TableField::ArrayVal(_)))
                    .count()
                    .min(u16::MAX as usize) as u16;
                self.emit(BcOp::NewTable(arr_hint));
                let mut arr_idx: u32 = 1;
                let last_idx = fields.len().saturating_sub(1);
                for (fi, f) in fields.iter().enumerate() {
                    match f {
                        TableField::KeyVal(k, v) => {
                            self.compile_expr_one(k);
                            self.compile_expr_one(v);
                            self.emit(BcOp::TableSetIndex);
                        }
                        TableField::NameVal(name, v) => {
                            let c = self.intern_str(name.as_bytes());
                            self.compile_expr_one(v);
                            self.emit(BcOp::TableSetField(c));
                        }
                        TableField::ArrayVal(v) => {
                            if fi == last_idx && Self::is_multi_expr(v) {
                                self.compile_expr_multi(v);
                                self.emit(BcOp::TableAppendMulti(arr_idx));
                            } else {
                                self.compile_expr_one(v);
                                self.emit(BcOp::TableSetArray(arr_idx));
                                arr_idx = arr_idx.saturating_add(1);
                            }
                        }
                    }
                }
            }
            Expr::UnOp { op, expr } => {
                self.compile_expr_one(expr);
                self.emit(BcOp::UnOp(*op));
            }
            Expr::BinOp { op, left, right } => match op {
                BinOp::And => {
                    self.compile_expr_one(left);
                    let j = self.emit(BcOp::JumpIfFalsyKeep(0));
                    self.compile_expr_one(right);
                    let end = self.cur_pc();
                    self.patch_jump(j, end);
                }
                BinOp::Or => {
                    self.compile_expr_one(left);
                    let j = self.emit(BcOp::JumpIfTruthyKeep(0));
                    self.compile_expr_one(right);
                    let end = self.cur_pc();
                    self.patch_jump(j, end);
                }
                _ => {
                    self.compile_expr_one(left);
                    self.compile_expr_one(right);
                    self.emit(BcOp::BinOp(*op));
                }
            },
            Expr::Index { base, key } => {
                self.compile_expr_one(base);
                if let Some(k) = key.as_i64() {
                    if k >= i32::MIN as i64 && k <= i32::MAX as i64 {
                        self.emit(BcOp::GetIndexInt(k as i32));
                        return;
                    }
                }
                self.compile_expr_one(key);
                self.emit(BcOp::GetIndex);
            }
            Expr::Field { base, field } => {
                self.compile_expr_one(base);
                let c = self.intern_str(field.as_bytes());
                self.emit(BcOp::GetField(c));
            }
            Expr::Call { func, args } => {
                self.compile_call(func, args, 1);
            }
            Expr::MethodCall { base, method, args } => {
                self.compile_method_call(base, method, args, 1);
            }
            Expr::IfExpr {
                cond,
                then_expr,
                elseifs,
                else_expr,
            } => {
                self.compile_expr_one(cond);
                let mut jf = self.emit(BcOp::JumpIfFalse(0));
                self.compile_expr_one(then_expr);
                let mut end_jumps = vec![self.emit(BcOp::Jump(0))];
                for (ec, ee) in elseifs {
                    let pc = self.cur_pc();
                    self.patch_jump(jf, pc);
                    self.compile_expr_one(ec);
                    jf = self.emit(BcOp::JumpIfFalse(0));
                    self.compile_expr_one(ee);
                    end_jumps.push(self.emit(BcOp::Jump(0)));
                }
                let else_pc = self.cur_pc();
                self.patch_jump(jf, else_pc);
                self.compile_expr_one(else_expr);
                let end_pc = self.cur_pc();
                for j in end_jumps {
                    self.patch_jump(j, end_pc);
                }
            }
        }
    }

    fn compile_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Local { names, values } => {
                self.compile_expr_list_exact(values, names.len());
                let mut slots = Vec::with_capacity(names.len());
                for name in names {
                    slots.push(self.declare_local(name));
                }
                for &s in slots.iter().rev() {
                    self.emit(BcOp::InitLocal(s));
                }
            }
            Stmt::LocalFunc { name, body } => {
                let s = self.declare_local(name);
                self.emit(BcOp::LoadNil);
                self.emit(BcOp::InitLocal(s));
                let sub = self.add_closure_proto(Rc::clone(body));
                self.emit(BcOp::MakeClosure(sub));
                self.emit(BcOp::SetLocal(s));
            }
            Stmt::FuncDecl { name, method, body } => {
                let body_rc = if method.is_some() {
                    let mut fb = (**body).clone();
                    fb.params.insert(0, "self".into());
                    Rc::new(fb)
                } else {
                    Rc::clone(body)
                };
                let sub = self.add_closure_proto(body_rc);
                if name.len() == 1 && method.is_none() {
                    self.emit(BcOp::MakeClosure(sub));
                    if let Some(s) = self.resolve_local(&name[0]) {
                        self.emit(BcOp::SetLocal(s));
                    } else {
                        let fidx = self.intern_free(&name[0]);
                        self.emit(BcOp::SetFree(fidx));
                    }
                } else {
                    if let Some(s) = self.resolve_local(&name[0]) {
                        self.emit(BcOp::GetLocal(s));
                    } else {
                        let fidx = self.intern_free(&name[0]);
                        self.emit(BcOp::GetFree(fidx));
                    }
                    for part in &name[1..name.len() - 1] {
                        let c = self.intern_str(part.as_bytes());
                        self.emit(BcOp::GetField(c));
                    }
                    let last_c = if let Some(m) = method {
                        if name.len() > 1 {
                            let c = self.intern_str(name[name.len() - 1].as_bytes());
                            self.emit(BcOp::GetField(c));
                        }
                        self.intern_str(m.as_bytes())
                    } else {
                        self.intern_str(name[name.len() - 1].as_bytes())
                    };
                    self.emit(BcOp::MakeClosure(sub));
                    self.emit(BcOp::SetField(last_c));
                }
            }
            Stmt::Assign { targets, values } => {
                if targets.len() == 1 {
                    match &targets[0] {
                        Expr::Ident(name) => {
                            // Fast path: `x = x + const` or `x = x - const`
                            if values.len() == 1 {
                                if let Some((delta, same)) = match_inc_dec_expr(&values[0], name) {
                                    if same {
                                        if let Some(s) = self.resolve_local(name) {
                                            self.emit(BcOp::AddLocalNum(s, delta));
                                            return;
                                        } else {
                                            let fidx = self.intern_free(name);
                                            self.emit(BcOp::AddFreeNum(fidx, delta));
                                            return;
                                        }
                                    }
                                }
                            }
                            self.compile_expr_list_exact(values, 1);
                            if let Some(s) = self.resolve_local(name) {
                                self.emit(BcOp::SetLocal(s));
                            } else {
                                let fidx = self.intern_free(name);
                                self.emit(BcOp::SetFree(fidx));
                            }
                        }
                        Expr::Index { base, key } => {
                            self.compile_expr_one(base);
                            if let Some(k) = key.as_i64() {
                                if k >= i32::MIN as i64 && k <= i32::MAX as i64 {
                                    self.compile_expr_list_exact(values, 1);
                                    self.emit(BcOp::SetIndexInt(k as i32));
                                    return;
                                }
                            }
                            self.compile_expr_one(key);
                            self.compile_expr_list_exact(values, 1);
                            self.emit(BcOp::SetIndex);
                        }
                        Expr::Field { base, field } => {
                            self.compile_expr_one(base);
                            let c = self.intern_str(field.as_bytes());
                            self.compile_expr_list_exact(values, 1);
                            self.emit(BcOp::SetField(c));
                        }
                        _ => {
                            self.failed = true;
                        }
                    }
                } else {
                    // Fast path: when all targets are distinct simple variables (e.g. Luraph's
                    // `m, N, A, X, e, L, j, x, V, Q, F = J:qR(...)`), pop directly off the stack
                    // in reverse order instead of allocating N temporary locals and 3*N ops!
                    let all_distinct_idents = targets.iter().all(|t| matches!(t, Expr::Ident(_))) && {
                        let mut ok = true;
                        'dup: for i in 0..targets.len() {
                            if let Expr::Ident(ni) = &targets[i] {
                                for tj in &targets[i + 1..] {
                                    if let Expr::Ident(nj) = tj {
                                        if ni == nj {
                                            ok = false;
                                            break 'dup;
                                        }
                                    }
                                }
                            }
                        }
                        ok
                    };
                    if all_distinct_idents {
                        self.compile_expr_list_exact(values, targets.len());
                        for t in targets.iter().rev() {
                            if let Expr::Ident(name) = t {
                                if let Some(s) = self.resolve_local(name) {
                                    self.emit(BcOp::SetLocal(s));
                                } else {
                                    let fidx = self.intern_free(name);
                                    self.emit(BcOp::SetFree(fidx));
                                }
                            }
                        }
                        return;
                    }
                    enum TgtPlan {
                        Local(u16),
                        Free(u16),
                        Index(u16, u16),
                        Field(u16, u32),
                    }
                    let mut plans = Vec::with_capacity(targets.len());
                    for t in targets {
                        match t {
                            Expr::Ident(name) => {
                                if let Some(s) = self.resolve_local(name) {
                                    plans.push(TgtPlan::Local(s));
                                } else {
                                    let fidx = self.intern_free(name);
                                    plans.push(TgtPlan::Free(fidx));
                                }
                            }
                            Expr::Index { base, key } => {
                                let bs = self.alloc_slot();
                                let ks = self.alloc_slot();
                                self.compile_expr_one(base);
                                self.emit(BcOp::SetLocal(bs));
                                self.compile_expr_one(key);
                                self.emit(BcOp::SetLocal(ks));
                                plans.push(TgtPlan::Index(bs, ks));
                            }
                            Expr::Field { base, field } => {
                                let bs = self.alloc_slot();
                                self.compile_expr_one(base);
                                self.emit(BcOp::SetLocal(bs));
                                let c = self.intern_str(field.as_bytes());
                                plans.push(TgtPlan::Field(bs, c));
                            }
                            _ => {
                                self.failed = true;
                                return;
                            }
                        }
                    }
                    self.compile_expr_list_exact(values, targets.len());
                    let mut rhs_slots = Vec::with_capacity(targets.len());
                    for _ in 0..targets.len() {
                        rhs_slots.push(self.alloc_slot());
                    }
                    for &rs in rhs_slots.iter().rev() {
                        self.emit(BcOp::SetLocal(rs));
                    }
                    for (plan, rs) in plans.into_iter().zip(rhs_slots) {
                        match plan {
                            TgtPlan::Local(s) => {
                                self.emit(BcOp::GetLocal(rs));
                                self.emit(BcOp::SetLocal(s));
                            }
                            TgtPlan::Free(fidx) => {
                                self.emit(BcOp::GetLocal(rs));
                                self.emit(BcOp::SetFree(fidx));
                            }
                            TgtPlan::Index(bs, ks) => {
                                self.emit(BcOp::GetLocal(bs));
                                self.emit(BcOp::GetLocal(ks));
                                self.emit(BcOp::GetLocal(rs));
                                self.emit(BcOp::SetIndex);
                            }
                            TgtPlan::Field(bs, c) => {
                                self.emit(BcOp::GetLocal(bs));
                                self.emit(BcOp::GetLocal(rs));
                                self.emit(BcOp::SetField(c));
                            }
                        }
                    }
                }
            }
            Stmt::CompoundAssign { target, op, value } => {
                let binop = match op {
                    CompoundOp::Add => BinOp::Add,
                    CompoundOp::Sub => BinOp::Sub,
                    CompoundOp::Mul => BinOp::Mul,
                    CompoundOp::Div => BinOp::Div,
                    CompoundOp::FloorDiv => BinOp::FloorDiv,
                    CompoundOp::Mod => BinOp::Mod,
                    CompoundOp::Pow => BinOp::Pow,
                    CompoundOp::Concat => BinOp::Concat,
                };
                match target {
                    Expr::Ident(name) => {
                        if matches!(op, CompoundOp::Add | CompoundOp::Sub) {
                            if let Some(n) = value.as_num() {
                                let delta = if matches!(op, CompoundOp::Add) { n } else { -n };
                                if let Some(s) = self.resolve_local(name) {
                                    self.emit(BcOp::AddLocalNum(s, delta));
                                    return;
                                } else {
                                    let fidx = self.intern_free(name);
                                    self.emit(BcOp::AddFreeNum(fidx, delta));
                                    return;
                                }
                            }
                        }
                        if let Some(s) = self.resolve_local(name) {
                            // Evaluate rhs first to match eval.rs, then compute lhs op rhs
                            let rhs_slot = self.alloc_slot();
                            self.compile_expr_one(value);
                            self.emit(BcOp::SetLocal(rhs_slot));
                            self.emit(BcOp::GetLocal(s));
                            self.emit(BcOp::GetLocal(rhs_slot));
                            self.emit(BcOp::BinOp(binop));
                            self.emit(BcOp::SetLocal(s));
                        } else {
                            let fidx = self.intern_free(name);
                            let rhs_slot = self.alloc_slot();
                            self.compile_expr_one(value);
                            self.emit(BcOp::SetLocal(rhs_slot));
                            self.emit(BcOp::GetFree(fidx));
                            self.emit(BcOp::GetLocal(rhs_slot));
                            self.emit(BcOp::BinOp(binop));
                            self.emit(BcOp::SetFree(fidx));
                        }
                    }
                    Expr::Index { base, key } => {
                        let rhs_slot = self.alloc_slot();
                        self.compile_expr_one(value);
                        self.emit(BcOp::SetLocal(rhs_slot));
                        self.compile_expr_one(base);
                        self.compile_expr_one(key);
                        self.emit(BcOp::GetLocal(rhs_slot));
                        self.emit(BcOp::CompoundIndex(binop));
                    }
                    Expr::Field { base, field } => {
                        let rhs_slot = self.alloc_slot();
                        self.compile_expr_one(value);
                        self.emit(BcOp::SetLocal(rhs_slot));
                        self.compile_expr_one(base);
                        let c = self.intern_str(field.as_bytes());
                        self.emit(BcOp::GetLocal(rhs_slot));
                        self.emit(BcOp::CompoundField(c, binop));
                    }
                    _ => {
                        self.failed = true;
                    }
                }
            }
            Stmt::Call(expr) => {
                self.compile_expr_discard(expr);
            }
            Stmt::Do(body) => {
                self.compile_block(body);
            }
            Stmt::While { cond, body } => {
                let loop_pc = self.cur_pc();
                self.emit(BcOp::Tick);
                self.compile_expr_one(cond);
                let j_exit = self.emit(BcOp::JumpIfFalse(0));
                self.loops.push(LoopCtx {
                    break_jumps: Vec::new(),
                    continue_jumps: Vec::new(),
                });
                self.compile_block(body);
                self.emit(BcOp::Jump(loop_pc));
                let end_pc = self.cur_pc();
                self.patch_jump(j_exit, end_pc);
                if let Some(lctx) = self.loops.pop() {
                    for bj in lctx.break_jumps {
                        self.patch_jump(bj, end_pc);
                    }
                    for cj in lctx.continue_jumps {
                        self.patch_jump(cj, loop_pc);
                    }
                }
            }
            Stmt::Repeat { body, cond } => {
                let body_pc = self.cur_pc();
                self.emit(BcOp::Tick);
                self.push_scope();
                self.loops.push(LoopCtx {
                    break_jumps: Vec::new(),
                    continue_jumps: Vec::new(),
                });
                for s in body {
                    self.compile_stmt(s);
                    if self.failed {
                        break;
                    }
                }
                let cond_pc = self.cur_pc();
                self.compile_expr_one(cond);
                self.emit(BcOp::JumpIfFalse(body_pc));
                self.pop_scope();
                let end_pc = self.cur_pc();
                if let Some(lctx) = self.loops.pop() {
                    for bj in lctx.break_jumps {
                        self.patch_jump(bj, end_pc);
                    }
                    for cj in lctx.continue_jumps {
                        self.patch_jump(cj, cond_pc);
                    }
                }
            }
            Stmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                let mut jf = self.emit_jump_if_false_cond(cond);
                self.compile_block(then_body);
                let mut end_jumps = Vec::new();
                if !elseifs.is_empty() || else_body.is_some() {
                    end_jumps.push(self.emit(BcOp::Jump(0)));
                }
                for (ec, eb) in elseifs {
                    let pc = self.cur_pc();
                    self.patch_jump(jf, pc);
                    jf = self.emit_jump_if_false_cond(ec);
                    self.compile_block(eb);
                    end_jumps.push(self.emit(BcOp::Jump(0)));
                }
                let next_pc = self.cur_pc();
                self.patch_jump(jf, next_pc);
                if let Some(eb) = else_body {
                    self.compile_block(eb);
                }
                let end_pc = self.cur_pc();
                for j in end_jumps {
                    self.patch_jump(j, end_pc);
                }
            }
            Stmt::ForNum {
                var,
                start,
                end,
                step,
                body,
            } => {
                let ctrl_slot = self.alloc_slot();
                let _lim_slot = self.alloc_slot();
                let _step_slot = self.alloc_slot();
                self.compile_expr_one(start);
                self.compile_expr_one(end);
                if let Some(se) = step {
                    self.compile_expr_one(se);
                } else {
                    self.emit(BcOp::LoadNum(1.0));
                }
                self.push_scope();
                let var_slot = self.declare_local(var);
                let prep_idx = self.emit(BcOp::ForNumPrep {
                    ctrl_slot,
                    var_slot,
                    var_boxed: false,
                    exit_pc: 0,
                });
                let body_pc = self.cur_pc();
                self.loops.push(LoopCtx {
                    break_jumps: Vec::new(),
                    continue_jumps: Vec::new(),
                });
                for s in body {
                    self.compile_stmt(s);
                    if self.failed {
                        break;
                    }
                }
                let step_pc = self.cur_pc();
                self.emit(BcOp::ForNumStep {
                    ctrl_slot,
                    var_slot,
                    var_boxed: false,
                    body_pc,
                });
                self.pop_scope();
                let end_pc = self.cur_pc();
                self.patch_jump(prep_idx, end_pc);
                if let Some(lctx) = self.loops.pop() {
                    for bj in lctx.break_jumps {
                        self.patch_jump(bj, end_pc);
                    }
                    for cj in lctx.continue_jumps {
                        self.patch_jump(cj, step_pc);
                    }
                }
            }
            Stmt::ForGen { vars, iters, body } => {
                let ctrl_slot = self.alloc_slot();
                let _state_slot = self.alloc_slot();
                let _var_ctrl_slot = self.alloc_slot();
                self.compile_expr_list_exact(iters, 3);
                self.emit(BcOp::ForGenPrep { ctrl_slot });
                let step_pc = self.cur_pc();
                self.push_scope();
                let mut vslots = Vec::with_capacity(vars.len());
                for v in vars {
                    vslots.push(self.declare_local(v));
                }
                let step_idx = self.emit(BcOp::ForGenStep {
                    ctrl_slot,
                    nvars: vars.len() as u16,
                    exit_pc: 0,
                });
                for &vs in vslots.iter().rev() {
                    self.emit(BcOp::InitLocal(vs));
                }
                self.loops.push(LoopCtx {
                    break_jumps: Vec::new(),
                    continue_jumps: Vec::new(),
                });
                for s in body {
                    self.compile_stmt(s);
                    if self.failed {
                        break;
                    }
                }
                self.emit(BcOp::Jump(step_pc));
                self.pop_scope();
                let end_pc = self.cur_pc();
                self.patch_jump(step_idx, end_pc);
                if let Some(lctx) = self.loops.pop() {
                    for bj in lctx.break_jumps {
                        self.patch_jump(bj, end_pc);
                    }
                    for cj in lctx.continue_jumps {
                        self.patch_jump(cj, step_pc);
                    }
                }
            }
            Stmt::Return(exprs) => {
                if exprs.is_empty() {
                    self.emit(BcOp::ReturnFixed(0));
                } else {
                    let n = exprs.len();
                    for e in &exprs[..n - 1] {
                        self.compile_expr_one(e);
                    }
                    let last = &exprs[n - 1];
                    if Self::is_multi_expr(last) {
                        self.compile_expr_multi(last);
                        self.emit(BcOp::ReturnOpen((n - 1) as u16));
                    } else {
                        self.compile_expr_one(last);
                        self.emit(BcOp::ReturnFixed(n as u16));
                    }
                }
            }
            Stmt::Break => {
                let j = self.emit(BcOp::Jump(0));
                if let Some(lctx) = self.loops.last_mut() {
                    lctx.break_jumps.push(j);
                }
            }
            Stmt::Continue => {
                let j = self.emit(BcOp::Jump(0));
                if let Some(lctx) = self.loops.last_mut() {
                    lctx.continue_jumps.push(j);
                }
            }
        }
    }

    fn finalize_boxed_ops(&mut self) {
        let has_any = self.boxed_slots.iter().any(|&b| b);
        if !has_any {
            return;
        }
        for op in &mut self.code {
            match *op {
                BcOp::GetLocal(s) if self.boxed_slots[s as usize] => *op = BcOp::GetBoxed(s),
                BcOp::SetLocal(s) if self.boxed_slots[s as usize] => *op = BcOp::SetBoxed(s),
                BcOp::InitLocal(s) if self.boxed_slots[s as usize] => *op = BcOp::InitBoxed(s),
                BcOp::AddLocalNum(s, d) if self.boxed_slots[s as usize] => {
                    *op = BcOp::AddBoxedNum(s, d)
                }
                BcOp::JumpIfFalseLocalCmpNum {
                    slot,
                    op: bop,
                    rhs,
                    target,
                    lhs_is_num,
                    ..
                } if self.boxed_slots[slot as usize] => {
                    *op = BcOp::JumpIfFalseLocalCmpNum {
                        slot,
                        op: bop,
                        rhs,
                        target,
                        boxed: true,
                        lhs_is_num,
                    };
                }
                BcOp::ForNumPrep {
                    ctrl_slot,
                    var_slot,
                    exit_pc,
                    ..
                } if self.boxed_slots[var_slot as usize] => {
                    *op = BcOp::ForNumPrep {
                        ctrl_slot,
                        var_slot,
                        var_boxed: true,
                        exit_pc,
                    };
                }
                BcOp::ForNumStep {
                    ctrl_slot,
                    var_slot,
                    body_pc,
                    ..
                } if self.boxed_slots[var_slot as usize] => {
                    *op = BcOp::ForNumStep {
                        ctrl_slot,
                        var_slot,
                        var_boxed: true,
                        body_pc,
                    };
                }
                _ => {}
            }
        }
    }
}

fn match_inc_dec_expr(e: &Expr, name: &str) -> Option<(f64, bool)> {
    if let Expr::BinOp { op, left, right } = e.strip_parens() {
        match op {
            BinOp::Add => {
                if left.as_ident() == Some(name) {
                    if let Some(n) = right.as_num() {
                        return Some((n, true));
                    }
                } else if right.as_ident() == Some(name) {
                    if let Some(n) = left.as_num() {
                        return Some((n, true));
                    }
                }
            }
            BinOp::Sub => {
                if left.as_ident() == Some(name) {
                    if let Some(n) = right.as_num() {
                        return Some((-n, true));
                    }
                }
            }
            _ => {}
        }
    }
    None
}

pub fn compile_func(fb: &Rc<FuncBody>) -> Option<Rc<CompiledFunc>> {
    let mut comp = FuncCompiler::new();
    for pname in &fb.params {
        comp.declare_local(pname);
    }
    for s in &fb.body {
        comp.compile_stmt(s);
        if comp.failed {
            return None;
        }
    }
    comp.emit(BcOp::ReturnFixed(0));
    comp.finalize_boxed_ops();
    let has_any_boxed = comp.boxed_slots.iter().any(|&b| b);
    Some(Rc::new(CompiledFunc {
        _body_keepalive: Rc::clone(fb),
        code: comp.code,
        consts: comp.consts,
        free_names: comp.free_names,
        subfuncs: comp.subfuncs,
        num_params: fb.params.len(),
        is_vararg: fb.is_vararg,
        num_locals: comp.num_locals,
        boxed_slots: comp.boxed_slots,
        has_any_boxed,
    }))
}

#[inline]
fn resolve_str_idx(i: i64, len: i64) -> i64 {
    if i < 0 {
        len + i + 1
    } else {
        i
    }
}

/// Fast zero-allocation inline execution for `string.unpack(fmt, data, pos)` returning 2 values
/// `(unpacked_val, next_pos)` for the common single-item Luraph Stage-2 formats.
#[inline]
fn try_fast_string_unpack_2(args: &[Val]) -> Option<(Val, Val)> {
    let (Some(Val::Str(fmt)), Some(Val::Str(data))) = (args.first(), args.get(1)) else {
        return None;
    };
    let pos_arg = args.get(2).and_then(|v| v.as_num()).unwrap_or(1.0) as i64;
    let start = (resolve_str_idx(pos_arg, data.len() as i64).max(1) - 1) as usize;
    let d = data.as_slice();
    match fmt.as_slice() {
        b"B" | b"<B" | b">B" => {
            let b = *d.get(start)?;
            Some((Val::Num(b as f64), Val::Num((start + 2) as f64)))
        }
        b"b" | b"<b" | b">b" => {
            let b = *d.get(start)? as i8;
            Some((Val::Num(b as f64), Val::Num((start + 2) as f64)))
        }
        b"H" | b"<H" | b"<I2" | b"I2" => {
            if start + 2 > d.len() { return None; }
            let v = u16::from_le_bytes([d[start], d[start + 1]]);
            Some((Val::Num(v as f64), Val::Num((start + 3) as f64)))
        }
        b"h" | b"<h" | b"<i2" | b"i2" => {
            if start + 2 > d.len() { return None; }
            let v = i16::from_le_bytes([d[start], d[start + 1]]);
            Some((Val::Num(v as f64), Val::Num((start + 3) as f64)))
        }
        b"<I4" | b"I4" | b"I" | b"<I" => {
            if start + 4 > d.len() { return None; }
            let v = u32::from_le_bytes([d[start], d[start + 1], d[start + 2], d[start + 3]]);
            Some((Val::Num(v as f64), Val::Num((start + 5) as f64)))
        }
        b"<i4" | b"i4" | b"i" | b"<i" => {
            if start + 4 > d.len() { return None; }
            let v = i32::from_le_bytes([d[start], d[start + 1], d[start + 2], d[start + 3]]);
            Some((Val::Num(v as f64), Val::Num((start + 5) as f64)))
        }
        b"<I8" | b"I8" => {
            if start + 8 > d.len() { return None; }
            let v = u64::from_le_bytes([
                d[start], d[start + 1], d[start + 2], d[start + 3],
                d[start + 4], d[start + 5], d[start + 6], d[start + 7],
            ]);
            Some((Val::Num(v as f64), Val::Num((start + 9) as f64)))
        }
        b"<i8" | b"i8" => {
            if start + 8 > d.len() { return None; }
            let v = i64::from_le_bytes([
                d[start], d[start + 1], d[start + 2], d[start + 3],
                d[start + 4], d[start + 5], d[start + 6], d[start + 7],
            ]);
            Some((Val::Num(v as f64), Val::Num((start + 9) as f64)))
        }
        b"<d" | b"d" => {
            if start + 8 > d.len() { return None; }
            let v = f64::from_le_bytes([
                d[start], d[start + 1], d[start + 2], d[start + 3],
                d[start + 4], d[start + 5], d[start + 6], d[start + 7],
            ]);
            Some((Val::Num(v), Val::Num((start + 9) as f64)))
        }
        b"<f" | b"f" => {
            if start + 4 > d.len() { return None; }
            let v = f32::from_le_bytes([d[start], d[start + 1], d[start + 2], d[start + 3]]);
            Some((Val::Num(v as f64), Val::Num((start + 5) as f64)))
        }
        _ => None,
    }
}

/// Fast zero-allocation inline execution for pure, non-hooked hot builtins when `want <= 1`.
/// Takes `&mut u64` (`ev.next_obj_id`) instead of `&mut Evaluator` so callers can pass
/// `&ev.bc_stack[args_start..]` directly with zero copies and zero arg-count caps.
#[inline]
fn try_fast_builtin_1(
    next_obj_id: &mut u64,
    bid: BuiltinId,
    args: &[Val],
) -> Option<Result<Val, EvalError>> {
    match bid {
        BuiltinId::Bit32Bxor => {
            if args.is_empty() {
                return Some(Ok(Val::Num(0.0)));
            }
            let mut acc = 0u32;
            for a in args {
                acc ^= to_u32(a.as_num()?);
            }
            Some(Ok(Val::Num(acc as f64)))
        }
        BuiltinId::Bit32Band => {
            if args.is_empty() {
                return Some(Ok(Val::Num(u32::MAX as f64)));
            }
            let mut acc = u32::MAX;
            for a in args {
                acc &= to_u32(a.as_num()?);
            }
            Some(Ok(Val::Num(acc as f64)))
        }
        BuiltinId::Bit32Bor => {
            if args.is_empty() {
                return Some(Ok(Val::Num(0.0)));
            }
            let mut acc = 0u32;
            for a in args {
                acc |= to_u32(a.as_num()?);
            }
            Some(Ok(Val::Num(acc as f64)))
        }
        BuiltinId::Bit32Btest => {
            if args.is_empty() {
                return Some(Ok(Val::Bool(true)));
            }
            let mut acc = u32::MAX;
            for a in args {
                acc &= to_u32(a.as_num()?);
            }
            Some(Ok(Val::Bool(acc != 0)))
        }
        BuiltinId::Bit32Bnot => {
            let a = args.first()?.as_num()?;
            Some(Ok(Val::Num((!to_u32(a)) as f64)))
        }
        BuiltinId::Bit32Lshift => {
            if args.len() < 2 { return None; }
            let a = args[0].as_num()?;
            let b = args[1].as_num()?;
            let v = to_u32(a);
            let disp = b as i64;
            let res = if disp >= 32 || disp <= -32 {
                0
            } else if disp >= 0 {
                v << (disp as u32)
            } else {
                v >> ((-disp) as u32)
            };
            Some(Ok(Val::Num(res as f64)))
        }
        BuiltinId::Bit32Rshift => {
            if args.len() < 2 { return None; }
            let a = args[0].as_num()?;
            let b = args[1].as_num()?;
            let v = to_u32(a);
            let disp = b as i64;
            let res = if disp >= 32 || disp <= -32 {
                0
            } else if disp >= 0 {
                v >> (disp as u32)
            } else {
                v << ((-disp) as u32)
            };
            Some(Ok(Val::Num(res as f64)))
        }
        BuiltinId::Bit32Arshift => {
            if args.len() < 2 { return None; }
            let a = args[0].as_num()?;
            let b = args[1].as_num()?;
            let v = to_u32(a);
            let disp = b as i64;
            let res = if disp >= 32 {
                if (v as i32) < 0 { u32::MAX } else { 0 }
            } else if disp <= -32 {
                0
            } else if disp >= 0 {
                ((v as i32) >> (disp as u32)) as u32
            } else {
                v << ((-disp) as u32)
            };
            Some(Ok(Val::Num(res as f64)))
        }
        BuiltinId::Bit32Lrotate => {
            if args.len() < 2 { return None; }
            let v = to_u32(args[0].as_num()?);
            let disp = (args[1].as_num()? as i64).rem_euclid(32) as u32;
            Some(Ok(Val::Num(v.rotate_left(disp) as f64)))
        }
        BuiltinId::Bit32Rrotate => {
            if args.len() < 2 { return None; }
            let v = to_u32(args[0].as_num()?);
            let disp = (args[1].as_num()? as i64).rem_euclid(32) as u32;
            Some(Ok(Val::Num(v.rotate_right(disp) as f64)))
        }
        BuiltinId::Bit32Extract => {
            if args.len() < 2 { return None; }
            let n = args[0].as_num()?;
            let f = args[1].as_num()?;
            let w = args.get(2).and_then(|v| v.as_num()).unwrap_or(1.0) as i64;
            let fi = f as i64;
            if fi >= 0 && w >= 1 && fi + w <= 32 {
                let v = to_u32(n);
                let mask = if w == 32 { u32::MAX } else { (1u32 << (w as u32)) - 1 };
                return Some(Ok(Val::Num(((v >> (fi as u32)) & mask) as f64)));
            }
            None
        }
        BuiltinId::Bit32Replace => {
            if args.len() < 3 { return None; }
            let n = to_u32(args[0].as_num()?);
            let v = to_u32(args[1].as_num()?);
            let fi = args[2].as_num()? as i64;
            let w = args.get(3).and_then(|x| x.as_num()).unwrap_or(1.0) as i64;
            if fi >= 0 && w >= 1 && fi + w <= 32 {
                let mask = if w == 32 { u32::MAX } else { (1u32 << (w as u32)) - 1 };
                let f = fi as u32;
                let res = (n & !(mask << f)) | ((v & mask) << f);
                return Some(Ok(Val::Num(res as f64)));
            }
            None
        }
        BuiltinId::Bit32Countlz => {
            let v = to_u32(args.first()?.as_num()?);
            Some(Ok(Val::Num(v.leading_zeros() as f64)))
        }
        BuiltinId::Bit32Countrz => {
            let v = to_u32(args.first()?.as_num()?);
            Some(Ok(Val::Num(v.trailing_zeros() as f64)))
        }
        BuiltinId::Bit32Byteswap => {
            let v = to_u32(args.first()?.as_num()?);
            Some(Ok(Val::Num(v.swap_bytes() as f64)))
        }
        BuiltinId::BufferReadi8 => {
            if let (Some(Val::Buf(_, b)), Some(off)) = (args.first(), args.get(1).and_then(|v| v.as_num())) {
                if off >= 0.0 && off.is_finite() {
                    if let Some(&byte) = b.borrow().get(off as usize) {
                        return Some(Ok(Val::Num((byte as i8) as f64)));
                    }
                }
            }
            None
        }
        BuiltinId::BufferReadu8 => {
            if let (Some(Val::Buf(_, b)), Some(off)) = (args.first(), args.get(1).and_then(|v| v.as_num())) {
                if off >= 0.0 && off.is_finite() {
                    if let Some(&byte) = b.borrow().get(off as usize) {
                        return Some(Ok(Val::Num(byte as f64)));
                    }
                }
            }
            None
        }
        BuiltinId::BufferReadi16 => {
            if let (Some(Val::Buf(_, b)), Some(off)) = (args.first(), args.get(1).and_then(|v| v.as_num())) {
                if off >= 0.0 && off.is_finite() {
                    let o = off as usize;
                    let bb = b.borrow();
                    if o + 2 <= bb.len() {
                        return Some(Ok(Val::Num(i16::from_le_bytes([bb[o], bb[o + 1]]) as f64)));
                    }
                }
            }
            None
        }
        BuiltinId::BufferReadu16 => {
            if let (Some(Val::Buf(_, b)), Some(off)) = (args.first(), args.get(1).and_then(|v| v.as_num())) {
                if off >= 0.0 && off.is_finite() {
                    let o = off as usize;
                    let bb = b.borrow();
                    if o + 2 <= bb.len() {
                        return Some(Ok(Val::Num(u16::from_le_bytes([bb[o], bb[o + 1]]) as f64)));
                    }
                }
            }
            None
        }
        BuiltinId::BufferReadu32 => {
            if let (Some(Val::Buf(_, b)), Some(off)) = (args.first(), args.get(1).and_then(|v| v.as_num())) {
                if off >= 0.0 && off.is_finite() {
                    let o = off as usize;
                    let bb = b.borrow();
                    if o + 4 <= bb.len() {
                        return Some(Ok(Val::Num(
                            u32::from_le_bytes([bb[o], bb[o + 1], bb[o + 2], bb[o + 3]]) as f64,
                        )));
                    }
                }
            }
            None
        }
        BuiltinId::BufferReadi32 => {
            if let (Some(Val::Buf(_, b)), Some(off)) = (args.first(), args.get(1).and_then(|v| v.as_num())) {
                if off >= 0.0 && off.is_finite() {
                    let o = off as usize;
                    let bb = b.borrow();
                    if o + 4 <= bb.len() {
                        return Some(Ok(Val::Num(
                            i32::from_le_bytes([bb[o], bb[o + 1], bb[o + 2], bb[o + 3]]) as f64,
                        )));
                    }
                }
            }
            None
        }
        BuiltinId::BufferReadf32 => {
            if let (Some(Val::Buf(_, b)), Some(off)) = (args.first(), args.get(1).and_then(|v| v.as_num())) {
                if off >= 0.0 && off.is_finite() {
                    let o = off as usize;
                    let bb = b.borrow();
                    if o + 4 <= bb.len() {
                        return Some(Ok(Val::Num(
                            f32::from_le_bytes([bb[o], bb[o + 1], bb[o + 2], bb[o + 3]]) as f64,
                        )));
                    }
                }
            }
            None
        }
        BuiltinId::BufferReadf64 => {
            if let (Some(Val::Buf(_, b)), Some(off)) = (args.first(), args.get(1).and_then(|v| v.as_num())) {
                if off >= 0.0 && off.is_finite() {
                    let o = off as usize;
                    let bb = b.borrow();
                    if o + 8 <= bb.len() {
                        return Some(Ok(Val::Num(f64::from_le_bytes([
                            bb[o],
                            bb[o + 1],
                            bb[o + 2],
                            bb[o + 3],
                            bb[o + 4],
                            bb[o + 5],
                            bb[o + 6],
                            bb[o + 7],
                        ]))));
                    }
                }
            }
            None
        }
        BuiltinId::BufferWritei8 | BuiltinId::BufferWriteu8 => {
            if let (Some(Val::Buf(_, b)), Some(off), Some(v)) = (
                args.first(),
                args.get(1).and_then(|x| x.as_num()),
                args.get(2).and_then(|x| x.as_num()),
            ) {
                if off >= 0.0 && off.is_finite() {
                    let o = off as usize;
                    let mut bb = b.borrow_mut();
                    if o < bb.len() {
                        bb[o] = (v as i64) as u8;
                        return Some(Ok(Val::Nil));
                    }
                }
            }
            None
        }
        BuiltinId::BufferWritei16 | BuiltinId::BufferWriteu16 => {
            if let (Some(Val::Buf(_, b)), Some(off), Some(v)) = (
                args.first(),
                args.get(1).and_then(|x| x.as_num()),
                args.get(2).and_then(|x| x.as_num()),
            ) {
                if off >= 0.0 && off.is_finite() {
                    let o = off as usize;
                    let mut bb = b.borrow_mut();
                    if o + 2 <= bb.len() {
                        bb[o..o + 2].copy_from_slice(&((v as i64) as u16).to_le_bytes());
                        return Some(Ok(Val::Nil));
                    }
                }
            }
            None
        }
        BuiltinId::BufferWritei32 | BuiltinId::BufferWriteu32 => {
            if let (Some(Val::Buf(_, b)), Some(off), Some(v)) = (
                args.first(),
                args.get(1).and_then(|x| x.as_num()),
                args.get(2).and_then(|x| x.as_num()),
            ) {
                if off >= 0.0 && off.is_finite() {
                    let o = off as usize;
                    let mut bb = b.borrow_mut();
                    if o + 4 <= bb.len() {
                        bb[o..o + 4].copy_from_slice(&to_u32(v).to_le_bytes());
                        return Some(Ok(Val::Nil));
                    }
                }
            }
            None
        }
        BuiltinId::BufferWritef32 => {
            if let (Some(Val::Buf(_, b)), Some(off), Some(v)) = (
                args.first(),
                args.get(1).and_then(|x| x.as_num()),
                args.get(2).and_then(|x| x.as_num()),
            ) {
                if off >= 0.0 && off.is_finite() {
                    let o = off as usize;
                    let mut bb = b.borrow_mut();
                    if o + 4 <= bb.len() {
                        bb[o..o + 4].copy_from_slice(&(v as f32).to_le_bytes());
                        return Some(Ok(Val::Nil));
                    }
                }
            }
            None
        }
        BuiltinId::BufferWritef64 => {
            if let (Some(Val::Buf(_, b)), Some(off), Some(v)) = (
                args.first(),
                args.get(1).and_then(|x| x.as_num()),
                args.get(2).and_then(|x| x.as_num()),
            ) {
                if off >= 0.0 && off.is_finite() {
                    let o = off as usize;
                    let mut bb = b.borrow_mut();
                    if o + 8 <= bb.len() {
                        bb[o..o + 8].copy_from_slice(&v.to_le_bytes());
                        return Some(Ok(Val::Nil));
                    }
                }
            }
            None
        }
        BuiltinId::BufferReadstring => {
            if let (Some(Val::Buf(_, b)), Some(off), Some(cnt)) = (
                args.first(),
                args.get(1).and_then(|x| x.as_num()),
                args.get(2).and_then(|x| x.as_num()),
            ) {
                if off >= 0.0 && off.is_finite() && cnt >= 0.0 && cnt.is_finite() {
                    let o = off as usize;
                    let c = cnt as usize;
                    let bb = b.borrow();
                    if o.checked_add(c).map_or(false, |e| e <= bb.len()) {
                        return Some(Ok(Val::str_from(&bb[o..o + c])));
                    }
                }
            }
            None
        }
        BuiltinId::BufferWritestring => {
            if let (Some(Val::Buf(_, b)), Some(off), Some(Val::Str(s))) = (
                args.first(),
                args.get(1).and_then(|x| x.as_num()),
                args.get(2),
            ) {
                if off >= 0.0 && off.is_finite() {
                    let o = off as usize;
                    let cnt = match args.get(3) {
                        Some(Val::Nil) | None => s.len(),
                        Some(v) => {
                            let c = v.as_num()?;
                            if c < 0.0 || !c.is_finite() { return None; }
                            (c as usize).min(s.len())
                        }
                    };
                    let mut bb = b.borrow_mut();
                    if o.checked_add(cnt).map_or(false, |e| e <= bb.len()) {
                        bb[o..o + cnt].copy_from_slice(&s[..cnt]);
                        return Some(Ok(Val::Nil));
                    }
                }
            }
            None
        }
        BuiltinId::BufferCreate => {
            if let Some(n) = args.first().and_then(|v| v.as_num()) {
                if n >= 0.0 && n.is_finite() && n <= (32 * 1024 * 1024) as f64 {
                    let id = *next_obj_id;
                    *next_obj_id += 1;
                    return Some(Ok(Val::Buf(id, Rc::new(RefCell::new(vec![0u8; n as usize])))));
                }
            }
            None
        }
        BuiltinId::BufferLen => {
            if let Some(Val::Buf(_, b)) = args.first() {
                return Some(Ok(Val::Num(b.borrow().len() as f64)));
            }
            None
        }
        BuiltinId::StringByte => {
            if let Some(Val::Str(s)) = args.first() {
                let len = s.len() as i64;
                let i = resolve_str_idx(args.get(1).and_then(|v| v.as_num()).unwrap_or(1.0) as i64, len);
                let j = resolve_str_idx(
                    args.get(2).and_then(|v| v.as_num()).map(|n| n as i64).unwrap_or(i),
                    len,
                );
                let i = i.max(1);
                let j = j.min(len);
                if i > j {
                    return Some(Ok(Val::Nil));
                }
                return Some(Ok(Val::Num(s[(i - 1) as usize] as f64)));
            }
            None
        }
        BuiltinId::StringSub => {
            if let (Some(Val::Str(s)), Some(i_f)) = (args.first(), args.get(1).and_then(|v| v.as_num())) {
                let len = s.len() as i64;
                let i = resolve_str_idx(i_f as i64, len).max(1);
                let j = resolve_str_idx(
                    args.get(2).and_then(|v| v.as_num()).map(|n| n as i64).unwrap_or(-1),
                    len,
                )
                .min(len);
                if i > j {
                    return Some(Ok(Val::Str(LuaStr::empty())));
                }
                return Some(Ok(Val::str_from(&s[(i - 1) as usize..j as usize])));
            }
            None
        }
        BuiltinId::StringLen => {
            if let Some(Val::Str(s)) = args.first() {
                return Some(Ok(Val::Num(s.len() as f64)));
            }
            None
        }
        BuiltinId::StringUnpack => {
            let (v1, _) = try_fast_string_unpack_2(args)?;
            Some(Ok(v1))
        }
        BuiltinId::MathFloor => {
            if let Some(n) = args.first().and_then(|v| v.as_num()) {
                return Some(Ok(Val::Num(n.floor())));
            }
            None
        }
        BuiltinId::MathCeil => {
            if let Some(n) = args.first().and_then(|v| v.as_num()) {
                return Some(Ok(Val::Num(n.ceil())));
            }
            None
        }
        BuiltinId::MathAbs => {
            if let Some(n) = args.first().and_then(|v| v.as_num()) {
                return Some(Ok(Val::Num(n.abs())));
            }
            None
        }
        BuiltinId::MathMin => {
            if args.len() == 2 {
                let a = args[0].as_num()?;
                let b = args[1].as_num()?;
                return Some(Ok(Val::Num(if b < a { b } else { a })));
            }
            None
        }
        BuiltinId::MathMax => {
            if args.len() == 2 {
                let a = args[0].as_num()?;
                let b = args[1].as_num()?;
                return Some(Ok(Val::Num(if b > a { b } else { a })));
            }
            None
        }
        BuiltinId::MathLdexp => {
            if args.len() >= 2 {
                let x = args[0].as_num()?;
                let e = args[1].as_num()? as i32;
                return Some(Ok(Val::Num(x * 2.0f64.powi(e))));
            }
            None
        }
        BuiltinId::TableCreate => {
            if let Some(n) = args.first().and_then(|v| v.as_num()) {
                if n >= 0.0 && n.is_finite() && n <= 1_048_576.0 {
                    let id = *next_obj_id;
                    *next_obj_id += 1;
                    let fill = args.get(1).cloned();
                    return Some(Ok(Val::Table(Rc::new(RefCell::new(
                        LuaTable::with_capacity(id, n as usize, fill),
                    )))));
                }
            }
            None
        }
        BuiltinId::TableInsert => {
            if args.len() == 2 {
                if let Val::Table(t) = &args[0] {
                    let mut tb = t.borrow_mut();
                    let idx = (tb.raw_len() + 1) as i64;
                    tb.raw_set_int(idx, args[1].clone());
                    return Some(Ok(Val::Nil));
                }
            }
            None
        }
        BuiltinId::StringChar => {
            if args.len() <= 16 {
                let mut out = Vec::with_capacity(args.len());
                for a in args {
                    let n = a.as_num()?;
                    out.push((n as u32 & 0xFF) as u8);
                }
                return Some(Ok(Val::str_from(out)));
            }
            None
        }
        BuiltinId::Rawget => {
            if let (Some(Val::Table(t)), Some(k)) = (args.first(), args.get(1)) {
                return Some(Ok(t.borrow().raw_get(k)));
            }
            None
        }
        BuiltinId::Rawset => {
            if let (Some(Val::Table(t)), Some(k)) = (args.first(), args.get(1)) {
                let v = args.get(2).cloned().unwrap_or(Val::Nil);
                match t.borrow_mut().raw_set(k.clone(), v) {
                    Ok(()) => return Some(Ok(Val::Table(Rc::clone(t)))),
                    Err(e) => return Some(Err(EvalError::Runtime(e))),
                }
            }
            None
        }
        BuiltinId::Rawequal => {
            if args.len() >= 2 {
                return Some(Ok(Val::Bool(args[0].raw_eq(&args[1]))));
            }
            None
        }
        BuiltinId::Rawlen => match args.first() {
            Some(Val::Table(t)) => Some(Ok(Val::Num(t.borrow().raw_len() as f64))),
            Some(Val::Str(s)) => Some(Ok(Val::Num(s.len() as f64))),
            _ => None,
        },
        BuiltinId::Type => {
            if let Some(v) = args.first() {
                return Some(Ok(Val::str_from(v.type_name())));
            }
            None
        }
        BuiltinId::Typeof => {
            if let Some(v) = args.first() {
                return Some(Ok(Val::str_from(v.typeof_name())));
            }
            None
        }
        _ => None,
    }
}

pub fn exec_compiled<'h>(
    ev: &mut Evaluator,
    cf: &Rc<CompiledFunc>,
    c: &Closure,
    args: &[Val],
    mut host: Option<&mut (dyn EvalHost + 'h)>,
) -> Result<Vec<Val>, EvalError> {
    let slot_base = ev.bc_slots.len();
    let ret_base = ev.bc_stack.len();

    let mut boxed: Vec<Option<Rc<RefCell<Val>>>> = if cf.has_any_boxed {
        ev.bc_slots.resize(slot_base + cf.num_locals, Val::Nil);
        let mut bx = vec![None; cf.num_locals];
        for i in 0..cf.num_params {
            let v = args.get(i).cloned().unwrap_or(Val::Nil);
            if cf.boxed_slots[i] {
                bx[i] = Some(Rc::new(RefCell::new(v)));
            } else {
                ev.bc_slots[slot_base + i] = v;
            }
        }
        bx
    } else {
        let take = cf.num_params.min(args.len());
        for a in &args[..take] {
            ev.bc_slots.push(a.clone());
        }
        if cf.num_locals > take {
            ev.bc_slots.resize(slot_base + cf.num_locals, Val::Nil);
        }
        Vec::new()
    };

    let resolved_upvals_rc = resolve_closure_upvals(ev, cf, c);
    let resolved_upvals: &[Option<Rc<RefCell<Val>>>] = match &resolved_upvals_rc {
        Some(rc) => rc.as_slice(),
        None => &[],
    };

    let varargs: &[Val] = if cf.is_vararg && args.len() > cf.num_params {
        &args[cf.num_params..]
    } else {
        &[]
    };

    let res = run_bc_loop(
        ev,
        cf,
        c,
        slot_base,
        ret_base,
        u16::MAX,
        &mut boxed,
        resolved_upvals,
        varargs,
        host.as_deref_mut(),
    );

    ev.bc_slots.truncate(slot_base);
    match res {
        Ok(_) => Ok(ev.bc_stack.drain(ret_base..).collect()),
        Err(e) => {
            ev.bc_stack.truncate(ret_base);
            Err(e)
        }
    }
}

#[inline]
fn resolve_closure_upvals(
    ev: &mut Evaluator,
    cf: &CompiledFunc,
    c: &Closure,
) -> Option<Rc<Vec<Option<Rc<RefCell<Val>>>>>> {
    if cf.free_names.is_empty() || c.upvals.is_empty() {
        return None;
    }
    if let Some(cached) = ev.upval_resolve_cache.get(&c.id) {
        return Some(Rc::clone(cached));
    }
    let mut ru = Vec::with_capacity(cf.free_names.len());
    for fname in &cf.free_names {
        let cell = c
            .upvals
            .iter()
            .rev()
            .find(|(k, _)| k == fname)
            .map(|(_, cell)| cell.clone());
        ru.push(cell);
    }
    let rc = Rc::new(ru);
    ev.upval_resolve_cache.insert(c.id, Rc::clone(&rc));
    Some(rc)
}

/// Zero-allocation in-place invocation of an untagged compiled closure whose arguments sit
/// contiguously at `ev.bc_stack[arg_start..arg_start + arg_count]`. Places the exact requested
/// return values directly at `ev.bc_stack[ret_base..]` and returns the number of values placed.
#[allow(clippy::too_many_arguments)]
fn exec_compiled_in_place<'h>(
    ev: &mut Evaluator,
    cf: &Rc<CompiledFunc>,
    c: &Closure,
    arg_start: usize,
    arg_count: usize,
    ret_base: usize,
    want: u16,
    mut host: Option<&mut (dyn EvalHost + 'h)>,
) -> Result<usize, EvalError> {
    let slot_base = ev.bc_slots.len();

    let mut boxed: Vec<Option<Rc<RefCell<Val>>>> = if cf.has_any_boxed {
        ev.bc_slots.resize(slot_base + cf.num_locals, Val::Nil);
        let mut bx = vec![None; cf.num_locals];
        for i in 0..cf.num_params {
            let v = if i < arg_count {
                std::mem::replace(&mut ev.bc_stack[arg_start + i], Val::Nil)
            } else {
                Val::Nil
            };
            if cf.boxed_slots[i] {
                bx[i] = Some(Rc::new(RefCell::new(v)));
            } else {
                ev.bc_slots[slot_base + i] = v;
            }
        }
        bx
    } else {
        let take = cf.num_params.min(arg_count);
        for i in 0..take {
            let v = std::mem::replace(&mut ev.bc_stack[arg_start + i], Val::Nil);
            ev.bc_slots.push(v);
        }
        if cf.num_locals > take {
            ev.bc_slots.resize(slot_base + cf.num_locals, Val::Nil);
        }
        Vec::new()
    };

    let varargs_owned: Vec<Val> = if cf.is_vararg && arg_count > cf.num_params {
        ev.bc_stack[arg_start + cf.num_params..arg_start + arg_count]
            .iter_mut()
            .map(|v| std::mem::replace(v, Val::Nil))
            .collect()
    } else {
        Vec::new()
    };

    ev.bc_stack.truncate(ret_base);

    let resolved_upvals_rc = resolve_closure_upvals(ev, cf, c);
    let resolved_upvals: &[Option<Rc<RefCell<Val>>>] = match &resolved_upvals_rc {
        Some(rc) => rc.as_slice(),
        None => &[],
    };

    let res = run_bc_loop(
        ev,
        cf,
        c,
        slot_base,
        ret_base,
        want,
        &mut boxed,
        resolved_upvals,
        &varargs_owned,
        host.as_deref_mut(),
    );

    ev.bc_slots.truncate(slot_base);
    if res.is_err() {
        ev.bc_stack.truncate(ret_base);
    }
    res
}

#[allow(clippy::too_many_arguments)]
fn run_bc_loop<'h>(
    ev: &mut Evaluator,
    cf: &CompiledFunc,
    closure: &Closure,
    slot_base: usize,
    ret_base: usize,
    ret_want: u16,
    boxed: &mut [Option<Rc<RefCell<Val>>>],
    resolved_upvals: &[Option<Rc<RefCell<Val>>>],
    varargs: &[Val],
    mut host: Option<&mut (dyn EvalHost + 'h)>,
) -> Result<usize, EvalError> {
    let code = &cf.code;
    let consts = &cf.consts;
    static DBG_XTID: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let dbg_xtid = *DBG_XTID.get_or_init(|| {
        std::env::var("LURAPH_DBG_XTID").ok().and_then(|s| s.parse::<u64>().ok())
    });
    let mut pc: usize = 0;
    let mut last_multi: usize = 0;

    loop {
        match &code[pc] {
            BcOp::LoadNil => {
                ev.bc_stack.push(Val::Nil);
                pc += 1;
            }
            BcOp::LoadBool(b) => {
                ev.bc_stack.push(Val::Bool(*b));
                pc += 1;
            }
            BcOp::LoadNum(n) => {
                ev.bc_stack.push(Val::Num(*n));
                pc += 1;
            }
            BcOp::LoadConst(idx) => {
                ev.bc_stack.push(Val::Str(consts[*idx as usize].clone()));
                pc += 1;
            }
            BcOp::GetLocal(s) => {
                let v = ev.bc_slots[slot_base + *s as usize].clone();
                ev.bc_stack.push(v);
                pc += 1;
            }
            BcOp::SetLocal(s) | BcOp::InitLocal(s) => {
                let v = ev.bc_stack.pop().unwrap_or(Val::Nil);
                ev.bc_slots[slot_base + *s as usize] = v;
                pc += 1;
            }
            BcOp::GetBoxed(s) => {
                let v = match &boxed[*s as usize] {
                    Some(cell) => cell.borrow().clone(),
                    None => Val::Nil,
                };
                ev.bc_stack.push(v);
                pc += 1;
            }
            BcOp::SetBoxed(s) => {
                let v = ev.bc_stack.pop().unwrap_or(Val::Nil);
                if let Some(cell) = &boxed[*s as usize] {
                    *cell.borrow_mut() = v;
                } else {
                    boxed[*s as usize] = Some(Rc::new(RefCell::new(v)));
                }
                pc += 1;
            }
            BcOp::InitBoxed(s) => {
                let v = ev.bc_stack.pop().unwrap_or(Val::Nil);
                boxed[*s as usize] = Some(Rc::new(RefCell::new(v)));
                pc += 1;
            }
            BcOp::GetFree(fidx) => {
                let i = *fidx as usize;
                let v = if let Some(Some(cell)) = resolved_upvals.get(i) {
                    cell.borrow().clone()
                } else {
                    let name = &cf.free_names[i];
                    ev.get_global_only_hosted(name, host.as_deref_mut())?
                };
                ev.bc_stack.push(v);
                pc += 1;
            }
            BcOp::SetFree(fidx) => {
                let v = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let i = *fidx as usize;
                if let Some(Some(cell)) = resolved_upvals.get(i) {
                    *cell.borrow_mut() = v;
                } else {
                    let handled = host
                        .as_deref_mut()
                        .map_or(false, |h| h.set_global(ev, &cf.free_names[i], v));
                    if !handled {
                        return Err(EvalError::EnvAccessAttempt(format!(
                            "assign to global '{}'",
                            cf.free_names[i]
                        )));
                    }
                }
                pc += 1;
            }
            BcOp::Pop(n) => {
                let new_len = ev.bc_stack.len().saturating_sub(*n as usize);
                ev.bc_stack.truncate(new_len);
                pc += 1;
            }
            BcOp::NewTable(cap) => {
                let id = ev.next_id();
                let mut t = LuaTable::new(id);
                if *cap > 0 {
                    t.array.reserve(*cap as usize);
                }
                ev.bc_stack.push(Val::Table(Rc::new(RefCell::new(t))));
                pc += 1;
            }
            BcOp::TableSetField(cidx) => {
                let val = ev.bc_stack.pop().unwrap_or(Val::Nil);
                if let Some(Val::Table(t)) = ev.bc_stack.last() {
                    t.borrow_mut().raw_set_str(consts[*cidx as usize].clone(), val);
                }
                pc += 1;
            }
            BcOp::TableSetIndex => {
                let val = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let key = ev.bc_stack.pop().unwrap_or(Val::Nil);
                if let Some(Val::Table(t)) = ev.bc_stack.last() {
                    t.borrow_mut().raw_set(key, val).map_err(EvalError::Runtime)?;
                }
                pc += 1;
            }
            BcOp::TableSetArray(idx) => {
                let val = ev.bc_stack.pop().unwrap_or(Val::Nil);
                if let Some(Val::Table(t)) = ev.bc_stack.last() {
                    t.borrow_mut().raw_set_int(*idx as i64, val);
                }
                pc += 1;
            }
            BcOp::TableAppendMulti(start_idx) => {
                let m = last_multi;
                let base_pos = ev.bc_stack.len().saturating_sub(m);
                let tbl_opt = base_pos
                    .checked_sub(1)
                    .and_then(|ti| match &ev.bc_stack[ti] {
                        Val::Table(t) => Some(t.clone()),
                        _ => None,
                    });
                if let Some(t) = tbl_opt {
                    let mut tb = t.borrow_mut();
                    let mut idx = *start_idx as i64;
                    for v in ev.bc_stack.drain(base_pos..) {
                        tb.raw_set_int(idx, v);
                        idx += 1;
                    }
                } else {
                    ev.bc_stack.truncate(base_pos);
                }
                pc += 1;
            }
            BcOp::GetIndex => {
                let key = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let base = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let res = match &base {
                    Val::Table(t) => {
                        let tb = t.borrow();
                        let v = tb.raw_get(&key);
                        if !matches!(v, Val::Nil) || tb.metatable.is_none() {
                            v
                        } else {
                            drop(tb);
                            ev.index_get_hosted(base, key, host.as_deref_mut())?
                        }
                    }
                    _ => ev.index_get_hosted(base, key, host.as_deref_mut())?,
                };
                ev.bc_stack.push(res);
                pc += 1;
            }
            BcOp::GetIndexInt(k) => {
                let base = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let ki = *k as i64;
                let res = match &base {
                    Val::Table(t) => {
                        let tb = t.borrow();
                        let v = tb.raw_get_int(ki);
                        if !matches!(v, Val::Nil) || tb.metatable.is_none() {
                            v
                        } else {
                            drop(tb);
                            ev.index_get_hosted(base, Val::Num(ki as f64), host.as_deref_mut())?
                        }
                    }
                    _ => ev.index_get_hosted(base, Val::Num(ki as f64), host.as_deref_mut())?,
                };
                ev.bc_stack.push(res);
                pc += 1;
            }
            BcOp::GetField(cidx) => {
                let base = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let key_ls = &consts[*cidx as usize];
                let res = match &base {
                    Val::Table(t) => {
                        let tb = t.borrow();
                        let v = tb.raw_get_str(key_ls.as_slice());
                        if !matches!(v, Val::Nil) || tb.metatable.is_none() {
                            v
                        } else {
                            drop(tb);
                            ev.index_get_hosted(base, Val::Str(key_ls.clone()), host.as_deref_mut())?
                        }
                    }
                    _ => ev.index_get_hosted(base, Val::Str(key_ls.clone()), host.as_deref_mut())?,
                };
                ev.bc_stack.push(res);
                pc += 1;
            }
            BcOp::SetIndex => {
                let val = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let key = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let base = ev.bc_stack.pop().unwrap_or(Val::Nil);
                if let Val::Table(ref t) = base {
                    if dbg_xtid == Some(t.borrow().id) {
                        eprintln!("[DBG XSET] pc={} key={:?} val={:?}", pc, key, val);
                    }
                    let fast = {
                        let mut tb = t.borrow_mut();
                        if tb.metatable.is_none() {
                            tb.raw_set(key.clone(), val.clone()).map_err(EvalError::Runtime)?;
                            true
                        } else {
                            false
                        }
                    };
                    if !fast {
                        ev.index_set_hosted(base, key, val, host.as_deref_mut())?;
                    }
                } else {
                    ev.index_set_hosted(base, key, val, host.as_deref_mut())?;
                }
                pc += 1;
            }
            BcOp::SetIndexInt(k) => {
                let val = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let base = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let ki = *k as i64;
                if let Val::Table(ref t) = base {
                    let mut tb = t.borrow_mut();
                    if dbg_xtid == Some(tb.id) {
                        eprintln!("[DBG XSETI] pc={} key={} val={:?}", pc, ki, val);
                    }
                    if tb.metatable.is_none() {
                        tb.raw_set_int(ki, val);
                        pc += 1;
                        continue;
                    }
                }
                ev.index_set_hosted(base, Val::Num(ki as f64), val, host.as_deref_mut())?;
                pc += 1;
            }
            BcOp::SetField(cidx) => {
                let val = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let base = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let key_ls = consts[*cidx as usize].clone();
                if let Val::Table(ref t) = base {
                    let mut tb = t.borrow_mut();
                    if tb.metatable.is_none() {
                        tb.raw_set_str(key_ls, val);
                        pc += 1;
                        continue;
                    }
                }
                ev.index_set_hosted(base, Val::Str(key_ls), val, host.as_deref_mut())?;
                pc += 1;
            }
            BcOp::AddLocalNum(s, delta) => {
                let idx = slot_base + *s as usize;
                if let Val::Num(x) = ev.bc_slots[idx] {
                    ev.bc_slots[idx] = Val::Num(x + *delta);
                } else {
                    let lhs = ev.bc_slots[idx].clone();
                    let res = ev.eval_binop_vals_hosted(
                        BinOp::Add,
                        lhs,
                        Val::Num(*delta),
                        host.as_deref_mut(),
                    )?;
                    ev.bc_slots[idx] = res;
                }
                pc += 1;
            }
            BcOp::AddBoxedNum(s, delta) => {
                if let Some(cell) = &boxed[*s as usize] {
                    let fast = {
                        let mut b = cell.borrow_mut();
                        if let Val::Num(x) = *b {
                            *b = Val::Num(x + *delta);
                            true
                        } else {
                            false
                        }
                    };
                    if !fast {
                        let lhs = cell.borrow().clone();
                        let res = ev.eval_binop_vals_hosted(
                            BinOp::Add,
                            lhs,
                            Val::Num(*delta),
                            host.as_deref_mut(),
                        )?;
                        *cell.borrow_mut() = res;
                    }
                }
                pc += 1;
            }
            BcOp::AddFreeNum(fidx, delta) => {
                let i = *fidx as usize;
                if let Some(Some(cell)) = resolved_upvals.get(i) {
                    let fast = {
                        let mut b = cell.borrow_mut();
                        if let Val::Num(x) = *b {
                            *b = Val::Num(x + *delta);
                            true
                        } else {
                            false
                        }
                    };
                    if !fast {
                        let lhs = cell.borrow().clone();
                        let res = ev.eval_binop_vals_hosted(
                            BinOp::Add,
                            lhs,
                            Val::Num(*delta),
                            host.as_deref_mut(),
                        )?;
                        *cell.borrow_mut() = res;
                    }
                } else {
                    return Err(EvalError::EnvAccessAttempt(format!(
                        "assign to global '{}'",
                        cf.free_names[i]
                    )));
                }
                pc += 1;
            }
            BcOp::BinOp(op) => {
                let r = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let l = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let res = match (&l, &r) {
                    (Val::Num(a), Val::Num(b)) => match op {
                        BinOp::Add => Val::Num(*a + *b),
                        BinOp::Sub => Val::Num(*a - *b),
                        BinOp::Mul => Val::Num(*a * *b),
                        BinOp::Div => Val::Num(*a / *b),
                        BinOp::FloorDiv => Val::Num((*a / *b).floor()),
                        BinOp::Mod => Val::Num(*a - (*a / *b).floor() * *b),
                        BinOp::Pow => Val::Num(a.powf(*b)),
                        BinOp::Eq => Val::Bool(*a == *b),
                        BinOp::Ne => Val::Bool(*a != *b),
                        BinOp::Lt => Val::Bool(*a < *b),
                        BinOp::Le => Val::Bool(*a <= *b),
                        BinOp::Gt => Val::Bool(*a > *b),
                        BinOp::Ge => Val::Bool(*a >= *b),
                        _ => ev.eval_binop_vals_hosted(*op, l, r, host.as_deref_mut())?,
                    },
                    _ => ev.eval_binop_vals_hosted(*op, l, r, host.as_deref_mut())?,
                };
                ev.bc_stack.push(res);
                pc += 1;
            }
            BcOp::UnOp(op) => {
                let v = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let res = match op {
                    UnOp::Not => Val::Bool(!v.is_truthy()),
                    UnOp::Neg => {
                        let n = v
                            .as_num()
                            .ok_or_else(|| EvalError::Runtime("attempt to negate non-number".into()))?;
                        Val::Num(-n)
                    }
                    UnOp::Len => match v {
                        Val::Str(s) => Val::Num(s.len() as f64),
                        Val::Table(t) => Val::Num(t.borrow().raw_len() as f64),
                        _ => {
                            if std::env::var("LURAPH_DBG_C2_ERR").is_ok() {
                                eprintln!("[DBG LEN_NIL_BC] val={:?} pc={} tag={:?} params={:?} consts_head={:?}", v, pc, closure.tag, closure.body.params, consts.iter().take(12).map(|s| String::from_utf8_lossy(s.as_slice()).into_owned()).collect::<Vec<_>>());
                                let lo = pc.saturating_sub(20);
                                eprintln!("[DBG LEN_NIL_CODE] {:?}", &code[lo..=pc]);
                                eprintln!("[DBG LEN_NIL_FREE] names={:?} locals={} upvals={}", cf.free_names, cf.num_locals, closure.upvals.len());
                                let sb = slot_base;
                                let mut lv = Vec::new();
                                for i in 0..cf.num_locals.min(32) {
                                    let val = if cf.boxed_slots.get(i).copied().unwrap_or(false) {
                                        boxed.get(i).and_then(|b| b.as_ref()).map(|c| c.borrow().clone()).unwrap_or(Val::Nil)
                                    } else { ev.bc_slots.get(sb + i).cloned().unwrap_or(Val::Nil) };
                                    lv.push(format!("s{}={:?}", i, val));
                                }
                                eprintln!("[DBG LEN_NIL_LOCALS] {}", lv.join(" "));
                                let stv: Vec<String> = ev.bc_stack.iter().rev().take(12).rev().map(|x| format!("{:?}", x)).collect();
                                eprintln!("[DBG LEN_NIL_STACK] {}", stv.join(" "));
                                let mut ctx9 = Vec::new();
                                let mut ctx11 = Vec::new();
                                for (ii, op) in code[..=pc].iter().enumerate() {
                                    if matches!(op, BcOp::SetLocal(9) | BcOp::InitLocal(9)) { ctx9.push(ii); }
                                    if matches!(op, BcOp::SetLocal(11) | BcOp::InitLocal(11)) { ctx11.push(ii); }
                                }
                                for (tag, positions) in [("s9", ctx9), ("s11", ctx11)] {
                                    if let Some(&last) = positions.last() {
                                        let lo = last.saturating_sub(8);
                                        eprintln!("[DBG LEN_NIL_{}] at {} ctx {:?}", tag, last, &code[lo..=last]);
                                    }
                                }
                                let rel: Vec<String> = closure.upvals.iter().take(20).map(|(n, cell)| {
                                    let cv = cell.borrow().clone();
                                    format!("{n}={}", match &cv { Val::Table(t) => { let tb=t.borrow(); format!("T{}[arr={},ent={}]", tb.id, tb.array.len(), tb.entries.len()) }, other => format!("{:?}", other).chars().take(40).collect::<String>() })
                                }).collect();
                                eprintln!("[DBG LEN_NIL_UPVALS] {}", rel.join(" "));
                                if let Val::Table(t) = ev.bc_slots.get(slot_base + 9).cloned().unwrap_or(Val::Nil) {
                                    let tb = t.borrow();
                                    let sample: Vec<String> = (1..=40i64).map(|k| format!("{}:{}", k, match tb.raw_get_int(k) { Val::Nil => "nil".into(), Val::Num(n) => format!("{}", n), Val::Str(s) => format!("S{:?}", String::from_utf8_lossy(&s[..s.len().min(16)])), other => other.type_name().into() })).collect();
                                    eprintln!("[DBG LEN_NIL_T9] id={} arr={} ent={} sample=[{}]", tb.id, tb.array.len(), tb.entries.len(), sample.join(","));
                                }
                                let rel2: Vec<String> = cf.free_names.iter().enumerate().filter(|(_, n)| n.as_str()=="R" || n.as_str()=="D").map(|(i, n)| {
                                    let v = resolved_upvals.get(i).and_then(|o| o.as_ref()).map(|c| c.borrow().clone()).unwrap_or(Val::Nil);
                                    format!("free{}={}={:?}", i, n, v)
                                }).collect();
                                eprintln!("[DBG LEN_NIL_RD] {}", rel2.join(" "));
                                for (tag, si) in [("s2", 2usize), ("s5", 5usize)] {
                                    if let Some(Val::Table(t)) = ev.bc_slots.get(slot_base + si) {
                                        let tb = t.borrow();
                                        let mut ss = Vec::new();
                                        for k in 1..=8i64 {
                                            ss.push(format!("{}:{:?}", k, match tb.raw_get_int(k) { Val::Nil => "nil".into(), Val::Str(s) => format!("S{:?}", String::from_utf8_lossy(&s[..s.len().min(24)])), Val::Num(n) => format!("N{}", n), Val::Table(tt) => format!("T{}", tt.borrow().id), other => other.type_name().to_string() }));
                                        }
                                        eprintln!("[DBG LEN_NIL_{}] id={} arr={} ent={} [{}]", tag, tb.id, tb.array.len(), tb.entries.len(), ss.join(","));
                                    }
                                }
                                let _ = std::fs::write("target/tmp_len_ast.txt", format!("{:#?}", closure.body));
                            }
                            return Err(EvalError::Runtime(format!(
                                "attempt to get length of {}",
                                v.type_name()
                            )));
                        }
                    },
                };
                ev.bc_stack.push(res);
                pc += 1;
            }
            BcOp::CompoundIndex(binop) => {
                let rhs = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let key = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let base = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let lhs = ev.index_get_hosted(base.clone(), key.clone(), host.as_deref_mut())?;
                let res = ev.eval_binop_vals_hosted(*binop, lhs, rhs, host.as_deref_mut())?;
                ev.index_set_hosted(base, key, res, host.as_deref_mut())?;
                pc += 1;
            }
            BcOp::CompoundField(cidx, binop) => {
                let rhs = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let base = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let k = Val::Str(consts[*cidx as usize].clone());
                let lhs = ev.index_get_hosted(base.clone(), k.clone(), host.as_deref_mut())?;
                let res = ev.eval_binop_vals_hosted(*binop, lhs, rhs, host.as_deref_mut())?;
                ev.index_set_hosted(base, k, res, host.as_deref_mut())?;
                pc += 1;
            }
            BcOp::Jump(tgt) => {
                pc = *tgt as usize;
            }
            BcOp::JumpIfFalse(tgt) => {
                let c = ev.bc_stack.pop().unwrap_or(Val::Nil);
                if !c.is_truthy() {
                    pc = *tgt as usize;
                } else {
                    pc += 1;
                }
            }
            BcOp::JumpIfTrue(tgt) => {
                let c = ev.bc_stack.pop().unwrap_or(Val::Nil);
                if c.is_truthy() {
                    pc = *tgt as usize;
                } else {
                    pc += 1;
                }
            }
            BcOp::JumpIfFalsyKeep(tgt) => {
                let truthy = ev.bc_stack.last().map_or(false, Val::is_truthy);
                if !truthy {
                    pc = *tgt as usize;
                } else {
                    ev.bc_stack.pop();
                    pc += 1;
                }
            }
            BcOp::JumpIfTruthyKeep(tgt) => {
                let truthy = ev.bc_stack.last().map_or(false, Val::is_truthy);
                if truthy {
                    pc = *tgt as usize;
                } else {
                    ev.bc_stack.pop();
                    pc += 1;
                }
            }
            BcOp::JumpIfFalseLocalCmpNum {
                slot,
                op,
                rhs,
                target,
                boxed: is_boxed,
                lhs_is_num,
            } => {
                let num_opt = if *is_boxed {
                    boxed[*slot as usize]
                        .as_ref()
                        .and_then(|c| c.borrow().as_num())
                } else if let Val::Num(a) = ev.bc_slots[slot_base + *slot as usize] {
                    Some(a)
                } else {
                    None
                };
                let cond_true = if let Some(a) = num_opt {
                    let b = *rhs;
                    match op {
                        BinOp::Le => a <= b,
                        BinOp::Lt => a < b,
                        BinOp::Ge => a >= b,
                        BinOp::Gt => a > b,
                        BinOp::Eq => a == b,
                        BinOp::Ne => a != b,
                        _ => false,
                    }
                } else {
                    let val = if *is_boxed {
                        boxed[*slot as usize]
                            .as_ref()
                            .map(|c| c.borrow().clone())
                            .unwrap_or(Val::Nil)
                    } else {
                        ev.bc_slots[slot_base + *slot as usize].clone()
                    };
                    let (orig_op, lv, rv) = if *lhs_is_num {
                        let o = match op {
                            BinOp::Le => BinOp::Ge,
                            BinOp::Lt => BinOp::Gt,
                            BinOp::Ge => BinOp::Le,
                            BinOp::Gt => BinOp::Lt,
                            other => *other,
                        };
                        (o, Val::Num(*rhs), val)
                    } else {
                        (*op, val, Val::Num(*rhs))
                    };
                    ev.eval_binop_vals_hosted(orig_op, lv, rv, host.as_deref_mut())?
                        .is_truthy()
                };
                if !cond_true {
                    pc = *target as usize;
                } else {
                    pc += 1;
                }
            }
            BcOp::Tick => {
                ev.tick_fast()?;
                pc += 1;
            }
            BcOp::ForNumPrep {
                ctrl_slot,
                var_slot,
                var_boxed,
                exit_pc,
            } => {
                let step = ev
                    .bc_stack
                    .pop()
                    .unwrap_or(Val::Nil)
                    .as_num()
                    .ok_or_else(|| EvalError::Runtime("for step must be number".into()))?;
                let lim = ev
                    .bc_stack
                    .pop()
                    .unwrap_or(Val::Nil)
                    .as_num()
                    .ok_or_else(|| EvalError::Runtime("for limit must be number".into()))?;
                let cur = ev
                    .bc_stack
                    .pop()
                    .unwrap_or(Val::Nil)
                    .as_num()
                    .ok_or_else(|| EvalError::Runtime("for start must be number".into()))?;
                let cs = slot_base + *ctrl_slot as usize;
                ev.bc_slots[cs] = Val::Num(cur);
                ev.bc_slots[cs + 1] = Val::Num(lim);
                ev.bc_slots[cs + 2] = Val::Num(step);
                ev.tick_fast()?;
                if (step > 0.0 && cur > lim) || (step <= 0.0 && cur < lim) {
                    pc = *exit_pc as usize;
                } else {
                    if *var_boxed {
                        boxed[*var_slot as usize] = Some(Rc::new(RefCell::new(Val::Num(cur))));
                    } else {
                        ev.bc_slots[slot_base + *var_slot as usize] = Val::Num(cur);
                    }
                    pc += 1;
                }
            }
            BcOp::ForNumStep {
                ctrl_slot,
                var_slot,
                var_boxed,
                body_pc,
            } => {
                let cs = slot_base + *ctrl_slot as usize;
                let (cur, lim, step) = match (&ev.bc_slots[cs], &ev.bc_slots[cs + 1], &ev.bc_slots[cs + 2]) {
                    (Val::Num(c), Val::Num(l), Val::Num(s)) => (*c, *l, *s),
                    _ => (0.0, -1.0, 1.0),
                };
                let next = cur + step;
                ev.tick_fast()?;
                if (step > 0.0 && next > lim) || (step <= 0.0 && next < lim) {
                    pc += 1;
                } else {
                    ev.bc_slots[cs] = Val::Num(next);
                    if *var_boxed {
                        boxed[*var_slot as usize] = Some(Rc::new(RefCell::new(Val::Num(next))));
                    } else {
                        ev.bc_slots[slot_base + *var_slot as usize] = Val::Num(next);
                    }
                    pc = *body_pc as usize;
                }
            }
            BcOp::ForGenPrep { ctrl_slot } => {
                let mut ctrl = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let mut state = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let mut iter_fn = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let general_iter_table = if let Val::Table(tbl) = &iter_fn {
                    let has_call = tbl
                        .borrow()
                        .metatable
                        .as_ref()
                        .map(|mt| !matches!(mt.borrow().raw_get_str(b"__call"), Val::Nil))
                        .unwrap_or(false);
                    if has_call { None } else { Some(tbl.clone()) }
                } else {
                    None
                };
                if let Some(tbl) = general_iter_table {
                    iter_fn = Val::Builtin(BuiltinId::Next);
                    state = Val::Table(tbl);
                    ctrl = Val::Nil;
                }
                let cs = slot_base + *ctrl_slot as usize;
                ev.bc_slots[cs] = iter_fn;
                ev.bc_slots[cs + 1] = state;
                ev.bc_slots[cs + 2] = ctrl;
                pc += 1;
            }
            BcOp::ForGenStep {
                ctrl_slot,
                nvars,
                exit_pc,
            } => {
                ev.tick_fast()?;
                let cs = slot_base + *ctrl_slot as usize;
                let iter_fn = ev.bc_slots[cs].clone();
                let state = ev.bc_slots[cs + 1].clone();
                let ctrl = ev.bc_slots[cs + 2].clone();
                let res = ev.call_val_hosted(iter_fn, vec![state, ctrl], host.as_deref_mut())?;
                let first = res.first().cloned().unwrap_or(Val::Nil);
                if matches!(first, Val::Nil) {
                    pc = *exit_pc as usize;
                } else {
                    ev.bc_slots[cs + 2] = first;
                    for i in 0..(*nvars as usize) {
                        ev.bc_stack.push(res.get(i).cloned().unwrap_or(Val::Nil));
                    }
                    pc += 1;
                }
            }
            BcOp::PushVarargOne => {
                ev.bc_stack.push(varargs.first().cloned().unwrap_or(Val::Nil));
                pc += 1;
            }
            BcOp::PushVarargMulti => {
                ev.bc_stack.extend(varargs.iter().cloned());
                last_multi = varargs.len();
                pc += 1;
            }
            BcOp::PushVarargExact(n) => {
                let want = *n as usize;
                for i in 0..want {
                    ev.bc_stack.push(varargs.get(i).cloned().unwrap_or(Val::Nil));
                }
                pc += 1;
            }
            BcOp::CallFixed { nargs, want } => {
                let n = *nargs as usize;
                let w = *want;
                let args_start = ev.bc_stack.len() - n;
                let func_pos = args_start - 1;
                match ev.bc_stack[func_pos] {
                    Val::Builtin(bid) => {
                        if w <= 1 {
                            if let Some(fast_res) =
                                try_fast_builtin_1(&mut ev.next_obj_id, bid, &ev.bc_stack[args_start..])
                            {
                                ev.tick_fast()?;
                                let val = fast_res?;
                                ev.bc_stack.truncate(func_pos);
                                if w == 1 {
                                    ev.bc_stack.push(val);
                                }
                                pc += 1;
                                continue;
                            }
                        } else if bid == BuiltinId::StringUnpack && (w == 2 || w == u16::MAX) {
                            if let Some((v1, v2)) = try_fast_string_unpack_2(&ev.bc_stack[args_start..]) {
                                ev.tick_fast()?;
                                ev.bc_stack.truncate(func_pos);
                                ev.bc_stack.push(v1);
                                ev.bc_stack.push(v2);
                                if w == u16::MAX {
                                    last_multi = 2;
                                }
                                pc += 1;
                                continue;
                            }
                        }
                    }
                    Val::Closure(ref cl) if cl.tag.is_none() => {
                        let cl = Rc::clone(cl);
                        if let Some(child_cf) = ev.get_or_compile(&cl.body) {
                            ev.tick_fast()?;
                            let pushed = if let Some(h) = host.as_deref_mut() {
                                h.push_native_frame(Val::Closure(Rc::clone(&cl)))?;
                                true
                            } else {
                                false
                            };
                            let ret = exec_compiled_in_place(
                                ev,
                                &child_cf,
                                &cl,
                                args_start,
                                n,
                                func_pos,
                                w,
                                host.as_deref_mut(),
                            );
                            if pushed {
                                if let Some(h) = host.as_deref_mut() {
                                    h.pop_native_frame();
                                }
                            }
                            let nret = ret?;
                            if w == u16::MAX {
                                last_multi = nret;
                            }
                            pc += 1;
                            continue;
                        }
                    }
                    _ => {}
                }
                let args_vec: Vec<Val> = ev.bc_stack.drain(args_start..).collect();
                let func = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let res = ev.call_val_hosted(func, args_vec, host.as_deref_mut())?;
                push_call_results(&mut ev.bc_stack, res, w, &mut last_multi);
                pc += 1;
            }
            BcOp::CallOpen { fixed_args, want } => {
                let n = *fixed_args as usize + last_multi;
                let w = *want;
                let args_start = ev.bc_stack.len() - n;
                let args_vec: Vec<Val> = ev.bc_stack.drain(args_start..).collect();
                let func = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let res = ev.call_val_hosted(func, args_vec, host.as_deref_mut())?;
                push_call_results(&mut ev.bc_stack, res, w, &mut last_multi);
                pc += 1;
            }
            BcOp::CallIndexFixed { nargs, want } => {
                let n = *nargs as usize;
                let w = *want;
                let args_start = ev.bc_stack.len() - n;
                let key_pos = args_start - 1;
                let base_pos = key_pos - 1;
                // Ultra-fast lookup for `outer_table[int_slot](args)` (the #1 call in Stage 2!)
                if !ev.has_synth_native_factories {
                    if let Val::Table(ref t) = ev.bc_stack[base_pos] {
                        let f_fast = {
                            let tb = t.borrow();
                            let v = tb.raw_get(&ev.bc_stack[key_pos]);
                            if !matches!(v, Val::Nil) || tb.metatable.is_none() {
                                Some(v)
                            } else {
                                None
                            }
                        };
                        match f_fast {
                            Some(Val::Builtin(bid)) if w <= 1 => {
                                if let Some(fast_res) = try_fast_builtin_1(
                                    &mut ev.next_obj_id,
                                    bid,
                                    &ev.bc_stack[args_start..],
                                ) {
                                    ev.tick_fast()?;
                                    let val = fast_res?;
                                    ev.bc_stack.truncate(base_pos);
                                    if w == 1 {
                                        ev.bc_stack.push(val);
                                    }
                                    pc += 1;
                                    continue;
                                }
                            }
                            Some(Val::Builtin(BuiltinId::StringUnpack)) if w == 2 || w == u16::MAX => {
                                if let Some((v1, v2)) = try_fast_string_unpack_2(&ev.bc_stack[args_start..]) {
                                    ev.tick_fast()?;
                                    ev.bc_stack.truncate(base_pos);
                                    ev.bc_stack.push(v1);
                                    ev.bc_stack.push(v2);
                                    if w == u16::MAX {
                                        last_multi = 2;
                                    }
                                    pc += 1;
                                    continue;
                                }
                            }
                            Some(Val::Closure(cl)) if cl.tag.is_none() => {
                                if let Some(child_cf) = ev.get_or_compile(&cl.body) {
                                    ev.tick_fast()?;
                                    let pushed = if let Some(h) = host.as_deref_mut() {
                                        h.push_native_frame(Val::Closure(Rc::clone(&cl)))?;
                                        true
                                    } else {
                                        false
                                    };
                                    let ret = exec_compiled_in_place(
                                        ev,
                                        &child_cf,
                                        &cl,
                                        args_start,
                                        n,
                                        base_pos,
                                        w,
                                        host.as_deref_mut(),
                                    );
                                    if pushed {
                                        if let Some(h) = host.as_deref_mut() {
                                            h.pop_native_frame();
                                        }
                                    }
                                    let nret = ret?;
                                    if w == u16::MAX {
                                        last_multi = nret;
                                    }
                                    pc += 1;
                                    continue;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                let args_vec: Vec<Val> = ev.bc_stack.drain(args_start..).collect();
                let kv = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let bv = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let mut f = ev.index_get_hosted(bv.clone(), kv.clone(), host.as_deref_mut())?;
                if matches!(f, Val::Nil) && ev.has_synth_native_factories {
                    f = ev.maybe_synth_native_factory(bv, kv);
                }
                let res = ev.call_val_hosted(f, args_vec, host.as_deref_mut())?;
                push_call_results(&mut ev.bc_stack, res, w, &mut last_multi);
                pc += 1;
            }
            BcOp::CallIndexOpen { fixed_args, want } => {
                let n = *fixed_args as usize + last_multi;
                let w = *want;
                let args_start = ev.bc_stack.len() - n;
                let args_vec: Vec<Val> = ev.bc_stack.drain(args_start..).collect();
                let kv = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let bv = ev.bc_stack.pop().unwrap_or(Val::Nil);
                let mut f = ev.index_get_hosted(bv.clone(), kv.clone(), host.as_deref_mut())?;
                if matches!(f, Val::Nil) && ev.has_synth_native_factories {
                    f = ev.maybe_synth_native_factory(bv, kv);
                }
                let res = ev.call_val_hosted(f, args_vec, host.as_deref_mut())?;
                push_call_results(&mut ev.bc_stack, res, w, &mut last_multi);
                pc += 1;
            }
            BcOp::MethodCallFixed {
                method_const,
                nargs,
                want,
            } => {
                let n = *nargs as usize;
                let w = *want;
                let args_start = ev.bc_stack.len() - n;
                let base_pos = args_start - 1;
                let method_ls = &consts[*method_const as usize];
                let f = match &ev.bc_stack[base_pos] {
                    Val::Table(t) => {
                        let tb = t.borrow();
                        let v = tb.raw_get_str(method_ls.as_slice());
                        if !matches!(v, Val::Nil) || tb.metatable.is_none() {
                            v
                        } else {
                            let b = ev.bc_stack[base_pos].clone();
                            drop(tb);
                            ev.index_get_hosted(b, Val::Str(method_ls.clone()), host.as_deref_mut())?
                        }
                    }
                    _ => {
                        let b = ev.bc_stack[base_pos].clone();
                        ev.index_get_hosted(b, Val::Str(method_ls.clone()), host.as_deref_mut())?
                    }
                };
                // Args including `self` start at `base_pos`!
                let total_args = n + 1;
                match f {
                    Val::Builtin(bid) if w <= 1 => {
                        if let Some(fast_res) = try_fast_builtin_1(
                            &mut ev.next_obj_id,
                            bid,
                            &ev.bc_stack[base_pos..],
                        ) {
                            ev.tick_fast()?;
                            let val = fast_res?;
                            ev.bc_stack.truncate(base_pos);
                            if w == 1 {
                                ev.bc_stack.push(val);
                            }
                            pc += 1;
                            continue;
                        }
                    }
                    Val::Closure(cl) if cl.tag.is_none() => {
                        if let Some(child_cf) = ev.get_or_compile(&cl.body) {
                            ev.tick_fast()?;
                            let pushed = if let Some(h) = host.as_deref_mut() {
                                h.push_native_frame(Val::Closure(Rc::clone(&cl)))?;
                                true
                            } else {
                                false
                            };
                            let ret = exec_compiled_in_place(
                                ev,
                                &child_cf,
                                &cl,
                                base_pos,
                                total_args,
                                base_pos,
                                w,
                                host.as_deref_mut(),
                            );
                            if pushed {
                                if let Some(h) = host.as_deref_mut() {
                                    h.pop_native_frame();
                                }
                            }
                            let nret = ret?;
                            if w == u16::MAX {
                                last_multi = nret;
                            }
                            pc += 1;
                            continue;
                        }
                        let args_vec: Vec<Val> = ev.bc_stack.drain(base_pos..).collect();
                        let res = ev.call_val_hosted(Val::Closure(cl), args_vec, host.as_deref_mut())?;
                        push_call_results(&mut ev.bc_stack, res, w, &mut last_multi);
                        pc += 1;
                        continue;
                    }
                    _ => {}
                }
                let args_vec: Vec<Val> = ev.bc_stack.drain(base_pos..).collect();
                let res = ev.call_val_hosted(f, args_vec, host.as_deref_mut())?;
                push_call_results(&mut ev.bc_stack, res, w, &mut last_multi);
                pc += 1;
            }
            BcOp::MethodCallOpen {
                method_const,
                fixed_args,
                want,
            } => {
                let n = *fixed_args as usize + last_multi;
                let w = *want;
                let args_start = ev.bc_stack.len() - n;
                let base_pos = args_start - 1;
                let method_ls = consts[*method_const as usize].clone();
                let b = ev.bc_stack[base_pos].clone();
                let f = ev.index_get_hosted(b, Val::Str(method_ls), host.as_deref_mut())?;
                let args_vec: Vec<Val> = ev.bc_stack.drain(base_pos..).collect();
                let res = ev.call_val_hosted(f, args_vec, host.as_deref_mut())?;
                push_call_results(&mut ev.bc_stack, res, w, &mut last_multi);
                pc += 1;
            }
            BcOp::ReturnFixed(n) => {
                let cnt = *n as usize;
                return Ok(finalize_return_in_place(&mut ev.bc_stack, ret_base, cnt, ret_want));
            }
            BcOp::ReturnOpen(fixed) => {
                let cnt = *fixed as usize + last_multi;
                return Ok(finalize_return_in_place(&mut ev.bc_stack, ret_base, cnt, ret_want));
            }
            BcOp::MakeClosure(sub_idx) => {
                let proto = &cf.subfuncs[*sub_idx as usize];
                let mut upvals: Vec<(String, Rc<RefCell<Val>>)> =
                    Vec::with_capacity(closure.upvals.len() + proto.capture_locals.len());
                // Include parent's upvals that are not shadowed by `proto.capture_locals`
                for (pname, pcell) in &closure.upvals {
                    if !proto.capture_locals.iter().any(|(ln, _)| ln == pname) {
                        upvals.push((pname.clone(), pcell.clone()));
                    }
                }
                for (lname, slot) in &proto.capture_locals {
                    let cell = match &boxed[*slot as usize] {
                        Some(c) => c.clone(),
                        None => {
                            let c = Rc::new(RefCell::new(Val::Nil));
                            boxed[*slot as usize] = Some(c.clone());
                            c
                        }
                    };
                    upvals.push((lname.clone(), cell));
                }
                let id = ev.next_id();
                ev.bc_stack.push(Val::Closure(Rc::new(Closure {
                    id,
                    body: Rc::clone(&proto.body),
                    upvals,
                    tag: None,
                })));
                pc += 1;
            }
        }
    }
}

#[inline]
fn finalize_return_in_place(stack: &mut Vec<Val>, ret_base: usize, cnt: usize, want: u16) -> usize {
    if want == 0 {
        stack.truncate(ret_base);
        return 0;
    }
    let src_start = stack.len().saturating_sub(cnt);
    if want == u16::MAX {
        if src_start > ret_base {
            for i in 0..cnt {
                stack.swap(ret_base + i, src_start + i);
            }
            stack.truncate(ret_base + cnt);
        }
        return cnt;
    }
    let w = want as usize;
    let keep = cnt.min(w);
    if src_start == ret_base {
        if cnt > w {
            stack.truncate(ret_base + w);
        } else if cnt < w {
            stack.resize(ret_base + w, Val::Nil);
        }
    } else {
        for i in 0..keep {
            stack.swap(ret_base + i, src_start + i);
        }
        stack.truncate(ret_base + keep);
        if keep < w {
            stack.resize(ret_base + w, Val::Nil);
        }
    }
    w
}

#[inline]
fn push_call_results(stack: &mut Vec<Val>, res: Vec<Val>, want: u16, last_multi: &mut usize) {
    if want == 0 {
        return;
    }
    if want == 1 {
        stack.push(res.into_iter().next().unwrap_or(Val::Nil));
        return;
    }
    if want == u16::MAX {
        *last_multi = res.len();
        stack.extend(res);
        return;
    }
    let w = want as usize;
    let take = res.len().min(w);
    stack.extend(res.into_iter().take(take));
    for _ in take..w {
        stack.push(Val::Nil);
    }
}
