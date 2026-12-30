use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::luau::ast::*;
use crate::stage1::extract_outer_setmetatable;

use super::eval::{EvalError, Evaluator, RawProtoCapture, RawProtoKind};
use super::value::*;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OuterEntryRole {
    Builtin(BuiltinId),
    VmFactory,
    InternalCffHelper,
    UserJitFactory,
    ChunkDecryptor,
    ForIterHelper,
    DeserializerMethod,
    Other,
}

pub struct Stage2Session {
    pub evaluator: Evaluator,
    pub outer_table: Rc<RefCell<LuaTable>>,
    pub outer_roles: HashMap<String, OuterEntryRole>,
    pub vm_factories: HashMap<String, Rc<FuncBody>>,
    pub native_factories: HashMap<String, Rc<FuncBody>>,
    pub entry_method: String,
    pub root_closure: Option<Val>,
    pub root_proto_id: Option<ProtoId>,
    pub eval_steps: u64,
}

pub fn classify_outer_table(
    fields: &[TableField],
) -> (
    HashMap<String, OuterEntryRole>,
    HashMap<String, Rc<FuncBody>>,
    HashMap<String, Rc<FuncBody>>,
) {
    let mut roles = HashMap::new();
    let mut vm_factories = HashMap::new();
    let mut native_factories = HashMap::new();

    for field in fields {
        let (key_str, is_int_key, val) = match field {
            TableField::NameVal(name, v) => (name.clone(), false, v),
            TableField::KeyVal(k, v) => {
                if let Some(n) = k.as_i64() {
                    (format!("{}", n), true, v)
                } else if let Expr::Str(s) = k.strip_parens() {
                    (String::from_utf8_lossy(s).into_owned(), false, v)
                } else {
                    continue;
                }
            }
            TableField::ArrayVal(_) => continue,
        };

        if let Some(bid) = expr_to_builtin(val) {
            roles.insert(key_str, OuterEntryRole::Builtin(bid));
            continue;
        }

        if let Expr::Func(fb) = val.strip_parens() {
            if is_int_key && is_vm_factory(fb) {
                roles.insert(key_str.clone(), OuterEntryRole::VmFactory);
                vm_factories.insert(key_str, Rc::new(fb.clone()));
            } else if is_int_key && is_curried_native_closure(fb) {
                let role = classify_curried_native(fb);
                roles.insert(key_str.clone(), role);
                native_factories.insert(key_str, Rc::new(fb.clone()));
            } else if is_for_iter_helper(fb) {
                roles.insert(key_str, OuterEntryRole::ForIterHelper);
            } else {
                roles.insert(key_str, OuterEntryRole::DeserializerMethod);
            }
        } else {
            roles.insert(key_str, OuterEntryRole::Other);
        }
    }

    (roles, vm_factories, native_factories)
}

pub fn expr_to_builtin(expr: &Expr) -> Option<BuiltinId> {
    match expr.strip_parens() {
        Expr::Ident(s) => BuiltinId::from_name(s),
        Expr::Field { base, field } => {
            let b = base.as_ident()?;
            let full = format!("{}.{}", b, field);
            BuiltinId::from_name(&full)
        }
        Expr::Call { func, args } if args.is_empty() && func.as_ident() == Some("getfenv") => {
            Some(BuiltinId::Getfenv)
        }
        _ => None,
    }
}

fn is_vm_factory(fb: &FuncBody) -> bool {
    if fb.params.len() < 10 {
        return false;
    }
    let mut found = false;
    scan_for_vm_loop(&fb.body, &mut found);
    found
}

fn scan_for_vm_loop(stmts: &[Stmt], found: &mut bool) {
    if *found {
        return;
    }
    for s in stmts {
        if crate::stage1::infinite_vm_loop_body(s).is_some() {
            *found = true;
            return;
        }
        match s {
            Stmt::LocalFunc { body, .. } | Stmt::FuncDecl { body, .. } => {
                scan_for_vm_loop(&body.body, found);
            }
            Stmt::Local { values, .. } | Stmt::Assign { values, .. } | Stmt::Return(values) => {
                for e in values {
                    scan_expr_for_vm_loop(e, found);
                }
            }
            Stmt::Call(e) => scan_expr_for_vm_loop(e, found),
            Stmt::If {
                then_body,
                elseifs,
                else_body,
                ..
            } => {
                scan_for_vm_loop(then_body, found);
                for (_, b) in elseifs {
                    scan_for_vm_loop(b, found);
                }
                if let Some(eb) = else_body {
                    scan_for_vm_loop(eb, found);
                }
            }
            Stmt::Do(b) | Stmt::Repeat { body: b, .. } => scan_for_vm_loop(b, found),
            _ => {}
        }
    }
}

fn scan_expr_for_vm_loop(e: &Expr, found: &mut bool) {
    if *found {
        return;
    }
    match e.strip_parens() {
        Expr::Func(fb) => scan_for_vm_loop(&fb.body, found),
        Expr::Call { func, args } => {
            scan_expr_for_vm_loop(func, found);
            for a in args {
                scan_expr_for_vm_loop(a, found);
            }
        }
        _ => {}
    }
}

/// Checks if a function has the curried shape:
/// `function(K, ...) return function(upvals, ...) ... return function(...) ... end end end`
fn is_curried_native_closure(fb: &FuncBody) -> bool {
    let Some(Stmt::Return(vals)) = fb.body.last() else {
        return false;
    };
    if vals.len() != 1 {
        return false;
    }
    let Expr::Func(inner1) = vals[0].strip_parens() else {
        return false;
    };
    let Some(Stmt::Return(vals2)) = inner1.body.last() else {
        return false;
    };
    vals2.len() == 1 && matches!(vals2[0].strip_parens(), Expr::Func(_))
}

fn classify_curried_native(fb: &FuncBody) -> OuterEntryRole {
    // Check inner body for internal Stage-2.5 signatures:
    // - LCG key evolver: contains `% 268435456`
    // - Nil-index trap: contains `[nil]`
    // - Chunk decryptor (`[1]` / `[40]`): contains `16843009` and method call on `K` (`M:DO` / `K:OT`)
    // - RC4 CFF helper (`[42]` / `[52]`): contains `255` & `16` & `24` & `8` bit shifts
    let mut has_lcg_mod = false;
    let mut has_16843009 = false;
    let mut has_nil_index = false;
    let mut has_self_method_call = false;
    let mut has_255 = false;
    let mut has_shift_24 = false;

    scan_native_markers(
        &fb.body,
        &mut has_lcg_mod,
        &mut has_16843009,
        &mut has_nil_index,
        &mut has_self_method_call,
        &mut has_255,
        &mut has_shift_24,
    );

    if has_16843009 && has_self_method_call {
        OuterEntryRole::ChunkDecryptor
    } else if has_lcg_mod || has_nil_index || (has_255 && has_shift_24) {
        OuterEntryRole::InternalCffHelper
    } else {
        OuterEntryRole::UserJitFactory
    }
}

fn scan_native_markers(
    stmts: &[Stmt],
    has_lcg: &mut bool,
    has_16843009: &mut bool,
    has_nil_idx: &mut bool,
    has_mcall: &mut bool,
    has_255: &mut bool,
    has_24: &mut bool,
) {
    for s in stmts {
        match s {
            Stmt::Local { values, .. } | Stmt::Assign { values, .. } | Stmt::Return(values) => {
                for e in values {
                    scan_native_expr(e, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
                }
            }
            Stmt::CompoundAssign { target, value, .. } => {
                scan_native_expr(target, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
                scan_native_expr(value, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
            }
            Stmt::Call(e) => scan_native_expr(e, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24),
            Stmt::While { cond, body } | Stmt::Repeat { body, cond } => {
                scan_native_expr(cond, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
                scan_native_markers(body, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
            }
            Stmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                scan_native_expr(cond, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
                scan_native_markers(then_body, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
                for (c, b) in elseifs {
                    scan_native_expr(c, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
                    scan_native_markers(b, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
                }
                if let Some(eb) = else_body {
                    scan_native_markers(eb, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
                }
            }
            Stmt::Do(b) => scan_native_markers(b, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24),
            Stmt::ForNum { body, .. } | Stmt::ForGen { body, .. } => {
                scan_native_markers(body, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
            }
            Stmt::LocalFunc { body, .. } | Stmt::FuncDecl { body, .. } => {
                scan_native_markers(&body.body, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
            }
            Stmt::Break | Stmt::Continue => {}
        }
    }
}

fn scan_native_expr(
    e: &Expr,
    has_lcg: &mut bool,
    has_16843009: &mut bool,
    has_nil_idx: &mut bool,
    has_mcall: &mut bool,
    has_255: &mut bool,
    has_24: &mut bool,
) {
    match e {
        Expr::Num(n) => {
            if *n == 268435456.0 {
                *has_lcg = true;
            } else if *n == 16843009.0 {
                *has_16843009 = true;
            } else if *n == 255.0 {
                *has_255 = true;
            } else if *n == 24.0 {
                *has_24 = true;
            }
        }
        Expr::Index { base, key } => {
            if matches!(key.strip_parens(), Expr::Nil) {
                *has_nil_idx = true;
            }
            scan_native_expr(base, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
            scan_native_expr(key, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
        }
        Expr::MethodCall { base, args, .. } => {
            *has_mcall = true;
            scan_native_expr(base, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
            for a in args {
                scan_native_expr(a, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
            }
        }
        Expr::Call { func, args } => {
            scan_native_expr(func, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
            for a in args {
                scan_native_expr(a, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
            }
        }
        Expr::BinOp { left, right, .. } => {
            scan_native_expr(left, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
            scan_native_expr(right, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
        }
        Expr::UnOp { expr, .. } | Expr::Paren(expr) | Expr::Field { base: expr, .. } => {
            scan_native_expr(expr, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
        }
        Expr::Func(fb) => {
            scan_native_markers(&fb.body, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
        }
        Expr::Table(fields) => {
            for f in fields {
                match f {
                    TableField::KeyVal(k, v) => {
                        scan_native_expr(k, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
                        scan_native_expr(v, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
                    }
                    TableField::NameVal(_, v) | TableField::ArrayVal(v) => {
                        scan_native_expr(v, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
                    }
                }
            }
        }
        Expr::IfExpr {
            cond,
            then_expr,
            elseifs,
            else_expr,
        } => {
            scan_native_expr(cond, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
            scan_native_expr(then_expr, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
            for (c, t) in elseifs {
                scan_native_expr(c, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
                scan_native_expr(t, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
            }
            scan_native_expr(else_expr, has_lcg, has_16843009, has_nil_idx, has_mcall, has_255, has_24);
        }
        _ => {}
    }
}

fn is_for_iter_helper(fb: &FuncBody) -> bool {
    fb.params.len() == 4
        && fb.body.len() == 3
        && matches!(fb.body[2], Stmt::ForGen { .. })
}

/// Executes Stage-2 deserialization + Stage-2.5 internal bootstrapper in the strict pure-data
/// sandbox, returning immediately BEFORE any user script instruction executes!
pub fn deserialize_stage2(
    stage2_chunk: &Chunk,
    external_bytecode: Option<&[u8]>,
) -> Result<Stage2Session, String> {
    let (fields, entry_method) = extract_outer_setmetatable(stage2_chunk)
        .ok_or_else(|| "Stage-2 chunk lacks outer setmetatable({...}, {}):<entry>()".to_string())?;

    let (outer_roles, vm_factories, native_factories) = classify_outer_table(fields);

    // Budget: 40M steps handles even 2.2 MB scripts
    let mut ev = Evaluator::new(40_000_000);
    for (k, r) in &outer_roles {
        match r {
            OuterEntryRole::ChunkDecryptor => {
                ev.chunk_decryptor_keys.insert(k.clone());
            }
            OuterEntryRole::UserJitFactory => {
                ev.user_jit_keys.insert(k.clone());
            }
            _ => {}
        }
    }
    let outer_table = ev
        .build_outer_table(fields, &vm_factories, &native_factories)
        .map_err(|e| format!("failed to build Stage-2 outer table: {}", e))?;

    // Invoke `outer_table:<entry_method>(bytecode?)` — deserializes the outer chunk and
    // returns the top-level closure without executing a single instruction of it.
    let entry_fn = outer_table.borrow().raw_get_str(entry_method.as_bytes());
    let mut call_args = vec![Val::Table(outer_table.clone())];
    if let Some(bc) = external_bytecode {
        call_args.push(ev.new_buf_val(bc.to_vec()));
    }

    let result = ev.call_val(entry_fn, call_args);
    let root_closure = match result {
        Ok(vals) => vals.into_iter().next(),
        Err(EvalError::EnvAccessAttempt(msg)) => {
            return Err(format!("Stage-2 hit EnvSentinel unexpectedly: {}", msg));
        }
        Err(e) => return Err(format!("Stage-2 deserialization failed: {}", e)),
    };

    let root_proto_id = root_closure.as_ref().and_then(|v| match v {
        Val::Closure(c) => ev.closure_to_proto.get(&c.id).copied(),
        _ => None,
    });

    let eval_steps = ev.steps;
    Ok(Stage2Session {
        evaluator: ev,
        outer_table,
        outer_roles,
        vm_factories,
        native_factories,
        entry_method: entry_method.to_string(),
        root_closure,
        root_proto_id,
        eval_steps,
    })
}

impl Stage2Session {
    /// Materializes a lazy constant `const_table[pc]` via Luraph's own `__index` decoder in the sandbox!
    pub fn decode_const_at(
        &mut self,
        const_table: &Rc<RefCell<LuaTable>>,
        pc: usize,
    ) -> Result<Val, EvalError> {
        self.evaluator
            .index_get(Val::Table(const_table.clone()), Val::Num(pc as f64))
    }

    pub fn user_protos(&self) -> Vec<&RawProtoCapture> {
        self.evaluator
            .captured_protos
            .iter()
            .filter(|p| !p.was_invoked || Some(p.id) == self.root_proto_id)
            .collect()
    }

    pub fn summary(&self) -> (usize, usize, usize, bool) {
        let total = self.evaluator.captured_protos.len();
        let vm_count = self
            .evaluator
            .captured_protos
            .iter()
            .filter(|p| p.kind == RawProtoKind::Vm)
            .count();
        let native_count = total - vm_count;
        let has_root = self.root_proto_id.is_some();
        (total, vm_count, native_count, has_root)
    }

    pub fn find_chunk_decryptor_keys(&self) -> HashSet<String> {
        self.outer_roles
            .iter()
            .filter_map(|(k, r)| {
                if *r == OuterEntryRole::ChunkDecryptor {
                    Some(k.clone())
                } else {
                    None
                }
            })
            .collect()
    }

    /// Deep-clones the pure-data Stage-2 session (preserving shared table/buffer/upval aliasing)
    /// so retries, probes, and fallback CFG avoid re-running the Stage-2 deserializer.
    pub fn deep_clone(&self) -> Self {
        let mut cloner = super::eval::DeepCloner::new();
        let evaluator = self.evaluator.deep_clone_with(&mut cloner);
        let outer_table = cloner.clone_table(&self.outer_table);
        let root_closure = self.root_closure.as_ref().map(|v| cloner.clone_val(v));
        Self {
            evaluator,
            outer_table,
            outer_roles: self.outer_roles.clone(),
            vm_factories: self.vm_factories.clone(),
            native_factories: self.native_factories.clone(),
            entry_method: self.entry_method.clone(),
            root_closure,
            root_proto_id: self.root_proto_id,
            eval_steps: self.eval_steps,
        }
    }
}
