use std::collections::HashMap;
use std::fmt::Write;

use crate::cfg::CfgBuildStats;
use crate::deser::value::fmt_num;
use crate::deser::ProtoId;
use crate::ir::{IrBinOp, IrModule, IrUnOp};
use crate::opt::{
    collect_mutated_upvals, infer_module_semantics, is_valid_luau_ident_bytes, optimize_func_with,
    OutExpr, OutLhs, OutStmt,
};
use crate::structurer::{is_vm_bootstrap_func, structure_func, StructuredFunc};
use crate::vm::LiftedVmFactory;

#[derive(Debug, Clone)]
pub struct CodegenOptions {
    pub keep_bootstrap: bool,
    pub source_name: String,
}

/// Optimize, structure, and emit clean, valid, precedence-aware Luau source for an `IrModule`.
pub fn emit_module_luau(
    module: &mut IrModule,
    stats: &CfgBuildStats,
    opts: &CodegenOptions,
) -> String {
    // 1. Collect module-wide mutated upvalues so read-only captured constants (e.g. `UDim2.new`, `task.spawn`, `fn_K`)
    //    propagate cleanly across calls while truly mutated upvalues stay conservatively sound!
    let mutated_upvals = collect_mutated_upvals(module);
    for f in &mut module.funcs {
        if !stats.unpacked_chunk2 && is_vm_bootstrap_func(f, module.root_proto_id) {
            f.is_bootstrap = true;
        }
        optimize_func_with(f, Some(&mutated_upvals));
    }

    // 2. Assign stable function names
    let mut proto_names: HashMap<ProtoId, String> = HashMap::new();
    for f in &module.funcs {
        let name = if f.proto_id == module.root_proto_id {
            "main".to_string()
        } else if f.is_native_jit {
            format!("jit_{}", f.proto_id)
        } else {
            format!("fn_{}", f.proto_id)
        };
        proto_names.insert(f.proto_id, name);
    }

    // 2b. Run module-wide Roblox Full-API-Dump semantic type inference & event callback parameter naming
    let sem_map = infer_module_semantics(module);

    // 3. Structure every kept function
    let mut structured: Vec<StructuredFunc> = Vec::new();
    let mut root_func: Option<StructuredFunc> = None;
    for f in &module.funcs {
        let sem = sem_map.get(&f.proto_id);
        if f.proto_id == module.root_proto_id {
            root_func = Some(structure_func(f, proto_names.clone(), sem));
        } else if opts.keep_bootstrap || !f.is_bootstrap {
            structured.push(structure_func(f, proto_names.clone(), sem));
        }
    }
    structured.sort_by_key(|f| f.proto_id);

    // 4. Emit header & pretty Luau source
    let mut out = String::with_capacity(16 * 1024);
    let lift_pct = if stats.total_instrs + stats.unlifted_instrs > 0 {
        (stats.total_instrs as f64 / (stats.total_instrs + stats.unlifted_instrs) as f64) * 100.0
    } else {
        100.0
    };
    let _ = writeln!(out, "-- Deobfuscated from Luraph v15.2 by luraph_deobf");
    let _ = writeln!(out, "-- Source: {}", opts.source_name);
    if stats.unpacked_chunk2 {
        let _ = writeln!(
            out,
            "-- Stage-2.5: Unpacked Chunk #2 (user root=proto#{}, bootstrap_steps={})",
            module.root_proto_id, stats.unpack_vm_steps
        );
    } else if let Some(ref note) = stats.unpack_note {
        let clean_note = note.replace('\n', " ").replace('\r', "");
        let _ = writeln!(out, "-- Stage-2.5: Fallback Chunk #1 ({})", clean_note);
    }
    let _ = writeln!(
        out,
        "-- Protos: {} VM + {} native JIT | Blocks: {} | Ops lifted: {} ({:.2}%) | SMC: xorshift={}, dyn_unpack={}, lazy_xor={}",
        stats.vm_protos_lifted,
        stats.native_protos_discovered,
        stats.total_blocks,
        stats.total_instrs,
        lift_pct,
        stats.smc_xorshifts,
        stats.smc_dyn_unpacks,
        stats.smc_lazy_xors
    );
    let _ = writeln!(out);

    // Forward-declare all non-root helper functions so mutual/out-of-order references always resolve
    if !structured.is_empty() {
        let names: Vec<&str> = structured.iter().map(|f| f.name.as_str()).collect();
        for chunk in names.chunks(20) {
            let _ = writeln!(out, "local {}", chunk.join(", "));
        }
        let _ = writeln!(out);
    }

    // Emit each helper function
    for sf in &structured {
        emit_helper_function(&mut out, sf);
        let _ = writeln!(out);
    }

    // Emit main entry body at top level
    if let Some(root) = root_func {
        emit_top_level_decls(&mut out, &root, 0);
        emit_stmt_list(&mut out, &root.body, 0);
    }

    out
}

/// Format a clean Luau-comment VM ISA & handler report for standalone Stage-2 VMs
/// (e.g. `776fcb7df2cee0f9.lua`) or files with corrupted payload streams.
pub fn format_vm_isa_report(
    source_name: &str,
    diagnostic: &str,
    factories: &HashMap<String, LiftedVmFactory>,
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "-- Luraph v15.2 Static VM ISA Report (luraph_deobf)");
    let _ = writeln!(out, "-- Source: {}", source_name);
    let _ = writeln!(out, "-- Diagnostic: {}", diagnostic);
    let _ = writeln!(out, "-- Detected VM Factories: {}", factories.len());
    let mut keys: Vec<&String> = factories.keys().collect();
    keys.sort();
    for k in keys {
        let lf = &factories[k];
        let pct = if lf.total_handlers > 0 {
            (lf.lifted_handlers as f64 / lf.total_handlers as f64) * 100.0
        } else {
            100.0
        };
        let _ = writeln!(out, "--");
        let _ = writeln!(
            out,
            "-- Factory [{}]: dispatchers={} handlers={}/{} ({:.2}% lifted) pcall_wrapped={}",
            k,
            lf.dispatchers.len(),
            lf.lifted_handlers,
            lf.total_handlers,
            pct,
            lf.roles.is_pcall_wrapped
        );
        let _ = writeln!(
            out,
            "--   int_cols={:?} const_cols={:?} init_disp_arg={:?} entry_pc_arg={:?} chunk_arg={:?}",
            lf.roles.int_col_names,
            lf.roles.const_col_names,
            lf.roles.init_disp_arg_idx,
            lf.roles.entry_pc_arg_idx,
            lf.roles.chunk_arg_idx
        );
        let mut disp_ids: Vec<u32> = lf.dispatchers.keys().copied().collect();
        disp_ids.sort_unstable();
        for did in disp_ids {
            let d = &lf.dispatchers[&did];
            let _ = writeln!(
                out,
                "--   Dispatcher #{}: op_col={} handlers={}",
                did,
                d.op_col,
                d.handlers.len()
            );
        }
    }
    out
}

fn emit_helper_function(out: &mut String, sf: &StructuredFunc) {
    let mut sig_parts = sf.params.clone();
    if sf.is_vararg {
        sig_parts.push("...".to_string());
    }
    let kind_tag = if sf.is_native_jit {
        "native JIT"
    } else {
        "VM proto"
    };
    let _ = writeln!(
        out,
        "-- {} #{}",
        kind_tag, sf.proto_id
    );
    let _ = writeln!(out, "{} = function({})", sf.name, sig_parts.join(", "));
    emit_top_level_decls(out, sf, 1);
    emit_stmt_list(out, &sf.body, 1);
    let _ = writeln!(out, "end");
}

fn emit_top_level_decls(out: &mut String, sf: &StructuredFunc, indent: usize) {
    let mut decls: Vec<String> = Vec::new();
    if sf.uses_rt {
        decls.push("_LPH_RT".to_string());
    }
    if sf.uses_chunk {
        decls.push("_LPH_CHUNK".to_string());
    }
    if sf.uses_regs_table {
        decls.push("_regs".to_string());
    }
    for &u in &sf.upvals_used {
        decls.push(format!("uv{}", u));
    }
    for l in &sf.locals {
        if !decls.contains(l) {
            decls.push(l.clone());
        }
    }
    for chunk in decls.chunks(16) {
        write_indent(out, indent);
        let _ = writeln!(out, "local {}", chunk.join(", "));
    }
}

fn write_indent(out: &mut String, indent: usize) {
    for _ in 0..indent {
        out.push_str("    ");
    }
}

fn emit_stmt_list(out: &mut String, stmts: &[OutStmt], indent: usize) {
    for stmt in stmts {
        let is_terminal = matches!(
            stmt,
            OutStmt::Return(_) | OutStmt::Break | OutStmt::Continue
        );
        emit_stmt(out, stmt, indent);
        if is_terminal {
            // Luau strictly forbids any statement after `return`/`break`/`continue` in the same block!
            break;
        }
    }
}

fn emit_stmt(out: &mut String, stmt: &OutStmt, indent: usize) {
    match stmt {
        OutStmt::LocalDecl(names) => {
            if names.is_empty() {
                return;
            }
            for chunk in names.chunks(16) {
                write_indent(out, indent);
                let _ = writeln!(out, "local {}", chunk.join(", "));
            }
        }
        OutStmt::LocalAssign { names, values } => {
            if names.is_empty() {
                return;
            }
            write_indent(out, indent);
            out.push_str("local ");
            out.push_str(&names.join(", "));
            out.push_str(" = ");
            if values.is_empty() {
                out.push_str("nil");
            } else {
                for (i, v) in values.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    emit_expr(out, v, 0);
                }
            }
            out.push('\n');
        }
        OutStmt::Assign { targets, values } => {
            if targets.is_empty() {
                return;
            }
            write_indent(out, indent);
            // Prefix `;` when LHS starts with `(` (parenthesized prefix expr) so Luau never parses it as calling the previous line!
            if let OutLhs::Index(base, _) = &targets[0] {
                if !is_natural_prefix_expr(base) {
                    out.push(';');
                }
            }
            for (i, t) in targets.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                emit_lhs(out, t);
            }
            out.push_str(" = ");
            if values.is_empty() {
                out.push_str("nil");
            } else {
                for (i, v) in values.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    emit_expr(out, v, 0);
                }
            }
            out.push('\n');
        }
        OutStmt::ExprCall(e) => {
            // Guarantee valid Luau call-statement syntax (prefix `;` if call receiver starts with `(`)
            write_indent(out, indent);
            match e {
                OutExpr::Call { func, .. } => {
                    if !is_natural_prefix_expr(func) {
                        out.push(';');
                    }
                    emit_expr(out, e, 0);
                }
                OutExpr::MethodCall { obj, .. } => {
                    if !is_natural_prefix_expr(obj) {
                        out.push(';');
                    }
                    emit_expr(out, e, 0);
                }
                other => {
                    out.push_str("local _ = ");
                    emit_expr(out, other, 0);
                }
            }
            out.push('\n');
        }
        OutStmt::Return(vals) => {
            write_indent(out, indent);
            if vals.is_empty() {
                out.push_str("return\n");
            } else {
                out.push_str("return ");
                for (i, v) in vals.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    emit_expr(out, v, 0);
                }
                out.push('\n');
            }
        }
        OutStmt::Break => {
            write_indent(out, indent);
            out.push_str("break\n");
        }
        OutStmt::Continue => {
            write_indent(out, indent);
            out.push_str("continue\n");
        }
        OutStmt::Comment(text) => {
            write_indent(out, indent);
            let clean = text.replace('\n', " ").replace('\r', "");
            let _ = writeln!(out, "-- {}", clean);
        }
        OutStmt::If {
            cond,
            then_body,
            elseifs,
            else_body,
        } => {
            write_indent(out, indent);
            out.push_str("if ");
            emit_expr(out, cond, 0);
            out.push_str(" then\n");
            emit_stmt_list(out, then_body, indent + 1);
            for (ec, eb) in elseifs {
                write_indent(out, indent);
                out.push_str("elseif ");
                emit_expr(out, ec, 0);
                out.push_str(" then\n");
                emit_stmt_list(out, eb, indent + 1);
            }
            if !else_body.is_empty() {
                write_indent(out, indent);
                out.push_str("else\n");
                emit_stmt_list(out, else_body, indent + 1);
            }
            write_indent(out, indent);
            out.push_str("end\n");
        }
        OutStmt::While { cond, body } => {
            write_indent(out, indent);
            out.push_str("while ");
            emit_expr(out, cond, 0);
            out.push_str(" do\n");
            emit_stmt_list(out, body, indent + 1);
            write_indent(out, indent);
            out.push_str("end\n");
        }
        OutStmt::Repeat { body, cond } => {
            write_indent(out, indent);
            out.push_str("repeat\n");
            emit_stmt_list(out, body, indent + 1);
            write_indent(out, indent);
            out.push_str("until ");
            emit_expr(out, cond, 0);
            out.push('\n');
        }
        OutStmt::ForNum {
            var,
            start,
            limit,
            step,
            body,
        } => {
            write_indent(out, indent);
            let _ = write!(out, "for {} = ", var);
            emit_expr(out, start, 0);
            out.push_str(", ");
            emit_expr(out, limit, 0);
            if !matches!(step, OutExpr::Num(n) if *n == 1.0) {
                out.push_str(", ");
                emit_expr(out, step, 0);
            }
            out.push_str(" do\n");
            emit_stmt_list(out, body, indent + 1);
            write_indent(out, indent);
            out.push_str("end\n");
        }
        OutStmt::ForGen { vars, iters, body } => {
            write_indent(out, indent);
            let vlist = if vars.is_empty() {
                "_".to_string()
            } else {
                vars.join(", ")
            };
            let _ = write!(out, "for {} in ", vlist);
            if iters.is_empty() {
                out.push_str("pairs({})");
            } else {
                for (i, it) in iters.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    emit_expr(out, it, 0);
                }
            }
            out.push_str(" do\n");
            emit_stmt_list(out, body, indent + 1);
            write_indent(out, indent);
            out.push_str("end\n");
        }
        OutStmt::Irreducible {
            state_var,
            init_state,
            cases,
        } => {
            write_indent(out, indent);
            let _ = writeln!(out, "local {} = {}", state_var, init_state);
            write_indent(out, indent);
            out.push_str("while true do\n");
            for (i, (st_id, cbody)) in cases.iter().enumerate() {
                write_indent(out, indent + 1);
                if i == 0 {
                    let _ = writeln!(out, "if {} == {} then", state_var, st_id);
                } else {
                    let _ = writeln!(out, "elseif {} == {} then", state_var, st_id);
                }
                emit_stmt_list(out, cbody, indent + 2);
            }
            if !cases.is_empty() {
                write_indent(out, indent + 1);
                out.push_str("else\n");
                write_indent(out, indent + 2);
                out.push_str("break\n");
                write_indent(out, indent + 1);
                out.push_str("end\n");
            } else {
                write_indent(out, indent + 1);
                out.push_str("break\n");
            }
            write_indent(out, indent);
            out.push_str("end\n");
        }
    }
}

fn emit_lhs(out: &mut String, lhs: &OutLhs) {
    match lhs {
        OutLhs::Var(n) | OutLhs::Global(n) => out.push_str(n),
        OutLhs::Upval(u) => {
            let _ = write!(out, "uv{}", u);
        }
        OutLhs::Index(base, key) => {
            emit_prefix_expr(out, base);
            emit_index_suffix(out, key);
        }
    }
}

fn is_natural_prefix_expr(e: &OutExpr) -> bool {
    matches!(
        e,
        OutExpr::Var(_)
            | OutExpr::Global(_)
            | OutExpr::GlobalPath(_)
            | OutExpr::Upval(_)
            | OutExpr::Env
            | OutExpr::Builtin(_)
            | OutExpr::FnRef(_, _)
            | OutExpr::Index { .. }
            | OutExpr::Call { .. }
            | OutExpr::MethodCall { .. }
    )
}

fn emit_prefix_expr(out: &mut String, e: &OutExpr) {
    if is_natural_prefix_expr(e) {
        emit_expr(out, e, 100);
    } else {
        out.push('(');
        emit_expr(out, e, 0);
        out.push(')');
    }
}

fn emit_index_suffix(out: &mut String, key: &OutExpr) {
    if let OutExpr::Str(bs) = key {
        if is_valid_luau_ident_bytes(bs) {
            out.push('.');
            out.push_str(&String::from_utf8_lossy(bs));
            return;
        }
    }
    out.push('[');
    emit_expr(out, key, 0);
    out.push(']');
}

/// Luau binary operator precedence (returns `None` for bitwise ops emitted as `bit32.*(...)` calls).
fn binop_prec(op: IrBinOp) -> Option<(u8, u8, &'static str)> {
    Some(match op {
        IrBinOp::Eq => (3, 4, "=="),
        IrBinOp::Ne => (3, 4, "~="),
        IrBinOp::Lt => (3, 4, "<"),
        IrBinOp::Le => (3, 4, "<="),
        IrBinOp::Gt => (3, 4, ">"),
        IrBinOp::Ge => (3, 4, ">="),
        IrBinOp::Concat => (5, 5, ".."), // right-associative
        IrBinOp::Add => (6, 7, "+"),
        IrBinOp::Sub => (6, 7, "-"),
        IrBinOp::Mul => (8, 9, "*"),
        IrBinOp::Div => (8, 9, "/"),
        IrBinOp::FloorDiv => (8, 9, "//"),
        IrBinOp::Mod => (8, 9, "%"),
        IrBinOp::Pow => (11, 11, "^"), // right-associative
        _ => return None,
    })
}

fn emit_expr(out: &mut String, expr: &OutExpr, min_prec: u8) {
    match expr {
        OutExpr::Nil => out.push_str("nil"),
        OutExpr::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        OutExpr::Num(n) => {
            let s = fmt_num(*n);
            let needs_paren = min_prec > 10 && (s.starts_with('-') || s.contains('/'));
            if needs_paren {
                out.push('(');
                out.push_str(&s);
                out.push(')');
            } else {
                out.push_str(&s);
            }
        }
        OutExpr::Str(bs) => emit_luau_string(out, bs),
        OutExpr::Roblox(r) => out.push_str(&r.luau_expr()),
        OutExpr::Builtin(b) => out.push_str(b.luau_name()),
        OutExpr::GlobalPath(parts) => out.push_str(&parts.join(".")),
        OutExpr::Var(n) | OutExpr::Global(n) => out.push_str(n),
        OutExpr::Upval(u) => {
            let _ = write!(out, "uv{}", u);
        }
        OutExpr::Env => out.push_str("_ENV"),
        OutExpr::Vararg => out.push_str("..."),
        OutExpr::FnRef(_, name) => out.push_str(name),
        OutExpr::BinOp { op, lhs, rhs } => {
            if let Some((prec, rhs_prec, sym)) = binop_prec(*op) {
                let wrap = prec < min_prec;
                if wrap {
                    out.push('(');
                }
                emit_expr(out, lhs, prec);
                let _ = write!(out, " {} ", sym);
                emit_expr(out, rhs, rhs_prec);
                if wrap {
                    out.push(')');
                }
            } else {
                match op {
                    IrBinOp::BitXor => {
                        out.push_str("bit32.bxor(");
                        emit_expr(out, lhs, 0);
                        out.push_str(", ");
                        emit_expr(out, rhs, 0);
                        out.push(')');
                    }
                    IrBinOp::BitAnd => {
                        out.push_str("bit32.band(");
                        emit_expr(out, lhs, 0);
                        out.push_str(", ");
                        emit_expr(out, rhs, 0);
                        out.push(')');
                    }
                    IrBinOp::BitOr => {
                        out.push_str("bit32.bor(");
                        emit_expr(out, lhs, 0);
                        out.push_str(", ");
                        emit_expr(out, rhs, 0);
                        out.push(')');
                    }
                    IrBinOp::BitLshift => {
                        out.push_str("bit32.lshift(");
                        emit_expr(out, lhs, 0);
                        out.push_str(", ");
                        emit_expr(out, rhs, 0);
                        out.push(')');
                    }
                    IrBinOp::BitRshift => {
                        out.push_str("bit32.rshift(");
                        emit_expr(out, lhs, 0);
                        out.push_str(", ");
                        emit_expr(out, rhs, 0);
                        out.push(')');
                    }
                    IrBinOp::BitArshift => {
                        out.push_str("bit32.arshift(");
                        emit_expr(out, lhs, 0);
                        out.push_str(", ");
                        emit_expr(out, rhs, 0);
                        out.push(')');
                    }
                    IrBinOp::BitLrotate => {
                        out.push_str("bit32.lrotate(");
                        emit_expr(out, lhs, 0);
                        out.push_str(", ");
                        emit_expr(out, rhs, 0);
                        out.push(')');
                    }
                    IrBinOp::BitRrotate => {
                        out.push_str("bit32.rrotate(");
                        emit_expr(out, lhs, 0);
                        out.push_str(", ");
                        emit_expr(out, rhs, 0);
                        out.push(')');
                    }
                    IrBinOp::Imul32 => {
                        out.push_str("bit32.band(");
                        emit_expr(out, lhs, 8);
                        out.push_str(" * ");
                        emit_expr(out, rhs, 9);
                        out.push_str(", 4294967295)");
                    }
                    _ => unreachable!(),
                }
            }
        }
        OutExpr::UnOp { op, val } => match op {
            IrUnOp::Neg => {
                let wrap = 10 < min_prec;
                if wrap {
                    out.push('(');
                }
                out.push('-');
                // Guard against `--` turning into a Lua comment when negating a negative number!
                if matches!(val.as_ref(), OutExpr::Num(n) if *n < 0.0)
                    || matches!(val.as_ref(), OutExpr::UnOp { op: IrUnOp::Neg, .. })
                {
                    out.push('(');
                    emit_expr(out, val, 0);
                    out.push(')');
                } else {
                    emit_expr(out, val, 10);
                }
                if wrap {
                    out.push(')');
                }
            }
            IrUnOp::Not => {
                let wrap = 10 < min_prec;
                if wrap {
                    out.push('(');
                }
                out.push_str("not ");
                emit_expr(out, val, 10);
                if wrap {
                    out.push(')');
                }
            }
            IrUnOp::Len => {
                let wrap = 10 < min_prec;
                if wrap {
                    out.push('(');
                }
                out.push('#');
                emit_expr(out, val, 10);
                if wrap {
                    out.push(')');
                }
            }
            IrUnOp::BitNot => {
                out.push_str("bit32.bnot(");
                emit_expr(out, val, 0);
                out.push(')');
            }
            IrUnOp::ToU32 => {
                out.push_str("bit32.bor(");
                emit_expr(out, val, 0);
                out.push_str(", 0)");
            }
        },
        OutExpr::Index { base, key } => {
            emit_prefix_expr(out, base);
            emit_index_suffix(out, key);
        }
        OutExpr::Call { func, args } => {
            emit_prefix_expr(out, func);
            out.push('(');
            for (i, a) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                emit_expr(out, a, 0);
            }
            out.push(')');
        }
        OutExpr::MethodCall { obj, method, args } => {
            emit_prefix_expr(out, obj);
            let _ = write!(out, ":{}(", method);
            for (i, a) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                emit_expr(out, a, 0);
            }
            out.push(')');
        }
        OutExpr::Table(fields) => {
            if fields.is_empty() {
                out.push_str("{}");
            } else {
                out.push_str("{ ");
                for (i, (k, v)) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    if let Some(ke) = k {
                        if let OutExpr::Str(bs) = ke {
                            if is_valid_luau_ident_bytes(bs) {
                                out.push_str(&String::from_utf8_lossy(bs));
                                out.push_str(" = ");
                                emit_expr(out, v, 0);
                                continue;
                            }
                        }
                        out.push('[');
                        emit_expr(out, ke, 0);
                        out.push_str("] = ");
                    }
                    emit_expr(out, v, 0);
                }
                out.push_str(" }");
            }
        }
        OutExpr::UnpackPack(p) => {
            out.push_str("table.unpack(");
            emit_expr(out, p, 0);
            out.push_str(", 1, ");
            emit_prefix_expr(out, p);
            out.push_str(".n)");
        }
        OutExpr::UnpackSlice(p, start) => {
            out.push_str("table.unpack(");
            emit_expr(out, p, 0);
            let _ = write!(out, ", {}, ", start);
            emit_prefix_expr(out, p);
            out.push_str(".n)");
        }
    }
}

pub fn emit_luau_string(out: &mut String, bytes: &[u8]) {
    out.push('"');
    for &b in bytes {
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            0x20..=0x7E => out.push(b as char),
            _ => {
                // Always 3-digit zero-padded decimal escape so a following ASCII digit never merges!
                let _ = write!(out, "\\{:03}", b);
            }
        }
    }
    out.push('"');
}
