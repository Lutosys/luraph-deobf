pub mod builder;
pub mod smc;
pub mod unicode_norm;

pub use builder::{
    build_module_cfg, build_module_cfg_with_hints, build_module_cfg_with_vm, CfgBuildStats,
};
pub use smc::{apply_dynamic_unpack, apply_lazy_buf_xor, apply_xorshift29, resolve_seed};

use crate::ir::IrModule;

/// Format a human-readable disassembly dump of an `IrModule` (`--dump-disasm` / `--dump-ir`).
pub fn format_ir_module(module: &IrModule) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "-- IrModule (root=proto#{}, funcs={})\n",
        module.root_proto_id,
        module.funcs.len()
    ));
    for f in &module.funcs {
        out.push_str(&f.dump_text());
        out.push('\n');
    }
    out
}
