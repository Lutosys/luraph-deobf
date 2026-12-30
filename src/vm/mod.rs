pub mod dispatch;
pub mod lifter;
pub mod roles;

use std::collections::HashMap;
use std::rc::Rc;

use crate::deser::OuterEntryRole;
use crate::luau::ast::FuncBody;

pub use dispatch::{extract_dispatchers, DispatcherInfo, HandlerAst, UNRESOLVED_DISP_ID};
pub use lifter::{
    lift_vm_factory, DynColPatch, DynSplitMode, DynValSrc, LiftedVmFactory, SeedSource,
    TmplCallArgs, TmplCallRets, TmplCond, TmplOp, TmplReturnVals, TmplTerm, TmplVal,
    UpvalKindMap, VarintScheme, VmHandlerSemantics,
};
pub use roles::{analyze_vm_roles, VmFactoryRoles, VmRole};

pub fn analyze_all_vm_factories(
    vm_factories: &HashMap<String, Rc<FuncBody>>,
    outer_roles: &HashMap<String, OuterEntryRole>,
) -> HashMap<String, LiftedVmFactory> {
    let mut out = HashMap::new();
    for (key, fb) in vm_factories {
        if let Some(lifted) = lift_vm_factory(key, fb, outer_roles) {
            out.insert(key.clone(), lifted);
        }
    }
    out
}
