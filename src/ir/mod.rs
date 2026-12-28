use std::fmt;

use crate::deser::{BuiltinId, ProtoId, RobloxConst};
use crate::luau::ast::{BinOp, UnOp};

pub type BlockId = usize;

#[derive(Debug, Clone, PartialEq)]
pub enum ConstVal {
    Nil,
    Bool(bool),
    Num(f64),
    Str(Vec<u8>),
    Roblox(RobloxConst),
    Builtin(BuiltinId),
    ProtoRef(ProtoId),
    /// Resolved immutable Luau/Roblox global or member chain (e.g. `game`, `Instance.new`, `UDim2.new`, `Enum.Axis.Y`)
    GlobalPath(Vec<String>),
    RawOpaque(String),
}

impl ConstVal {
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            ConstVal::Num(n) if n.is_finite() && n.fract() == 0.0 => Some(*n as i64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&[u8]> {
        match self {
            ConstVal::Str(s) => Some(s),
            _ => None,
        }
    }
}

impl fmt::Display for ConstVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConstVal::Nil => write!(f, "nil"),
            ConstVal::Bool(b) => write!(f, "{}", b),
            ConstVal::Num(n) => write!(f, "{}", crate::deser::value::fmt_num(*n)),
            ConstVal::Str(s) => {
                let preview: String = s
                    .iter()
                    .take(40)
                    .map(|&b| {
                        if (0x20..0x7f).contains(&b) && b != b'"' && b != b'\\' {
                            (b as char).to_string()
                        } else {
                            format!("\\{}", b)
                        }
                    })
                    .collect();
                write!(f, "\"{}{}\"", preview, if s.len() > 40 { "..." } else { "" })
            }
            ConstVal::Roblox(r) => write!(f, "{}", r.luau_expr()),
            ConstVal::Builtin(b) => write!(f, "{}", b.luau_name()),
            ConstVal::ProtoRef(pid) => write!(f, "proto#{}", pid),
            ConstVal::GlobalPath(parts) => write!(f, "{}", parts.join(".")),
            ConstVal::RawOpaque(s) => write!(f, "<{}>", s),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IrBinOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
    Concat,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    BitXor,
    BitAnd,
    BitOr,
    BitLshift,
    BitRshift,
    BitArshift,
    BitLrotate,
    BitRrotate,
    Imul32,
}

impl IrBinOp {
    pub fn from_ast(op: BinOp) -> Option<Self> {
        Some(match op {
            BinOp::Add => Self::Add,
            BinOp::Sub => Self::Sub,
            BinOp::Mul => Self::Mul,
            BinOp::Div => Self::Div,
            BinOp::FloorDiv => Self::FloorDiv,
            BinOp::Mod => Self::Mod,
            BinOp::Pow => Self::Pow,
            BinOp::Concat => Self::Concat,
            BinOp::Eq => Self::Eq,
            BinOp::Ne => Self::Ne,
            BinOp::Lt => Self::Lt,
            BinOp::Le => Self::Le,
            BinOp::Gt => Self::Gt,
            BinOp::Ge => Self::Ge,
            BinOp::And | BinOp::Or => return None,
        })
    }

    pub fn from_bit32(bid: BuiltinId) -> Option<Self> {
        Some(match bid {
            BuiltinId::Bit32Bxor => Self::BitXor,
            BuiltinId::Bit32Band => Self::BitAnd,
            BuiltinId::Bit32Bor => Self::BitOr,
            BuiltinId::Bit32Lshift => Self::BitLshift,
            BuiltinId::Bit32Rshift => Self::BitRshift,
            BuiltinId::Bit32Arshift => Self::BitArshift,
            BuiltinId::Bit32Lrotate => Self::BitLrotate,
            BuiltinId::Bit32Rrotate => Self::BitRrotate,
            _ => return None,
        })
    }

    pub fn is_cmp(self) -> bool {
        matches!(
            self,
            Self::Eq | Self::Ne | Self::Lt | Self::Le | Self::Gt | Self::Ge
        )
    }

    pub fn invert_cmp(self) -> Option<Self> {
        Some(match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Lt => Self::Ge,
            Self::Le => Self::Gt,
            Self::Gt => Self::Le,
            Self::Ge => Self::Lt,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IrUnOp {
    Neg,
    Not,
    Len,
    BitNot,
    ToU32,
}

impl IrUnOp {
    pub fn from_ast(op: UnOp) -> Self {
        match op {
            UnOp::Neg => Self::Neg,
            UnOp::Not => Self::Not,
            UnOp::Len => Self::Len,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum IrVal {
    Reg(u32),
    Const(ConstVal),
    Upval { idx: u32, is_cell: bool },
    Env,
    Chunk,
    VmInternal(String),
    RuntimeTable,
    RuntimeField(String),
    Vararg,
    KeyReg(u8),
    /// Dynamic register address `R[base + R[off]]` (rare fused indexing)
    DynReg(Box<IrVal>, Box<IrVal>),
}

impl fmt::Display for IrVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IrVal::Reg(r) => write!(f, "r{}", r),
            IrVal::Const(c) => write!(f, "{}", c),
            IrVal::Upval { idx, is_cell } => {
                if *is_cell {
                    write!(f, "uv{}", idx)
                } else {
                    write!(f, "uv{}_val", idx)
                }
            }
            IrVal::Env => write!(f, "_ENV"),
            IrVal::Chunk => write!(f, "_LPH_CHUNK"),
            IrVal::VmInternal(s) => write!(f, "_LPH_{}", s),
            IrVal::RuntimeTable => write!(f, "_LPH_RT"),
            IrVal::RuntimeField(k) => write!(f, "_LPH_RT[{}]", k),
            IrVal::Vararg => write!(f, "..."),
            IrVal::KeyReg(k) => write!(f, "key{}", k),
            IrVal::DynReg(a, b) => write!(f, "r[{} + {}]", a, b),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum CallArgs {
    Fixed(Vec<IrVal>),
    Range {
        base: u32,
        count: u32,
    },
    RangeWithPack {
        fixed: Vec<IrVal>,
        pack_reg: u32,
    },
    RangeOpen {
        base: u32,
        fixed_count: u32,
        pack_reg: u32,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum CallRets {
    None,
    Single(u32),
    Multi(Vec<u32>),
    Range { base: u32, count: u32 },
    Pack(u32),
}

#[derive(Debug, Clone, PartialEq)]
pub enum ReturnVals {
    Empty,
    Fixed(Vec<IrVal>),
    Range { base: u32, end: u32 },
    Pack(u32),
    FixedPlusPack { fixed: Vec<IrVal>, pack_reg: u32 },
}

#[derive(Debug, Clone, PartialEq)]
pub enum UpvalCaptureSpec {
    /// Captures local register `reg` as a mutable cell
    OpenReg(u32),
    /// Copies local register `reg` by value (immutable upval)
    CopyReg(u32),
    /// Inherits parent upvalue `idx`
    ParentUpval(u32),
    /// Captures a contiguous register range `[reg .. reg + len)`
    VarargRange { reg: u32, len: u32 },
}

#[derive(Debug, Clone, PartialEq)]
pub enum IrCond {
    Truthy(IrVal),
    Falsy(IrVal),
    Cmp {
        op: IrBinOp,
        lhs: IrVal,
        rhs: IrVal,
    },
}

impl IrCond {
    pub fn invert(&self) -> Self {
        match self {
            IrCond::Truthy(v) => IrCond::Falsy(v.clone()),
            IrCond::Falsy(v) => IrCond::Truthy(v.clone()),
            IrCond::Cmp { op, lhs, rhs } => {
                if let Some(inv) = op.invert_cmp() {
                    IrCond::Cmp {
                        op: inv,
                        lhs: lhs.clone(),
                        rhs: rhs.clone(),
                    }
                } else {
                    IrCond::Falsy(lhs.clone())
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum IrOp {
    Move {
        dst: u32,
        src: IrVal,
    },
    MoveDyn {
        dst_base: IrVal,
        dst_off: IrVal,
        src: IrVal,
    },
    LoadGlobal {
        dst: u32,
        key: IrVal,
    },
    SetGlobal {
        key: IrVal,
        val: IrVal,
    },
    GetTable {
        dst: u32,
        tbl: IrVal,
        key: IrVal,
    },
    SetTable {
        tbl: IrVal,
        key: IrVal,
        val: IrVal,
    },
    NewTable {
        dst: u32,
    },
    SetList {
        tbl_reg: u32,
        start_reg: u32,
        count: u32,
        offset: u32,
        vararg_reg: Option<u32>,
    },
    /// Normalized `SetList` with explicit element `IrVal`s (unpins registers for propagation, DSE & web splitting)
    SetListFixed {
        tbl: IrVal,
        offset: u32,
        elems: Vec<IrVal>,
        vararg_reg: Option<u32>,
    },
    BinOp {
        dst: u32,
        op: IrBinOp,
        lhs: IrVal,
        rhs: IrVal,
    },
    UnOp {
        dst: u32,
        op: IrUnOp,
        val: IrVal,
    },
    BuiltinCall {
        dst: Option<u32>,
        builtin: BuiltinId,
        args: Vec<IrVal>,
    },
    MethodPrep {
        dst_base: u32,
        obj: IrVal,
        method: IrVal,
    },
    Call {
        func: IrVal,
        args: CallArgs,
        rets: CallRets,
    },
    /// Fused `MethodPrep` + `Call` (`obj:method(args...)`), enabling full propagation, web splitting & Roblox typing
    MethodCall {
        obj: IrVal,
        method: String,
        args: CallArgs,
        rets: CallRets,
    },
    PackRange {
        dst: u32,
        start_reg: u32,
        end_reg: u32,
    },
    PackSlice {
        dst: u32,
        src_pack_reg: u32,
        start_idx: u32,
    },
    VarargLoad {
        base_reg: u32,
        count: u32,
        pack_rest: bool,
    },
    GetUpval {
        dst: u32,
        idx: u32,
        is_cell: bool,
    },
    SetUpval {
        idx: u32,
        is_cell: bool,
        val: IrVal,
    },
    GetUpvalTable {
        dst: u32,
        idx: u32,
        is_cell: bool,
        key: IrVal,
    },
    SetUpvalTable {
        idx: u32,
        is_cell: bool,
        key: IrVal,
        val: IrVal,
    },
    NewClosure {
        dst: u32,
        proto_id: ProtoId,
        upvals: Vec<UpvalCaptureSpec>,
    },
    CloseUpvals {
        regs: Vec<u32>,
    },
    SetKey {
        key_idx: u8,
        val: IrVal,
    },
    GetKey {
        dst: u32,
        key_idx: u8,
    },
    ForNumPrep {
        base_reg: u32,
    },
    ForGenPrep {
        base_reg: u32,
        var_count: u32,
    },
    ForPop,
    ClearRegs {
        start: u32,
        end: u32,
    },
    Nop,
    Unlifted {
        disp: u32,
        opcode: u32,
        pc: usize,
        note: String,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum Terminator {
    Jump(BlockId),
    CondJump {
        cond: IrCond,
        then_bb: BlockId,
        else_bb: BlockId,
    },
    ForNumStep {
        var_reg: u32,
        body_bb: BlockId,
        exit_bb: BlockId,
    },
    ForGenStep {
        base_reg: u32,
        var_regs: Vec<u32>,
        body_bb: BlockId,
        exit_bb: BlockId,
    },
    Return(ReturnVals),
    TailCall {
        func: IrVal,
        args: CallArgs,
    },
    IndirectJump {
        reg: u32,
        targets: Vec<(i64, BlockId)>,
    },
    Unreachable,
}

impl Terminator {
    pub fn successors(&self) -> Vec<BlockId> {
        match self {
            Terminator::Jump(b) => vec![*b],
            Terminator::CondJump { then_bb, else_bb, .. } => {
                if then_bb == else_bb {
                    vec![*then_bb]
                } else {
                    vec![*then_bb, *else_bb]
                }
            }
            Terminator::ForNumStep { body_bb, exit_bb, .. }
            | Terminator::ForGenStep { body_bb, exit_bb, .. } => vec![*body_bb, *exit_bb],
            Terminator::IndirectJump { targets, .. } => {
                let mut v: Vec<BlockId> = targets.iter().map(|(_, b)| *b).collect();
                v.sort_unstable();
                v.dedup();
                v
            }
            Terminator::Return(_) | Terminator::TailCall { .. } | Terminator::Unreachable => {
                Vec::new()
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct BasicBlock {
    pub id: BlockId,
    pub start_pc: usize,
    pub disp_id: u32,
    pub ops: Vec<(usize, IrOp)>, // (origin pc, op)
    pub term: Terminator,
}

#[derive(Debug, Clone)]
pub struct IrFunc {
    pub proto_id: ProtoId,
    pub name: String,
    pub num_params: u32,
    pub is_vararg: bool,
    pub num_upvals: u32,
    pub is_bootstrap: bool,
    pub is_native_jit: bool,
    pub entry: BlockId,
    pub blocks: Vec<BasicBlock>,
    pub total_instrs_lifted: usize,
    pub unlifted_instrs: usize,
}

impl IrFunc {
    pub fn dump_text(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "func {} (proto#{}, params={}, vararg={}, blocks={}, lifted={}, unlifted={})\n",
            self.name,
            self.proto_id,
            self.num_params,
            self.is_vararg,
            self.blocks.len(),
            self.total_instrs_lifted,
            self.unlifted_instrs
        ));
        for bb in &self.blocks {
            out.push_str(&format!("  bb{} [disp={} pc={}]:\n", bb.id, bb.disp_id, bb.start_pc));
            for (pc, op) in &bb.ops {
                out.push_str(&format!("    {:4}: {:?}\n", pc, op));
            }
            out.push_str(&format!("    TERM: {:?}\n", bb.term));
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct IrModule {
    pub root_proto_id: ProtoId,
    pub funcs: Vec<IrFunc>,
}
