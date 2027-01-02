use std::cell::RefCell;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::Deref;
use std::rc::Rc;

use crate::fast_hash::FxHashMap;
use crate::luau::ast::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BuiltinId {
    // Globals
    Pcall,
    Xpcall,
    Error,
    Assert,
    Type,
    Typeof,
    Tonumber,
    Tostring,
    Select,
    Next,
    Pairs,
    Ipairs,
    Unpack,
    Rawget,
    Rawset,
    Rawequal,
    Rawlen,
    Getmetatable,
    Setmetatable,
    Getfenv,
    Setfenv,
    Loadstring,
    Newproxy,

    // buffer.*
    BufferCreate,
    BufferFromstring,
    BufferTostring,
    BufferLen,
    BufferReadi8,
    BufferReadu8,
    BufferReadi16,
    BufferReadu16,
    BufferReadi32,
    BufferReadu32,
    BufferReadf32,
    BufferReadf64,
    BufferWritei8,
    BufferWriteu8,
    BufferWritei16,
    BufferWriteu16,
    BufferWritei32,
    BufferWriteu32,
    BufferWritef32,
    BufferWritef64,
    BufferReadstring,
    BufferWritestring,
    BufferCopy,
    BufferFill,
    BufferReadbits,
    BufferWritebits,

    // bit32.*
    Bit32Bxor,
    Bit32Band,
    Bit32Bor,
    Bit32Bnot,
    Bit32Lshift,
    Bit32Rshift,
    Bit32Arshift,
    Bit32Lrotate,
    Bit32Rrotate,
    Bit32Extract,
    Bit32Replace,
    Bit32Btest,
    Bit32Countlz,
    Bit32Countrz,
    Bit32Byteswap,

    // table.*
    TableCreate,
    TableMove,
    TablePack,
    TableUnpack,
    TableConcat,
    TableInsert,
    TableRemove,
    TableClear,
    TableClone,
    TableFind,
    TableSort,
    TableMaxn,
    TableGetn,

    // string.*
    StringByte,
    StringChar,
    StringSub,
    StringGsub,
    StringMatch,
    StringGmatch,
    StringFind,
    StringRep,
    StringFormat,
    StringPack,
    StringUnpack,
    StringPacksize,
    StringLen,
    StringLower,
    StringUpper,
    StringReverse,
    StringSplit,

    // math.*
    MathFloor,
    MathCeil,
    MathAbs,
    MathMin,
    MathMax,
    MathSqrt,
    MathPow,
    MathFmod,
    MathModf,
    MathLdexp,
    MathFrexp,
    MathLog,
    MathExp,
    MathSin,
    MathCos,
    MathTan,
    MathClamp,
    MathRound,
    MathSign,

    // coroutine.*
    CoroutineCreate,
    CoroutineWrap,
    CoroutineResume,
    CoroutineYield,
    CoroutineStatus,
    CoroutineClose,
    CoroutineIsyieldable,
    CoroutineRunning,

    // Roblox pure math value constructors
    Vector2New,
    Vector3New,
    VectorCreate,
    Color3New,
    Color3FromRgb,
    Color3FromHsv,
    UDimNew,
    UDim2New,
    RectNew,
    CFrameNew,

    // Internal iterator helpers
    IpairsIter,
    GmatchIter,
}

impl BuiltinId {
    pub fn from_name(path: &str) -> Option<Self> {
        Some(match path {
            "pcall" => Self::Pcall,
            "xpcall" => Self::Xpcall,
            "error" => Self::Error,
            "assert" => Self::Assert,
            "type" => Self::Type,
            "typeof" => Self::Typeof,
            "tonumber" => Self::Tonumber,
            "tostring" => Self::Tostring,
            "select" => Self::Select,
            "next" => Self::Next,
            "pairs" => Self::Pairs,
            "ipairs" => Self::Ipairs,
            "unpack" => Self::Unpack,
            "rawget" => Self::Rawget,
            "rawset" => Self::Rawset,
            "rawequal" => Self::Rawequal,
            "rawlen" => Self::Rawlen,
            "getmetatable" => Self::Getmetatable,
            "setmetatable" => Self::Setmetatable,
            "getfenv" => Self::Getfenv,
            "setfenv" => Self::Setfenv,
            "loadstring" | "load" => Self::Loadstring,
            "newproxy" => Self::Newproxy,

            "buffer.create" => Self::BufferCreate,
            "buffer.fromstring" => Self::BufferFromstring,
            "buffer.tostring" => Self::BufferTostring,
            "buffer.len" => Self::BufferLen,
            "buffer.readi8" => Self::BufferReadi8,
            "buffer.readu8" => Self::BufferReadu8,
            "buffer.readi16" => Self::BufferReadi16,
            "buffer.readu16" => Self::BufferReadu16,
            "buffer.readi32" => Self::BufferReadi32,
            "buffer.readu32" => Self::BufferReadu32,
            "buffer.readf32" => Self::BufferReadf32,
            "buffer.readf64" => Self::BufferReadf64,
            "buffer.writei8" => Self::BufferWritei8,
            "buffer.writeu8" => Self::BufferWriteu8,
            "buffer.writei16" => Self::BufferWritei16,
            "buffer.writeu16" => Self::BufferWriteu16,
            "buffer.writei32" => Self::BufferWritei32,
            "buffer.writeu32" => Self::BufferWriteu32,
            "buffer.writef32" => Self::BufferWritef32,
            "buffer.writef64" => Self::BufferWritef64,
            "buffer.readstring" => Self::BufferReadstring,
            "buffer.writestring" => Self::BufferWritestring,
            "buffer.copy" => Self::BufferCopy,
            "buffer.fill" => Self::BufferFill,
            "buffer.readbits" => Self::BufferReadbits,
            "buffer.writebits" => Self::BufferWritebits,

            "bit32.bxor" => Self::Bit32Bxor,
            "bit32.band" => Self::Bit32Band,
            "bit32.bor" => Self::Bit32Bor,
            "bit32.bnot" => Self::Bit32Bnot,
            "bit32.lshift" => Self::Bit32Lshift,
            "bit32.rshift" => Self::Bit32Rshift,
            "bit32.arshift" => Self::Bit32Arshift,
            "bit32.lrotate" => Self::Bit32Lrotate,
            "bit32.rrotate" => Self::Bit32Rrotate,
            "bit32.extract" => Self::Bit32Extract,
            "bit32.replace" => Self::Bit32Replace,
            "bit32.btest" => Self::Bit32Btest,
            "bit32.countlz" => Self::Bit32Countlz,
            "bit32.countrz" => Self::Bit32Countrz,
            "bit32.byteswap" => Self::Bit32Byteswap,

            "table.create" => Self::TableCreate,
            "table.move" => Self::TableMove,
            "table.pack" => Self::TablePack,
            "table.unpack" => Self::TableUnpack,
            "table.concat" => Self::TableConcat,
            "table.insert" => Self::TableInsert,
            "table.remove" => Self::TableRemove,
            "table.clear" => Self::TableClear,
            "table.clone" => Self::TableClone,
            "table.find" => Self::TableFind,
            "table.sort" => Self::TableSort,
            "table.maxn" => Self::TableMaxn,
            "table.getn" => Self::TableGetn,

            "string.byte" => Self::StringByte,
            "string.char" => Self::StringChar,
            "string.sub" => Self::StringSub,
            "string.gsub" => Self::StringGsub,
            "string.match" => Self::StringMatch,
            "string.gmatch" => Self::StringGmatch,
            "string.find" => Self::StringFind,
            "string.rep" => Self::StringRep,
            "string.format" => Self::StringFormat,
            "string.pack" => Self::StringPack,
            "string.unpack" => Self::StringUnpack,
            "string.packsize" => Self::StringPacksize,
            "string.len" => Self::StringLen,
            "string.lower" => Self::StringLower,
            "string.upper" => Self::StringUpper,
            "string.reverse" => Self::StringReverse,
            "string.split" => Self::StringSplit,

            "math.floor" => Self::MathFloor,
            "math.ceil" => Self::MathCeil,
            "math.abs" => Self::MathAbs,
            "math.min" => Self::MathMin,
            "math.max" => Self::MathMax,
            "math.sqrt" => Self::MathSqrt,
            "math.pow" => Self::MathPow,
            "math.fmod" => Self::MathFmod,
            "math.modf" => Self::MathModf,
            "math.ldexp" => Self::MathLdexp,
            "math.frexp" => Self::MathFrexp,
            "math.log" => Self::MathLog,
            "math.exp" => Self::MathExp,
            "math.sin" => Self::MathSin,
            "math.cos" => Self::MathCos,
            "math.tan" => Self::MathTan,
            "math.clamp" => Self::MathClamp,
            "math.round" => Self::MathRound,
            "math.sign" => Self::MathSign,

            "coroutine.create" => Self::CoroutineCreate,
            "coroutine.wrap" => Self::CoroutineWrap,
            "coroutine.resume" => Self::CoroutineResume,
            "coroutine.yield" => Self::CoroutineYield,
            "coroutine.status" => Self::CoroutineStatus,
            "coroutine.close" => Self::CoroutineClose,
            "coroutine.isyieldable" => Self::CoroutineIsyieldable,
            "coroutine.running" => Self::CoroutineRunning,

            "Vector2.new" => Self::Vector2New,
            "Vector3.new" => Self::Vector3New,
            "vector.create" => Self::VectorCreate,
            "Color3.new" => Self::Color3New,
            "Color3.fromRGB" => Self::Color3FromRgb,
            "Color3.fromHSV" => Self::Color3FromHsv,
            "UDim.new" => Self::UDimNew,
            "UDim2.new" => Self::UDim2New,
            "Rect.new" => Self::RectNew,
            "CFrame.new" => Self::CFrameNew,
            _ => return None,
        })
    }

    pub fn luau_name(self) -> &'static str {
        match self {
            Self::Pcall => "pcall",
            Self::Xpcall => "xpcall",
            Self::Error => "error",
            Self::Assert => "assert",
            Self::Type => "type",
            Self::Typeof => "typeof",
            Self::Tonumber => "tonumber",
            Self::Tostring => "tostring",
            Self::Select => "select",
            Self::Next => "next",
            Self::Pairs => "pairs",
            Self::Ipairs => "ipairs",
            Self::Unpack => "unpack",
            Self::Rawget => "rawget",
            Self::Rawset => "rawset",
            Self::Rawequal => "rawequal",
            Self::Rawlen => "rawlen",
            Self::Getmetatable => "getmetatable",
            Self::Setmetatable => "setmetatable",
            Self::Getfenv => "getfenv",
            Self::Setfenv => "setfenv",
            Self::Loadstring => "loadstring",
            Self::Newproxy => "newproxy",

            Self::BufferCreate => "buffer.create",
            Self::BufferFromstring => "buffer.fromstring",
            Self::BufferTostring => "buffer.tostring",
            Self::BufferLen => "buffer.len",
            Self::BufferReadi8 => "buffer.readi8",
            Self::BufferReadu8 => "buffer.readu8",
            Self::BufferReadi16 => "buffer.readi16",
            Self::BufferReadu16 => "buffer.readu16",
            Self::BufferReadi32 => "buffer.readi32",
            Self::BufferReadu32 => "buffer.readu32",
            Self::BufferReadf32 => "buffer.readf32",
            Self::BufferReadf64 => "buffer.readf64",
            Self::BufferWritei8 => "buffer.writei8",
            Self::BufferWriteu8 => "buffer.writeu8",
            Self::BufferWritei16 => "buffer.writei16",
            Self::BufferWriteu16 => "buffer.writeu16",
            Self::BufferWritei32 => "buffer.writei32",
            Self::BufferWriteu32 => "buffer.writeu32",
            Self::BufferWritef32 => "buffer.writef32",
            Self::BufferWritef64 => "buffer.writef64",
            Self::BufferReadstring => "buffer.readstring",
            Self::BufferWritestring => "buffer.writestring",
            Self::BufferCopy => "buffer.copy",
            Self::BufferFill => "buffer.fill",
            Self::BufferReadbits => "buffer.readbits",
            Self::BufferWritebits => "buffer.writebits",

            Self::Bit32Bxor => "bit32.bxor",
            Self::Bit32Band => "bit32.band",
            Self::Bit32Bor => "bit32.bor",
            Self::Bit32Bnot => "bit32.bnot",
            Self::Bit32Lshift => "bit32.lshift",
            Self::Bit32Rshift => "bit32.rshift",
            Self::Bit32Arshift => "bit32.arshift",
            Self::Bit32Lrotate => "bit32.lrotate",
            Self::Bit32Rrotate => "bit32.rrotate",
            Self::Bit32Extract => "bit32.extract",
            Self::Bit32Replace => "bit32.replace",
            Self::Bit32Btest => "bit32.btest",
            Self::Bit32Countlz => "bit32.countlz",
            Self::Bit32Countrz => "bit32.countrz",
            Self::Bit32Byteswap => "bit32.byteswap",

            Self::TableCreate => "table.create",
            Self::TableMove => "table.move",
            Self::TablePack => "table.pack",
            Self::TableUnpack => "table.unpack",
            Self::TableConcat => "table.concat",
            Self::TableInsert => "table.insert",
            Self::TableRemove => "table.remove",
            Self::TableClear => "table.clear",
            Self::TableClone => "table.clone",
            Self::TableFind => "table.find",
            Self::TableSort => "table.sort",
            Self::TableMaxn => "table.maxn",
            Self::TableGetn => "table.getn",

            Self::StringByte => "string.byte",
            Self::StringChar => "string.char",
            Self::StringSub => "string.sub",
            Self::StringGsub => "string.gsub",
            Self::StringMatch => "string.match",
            Self::StringGmatch => "string.gmatch",
            Self::StringFind => "string.find",
            Self::StringRep => "string.rep",
            Self::StringFormat => "string.format",
            Self::StringPack => "string.pack",
            Self::StringUnpack => "string.unpack",
            Self::StringPacksize => "string.packsize",
            Self::StringLen => "string.len",
            Self::StringLower => "string.lower",
            Self::StringUpper => "string.upper",
            Self::StringReverse => "string.reverse",
            Self::StringSplit => "string.split",

            Self::MathFloor => "math.floor",
            Self::MathCeil => "math.ceil",
            Self::MathAbs => "math.abs",
            Self::MathMin => "math.min",
            Self::MathMax => "math.max",
            Self::MathSqrt => "math.sqrt",
            Self::MathPow => "math.pow",
            Self::MathFmod => "math.fmod",
            Self::MathModf => "math.modf",
            Self::MathLdexp => "math.ldexp",
            Self::MathFrexp => "math.frexp",
            Self::MathLog => "math.log",
            Self::MathExp => "math.exp",
            Self::MathSin => "math.sin",
            Self::MathCos => "math.cos",
            Self::MathTan => "math.tan",
            Self::MathClamp => "math.clamp",
            Self::MathRound => "math.round",
            Self::MathSign => "math.sign",

            Self::CoroutineCreate => "coroutine.create",
            Self::CoroutineWrap => "coroutine.wrap",
            Self::CoroutineResume => "coroutine.resume",
            Self::CoroutineYield => "coroutine.yield",
            Self::CoroutineStatus => "coroutine.status",
            Self::CoroutineClose => "coroutine.close",
            Self::CoroutineIsyieldable => "coroutine.isyieldable",
            Self::CoroutineRunning => "coroutine.running",

            Self::Vector2New => "Vector2.new",
            Self::Vector3New => "Vector3.new",
            Self::VectorCreate => "vector.create",
            Self::Color3New => "Color3.new",
            Self::Color3FromRgb => "Color3.fromRGB",
            Self::Color3FromHsv => "Color3.fromHSV",
            Self::UDimNew => "UDim.new",
            Self::UDim2New => "UDim2.new",
            Self::RectNew => "Rect.new",
            Self::CFrameNew => "CFrame.new",

            Self::IpairsIter => "_ipairs_iter",
            Self::GmatchIter => "_gmatch_iter",
        }
    }

    pub fn luau_short_name(self) -> &'static str {
        let full = self.luau_name();
        full.rsplit('.').next().unwrap_or(full)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum RobloxConst {
    Vector2(f64, f64),
    Vector3(f64, f64, f64),
    Vector(f64, f64, f64),
    Color3(f64, f64, f64),
    UDim(f64, f64),
    UDim2(f64, f64, f64, f64),
    Rect(f64, f64, f64, f64),
    CFrame(Vec<f64>),
}

impl RobloxConst {
    pub fn luau_expr(&self) -> String {
        match self {
            RobloxConst::Vector2(x, y) => format!("Vector2.new({}, {})", fmt_num(*x), fmt_num(*y)),
            RobloxConst::Vector3(x, y, z) => {
                format!("Vector3.new({}, {}, {})", fmt_num(*x), fmt_num(*y), fmt_num(*z))
            }
            RobloxConst::Vector(x, y, z) => {
                format!("vector.create({}, {}, {})", fmt_num(*x), fmt_num(*y), fmt_num(*z))
            }
            RobloxConst::Color3(r, g, b) => {
                format!("Color3.new({}, {}, {})", fmt_num(*r), fmt_num(*g), fmt_num(*b))
            }
            RobloxConst::UDim(s, o) => format!("UDim.new({}, {})", fmt_num(*s), fmt_num(*o)),
            RobloxConst::UDim2(xs, xo, ys, yo) => format!(
                "UDim2.new({}, {}, {}, {})",
                fmt_num(*xs),
                fmt_num(*xo),
                fmt_num(*ys),
                fmt_num(*yo)
            ),
            RobloxConst::Rect(a, b, c, d) => format!(
                "Rect.new({}, {}, {}, {})",
                fmt_num(*a),
                fmt_num(*b),
                fmt_num(*c),
                fmt_num(*d)
            ),
            RobloxConst::CFrame(args) => {
                let s: Vec<String> = args.iter().map(|v| fmt_num(*v)).collect();
                format!("CFrame.new({})", s.join(", "))
            }
        }
    }

    pub fn typeof_name(&self) -> &'static str {
        match self {
            RobloxConst::Vector2(..) => "Vector2",
            RobloxConst::Vector3(..) => "Vector3",
            RobloxConst::Vector(..) => "vector",
            RobloxConst::Color3(..) => "Color3",
            RobloxConst::UDim(..) => "UDim",
            RobloxConst::UDim2(..) => "UDim2",
            RobloxConst::Rect(..) => "Rect",
            RobloxConst::CFrame(..) => "CFrame",
        }
    }
}

pub fn fmt_num(n: f64) -> String {
    if n.is_nan() {
        "0/0".into()
    } else if n.is_infinite() {
        if n.is_sign_positive() {
            "math.huge".into()
        } else {
            "-math.huge".into()
        }
    } else if n == 0.0 {
        "0".into()
    } else if n.fract() == 0.0 && n.abs() < 9007199254740992.0 {
        format!("{}", n as i64)
    } else {
        format!("{}", n)
    }
}

pub type ProtoId = usize;

#[derive(Debug, Clone)]
pub enum ForCoroState {
    Init,
    Active {
        iter: Box<Val>,
        state: Box<Val>,
        ctrl: Box<Val>,
    },
    Dead,
}

#[derive(Debug, Clone)]
pub struct ForCoroutine {
    pub id: u64,
    pub state: ForCoroState,
    pub is_wrapped: bool,
}

#[derive(Clone)]
pub struct Closure {
    pub id: u64,
    pub body: Rc<FuncBody>,
    pub upvals: Vec<(String, Rc<RefCell<Val>>)>,
    /// Optional tag linking this closure (or closure factory) to an outer-table key or captured prototype.
    pub tag: Option<ClosureTag>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClosureTag {
    /// Outer table VM factory function `K[key]`
    VmFactory(String),
    /// Outer table native/JIT/internal factory `K[key]`
    NativeFactory(String),
    /// Curried prototype constructor returned by `K[vm_factory](...)`
    ProtoCurried(ProtoId),
    /// Instantiated VM closure returned by `proto_curried(upvals)`
    ProtoInstance(ProtoId),
    /// Curried native/JIT closure returned by `K[native_factory](...)`
    NativeCurried { factory_key: String, proto_id: ProtoId },
    /// Instantiated native/JIT closure returned by `native_curried(upvals)`
    NativeInstance { factory_key: String, proto_id: ProtoId },
    /// The `qT` / `gO` generic-for coroutine helper
    ForIterHelper,
}

impl fmt::Debug for Closure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Closure(#{}, tag={:?})", self.id, self.tag)
    }
}

/// Reference-counted immutable Lua byte string (`Rc<Vec<u8>>`).
/// Cloning is O(1) (refcount increment, zero bytes copied), avoiding multi-GB copies
/// when Stage-2 deserializers pass multi-megabyte bytecode strings into string builtins.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct LuaStr(Rc<Vec<u8>>);

impl LuaStr {
    #[inline]
    pub fn new(v: Vec<u8>) -> Self {
        Self(Rc::new(v))
    }

    #[inline]
    pub fn from_slice(s: &[u8]) -> Self {
        Self(Rc::new(s.to_vec()))
    }

    #[inline]
    pub fn empty() -> Self {
        Self(Rc::new(Vec::new()))
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        self.0.as_slice()
    }

    #[inline]
    pub fn to_vec(&self) -> Vec<u8> {
        (*self.0).clone()
    }

    #[inline]
    pub fn into_vec(self) -> Vec<u8> {
        Rc::try_unwrap(self.0).unwrap_or_else(|r| (*r).clone())
    }
}

impl Deref for LuaStr {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        self.0.as_slice()
    }
}

impl AsRef<[u8]> for LuaStr {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.0.as_slice()
    }
}

impl std::borrow::Borrow<[u8]> for LuaStr {
    #[inline]
    fn borrow(&self) -> &[u8] {
        self.0.as_slice()
    }
}

impl Hash for LuaStr {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.as_slice().hash(state);
    }
}

impl fmt::Debug for LuaStr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", String::from_utf8_lossy(&self.0))
    }
}

impl From<Vec<u8>> for LuaStr {
    #[inline]
    fn from(v: Vec<u8>) -> Self {
        Self(Rc::new(v))
    }
}

impl From<&[u8]> for LuaStr {
    #[inline]
    fn from(s: &[u8]) -> Self {
        Self(Rc::new(s.to_vec()))
    }
}

impl<const N: usize> From<&[u8; N]> for LuaStr {
    #[inline]
    fn from(s: &[u8; N]) -> Self {
        Self(Rc::new(s.to_vec()))
    }
}

impl From<&str> for LuaStr {
    #[inline]
    fn from(s: &str) -> Self {
        Self(Rc::new(s.as_bytes().to_vec()))
    }
}

impl From<String> for LuaStr {
    #[inline]
    fn from(s: String) -> Self {
        Self(Rc::new(s.into_bytes()))
    }
}

impl PartialEq<[u8]> for LuaStr {
    #[inline]
    fn eq(&self, other: &[u8]) -> bool {
        self.0.as_slice() == other
    }
}

impl PartialEq<&[u8]> for LuaStr {
    #[inline]
    fn eq(&self, other: &&[u8]) -> bool {
        self.0.as_slice() == *other
    }
}

impl<const N: usize> PartialEq<[u8; N]> for LuaStr {
    #[inline]
    fn eq(&self, other: &[u8; N]) -> bool {
        self.0.as_slice() == other.as_slice()
    }
}

impl<const N: usize> PartialEq<&[u8; N]> for LuaStr {
    #[inline]
    fn eq(&self, other: &&[u8; N]) -> bool {
        self.0.as_slice() == other.as_slice()
    }
}

impl PartialEq<Vec<u8>> for LuaStr {
    #[inline]
    fn eq(&self, other: &Vec<u8>) -> bool {
        self.0.as_slice() == other.as_slice()
    }
}

#[derive(Clone)]
pub enum Val {
    Nil,
    Bool(bool),
    Num(f64),
    Str(LuaStr),
    Buf(u64, Rc<RefCell<Vec<u8>>>),
    Table(Rc<RefCell<LuaTable>>),
    Closure(Rc<Closure>),
    Builtin(BuiltinId),
    ForCoro(Rc<RefCell<ForCoroutine>>),
    Roblox(RobloxConst),
    /// Pure-data deterministic host function (only active in Stage 2.5 anti-tamper sandbox)
    HostFn(u64, &'static str),
    /// Stackless coroutine handle owned by Stage 2.5 BootstrapVm `(coro_id, is_wrapped)`
    Thread(u64, bool),
    /// Pure-data Roblox mock userdata `(id, typeof_name, backing_props_table)`
    Userdata(u64, &'static str, Rc<RefCell<LuaTable>>),
    /// Poisoned `_ENV` sentinel: any read/write/call immediately halts execution!
    EnvSentinel,
}

impl fmt::Debug for Val {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Val::Nil => write!(f, "nil"),
            Val::Bool(b) => write!(f, "{}", b),
            Val::Num(n) => write!(f, "{}", n),
            Val::Str(s) => write!(f, "Str({}B)", s.len()),
            Val::Buf(id, b) => write!(f, "Buf(#{}, {}B)", id, b.borrow().len()),
            Val::Table(t) => write!(f, "Table(#{})", t.borrow().id),
            Val::Closure(c) => write!(f, "{:?}", c),
            Val::Builtin(b) => write!(f, "Builtin({:?})", b),
            Val::ForCoro(c) => write!(f, "ForCoro(#{})", c.borrow().id),
            Val::Roblox(r) => write!(f, "{}", r.luau_expr()),
            Val::HostFn(id, name) => write!(f, "HostFn(#{}, {})", id, name),
            Val::Thread(id, w) => write!(f, "Thread(#{}, wrapped={})", id, w),
            Val::Userdata(id, ty, _) => write!(f, "Userdata(#{}, {})", id, ty),
            Val::EnvSentinel => write!(f, "EnvSentinel"),
        }
    }
}

impl Val {
    #[inline]
    pub fn str_from(s: impl Into<LuaStr>) -> Self {
        Val::Str(s.into())
    }

    #[inline]
    pub fn is_truthy(&self) -> bool {
        !matches!(self, Val::Nil | Val::Bool(false))
    }

    pub fn type_name(&self) -> &'static str {
        match self {
            Val::Nil => "nil",
            Val::Bool(_) => "boolean",
            Val::Num(_) => "number",
            Val::Str(_) => "string",
            Val::Buf(_, _) => "buffer",
            Val::Table(_) => "table",
            Val::Closure(_) | Val::Builtin(_) | Val::HostFn(_, _) => "function",
            Val::ForCoro(c) => {
                if c.borrow().is_wrapped {
                    "function"
                } else {
                    "thread"
                }
            }
            Val::Thread(_, is_wrapped) => {
                if *is_wrapped {
                    "function"
                } else {
                    "thread"
                }
            }
            Val::Roblox(RobloxConst::Vector3(..)) | Val::Roblox(RobloxConst::Vector(..)) => "vector",
            Val::Roblox(_) | Val::Userdata(_, _, _) => "userdata",
            Val::EnvSentinel => "table",
        }
    }

    pub fn typeof_name(&self) -> &'static str {
        match self {
            Val::Roblox(r) => r.typeof_name(),
            Val::Userdata(_, ty, _) => ty,
            _ => self.type_name(),
        }
    }

    pub fn as_num(&self) -> Option<f64> {
        match self {
            Val::Num(n) => Some(*n),
            Val::Str(s) => std::str::from_utf8(s).ok()?.trim().parse::<f64>().ok(),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Val::Num(n) if n.is_finite() && n.fract() == 0.0 => Some(*n as i64),
            _ => None,
        }
    }

    pub fn to_lua_string(&self) -> Vec<u8> {
        match self {
            Val::Nil => b"nil".to_vec(),
            Val::Bool(true) => b"true".to_vec(),
            Val::Bool(false) => b"false".to_vec(),
            Val::Num(n) => {
                if n.is_nan() {
                    b"nan".to_vec()
                } else if n.is_infinite() {
                    if n.is_sign_positive() {
                        b"inf".to_vec()
                    } else {
                        b"-inf".to_vec()
                    }
                } else if *n == 0.0 {
                    b"0".to_vec()
                } else if n.fract() == 0.0 && n.abs() < 1e14 {
                    format!("{}", *n as i64).into_bytes()
                } else {
                    format!("{}", n).into_bytes()
                }
            }
            Val::Str(s) => s.to_vec(),
            Val::Buf(id, _) => format!("buffer: 0x{:x}", id).into_bytes(),
            Val::Table(t) => format!("table: 0x{:x}", t.borrow().id).into_bytes(),
            Val::Closure(c) => format!("function: 0x{:x}", c.id).into_bytes(),
            Val::Builtin(b) => format!("function: {:?}", b).into_bytes(),
            Val::ForCoro(c) => format!("thread: 0x{:x}", c.borrow().id).into_bytes(),
            Val::Roblox(r) => r.luau_expr().into_bytes(),
            Val::HostFn(id, _) => format!("function: 0x{:x}", id).into_bytes(),
            Val::Thread(id, w) => {
                if *w {
                    format!("function: 0x{:x}", id).into_bytes()
                } else {
                    format!("thread: 0x{:x}", id).into_bytes()
                }
            }
            Val::Userdata(id, ty, tbl) => {
                if let Val::Str(name) = tbl.borrow().raw_get_str(b"Name") {
                    name.to_vec()
                } else {
                    format!("{}: 0x{:x}", ty, id).into_bytes()
                }
            }
            Val::EnvSentinel => b"table: env".to_vec(),
        }
    }

    pub fn raw_eq(&self, other: &Val) -> bool {
        match (self, other) {
            (Val::Nil, Val::Nil) => true,
            (Val::Bool(a), Val::Bool(b)) => a == b,
            (Val::Num(a), Val::Num(b)) => a == b,
            (Val::Str(a), Val::Str(b)) => a == b,
            (Val::Buf(a, _), Val::Buf(b, _)) => a == b,
            (Val::Table(a), Val::Table(b)) => Rc::ptr_eq(a, b),
            (Val::Closure(a), Val::Closure(b)) => a.id == b.id,
            (Val::Builtin(a), Val::Builtin(b)) => a == b,
            (Val::ForCoro(a), Val::ForCoro(b)) => a.borrow().id == b.borrow().id,
            (Val::Roblox(a), Val::Roblox(b)) => a == b,
            (Val::HostFn(a, _), Val::HostFn(b, _)) => a == b,
            (Val::Thread(a, wa), Val::Thread(b, wb)) => a == b && wa == wb,
            (Val::Userdata(a, _, _), Val::Userdata(b, _, _)) => a == b,
            (Val::EnvSentinel, Val::EnvSentinel) => true,
            _ => false,
        }
    }

    pub fn to_table_key(&self) -> Option<TableKeyVal> {
        match self {
            Val::Nil => None,
            Val::Bool(b) => Some(TableKeyVal::Bool(*b)),
            Val::Num(n) => {
                if n.is_nan() {
                    None
                } else if *n == 0.0 {
                    Some(TableKeyVal::Int(0))
                } else if n.fract() == 0.0 && *n >= (i64::MIN as f64) && *n <= (i64::MAX as f64) {
                    Some(TableKeyVal::Int(*n as i64))
                } else {
                    Some(TableKeyVal::Float(n.to_bits()))
                }
            }
            Val::Str(s) => Some(TableKeyVal::Str(s.clone())),
            Val::Buf(id, _) => Some(TableKeyVal::Buf(*id)),
            Val::Table(t) => Some(TableKeyVal::Table(t.borrow().id)),
            Val::Closure(c) => Some(TableKeyVal::Closure(c.id)),
            Val::Builtin(b) => Some(TableKeyVal::Builtin(*b)),
            Val::ForCoro(c) => Some(TableKeyVal::Coro(c.borrow().id)),
            Val::Roblox(r) => Some(TableKeyVal::Str(LuaStr::from(r.luau_expr().into_bytes()))),
            Val::HostFn(id, _) => Some(TableKeyVal::HostFn(*id)),
            Val::Thread(id, _) => Some(TableKeyVal::Thread(*id)),
            Val::Userdata(id, _, _) => Some(TableKeyVal::Userdata(*id)),
            Val::EnvSentinel => Some(TableKeyVal::Env),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TableKeyVal {
    Bool(bool),
    Int(i64),
    Float(u64),
    Str(LuaStr),
    Buf(u64),
    Table(u64),
    Closure(u64),
    Builtin(BuiltinId),
    Coro(u64),
    HostFn(u64),
    Thread(u64),
    Userdata(u64),
    Env,
}

impl Hash for TableKeyVal {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            TableKeyVal::Bool(b) => b.hash(state),
            TableKeyVal::Int(i) => i.hash(state),
            TableKeyVal::Float(bits) => bits.hash(state),
            TableKeyVal::Str(s) => s.hash(state),
            TableKeyVal::Buf(id)
            | TableKeyVal::Table(id)
            | TableKeyVal::Closure(id)
            | TableKeyVal::Coro(id)
            | TableKeyVal::HostFn(id)
            | TableKeyVal::Thread(id)
            | TableKeyVal::Userdata(id) => id.hash(state),
            TableKeyVal::Builtin(b) => b.hash(state),
            TableKeyVal::Env => {}
        }
    }
}

impl TableKeyVal {
    pub fn to_val(&self) -> Val {
        match self {
            TableKeyVal::Bool(b) => Val::Bool(*b),
            TableKeyVal::Int(i) => Val::Num(*i as f64),
            TableKeyVal::Float(bits) => Val::Num(f64::from_bits(*bits)),
            TableKeyVal::Str(s) => Val::Str(s.clone()),
            _ => Val::Nil,
        }
    }
}

#[derive(Clone)]
pub struct TableSnapshot {
    pub array: Vec<Val>,
    pub entries: Vec<(TableKeyVal, Val, Val)>,
    pub int_index: FxHashMap<i64, usize>,
    pub str_index: FxHashMap<LuaStr, usize>,
    pub other_index: FxHashMap<TableKeyVal, usize>,
}

pub struct LuaTable {
    pub id: u64,
    /// Dense 1-based array slots: `array[i]` corresponds to Lua key `i + 1`.
    pub array: Vec<Val>,
    /// Insertion-ordered hash entries with tombstones (`Val::Nil`) so `next()` works across deletions.
    pub entries: Vec<(TableKeyVal, Val, Val)>, // (hash_key, original_val_key, value)
    pub int_index: FxHashMap<i64, usize>,
    pub str_index: FxHashMap<LuaStr, usize>,
    pub other_index: FxHashMap<TableKeyVal, usize>,
    pub metatable: Option<Rc<RefCell<LuaTable>>>,
}

static DBG_TABLE_ID: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
#[inline]
fn dbg_table_match(id: u64) -> bool {
    *DBG_TABLE_ID.get_or_init(|| {
        std::env::var("LURAPH_DBG_XTID").ok().and_then(|s| s.parse::<u64>().ok())
    }) == Some(id)
}

impl LuaTable {
    pub fn new(id: u64) -> Self {
        Self {
            id,
            array: Vec::new(),
            entries: Vec::new(),
            int_index: FxHashMap::default(),
            str_index: FxHashMap::default(),
            other_index: FxHashMap::default(),
            metatable: None,
        }
    }

    pub fn with_capacity(id: u64, cap: usize, fill: Option<Val>) -> Self {
        let safe_cap = cap.min(1_048_576);
        let mut array = Vec::with_capacity(safe_cap);
        if let Some(v) = fill {
            if !matches!(v, Val::Nil) {
                array.resize(safe_cap, v);
            }
        }
        Self {
            id,
            array,
            entries: Vec::new(),
            int_index: FxHashMap::default(),
            str_index: FxHashMap::default(),
            other_index: FxHashMap::default(),
            metatable: None,
        }
    }

    pub fn with_nil_array(id: u64, len: usize) -> Self {
        let safe_len = len.min(1_048_576);
        Self {
            id,
            array: vec![Val::Nil; safe_len],
            entries: Vec::new(),
            int_index: FxHashMap::default(),
            str_index: FxHashMap::default(),
            other_index: FxHashMap::default(),
            metatable: None,
        }
    }

    pub fn snapshot(&self) -> TableSnapshot {
        TableSnapshot {
            array: self.array.clone(),
            entries: self.entries.clone(),
            int_index: self.int_index.clone(),
            str_index: self.str_index.clone(),
            other_index: self.other_index.clone(),
        }
    }

    pub fn restore(&mut self, snap: &TableSnapshot) {
        self.array = snap.array.clone();
        self.entries = snap.entries.clone();
        self.int_index = snap.int_index.clone();
        self.str_index = snap.str_index.clone();
        self.other_index = snap.other_index.clone();
    }

    pub fn restore_owned(&mut self, snap: TableSnapshot) {
        self.array = snap.array;
        self.entries = snap.entries;
        self.int_index = snap.int_index;
        self.str_index = snap.str_index;
        self.other_index = snap.other_index;
    }

    pub fn clone_with_id(&self, id: u64) -> Self {
        Self {
            id,
            array: self.array.clone(),
            entries: self.entries.clone(),
            int_index: self.int_index.clone(),
            str_index: self.str_index.clone(),
            other_index: self.other_index.clone(),
            metatable: self.metatable.clone(),
        }
    }

    #[inline]
    pub fn raw_get(&self, key: &Val) -> Val {
        match key {
            Val::Num(n) => {
                if n.is_finite() && n.fract() == 0.0 && *n >= (i64::MIN as f64) && *n <= (i64::MAX as f64) {
                    return self.raw_get_int(*n as i64);
                }
                if n.is_nan() {
                    return Val::Nil;
                }
                if let Some(&pos) = self.other_index.get(&TableKeyVal::Float(n.to_bits())) {
                    self.entries[pos].2.clone()
                } else {
                    Val::Nil
                }
            }
            Val::Str(s) => self.raw_get_str(s.as_slice()),
            Val::Nil => Val::Nil,
            _ => {
                let Some(tk) = key.to_table_key() else {
                    return Val::Nil;
                };
                if let Some(&pos) = self.other_index.get(&tk) {
                    self.entries[pos].2.clone()
                } else {
                    Val::Nil
                }
            }
        }
    }

    #[inline]
    pub fn raw_get_int_ref(&self, idx: i64) -> Option<&Val> {
        if idx >= 1 && (idx as usize) <= self.array.len() {
            return Some(&self.array[(idx - 1) as usize]);
        }
        if !self.int_index.is_empty() {
            if let Some(&pos) = self.int_index.get(&idx) {
                return Some(&self.entries[pos].2);
            }
        }
        None
    }

    #[inline]
    pub fn raw_get_int(&self, idx: i64) -> Val {
        if idx >= 1 && (idx as usize) <= self.array.len() {
            return self.array[(idx - 1) as usize].clone();
        }
        if !self.int_index.is_empty() {
            if let Some(&pos) = self.int_index.get(&idx) {
                return self.entries[pos].2.clone();
            }
        }
        Val::Nil
    }

    #[inline]
    pub fn raw_get_str_ref(&self, s: &[u8]) -> Option<&Val> {
        if self.str_index.is_empty() {
            return None;
        }
        self.str_index.get(s).map(|&pos| &self.entries[pos].2)
    }

    #[inline]
    pub fn raw_get_str(&self, s: &[u8]) -> Val {
        if self.str_index.is_empty() {
            return Val::Nil;
        }
        if let Some(&pos) = self.str_index.get(s) {
            self.entries[pos].2.clone()
        } else {
            Val::Nil
        }
    }

    #[inline]
    pub fn raw_set_int(&mut self, idx: i64, val: Val) {
        if idx >= 30 && idx <= 45 && dbg_table_match(self.id) {
            eprintln!("[DBG TBL_SETI] id={} idx={} val={:?} arrlen_before={} arr36={:?}", self.id, idx, val, self.array.len(), self.array.get(35));
            if idx == 36 && matches!(val, Val::Nil) && std::env::var("LURAPH_DBG_TBL_BT").is_ok() {
                eprintln!("[DBG TBL_NIL_BT] {}", std::backtrace::Backtrace::force_capture());
            }
        }
        if idx >= 1 && idx <= (u32::MAX as i64) {
            let uidx = idx as usize;
            if uidx <= self.array.len() {
                self.array[uidx - 1] = val;
                return;
            } else if !matches!(val, Val::Nil)
                && uidx <= self.array.len().saturating_add(64)
                && uidx <= 2_000_000
            {
                let old_len = self.array.len();
                self.array.resize(uidx, Val::Nil);
                if !self.int_index.is_empty() {
                    for k in (old_len + 1)..uidx {
                        if let Some(&pos) = self.int_index.get(&(k as i64)) {
                            let moved = std::mem::replace(&mut self.entries[pos].2, Val::Nil);
                            self.array[k - 1] = moved;
                        }
                    }
                    if let Some(&pos) = self.int_index.get(&idx) {
                        self.entries[pos].2 = Val::Nil;
                    }
                }
                self.array[uidx - 1] = val;
                if !self.int_index.is_empty() {
                    while let Some(&pos) = self.int_index.get(&((self.array.len() + 1) as i64)) {
                        let v = std::mem::replace(&mut self.entries[pos].2, Val::Nil);
                        if matches!(v, Val::Nil) {
                            break;
                        }
                        self.array.push(v);
                    }
                }
                return;
            }
        }
        if let Some(&pos) = self.int_index.get(&idx) {
            self.entries[pos].2 = val;
        } else if !matches!(val, Val::Nil) {
            let pos = self.entries.len();
            self.entries
                .push((TableKeyVal::Int(idx), Val::Num(idx as f64), val));
            self.int_index.insert(idx, pos);
        }
    }

    #[inline]
    pub fn raw_set_str(&mut self, key: LuaStr, val: Val) {
        if let Some(&pos) = self.str_index.get(key.as_slice()) {
            self.entries[pos].2 = val;
        } else if !matches!(val, Val::Nil) {
            let pos = self.entries.len();
            self.entries
                .push((TableKeyVal::Str(key.clone()), Val::Str(key.clone()), val));
            self.str_index.insert(key, pos);
        }
    }

    pub fn raw_set(&mut self, key: Val, val: Val) -> Result<(), String> {
        match key {
            Val::Nil => return Err("table index is nil".into()),
            Val::Num(n) => {
                if n.is_nan() {
                    return Err("table index is NaN".into());
                }
                if n == 0.0 {
                    self.raw_set_int(0, val);
                    return Ok(());
                }
                if n.fract() == 0.0 && n >= (i64::MIN as f64) && n <= (i64::MAX as f64) {
                    self.raw_set_int(n as i64, val);
                    return Ok(());
                }
                let tk = TableKeyVal::Float(n.to_bits());
                if let Some(&pos) = self.other_index.get(&tk) {
                    self.entries[pos].2 = val;
                } else if !matches!(val, Val::Nil) {
                    let pos = self.entries.len();
                    self.entries.push((tk.clone(), Val::Num(n), val));
                    self.other_index.insert(tk, pos);
                }
                return Ok(());
            }
            Val::Str(s) => {
                self.raw_set_str(s, val);
                return Ok(());
            }
            other_key => {
                let tk = match &other_key {
                    // A table can be used as its own key (`t[t] = v`). `to_table_key` would try to
                    // immutably borrow the table while we already hold a mutable borrow of it, so
                    // resolve that case via pointer identity and `self.id`.
                    Val::Table(t) if std::ptr::eq(RefCell::as_ptr(t), self as *const LuaTable) => {
                        TableKeyVal::Table(self.id)
                    }
                    _ => match other_key.to_table_key() {
                        Some(tk) => tk,
                        None => return Err("invalid table index".into()),
                    },
                };
                if let TableKeyVal::Str(s) = tk {
                    self.raw_set_str(s, val);
                    return Ok(());
                }
                if let Some(&pos) = self.other_index.get(&tk) {
                    self.entries[pos].2 = val;
                } else if !matches!(val, Val::Nil) {
                    let pos = self.entries.len();
                    self.entries.push((tk.clone(), other_key, val));
                    self.other_index.insert(tk, pos);
                }
                Ok(())
            }
        }
    }

    pub fn raw_len(&self) -> usize {
        // Luau/Lua array border: largest contiguous non-nil from 1 (fast scan from array len)
        let mut n = self.array.len();
        while n > 0 && matches!(self.array[n - 1], Val::Nil) {
            n -= 1;
        }
        if n == self.array.len() && !self.int_index.is_empty() {
            loop {
                if let Some(&pos) = self.int_index.get(&((n + 1) as i64)) {
                    if !matches!(self.entries[pos].2, Val::Nil) {
                        n += 1;
                        continue;
                    }
                }
                break;
            }
        }
        n
    }

    pub fn clear(&mut self) {
        if dbg_table_match(self.id) { eprintln!("[DBG TBL_CLEAR] id={} arrlen={}", self.id, self.array.len()); }
        self.array.clear();
        self.entries.clear();
        self.int_index.clear();
        self.str_index.clear();
        self.other_index.clear();
    }

    pub fn next(&self, prev: &Val) -> Result<(Val, Val), String> {
        if matches!(prev, Val::Nil) {
            for (i, v) in self.array.iter().enumerate() {
                if !matches!(v, Val::Nil) {
                    return Ok((Val::Num((i + 1) as f64), v.clone()));
                }
            }
            for (_, k, v) in &self.entries {
                if !matches!(v, Val::Nil) {
                    return Ok((k.clone(), v.clone()));
                }
            }
            return Ok((Val::Nil, Val::Nil));
        }

        // Check if prev is an array index
        if let Some(idx) = prev.as_i64() {
            if idx >= 1 && (idx as usize) <= self.array.len() {
                for i in (idx as usize)..self.array.len() {
                    if !matches!(self.array[i], Val::Nil) {
                        return Ok((Val::Num((i + 1) as f64), self.array[i].clone()));
                    }
                }
                for (_, k, v) in &self.entries {
                    if !matches!(v, Val::Nil) {
                        return Ok((k.clone(), v.clone()));
                    }
                }
                return Ok((Val::Nil, Val::Nil));
            }
        }

        let pos_opt = match prev {
            Val::Num(n) if n.is_finite() && n.fract() == 0.0 && *n >= (i64::MIN as f64) && *n <= (i64::MAX as f64) => {
                self.int_index.get(&(*n as i64)).copied()
            }
            Val::Str(s) => self.str_index.get(s.as_slice()).copied(),
            _ => {
                let Some(tk) = prev.to_table_key() else {
                    return Err("invalid key to 'next'".into());
                };
                match &tk {
                    TableKeyVal::Int(i) => self.int_index.get(i).copied(),
                    TableKeyVal::Str(s) => self.str_index.get(s.as_slice()).copied(),
                    _ => self.other_index.get(&tk).copied(),
                }
            }
        };
        let Some(pos) = pos_opt else {
            return Err("invalid key to 'next'".into());
        };
        for i in (pos + 1)..self.entries.len() {
            if !matches!(self.entries[i].2, Val::Nil) {
                return Ok((self.entries[i].1.clone(), self.entries[i].2.clone()));
            }
        }
        Ok((Val::Nil, Val::Nil))
    }
}
