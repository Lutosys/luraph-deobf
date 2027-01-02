use std::borrow::Cow;
use std::cell::RefCell;
use std::rc::Rc;

use super::eval::{EvalError, EvalHost, Evaluator};
use super::value::*;

#[inline]
pub fn to_u32(n: f64) -> u32 {
    if !n.is_finite() {
        return 0;
    }
    let m = n.trunc().rem_euclid(4294967296.0);
    m as u32
}

#[inline]
pub fn arg_num(args: &[Val], idx: usize, name: &str) -> Result<f64, EvalError> {
    args.get(idx)
        .and_then(|v| v.as_num())
        .ok_or_else(|| {
            EvalError::Runtime(format!(
                "[string \"luraph\"]:1: invalid argument #{} to '{}' (number expected)",
                idx + 1,
                name
            ))
        })
}

#[inline]
pub fn arg_usize(args: &[Val], idx: usize, name: &str) -> Result<usize, EvalError> {
    let n = arg_num(args, idx, name)?;
    if n < 0.0 || !n.is_finite() {
        return Err(EvalError::Runtime(format!(
            "[string \"luraph\"]:1: invalid argument #{} to '{}' (negative/invalid index {})",
            idx + 1,
            name,
            n
        )));
    }
    Ok(n as usize)
}

#[inline]
pub fn arg_str(args: &[Val], idx: usize, name: &str) -> Result<Vec<u8>, EvalError> {
    match args.get(idx) {
        Some(Val::Str(s)) => Ok(s.to_vec()),
        Some(Val::Num(_)) => Ok(args[idx].to_lua_string()),
        _ => Err(EvalError::Runtime(format!(
            "[string \"luraph\"]:1: invalid argument #{} to '{}' (string expected)",
            idx + 1,
            name
        ))),
    }
}

#[inline]
pub fn arg_str_ref<'a>(args: &'a [Val], idx: usize, name: &str) -> Result<Cow<'a, [u8]>, EvalError> {
    match args.get(idx) {
        Some(Val::Str(s)) => Ok(Cow::Borrowed(s.as_slice())),
        Some(Val::Num(_)) => Ok(Cow::Owned(args[idx].to_lua_string())),
        _ => Err(EvalError::Runtime(format!(
            "[string \"luraph\"]:1: invalid argument #{} to '{}' (string expected)",
            idx + 1,
            name
        ))),
    }
}

#[inline]
pub fn arg_buf(args: &[Val], idx: usize, name: &str) -> Result<(u64, Rc<RefCell<Vec<u8>>>), EvalError> {
    match args.get(idx) {
        Some(Val::Buf(id, b)) => Ok((*id, b.clone())),
        _ => Err(EvalError::Runtime(format!(
            "[string \"luraph\"]:1: invalid argument #{} to '{}' (buffer expected)",
            idx + 1,
            name
        ))),
    }
}

#[inline]
pub fn arg_table(args: &[Val], idx: usize, name: &str) -> Result<Rc<RefCell<LuaTable>>, EvalError> {
    match args.get(idx) {
        Some(Val::Table(t)) => Ok(t.clone()),
        _ => Err(EvalError::Runtime(format!(
            "[string \"luraph\"]:1: invalid argument #{} to '{}' (table expected)",
            idx + 1,
            name
        ))),
    }
}

pub fn call_builtin(
    ev: &mut Evaluator,
    id: BuiltinId,
    args: Vec<Val>,
) -> Result<Vec<Val>, EvalError> {
    call_builtin_hosted(ev, id, args, None)
}

pub fn call_builtin_hosted<'h>(
    ev: &mut Evaluator,
    id: BuiltinId,
    args: Vec<Val>,
    mut host: Option<&mut (dyn EvalHost + 'h)>,
) -> Result<Vec<Val>, EvalError> {
    match id {
        // ---- Globals ----
        BuiltinId::Pcall => {
            if args.is_empty() {
                return Err(EvalError::Runtime("[string \"luraph\"]:1: missing argument #1 to 'pcall'".into()));
            }
            let func = args[0].clone();
            let call_args = args[1..].to_vec();
            match ev.call_val_hosted(func, call_args, host) {
                Ok(mut res) => {
                    let mut out = Vec::with_capacity(res.len() + 1);
                    out.push(Val::Bool(true));
                    out.append(&mut res);
                    Ok(out)
                }
                Err(EvalError::EnvAccessAttempt(msg)) => Err(EvalError::EnvAccessAttempt(msg)),
                Err(EvalError::UserEntryReached(pid)) => Err(EvalError::UserEntryReached(pid)),
                Err(EvalError::StepLimitExceeded) => Err(EvalError::StepLimitExceeded),
                Err(EvalError::Yield(vs)) => Err(EvalError::Yield(vs)),
                Err(EvalError::StackOverflow) => {
                    Ok(vec![Val::Bool(false), Val::str_from(b"[string \"luraph\"]:1: stack overflow".to_vec())])
                }
                Err(EvalError::Runtime(msg)) => {
                    Ok(vec![Val::Bool(false), Val::str_from(msg.into_bytes())])
                }
                Err(EvalError::LuaErrorVal(v)) => Ok(vec![Val::Bool(false), v]),
            }
        }
        BuiltinId::Xpcall => {
            if args.len() < 2 {
                return Err(EvalError::Runtime("[string \"luraph\"]:1: missing argument to 'xpcall'".into()));
            }
            let func = args[0].clone();
            let handler = args[1].clone();
            let call_args = args[2..].to_vec();
            match ev.call_val_hosted(func, call_args, host.as_deref_mut()) {
                Ok(mut res) => {
                    let mut out = Vec::with_capacity(res.len() + 1);
                    out.push(Val::Bool(true));
                    out.append(&mut res);
                    Ok(out)
                }
                Err(EvalError::EnvAccessAttempt(msg)) => Err(EvalError::EnvAccessAttempt(msg)),
                Err(EvalError::UserEntryReached(pid)) => Err(EvalError::UserEntryReached(pid)),
                Err(EvalError::StepLimitExceeded) => Err(EvalError::StepLimitExceeded),
                Err(EvalError::Yield(vs)) => Err(EvalError::Yield(vs)),
                Err(EvalError::StackOverflow) => {
                    let hres = ev
                        .call_val_hosted(handler, vec![Val::str_from(b"[string \"luraph\"]:1: stack overflow".to_vec())], host)
                        .unwrap_or_else(|_| vec![Val::Nil]);
                    Ok(vec![
                        Val::Bool(false),
                        hres.into_iter().next().unwrap_or(Val::Nil),
                    ])
                }
                Err(EvalError::Runtime(msg)) => {
                    let hres = ev
                        .call_val_hosted(handler, vec![Val::str_from(msg.into_bytes())], host)
                        .unwrap_or_else(|_| vec![Val::Nil]);
                    Ok(vec![
                        Val::Bool(false),
                        hres.into_iter().next().unwrap_or(Val::Nil),
                    ])
                }
                Err(EvalError::LuaErrorVal(v)) => {
                    let hres = ev
                        .call_val_hosted(handler, vec![v], host)
                        .unwrap_or_else(|_| vec![Val::Nil]);
                    Ok(vec![
                        Val::Bool(false),
                        hres.into_iter().next().unwrap_or(Val::Nil),
                    ])
                }
            }
        }
        BuiltinId::Error => {
            let v = args.into_iter().next().unwrap_or(Val::Nil);
            Err(EvalError::LuaErrorVal(v))
        }
        BuiltinId::Assert => {
            if args.is_empty() {
                return Err(EvalError::Runtime(
                    "[string \"luraph\"]:1: missing argument #1 to 'assert'".into(),
                ));
            }
            let cond = args.first().cloned().unwrap_or(Val::Nil);
            if cond.is_truthy() {
                Ok(args)
            } else {
                let msg = args
                    .get(1)
                    .cloned()
                    .unwrap_or_else(|| Val::str_from(b"[string \"luraph\"]:1: assertion failed!".to_vec()));
                Err(EvalError::LuaErrorVal(msg))
            }
        }
        BuiltinId::Type => {
            let v = args.first().ok_or_else(|| {
                EvalError::Runtime("[string \"luraph\"]:1: missing argument #1 to 'type'".into())
            })?;
            Ok(vec![Val::str_from(v.type_name().as_bytes().to_vec())])
        }
        BuiltinId::Typeof => {
            let v = args.first().ok_or_else(|| {
                EvalError::Runtime("[string \"luraph\"]:1: missing argument #1 to 'typeof'".into())
            })?;
            Ok(vec![Val::str_from(v.typeof_name().as_bytes().to_vec())])
        }
        BuiltinId::Tonumber => {
            let v = args.first().cloned().ok_or_else(|| {
                EvalError::Runtime("[string \"luraph\"]:1: missing argument #1 to 'tonumber'".into())
            })?;
            let base = args.get(1).and_then(|b| b.as_i64());
            let res = match base {
                None => match v {
                    Val::Num(n) => Val::Num(n),
                    Val::Str(s) => {
                        let st = String::from_utf8_lossy(&s);
                        let trimmed = st.trim();
                        if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
                            u64::from_str_radix(hex, 16)
                                .map(|n| Val::Num(n as f64))
                                .unwrap_or(Val::Nil)
                        } else {
                            trimmed.parse::<f64>().map(Val::Num).unwrap_or(Val::Nil)
                        }
                    }
                    _ => Val::Nil,
                },
                Some(b) if (2..=36).contains(&b) => {
                    let s = match v {
                        Val::Str(s) => s,
                        Val::Num(_) => LuaStr::from(v.to_lua_string()),
                        _ => return Ok(vec![Val::Nil]),
                    };
                    let st = String::from_utf8_lossy(&s);
                    let trimmed = st.trim();
                    i64::from_str_radix(trimmed, b as u32)
                        .map(|n| Val::Num(n as f64))
                        .unwrap_or(Val::Nil)
                }
                _ => return Err(EvalError::Runtime("[string \"luraph\"]:1: tonumber: base out of range".into())),
            };
            Ok(vec![res])
        }
        BuiltinId::Tostring => {
            let v = args.first().ok_or_else(|| {
                EvalError::Runtime("[string \"luraph\"]:1: missing argument #1 to 'tostring'".into())
            })?;
            let ts = v.to_lua_string();
            Ok(vec![Val::str_from(ts)])
        }
        BuiltinId::Select => {
            let sel = args.first().ok_or_else(|| EvalError::Runtime("select: missing arg".into()))?;
            if let Val::Str(s) = sel {
                if s.starts_with(b"#") {
                    return Ok(vec![Val::Num((args.len() - 1) as f64)]);
                }
            }
            let idx = sel
                .as_num()
                .ok_or_else(|| EvalError::Runtime("select: invalid selector".into()))?
                as i64;
            let count = (args.len() - 1) as i64;
            let start = if idx < 0 {
                (count + idx).max(0) as usize
            } else if idx == 0 {
                return Err(EvalError::Runtime("select: index out of range".into()));
            } else {
                (idx - 1) as usize
            };
            if start >= args.len() - 1 {
                Ok(Vec::new())
            } else {
                Ok(args[1 + start..].to_vec())
            }
        }
        BuiltinId::Next => {
            let tbl = arg_table(&args, 0, "next")?;
            let key = args.get(1).cloned().unwrap_or(Val::Nil);
            let (k, v) = tbl.borrow().next(&key).map_err(EvalError::Runtime)?;
            if matches!(k, Val::Nil) {
                Ok(vec![Val::Nil])
            } else {
                Ok(vec![k, v])
            }
        }
        BuiltinId::Pairs => {
            let tbl = args.first().cloned().unwrap_or(Val::Nil);
            Ok(vec![Val::Builtin(BuiltinId::Next), tbl, Val::Nil])
        }
        BuiltinId::Ipairs => {
            let tbl = args.first().cloned().unwrap_or(Val::Nil);
            Ok(vec![Val::Builtin(BuiltinId::IpairsIter), tbl, Val::Num(0.0)])
        }
        BuiltinId::IpairsIter => {
            let tbl = arg_table(&args, 0, "ipairs")?;
            let i = arg_num(&args, 1, "ipairs")? as i64 + 1;
            let v = tbl.borrow().raw_get_int(i);
            if matches!(v, Val::Nil) {
                Ok(vec![Val::Nil])
            } else {
                Ok(vec![Val::Num(i as f64), v])
            }
        }
        BuiltinId::Unpack | BuiltinId::TableUnpack => {
            let tbl = arg_table(&args, 0, "unpack")?;
            let tb = tbl.borrow();
            let i = args.get(1).and_then(|v| v.as_num()).unwrap_or(1.0) as i64;
            let j = args
                .get(2)
                .and_then(|v| v.as_num())
                .map(|n| n as i64)
                .unwrap_or_else(|| tb.raw_len() as i64);
            if i > j {
                return Ok(Vec::new());
            }
            let len = (j - i + 1) as usize;
            if len > 1_048_576 {
                return Err(EvalError::Runtime(format!("unpack range too large: {}", len)));
            }
            let mut out = Vec::with_capacity(len.min(65536));
            for k in i..=j {
                out.push(tb.raw_get_int(k));
            }
            Ok(out)
        }
        BuiltinId::Rawget => {
            let tbl = arg_table(&args, 0, "rawget")?;
            let k = args.get(1).unwrap_or(&Val::Nil);
            let v = tbl.borrow().raw_get(k);
            Ok(vec![v])
        }
        BuiltinId::Rawset => {
            let tbl = arg_table(&args, 0, "rawset")?;
            let k = args.get(1).cloned().unwrap_or(Val::Nil);
            let v = args.get(2).cloned().unwrap_or(Val::Nil);
            tbl.borrow_mut().raw_set(k, v).map_err(EvalError::Runtime)?;
            Ok(vec![Val::Table(tbl)])
        }
        BuiltinId::Rawequal => {
            let a = args.first().unwrap_or(&Val::Nil);
            let b = args.get(1).unwrap_or(&Val::Nil);
            Ok(vec![Val::Bool(a.raw_eq(b))])
        }
        BuiltinId::Rawlen => {
            match args.first() {
                Some(Val::Table(t)) => Ok(vec![Val::Num(t.borrow().raw_len() as f64)]),
                Some(Val::Str(s)) => Ok(vec![Val::Num(s.len() as f64)]),
                _ => Err(EvalError::Runtime("rawlen: expected table or string".into())),
            }
        }
        BuiltinId::Getmetatable => {
            let v = args.first().ok_or_else(|| {
                EvalError::Runtime("[string \"luraph\"]:1: missing argument #1 to 'getmetatable'".into())
            })?;
            let mt = match v {
                Val::Table(t) => t.borrow().metatable.clone().map(Val::Table).unwrap_or(Val::Nil),
                Val::Userdata(_, "userdata", t) => match t.borrow().metatable.clone() {
                    Some(mt) => {
                        let mm = mt.borrow().raw_get_str(b"__metatable");
                        if matches!(mm, Val::Nil) {
                            Val::Table(mt)
                        } else {
                            mm
                        }
                    }
                    None => Val::Nil,
                },
                Val::Userdata(_, _, _) | Val::Roblox(_) => {
                    Val::str_from(b"The metatable is locked".to_vec())
                }
                _ => Val::Nil,
            };
            Ok(vec![mt])
        }
        BuiltinId::Setmetatable => {
            if args.len() < 2 {
                return Err(EvalError::Runtime(
                    "[string \"luraph\"]:1: missing argument #2 to 'setmetatable'".into(),
                ));
            }
            let tbl = arg_table(&args, 0, "setmetatable")?;
            match args.get(1) {
                Some(Val::Nil) | None => tbl.borrow_mut().metatable = None,
                Some(Val::Table(mt)) => tbl.borrow_mut().metatable = Some(mt.clone()),
                _ => {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: setmetatable: expected table or nil".into(),
                    ))
                }
            }
            Ok(vec![Val::Table(tbl)])
        }
        BuiltinId::Getfenv => {
            if let Some(Val::Num(n)) = args.first() {
                if *n < 0.0 {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: invalid argument #1 to 'getfenv' (level must be non-negative)".into(),
                    ));
                }
            }
            Ok(vec![Val::EnvSentinel])
        }
        BuiltinId::Setfenv => {
            match args.first() {
                None => {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: missing argument #1 to 'setfenv'".into(),
                    ));
                }
                Some(Val::Builtin(_)) | Some(Val::HostFn(_, _)) => {
                    return Err(EvalError::Runtime(
                        "'setfenv' cannot change environment of given object".into(),
                    ));
                }
                Some(Val::Num(n)) if *n < 0.0 => {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: invalid argument #1 to 'setfenv' (level must be non-negative)".into(),
                    ));
                }
                _ => {}
            }
            Ok(vec![args.first().cloned().unwrap_or(Val::Nil)])
        }
        BuiltinId::Loadstring => {
            if args.is_empty() {
                return Err(EvalError::Runtime(
                    "[string \"luraph\"]:1: missing argument #1 to 'loadstring'".into(),
                ));
            }
            let allowed = host
                .as_deref()
                .map(|h| h.allow_loadstring())
                .unwrap_or(false);
            if !allowed {
                return Err(EvalError::EnvAccessAttempt(
                    "loadstring called inside Stage-2 sandbox".into(),
                ));
            }
            let src = arg_str(&args, 0, "loadstring")?.to_vec();
            if let Some(h) = host.as_deref_mut() {
                h.on_loadstring(&src);
            }
            match crate::luau::parse(&src) {
                Ok(chunk) => {
                    let body = Rc::new(crate::luau::ast::FuncBody {
                        params: Vec::new(),
                        is_vararg: true,
                        body: chunk.stmts,
                    });
                    let id = ev.next_id();
                    Ok(vec![Val::Closure(Rc::new(Closure {
                        id,
                        body,
                        upvals: Vec::new(),
                        tag: None,
                    }))])
                }
                Err(e) => Ok(vec![
                    Val::Nil,
                    Val::str_from(format!("{}", e).into_bytes()),
                ]),
            }
        }
        BuiltinId::Newproxy => {
            let id = ev.next_id();
            let mut tbl = LuaTable::new(id);
            match args.first() {
                None | Some(Val::Nil) | Some(Val::Bool(false)) => {}
                Some(Val::Bool(true)) => {
                    let mt_id = ev.next_id();
                    tbl.metatable = Some(Rc::new(RefCell::new(LuaTable::new(mt_id))));
                }
                Some(Val::Userdata(_, "userdata", other)) => {
                    tbl.metatable = other.borrow().metatable.clone();
                }
                Some(other) => {
                    return Err(EvalError::Runtime(format!(
                        "[string \"luraph\"]:1: invalid argument #1 to 'newproxy' (boolean or proxy expected, got {})",
                        other.type_name()
                    )));
                }
            }
            Ok(vec![Val::Userdata(id, "userdata", Rc::new(RefCell::new(tbl)))])
        }

        // ---- buffer.* ----
        BuiltinId::BufferCreate => {
            let sz = arg_usize(&args, 0, "buffer.create")?;
            if sz > 32 * 1024 * 1024 {
                return Err(EvalError::Runtime(format!("buffer.create too large: {}", sz)));
            }
            Ok(vec![ev.new_buf_val(vec![0u8; sz])])
        }
        BuiltinId::BufferFromstring => {
            let s = arg_str(&args, 0, "buffer.fromstring")?;
            Ok(vec![ev.new_buf_val(s)])
        }
        BuiltinId::BufferTostring => {
            let (_, b) = arg_buf(&args, 0, "buffer.tostring")?;
            let bytes = b.borrow().clone();
            Ok(vec![Val::str_from(bytes)])
        }
        BuiltinId::BufferLen => {
            let (_, b) = arg_buf(&args, 0, "buffer.len")?;
            let len = b.borrow().len() as f64;
            Ok(vec![Val::Num(len)])
        }
        BuiltinId::BufferReadi8 => {
            let (_, b) = arg_buf(&args, 0, "buffer.readi8")?;
            let off = arg_usize(&args, 1, "buffer.readi8")?;
            let b = b.borrow();
            let v = *b.get(off).ok_or_else(|| EvalError::Runtime("buffer.readi8 oob".into()))?;
            Ok(vec![Val::Num((v as i8) as f64)])
        }
        BuiltinId::BufferReadu8 => {
            let (_, b) = arg_buf(&args, 0, "buffer.readu8")?;
            let off = arg_usize(&args, 1, "buffer.readu8")?;
            let b = b.borrow();
            let v = *b.get(off).ok_or_else(|| EvalError::Runtime("buffer.readu8 oob".into()))?;
            Ok(vec![Val::Num(v as f64)])
        }
        BuiltinId::BufferReadi16 => {
            let (_, b) = arg_buf(&args, 0, "buffer.readi16")?;
            let off = arg_usize(&args, 1, "buffer.readi16")?;
            let b = b.borrow();
            let sl: [u8; 2] = b
                .get(off..off + 2)
                .ok_or_else(|| EvalError::Runtime("buffer.readi16 oob".into()))?
                .try_into()
                .unwrap();
            Ok(vec![Val::Num(i16::from_le_bytes(sl) as f64)])
        }
        BuiltinId::BufferReadu16 => {
            let (_, b) = arg_buf(&args, 0, "buffer.readu16")?;
            let off = arg_usize(&args, 1, "buffer.readu16")?;
            let b = b.borrow();
            let sl: [u8; 2] = b
                .get(off..off + 2)
                .ok_or_else(|| EvalError::Runtime("buffer.readu16 oob".into()))?
                .try_into()
                .unwrap();
            Ok(vec![Val::Num(u16::from_le_bytes(sl) as f64)])
        }
        BuiltinId::BufferReadi32 => {
            let (_, b) = arg_buf(&args, 0, "buffer.readi32")?;
            let off = arg_usize(&args, 1, "buffer.readi32")?;
            let b = b.borrow();
            let sl: [u8; 4] = b
                .get(off..off + 4)
                .ok_or_else(|| EvalError::Runtime("buffer.readi32 oob".into()))?
                .try_into()
                .unwrap();
            Ok(vec![Val::Num(i32::from_le_bytes(sl) as f64)])
        }
        BuiltinId::BufferReadu32 => {
            let (bid, b) = arg_buf(&args, 0, "buffer.readu32")?;
            let off = arg_usize(&args, 1, "buffer.readu32")?;
            let b = b.borrow();
            let sl: [u8; 4] = b
                .get(off..off + 4)
                .ok_or_else(|| {
                    EvalError::Runtime(format!(
                        "buffer.readu32 oob: id={} off={} len={}",
                        bid,
                        off,
                        b.len()
                    ))
                })?
                .try_into()
                .unwrap();
            Ok(vec![Val::Num(u32::from_le_bytes(sl) as f64)])
        }
        BuiltinId::BufferReadf32 => {
            let (_, b) = arg_buf(&args, 0, "buffer.readf32")?;
            let off = arg_usize(&args, 1, "buffer.readf32")?;
            let b = b.borrow();
            let sl: [u8; 4] = b
                .get(off..off + 4)
                .ok_or_else(|| EvalError::Runtime("buffer.readf32 oob".into()))?
                .try_into()
                .unwrap();
            Ok(vec![Val::Num(f32::from_le_bytes(sl) as f64)])
        }
        BuiltinId::BufferReadf64 => {
            let (_, b) = arg_buf(&args, 0, "buffer.readf64")?;
            let off = arg_usize(&args, 1, "buffer.readf64")?;
            let b = b.borrow();
            let sl: [u8; 8] = b
                .get(off..off + 8)
                .ok_or_else(|| EvalError::Runtime("buffer.readf64 oob".into()))?
                .try_into()
                .unwrap();
            Ok(vec![Val::Num(f64::from_le_bytes(sl))])
        }
        BuiltinId::BufferWritei8 | BuiltinId::BufferWriteu8 => {
            let (_, b) = arg_buf(&args, 0, "buffer.writeu8")?;
            let off = arg_usize(&args, 1, "buffer.writeu8")?;
            let v = to_u32(arg_num(&args, 2, "buffer.writeu8")?) as u8;
            let mut b = b.borrow_mut();
            let slot = b.get_mut(off).ok_or_else(|| EvalError::Runtime("buffer.writeu8 oob".into()))?;
            *slot = v;
            Ok(Vec::new())
        }
        BuiltinId::BufferWritei16 | BuiltinId::BufferWriteu16 => {
            let (_, b) = arg_buf(&args, 0, "buffer.writeu16")?;
            let off = arg_usize(&args, 1, "buffer.writeu16")?;
            let v = to_u32(arg_num(&args, 2, "buffer.writeu16")?) as u16;
            let mut b = b.borrow_mut();
            let sl = b
                .get_mut(off..off + 2)
                .ok_or_else(|| EvalError::Runtime("buffer.writeu16 oob".into()))?;
            sl.copy_from_slice(&v.to_le_bytes());
            Ok(Vec::new())
        }
        BuiltinId::BufferWritei32 | BuiltinId::BufferWriteu32 => {
            let (_, b) = arg_buf(&args, 0, "buffer.writeu32")?;
            let off = arg_usize(&args, 1, "buffer.writeu32")?;
            let v = to_u32(arg_num(&args, 2, "buffer.writeu32")?);
            let mut b = b.borrow_mut();
            let sl = b
                .get_mut(off..off + 4)
                .ok_or_else(|| EvalError::Runtime("buffer.writeu32 oob".into()))?;
            sl.copy_from_slice(&v.to_le_bytes());
            Ok(Vec::new())
        }
        BuiltinId::BufferWritef32 => {
            let (_, b) = arg_buf(&args, 0, "buffer.writef32")?;
            let off = arg_usize(&args, 1, "buffer.writef32")?;
            let v = arg_num(&args, 2, "buffer.writef32")? as f32;
            let mut b = b.borrow_mut();
            let sl = b
                .get_mut(off..off + 4)
                .ok_or_else(|| EvalError::Runtime("buffer.writef32 oob".into()))?;
            sl.copy_from_slice(&v.to_le_bytes());
            Ok(Vec::new())
        }
        BuiltinId::BufferWritef64 => {
            let (_, b) = arg_buf(&args, 0, "buffer.writef64")?;
            let off = arg_usize(&args, 1, "buffer.writef64")?;
            let v = arg_num(&args, 2, "buffer.writef64")?;
            let mut b = b.borrow_mut();
            let sl = b
                .get_mut(off..off + 8)
                .ok_or_else(|| EvalError::Runtime("buffer.writef64 oob".into()))?;
            sl.copy_from_slice(&v.to_le_bytes());
            Ok(Vec::new())
        }
        BuiltinId::BufferReadstring => {
            let (_, b) = arg_buf(&args, 0, "buffer.readstring")?;
            let off = arg_usize(&args, 1, "buffer.readstring")?;
            let cnt = arg_usize(&args, 2, "buffer.readstring")?;
            let b = b.borrow();
            let sl = b
                .get(off..off + cnt)
                .ok_or_else(|| EvalError::Runtime("buffer.readstring oob".into()))?;
            Ok(vec![Val::str_from(sl.to_vec())])
        }
        BuiltinId::BufferWritestring => {
            let (_, b) = arg_buf(&args, 0, "buffer.writestring")?;
            let off = arg_usize(&args, 1, "buffer.writestring")?;
            let s = arg_str_ref(&args, 2, "buffer.writestring")?;
            let cnt = args
                .get(3)
                .and_then(|v| v.as_num())
                .map(|n| n as usize)
                .unwrap_or(s.len());
            let mut b = b.borrow_mut();
            let sl = b
                .get_mut(off..off + cnt)
                .ok_or_else(|| EvalError::Runtime("buffer.writestring oob".into()))?;
            sl.copy_from_slice(&s[..cnt]);
            Ok(Vec::new())
        }
        BuiltinId::BufferCopy => {
            let (tid, target) = arg_buf(&args, 0, "buffer.copy")?;
            let toff = arg_usize(&args, 1, "buffer.copy")?;
            let (sid, source) = arg_buf(&args, 2, "buffer.copy")?;
            let soff = args
                .get(3)
                .and_then(|v| v.as_num())
                .map(|n| n as usize)
                .unwrap_or(0);
            if tid == sid {
                let mut b = target.borrow_mut();
                let count = args
                    .get(4)
                    .and_then(|v| v.as_num())
                    .map(|n| n as usize)
                    .unwrap_or_else(|| b.len().saturating_sub(soff));
                if soff + count > b.len() || toff + count > b.len() {
                    return Err(EvalError::Runtime("buffer.copy oob".into()));
                }
                b.copy_within(soff..soff + count, toff);
            } else {
                let s = source.borrow();
                let mut t = target.borrow_mut();
                let count = args
                    .get(4)
                    .and_then(|v| v.as_num())
                    .map(|n| n as usize)
                    .unwrap_or_else(|| s.len().saturating_sub(soff));
                if soff + count > s.len() || toff + count > t.len() {
                    return Err(EvalError::Runtime("buffer.copy oob".into()));
                }
                t[toff..toff + count].copy_from_slice(&s[soff..soff + count]);
            }
            Ok(Vec::new())
        }
        BuiltinId::BufferFill => {
            let (_, b) = arg_buf(&args, 0, "buffer.fill")?;
            let off = arg_usize(&args, 1, "buffer.fill")?;
            let val = to_u32(arg_num(&args, 2, "buffer.fill")?) as u8;
            let mut b = b.borrow_mut();
            let cnt = args
                .get(3)
                .and_then(|v| v.as_num())
                .map(|n| n as usize)
                .unwrap_or_else(|| b.len().saturating_sub(off));
            if off + cnt > b.len() {
                return Err(EvalError::Runtime("buffer.fill oob".into()));
            }
            b[off..off + cnt].fill(val);
            Ok(Vec::new())
        }
        BuiltinId::BufferReadbits => {
            let (_, b) = arg_buf(&args, 0, "buffer.readbits")?;
            let bit_off = arg_usize(&args, 1, "buffer.readbits")?;
            let bit_cnt = arg_usize(&args, 2, "buffer.readbits")?;
            let b = b.borrow();
            let mut acc: u32 = 0;
            for i in 0..bit_cnt {
                let bp = bit_off + i;
                let byte = *b
                    .get(bp / 8)
                    .ok_or_else(|| EvalError::Runtime("buffer.readbits oob".into()))?;
                let bit = ((byte >> (bp % 8)) & 1) as u32;
                acc |= bit << i;
            }
            Ok(vec![Val::Num(acc as f64)])
        }
        BuiltinId::BufferWritebits => {
            let (_, b) = arg_buf(&args, 0, "buffer.writebits")?;
            let bit_off = arg_usize(&args, 1, "buffer.writebits")?;
            let bit_cnt = arg_usize(&args, 2, "buffer.writebits")?;
            let val = to_u32(arg_num(&args, 3, "buffer.writebits")?);
            let mut b = b.borrow_mut();
            for i in 0..bit_cnt {
                let bp = bit_off + i;
                let slot = b
                    .get_mut(bp / 8)
                    .ok_or_else(|| EvalError::Runtime("buffer.writebits oob".into()))?;
                let mask = 1u8 << (bp % 8);
                if (val >> i) & 1 != 0 {
                    *slot |= mask;
                } else {
                    *slot &= !mask;
                }
            }
            Ok(Vec::new())
        }

        // ---- bit32.* ----
        BuiltinId::Bit32Bxor => {
            let mut acc: u32 = 0;
            for (i, _) in args.iter().enumerate() {
                acc ^= to_u32(arg_num(&args, i, "bit32.bxor")?);
            }
            Ok(vec![Val::Num(acc as f64)])
        }
        BuiltinId::Bit32Band => {
            let mut acc: u32 = u32::MAX;
            for (i, _) in args.iter().enumerate() {
                acc &= to_u32(arg_num(&args, i, "bit32.band")?);
            }
            Ok(vec![Val::Num(acc as f64)])
        }
        BuiltinId::Bit32Bor => {
            let mut acc: u32 = 0;
            for (i, _) in args.iter().enumerate() {
                acc |= to_u32(arg_num(&args, i, "bit32.bor")?);
            }
            Ok(vec![Val::Num(acc as f64)])
        }
        BuiltinId::Bit32Bnot => {
            let x = to_u32(arg_num(&args, 0, "bit32.bnot")?);
            Ok(vec![Val::Num((!x) as f64)])
        }
        BuiltinId::Bit32Lshift => {
            let x = to_u32(arg_num(&args, 0, "bit32.lshift")?);
            let disp = arg_num(&args, 1, "bit32.lshift")? as i64;
            let r = if disp >= 32 || disp <= -32 {
                0
            } else if disp >= 0 {
                x << (disp as u32)
            } else {
                x >> ((-disp) as u32)
            };
            Ok(vec![Val::Num(r as f64)])
        }
        BuiltinId::Bit32Rshift => {
            let x = to_u32(arg_num(&args, 0, "bit32.rshift")?);
            let disp = arg_num(&args, 1, "bit32.rshift")? as i64;
            let r = if disp >= 32 || disp <= -32 {
                0
            } else if disp >= 0 {
                x >> (disp as u32)
            } else {
                x << ((-disp) as u32)
            };
            Ok(vec![Val::Num(r as f64)])
        }
        BuiltinId::Bit32Arshift => {
            let x = to_u32(arg_num(&args, 0, "bit32.arshift")?);
            let disp = arg_num(&args, 1, "bit32.arshift")? as i64;
            let r = if disp >= 32 {
                if (x as i32) < 0 { u32::MAX } else { 0 }
            } else if disp <= -32 {
                0
            } else if disp >= 0 {
                ((x as i32) >> (disp as u32)) as u32
            } else {
                x << ((-disp) as u32)
            };
            Ok(vec![Val::Num(r as f64)])
        }
        BuiltinId::Bit32Lrotate => {
            let x = to_u32(arg_num(&args, 0, "bit32.lrotate")?);
            let disp = (arg_num(&args, 1, "bit32.lrotate")? as i64).rem_euclid(32) as u32;
            Ok(vec![Val::Num(x.rotate_left(disp) as f64)])
        }
        BuiltinId::Bit32Rrotate => {
            let x = to_u32(arg_num(&args, 0, "bit32.rrotate")?);
            let disp = (arg_num(&args, 1, "bit32.rrotate")? as i64).rem_euclid(32) as u32;
            Ok(vec![Val::Num(x.rotate_right(disp) as f64)])
        }
        BuiltinId::Bit32Extract => {
            let x = to_u32(arg_num(&args, 0, "bit32.extract")?);
            let field = arg_num(&args, 1, "bit32.extract")? as u32;
            let width = args.get(2).and_then(|v| v.as_num()).unwrap_or(1.0) as u32;
            let mask = if width >= 32 { u32::MAX } else { (1u32 << width) - 1 };
            Ok(vec![Val::Num(((x >> field) & mask) as f64)])
        }
        BuiltinId::Bit32Replace => {
            let x = to_u32(arg_num(&args, 0, "bit32.replace")?);
            let v = to_u32(arg_num(&args, 1, "bit32.replace")?);
            let field = arg_num(&args, 2, "bit32.replace")? as u32;
            let width = args.get(3).and_then(|v| v.as_num()).unwrap_or(1.0) as u32;
            let mask = if width >= 32 { u32::MAX } else { (1u32 << width) - 1 };
            let r = (x & !(mask << field)) | ((v & mask) << field);
            Ok(vec![Val::Num(r as f64)])
        }
        BuiltinId::Bit32Btest => {
            let mut acc: u32 = u32::MAX;
            for (i, _) in args.iter().enumerate() {
                acc &= to_u32(arg_num(&args, i, "bit32.btest")?);
            }
            Ok(vec![Val::Bool(acc != 0)])
        }
        BuiltinId::Bit32Countlz => {
            let x = to_u32(arg_num(&args, 0, "bit32.countlz")?);
            Ok(vec![Val::Num(x.leading_zeros() as f64)])
        }
        BuiltinId::Bit32Countrz => {
            let x = to_u32(arg_num(&args, 0, "bit32.countrz")?);
            Ok(vec![Val::Num(x.trailing_zeros() as f64)])
        }
        BuiltinId::Bit32Byteswap => {
            let x = to_u32(arg_num(&args, 0, "bit32.byteswap")?);
            Ok(vec![Val::Num(x.swap_bytes() as f64)])
        }

        // ---- table.* ----
        BuiltinId::TableCreate => {
            let count = arg_usize(&args, 0, "table.create")?;
            if count > 2_000_000 {
                return Err(EvalError::Runtime(format!("table.create too large: {}", count)));
            }
            let fill = args.get(1).cloned();
            let id = ev.next_id();
            Ok(vec![Val::Table(Rc::new(RefCell::new(
                LuaTable::with_capacity(id, count, fill),
            )))])
        }
        BuiltinId::TableMove => {
            let src = arg_table(&args, 0, "table.move")?;
            let a = arg_num(&args, 1, "table.move")? as i64;
            let b = arg_num(&args, 2, "table.move")? as i64;
            let t = arg_num(&args, 3, "table.move")? as i64;
            let dst = if args.len() >= 5 && !matches!(args[4], Val::Nil) {
                arg_table(&args, 4, "table.move")?
            } else {
                src.clone()
            };
            if let Ok(dbg_id) = std::env::var("LURAPH_DBG_XTID") {
                if let Ok(did) = dbg_id.parse::<u64>() {
                    let sid = src.borrow().id;
                    let tid = dst.borrow().id;
                    if sid == did || tid == did {
                        eprintln!("[DBG TMOVE] src={} dst={} a={} b={} t={}", sid, tid, a, b, t);
                    }
                }
            }
            if a <= b {
                let count = (b - a + 1) as usize;
                if count > 2_000_000 {
                    return Err(EvalError::Runtime(format!("table.move too large: {}", count)));
                }
                let mut tmp = Vec::with_capacity(count);
                {
                    let sb = src.borrow();
                    for i in a..=b {
                        tmp.push(sb.raw_get_int(i));
                    }
                }
                let mut db = dst.borrow_mut();
                for (off, val) in tmp.into_iter().enumerate() {
                    db.raw_set(Val::Num((t + off as i64) as f64), val)
                        .map_err(EvalError::Runtime)?;
                }
            }
            Ok(vec![Val::Table(dst)])
        }
        BuiltinId::TablePack => {
            let id = ev.next_id();
            let mut tbl = LuaTable::new(id);
            let n = args.len();
            tbl.array = args;
            tbl.raw_set(Val::str_from(b"n".to_vec()), Val::Num(n as f64))
                .map_err(EvalError::Runtime)?;
            Ok(vec![Val::Table(Rc::new(RefCell::new(tbl)))])
        }
        BuiltinId::TableConcat => {
            let tbl = arg_table(&args, 0, "table.concat")?;
            let sep = args
                .get(1)
                .filter(|v| !matches!(v, Val::Nil))
                .map(|v| v.to_lua_string())
                .unwrap_or_default();
            let tb = tbl.borrow();
            let i = args.get(2).and_then(|v| v.as_num()).unwrap_or(1.0) as i64;
            let j = args
                .get(3)
                .and_then(|v| v.as_num())
                .map(|n| n as i64)
                .unwrap_or_else(|| tb.raw_len() as i64);
            if i <= j && (j - i + 1) > 1_048_576 {
                return Err(EvalError::Runtime("table.concat range too large".into()));
            }
            let mut out = Vec::new();
            for k in i..=j {
                if k > i {
                    out.extend_from_slice(&sep);
                }
                out.extend_from_slice(&tb.raw_get_int(k).to_lua_string());
            }
            Ok(vec![Val::str_from(out)])
        }
        BuiltinId::TableInsert => {
            let tbl = arg_table(&args, 0, "table.insert")?;
            let mut tb = tbl.borrow_mut();
            if args.len() == 2 {
                let pos = tb.raw_len() + 1;
                tb.raw_set(Val::Num(pos as f64), args[1].clone())
                    .map_err(EvalError::Runtime)?;
            } else if args.len() >= 3 {
                let pos = arg_num(&args, 1, "table.insert")? as i64;
                let len = tb.raw_len() as i64;
                for k in (pos..=len).rev() {
                    let v = tb.raw_get_int(k);
                    tb.raw_set(Val::Num((k + 1) as f64), v)
                        .map_err(EvalError::Runtime)?;
                }
                tb.raw_set(Val::Num(pos as f64), args[2].clone())
                    .map_err(EvalError::Runtime)?;
            }
            Ok(Vec::new())
        }
        BuiltinId::TableRemove => {
            let tbl = arg_table(&args, 0, "table.remove")?;
            let mut tb = tbl.borrow_mut();
            let len = tb.raw_len() as i64;
            if len == 0 {
                return Ok(vec![Val::Nil]);
            }
            let pos = args
                .get(1)
                .and_then(|v| v.as_num())
                .map(|n| n as i64)
                .unwrap_or(len);
            let removed = tb.raw_get_int(pos);
            for k in pos..len {
                let v = tb.raw_get_int(k + 1);
                tb.raw_set(Val::Num(k as f64), v)
                    .map_err(EvalError::Runtime)?;
            }
            tb.raw_set(Val::Num(len as f64), Val::Nil)
                .map_err(EvalError::Runtime)?;
            Ok(vec![removed])
        }
        BuiltinId::TableClear => {
            let tbl = arg_table(&args, 0, "table.clear")?;
            tbl.borrow_mut().clear();
            Ok(Vec::new())
        }
        BuiltinId::TableClone => {
            let tbl = arg_table(&args, 0, "table.clone")?;
            let id = ev.next_id();
            let cloned = tbl.borrow().clone_with_id(id);
            Ok(vec![Val::Table(Rc::new(RefCell::new(cloned)))])
        }
        BuiltinId::TableFind => {
            let tbl = arg_table(&args, 0, "table.find")?;
            let needle = args.get(1).cloned().unwrap_or(Val::Nil);
            let init = args.get(2).and_then(|v| v.as_num()).unwrap_or(1.0) as i64;
            let tb = tbl.borrow();
            let len = tb.raw_len() as i64;
            for i in init..=len {
                if tb.raw_get_int(i).raw_eq(&needle) {
                    return Ok(vec![Val::Num(i as f64)]);
                }
            }
            Ok(vec![Val::Nil])
        }
        BuiltinId::TableSort => Ok(Vec::new()),
        BuiltinId::TableMaxn | BuiltinId::TableGetn => {
            let tbl = arg_table(&args, 0, "table.getn")?;
            let len = tbl.borrow().raw_len() as f64;
            Ok(vec![Val::Num(len)])
        }

        // ---- string.* ----
        BuiltinId::StringByte => {
            let s = arg_str_ref(&args, 0, "string.byte")?;
            let len = s.len() as i64;
            let i = resolve_str_idx(args.get(1).and_then(|v| v.as_num()).unwrap_or(1.0) as i64, len);
            let j = resolve_str_idx(
                args.get(2).and_then(|v| v.as_num()).map(|n| n as i64).unwrap_or(i),
                len,
            );
            let i = i.max(1);
            let j = j.min(len);
            if i > j {
                return Ok(Vec::new());
            }
            let mut out = Vec::with_capacity((j - i + 1) as usize);
            for k in i..=j {
                out.push(Val::Num(s[(k - 1) as usize] as f64));
            }
            Ok(out)
        }
        BuiltinId::StringChar => {
            let mut out = Vec::with_capacity(args.len());
            for (i, _) in args.iter().enumerate() {
                let n = arg_num(&args, i, "string.char")? as u32;
                out.push((n & 0xFF) as u8);
            }
            Ok(vec![Val::str_from(out)])
        }
        BuiltinId::StringSub => {
            let s = arg_str_ref(&args, 0, "string.sub")?;
            let len = s.len() as i64;
            let i = resolve_str_idx(arg_num(&args, 1, "string.sub")? as i64, len).max(1);
            let j = resolve_str_idx(
                args.get(2).and_then(|v| v.as_num()).map(|n| n as i64).unwrap_or(-1),
                len,
            )
            .min(len);
            if i > j {
                Ok(vec![Val::str_from(Vec::new())])
            } else {
                Ok(vec![Val::str_from(s[(i - 1) as usize..j as usize].to_vec())])
            }
        }
        BuiltinId::StringRep => {
            let s = arg_str_ref(&args, 0, "string.rep")?;
            let n = arg_num(&args, 1, "string.rep")? as i64;
            if n <= 0 {
                return Ok(vec![Val::str_from(Vec::new())]);
            }
            let n = n as usize;
            let total = s.len().saturating_mul(n);
            if total > 16 * 1024 * 1024 {
                return Err(EvalError::Runtime(format!("string.rep too large: {}", total)));
            }
            let mut out = Vec::with_capacity(total);
            for _ in 0..n {
                out.extend_from_slice(&s);
            }
            Ok(vec![Val::str_from(out)])
        }
        BuiltinId::StringLen => {
            let s = arg_str_ref(&args, 0, "string.len")?;
            Ok(vec![Val::Num(s.len() as f64)])
        }
        BuiltinId::StringLower => {
            let mut s = arg_str(&args, 0, "string.lower")?;
            s.make_ascii_lowercase();
            Ok(vec![Val::str_from(s)])
        }
        BuiltinId::StringUpper => {
            let mut s = arg_str(&args, 0, "string.upper")?;
            s.make_ascii_uppercase();
            Ok(vec![Val::str_from(s)])
        }
        BuiltinId::StringReverse => {
            let mut s = arg_str(&args, 0, "string.reverse")?;
            s.reverse();
            Ok(vec![Val::str_from(s)])
        }
        BuiltinId::StringSplit => {
            let s = arg_str_ref(&args, 0, "string.split")?;
            let sep = args
                .get(1)
                .map(|v| v.to_lua_string())
                .unwrap_or_else(|| b",".to_vec());
            let id = ev.next_id();
            let mut tbl = LuaTable::new(id);
            if sep.is_empty() {
                for &b in s.iter() {
                    tbl.array.push(Val::str_from(vec![b]));
                }
            } else {
                let mut start = 0;
                while start <= s.len() {
                    if let Some(rel) = find_subslice(&s[start..], &sep) {
                        tbl.array.push(Val::str_from(s[start..start + rel].to_vec()));
                        start += rel + sep.len();
                    } else {
                        tbl.array.push(Val::str_from(s[start..].to_vec()));
                        break;
                    }
                }
            }
            Ok(vec![Val::Table(Rc::new(RefCell::new(tbl)))])
        }
        BuiltinId::StringGsub => {
            let s = arg_str_ref(&args, 0, "string.gsub")?;
            let pat = arg_str_ref(&args, 1, "string.gsub")?;
            let repl = args.get(2).cloned().unwrap_or(Val::Nil);
            let max_n = args.get(3).and_then(|v| v.as_num()).map(|n| n as usize);
            // Fast path: single char class pattern `[...]` with table replacement (Luraph Base85 dict!)
            if let (Some(class_table), Val::Table(tbl)) = (parse_single_char_class(&pat), &repl) {
                let tb = tbl.borrow();
                let mut lut: [Option<Vec<u8>>; 256] = std::array::from_fn(|_| None);
                for b in 0u8..=255 {
                    if class_table[b as usize] {
                        if let Some(v) = tb.raw_get_str_ref(&[b]) {
                            if v.is_truthy() {
                                lut[b as usize] = Some(v.to_lua_string());
                            }
                        }
                    }
                }
                let mut out = Vec::with_capacity(s.len() * 2);
                let mut count = 0usize;
                for &b in s.iter() {
                    if class_table[b as usize] && max_n.map_or(true, |m| count < m) {
                        count += 1;
                        if let Some(ref rep) = lut[b as usize] {
                            out.extend_from_slice(rep);
                        } else {
                            out.push(b);
                        }
                    } else {
                        out.push(b);
                    }
                }
                return Ok(vec![Val::str_from(out), Val::Num(count as f64)]);
            }
            // General pattern gsub
            lua_gsub(ev, &s, &pat, repl, max_n, host)
        }
        BuiltinId::StringFind => {
            let s = arg_str_ref(&args, 0, "string.find")?;
            let pat = arg_str_ref(&args, 1, "string.find")?;
            let init = args.get(2).and_then(|v| v.as_num()).unwrap_or(1.0) as i64;
            let plain = args.get(3).map(|v| v.is_truthy()).unwrap_or(false);
            let start = (resolve_str_idx(init, s.len() as i64).max(1) - 1) as usize;
            if start > s.len() {
                return Ok(vec![Val::Nil]);
            }
            if plain {
                if let Some(rel) = find_subslice(&s[start..], &pat) {
                    let a = start + rel + 1;
                    let b = start + rel + pat.len();
                    return Ok(vec![Val::Num(a as f64), Val::Num(b as f64)]);
                }
                return Ok(vec![Val::Nil]);
            }
            if let Some((a, b, caps)) = lua_pattern_search(&s, &pat, start) {
                let mut out = vec![Val::Num((a + 1) as f64), Val::Num(b as f64)];
                for c in caps {
                    out.push(Val::str_from(c));
                }
                Ok(out)
            } else {
                Ok(vec![Val::Nil])
            }
        }
        BuiltinId::StringMatch => {
            let s = arg_str_ref(&args, 0, "string.match")?;
            let pat = arg_str_ref(&args, 1, "string.match")?;
            let init = args.get(2).and_then(|v| v.as_num()).unwrap_or(1.0) as i64;
            let start = (resolve_str_idx(init, s.len() as i64).max(1) - 1) as usize;
            if start > s.len() {
                return Ok(vec![Val::Nil]);
            }
            if let Some((a, b, caps)) = lua_pattern_search(&s, &pat, start) {
                if caps.is_empty() {
                    Ok(vec![Val::str_from(s[a..b].to_vec())])
                } else {
                    Ok(caps.into_iter().map(Val::str_from).collect())
                }
            } else {
                Ok(vec![Val::Nil])
            }
        }
        BuiltinId::StringGmatch => {
            let s = match args.first() {
                Some(Val::Str(ls)) => ls.clone(),
                _ => LuaStr::from(arg_str(&args, 0, "string.gmatch")?),
            };
            let pat = match args.get(1) {
                Some(Val::Str(ls)) => ls.clone(),
                _ => LuaStr::from(arg_str(&args, 1, "string.gmatch")?),
            };
            let id = ev.next_id();
            let mut st = LuaTable::new(id);
            st.raw_set_int(1, Val::Str(s));
            st.raw_set_int(2, Val::Str(pat));
            st.raw_set_int(3, Val::Num(0.0));
            Ok(vec![
                Val::Builtin(BuiltinId::GmatchIter),
                Val::Table(Rc::new(RefCell::new(st))),
                Val::Nil,
            ])
        }
        BuiltinId::GmatchIter => {
            let st = arg_table(&args, 0, "gmatch")?;
            let (s, pat, pos) = {
                let tb = st.borrow();
                let s = match tb.raw_get_int(1) {
                    Val::Str(b) => b,
                    _ => return Ok(vec![Val::Nil]),
                };
                let pat = match tb.raw_get_int(2) {
                    Val::Str(b) => b,
                    _ => return Ok(vec![Val::Nil]),
                };
                let pos = tb.raw_get_int(3).as_num().unwrap_or(0.0) as usize;
                (s, pat, pos)
            };
            if pos > s.len() {
                return Ok(vec![Val::Nil]);
            }
            if let Some((a, b, caps)) = lua_pattern_search(&s, &pat, pos) {
                let next_pos = if b > a { b } else { b + 1 };
                st.borrow_mut().raw_set_int(3, Val::Num(next_pos as f64));
                if caps.is_empty() {
                    Ok(vec![Val::str_from(s[a..b].to_vec())])
                } else {
                    Ok(caps.into_iter().map(Val::str_from).collect())
                }
            } else {
                Ok(vec![Val::Nil])
            }
        }
        BuiltinId::StringFormat => {
            let fmt_bytes = arg_str_ref(&args, 0, "string.format")?;
            let out = lua_format(&fmt_bytes, &args[1..])?;
            Ok(vec![Val::str_from(out)])
        }
        BuiltinId::StringPack => {
            let fmt = arg_str_ref(&args, 0, "string.pack")?;
            let out = lua_pack(&fmt, &args[1..])?;
            Ok(vec![Val::str_from(out)])
        }
        BuiltinId::StringUnpack => {
            let fmt = arg_str_ref(&args, 0, "string.unpack")?;
            let data = arg_str_ref(&args, 1, "string.unpack")?;
            let pos = args.get(2).and_then(|v| v.as_num()).unwrap_or(1.0) as i64;
            let start = (resolve_str_idx(pos, data.len() as i64).max(1) - 1) as usize;
            lua_unpack(&fmt, &data, start)
        }
        BuiltinId::StringPacksize => {
            let fmt = arg_str_ref(&args, 0, "string.packsize")?;
            Ok(vec![Val::Num(lua_packsize(&fmt)? as f64)])
        }

        // ---- math.* ----
        BuiltinId::MathFloor => Ok(vec![Val::Num(arg_num(&args, 0, "math.floor")?.floor())]),
        BuiltinId::MathCeil => Ok(vec![Val::Num(arg_num(&args, 0, "math.ceil")?.ceil())]),
        BuiltinId::MathAbs => Ok(vec![Val::Num(arg_num(&args, 0, "math.abs")?.abs())]),
        BuiltinId::MathSqrt => Ok(vec![Val::Num(arg_num(&args, 0, "math.sqrt")?.sqrt())]),
        BuiltinId::MathPow => Ok(vec![Val::Num(
            arg_num(&args, 0, "math.pow")?.powf(arg_num(&args, 1, "math.pow")?),
        )]),
        BuiltinId::MathFmod => {
            let a = arg_num(&args, 0, "math.fmod")?;
            let b = arg_num(&args, 1, "math.fmod")?;
            Ok(vec![Val::Num(a % b)])
        }
        BuiltinId::MathModf => {
            let a = arg_num(&args, 0, "math.modf")?;
            let t = a.trunc();
            Ok(vec![Val::Num(t), Val::Num(a - t)])
        }
        BuiltinId::MathLdexp => {
            let m = arg_num(&args, 0, "math.ldexp")?;
            let e = arg_num(&args, 1, "math.ldexp")? as i32;
            Ok(vec![Val::Num(m * (2.0f64).powi(e))])
        }
        BuiltinId::MathFrexp => {
            let x = arg_num(&args, 0, "math.frexp")?;
            if x == 0.0 || !x.is_finite() {
                Ok(vec![Val::Num(x), Val::Num(0.0)])
            } else {
                let e = x.abs().log2().floor() as i32 + 1;
                let m = x / (2.0f64).powi(e);
                Ok(vec![Val::Num(m), Val::Num(e as f64)])
            }
        }
        BuiltinId::MathMin => {
            let mut m = arg_num(&args, 0, "math.min")?;
            for i in 1..args.len() {
                let v = arg_num(&args, i, "math.min")?;
                if v < m {
                    m = v;
                }
            }
            Ok(vec![Val::Num(m)])
        }
        BuiltinId::MathMax => {
            let mut m = arg_num(&args, 0, "math.max")?;
            for i in 1..args.len() {
                let v = arg_num(&args, i, "math.max")?;
                if v > m {
                    m = v;
                }
            }
            Ok(vec![Val::Num(m)])
        }
        BuiltinId::MathLog => {
            let x = arg_num(&args, 0, "math.log")?;
            let res = if let Some(b) = args.get(1).and_then(|v| v.as_num()) {
                x.ln() / b.ln()
            } else {
                x.ln()
            };
            Ok(vec![Val::Num(res)])
        }
        BuiltinId::MathExp => Ok(vec![Val::Num(arg_num(&args, 0, "math.exp")?.exp())]),
        BuiltinId::MathSin => Ok(vec![Val::Num(arg_num(&args, 0, "math.sin")?.sin())]),
        BuiltinId::MathCos => Ok(vec![Val::Num(arg_num(&args, 0, "math.cos")?.cos())]),
        BuiltinId::MathTan => Ok(vec![Val::Num(arg_num(&args, 0, "math.tan")?.tan())]),
        BuiltinId::MathClamp => {
            let x = arg_num(&args, 0, "math.clamp")?;
            let lo = arg_num(&args, 1, "math.clamp")?;
            let hi = arg_num(&args, 2, "math.clamp")?;
            Ok(vec![Val::Num(x.clamp(lo, hi))])
        }
        BuiltinId::MathRound => Ok(vec![Val::Num(arg_num(&args, 0, "math.round")?.round())]),
        BuiltinId::MathSign => {
            let x = arg_num(&args, 0, "math.sign")?;
            Ok(vec![Val::Num(if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 })])
        }

        // ---- coroutine.* ----
        BuiltinId::CoroutineCreate | BuiltinId::CoroutineWrap => {
            let is_wrapped = matches!(id, BuiltinId::CoroutineWrap);
            let coro_id = ev.next_id();
            Ok(vec![Val::ForCoro(Rc::new(RefCell::new(ForCoroutine {
                id: coro_id,
                state: ForCoroState::Init,
                is_wrapped,
            })))])
        }
        BuiltinId::CoroutineResume => {
            let Val::ForCoro(c) = args.first().cloned().unwrap_or(Val::Nil) else {
                return Err(EvalError::Runtime("[string \"luraph\"]:1: coroutine.resume: expected thread".into()));
            };
            let res = step_for_coro_hosted(ev, &c, args[1..].to_vec(), host)?;
            let mut out = Vec::with_capacity(res.len() + 1);
            out.push(Val::Bool(true));
            out.extend(res);
            Ok(out)
        }
        BuiltinId::CoroutineYield => Err(EvalError::Yield(args)),
        BuiltinId::CoroutineStatus => {
            let st = match args.first() {
                Some(Val::ForCoro(c)) => match c.borrow().state {
                    ForCoroState::Dead => "dead",
                    _ => "suspended",
                },
                _ => "dead",
            };
            Ok(vec![Val::str_from(st.as_bytes().to_vec())])
        }
        BuiltinId::CoroutineClose => {
            if let Some(Val::ForCoro(c)) = args.first() {
                c.borrow_mut().state = ForCoroState::Dead;
            }
            Ok(vec![Val::Bool(true)])
        }
        BuiltinId::CoroutineIsyieldable => Ok(vec![Val::Bool(false)]),
        BuiltinId::CoroutineRunning => Ok(vec![Val::Nil, Val::Bool(true)]),

        // ---- Roblox value constructors ----
        BuiltinId::Vector2New => Ok(vec![Val::Roblox(RobloxConst::Vector2(
            args.first().and_then(|v| v.as_num()).unwrap_or(0.0),
            args.get(1).and_then(|v| v.as_num()).unwrap_or(0.0),
        ))]),
        BuiltinId::Vector3New => Ok(vec![Val::Roblox(RobloxConst::Vector3(
            args.first().and_then(|v| v.as_num()).unwrap_or(0.0),
            args.get(1).and_then(|v| v.as_num()).unwrap_or(0.0),
            args.get(2).and_then(|v| v.as_num()).unwrap_or(0.0),
        ))]),
        BuiltinId::VectorCreate => Ok(vec![Val::Roblox(RobloxConst::Vector(
            args.first().and_then(|v| v.as_num()).unwrap_or(0.0),
            args.get(1).and_then(|v| v.as_num()).unwrap_or(0.0),
            args.get(2).and_then(|v| v.as_num()).unwrap_or(0.0),
        ))]),
        BuiltinId::Color3New => Ok(vec![Val::Roblox(RobloxConst::Color3(
            args.first().and_then(|v| v.as_num()).unwrap_or(0.0),
            args.get(1).and_then(|v| v.as_num()).unwrap_or(0.0),
            args.get(2).and_then(|v| v.as_num()).unwrap_or(0.0),
        ))]),
        BuiltinId::Color3FromRgb => Ok(vec![Val::Roblox(RobloxConst::Color3(
            args.first().and_then(|v| v.as_num()).unwrap_or(0.0) / 255.0,
            args.get(1).and_then(|v| v.as_num()).unwrap_or(0.0) / 255.0,
            args.get(2).and_then(|v| v.as_num()).unwrap_or(0.0) / 255.0,
        ))]),
        BuiltinId::Color3FromHsv => {
            let h = args.first().and_then(|v| v.as_num()).unwrap_or(0.0);
            let s = args.get(1).and_then(|v| v.as_num()).unwrap_or(0.0);
            let v = args.get(2).and_then(|v| v.as_num()).unwrap_or(0.0);
            Ok(vec![Val::Roblox(RobloxConst::Color3(h, s, v))])
        }
        BuiltinId::UDimNew => Ok(vec![Val::Roblox(RobloxConst::UDim(
            args.first().and_then(|v| v.as_num()).unwrap_or(0.0),
            args.get(1).and_then(|v| v.as_num()).unwrap_or(0.0),
        ))]),
        BuiltinId::UDim2New => Ok(vec![Val::Roblox(RobloxConst::UDim2(
            args.first().and_then(|v| v.as_num()).unwrap_or(0.0),
            args.get(1).and_then(|v| v.as_num()).unwrap_or(0.0),
            args.get(2).and_then(|v| v.as_num()).unwrap_or(0.0),
            args.get(3).and_then(|v| v.as_num()).unwrap_or(0.0),
        ))]),
        BuiltinId::RectNew => Ok(vec![Val::Roblox(RobloxConst::Rect(
            args.first().and_then(|v| v.as_num()).unwrap_or(0.0),
            args.get(1).and_then(|v| v.as_num()).unwrap_or(0.0),
            args.get(2).and_then(|v| v.as_num()).unwrap_or(0.0),
            args.get(3).and_then(|v| v.as_num()).unwrap_or(0.0),
        ))]),
        BuiltinId::CFrameNew => {
            let nums: Vec<f64> = args.iter().filter_map(|v| v.as_num()).collect();
            Ok(vec![Val::Roblox(RobloxConst::CFrame(nums))])
        }
    }
}

pub fn step_for_coro(
    ev: &mut Evaluator,
    coro: &Rc<RefCell<ForCoroutine>>,
    args: Vec<Val>,
) -> Result<Vec<Val>, EvalError> {
    step_for_coro_hosted(ev, coro, args, None)
}

pub fn step_for_coro_hosted<'h>(
    ev: &mut Evaluator,
    coro: &Rc<RefCell<ForCoroutine>>,
    args: Vec<Val>,
    host: Option<&mut (dyn EvalHost + 'h)>,
) -> Result<Vec<Val>, EvalError> {
    let cur = coro.borrow().state.clone();
    match cur {
        ForCoroState::Init => {
            // Luraph `qT(K, iter, state, init)` yields immediately after saving iter/state/init
            let iter = args.get(1).cloned().unwrap_or(Val::Nil);
            let state = args.get(2).cloned().unwrap_or(Val::Nil);
            let ctrl = args.get(3).cloned().unwrap_or(Val::Nil);
            coro.borrow_mut().state = ForCoroState::Active {
                iter: Box::new(iter),
                state: Box::new(state),
                ctrl: Box::new(ctrl),
            };
            Ok(Vec::new())
        }
        ForCoroState::Active { iter, state, ctrl } => {
            let vals = ev.call_val_hosted(*iter.clone(), vec![*state.clone(), *ctrl], host)?;
            let first = vals.first().cloned().unwrap_or(Val::Nil);
            if matches!(first, Val::Nil) {
                coro.borrow_mut().state = ForCoroState::Dead;
                Ok(Vec::new())
            } else {
                coro.borrow_mut().state = ForCoroState::Active {
                    iter,
                    state,
                    ctrl: Box::new(first),
                };
                let mut out = Vec::with_capacity(vals.len() + 1);
                out.push(Val::Bool(true));
                out.extend(vals);
                Ok(out)
            }
        }
        ForCoroState::Dead => Err(EvalError::Runtime("cannot resume dead coroutine".into())),
    }
}

fn resolve_str_idx(idx: i64, len: i64) -> i64 {
    if idx < 0 {
        len + idx + 1
    } else {
        idx
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Fast parser for a single Lua character class pattern like `[ -#y-~]` or `[^a-z]`.
fn parse_single_char_class(pat: &[u8]) -> Option<[bool; 256]> {
    if pat.len() < 3 || pat[0] != b'[' || pat[pat.len() - 1] != b']' {
        return None;
    }
    let mut table = [false; 256];
    let mut i = 1;
    let end = pat.len() - 1;
    let negate = if i < end && pat[i] == b'^' {
        i += 1;
        true
    } else {
        false
    };
    while i < end {
        let c1 = if pat[i] == b'%' && i + 1 < end {
            i += 1;
            let esc = pat[i];
            i += 1;
            if fill_percent_class(esc, &mut table) {
                continue;
            }
            esc
        } else {
            let c = pat[i];
            i += 1;
            c
        };
        if i + 1 < end && pat[i] == b'-' {
            i += 1; // skip '-'
            let c2 = if pat[i] == b'%' && i + 1 < end {
                i += 1;
                let esc = pat[i];
                i += 1;
                esc
            } else {
                let c = pat[i];
                i += 1;
                c
            };
            if c1 <= c2 {
                for b in c1..=c2 {
                    table[b as usize] = true;
                }
            }
        } else {
            table[c1 as usize] = true;
        }
    }
    if negate {
        for slot in &mut table {
            *slot = !*slot;
        }
    }
    Some(table)
}

fn fill_percent_class(esc: u8, table: &mut [bool; 256]) -> bool {
    let lower = esc.to_ascii_lowercase();
    let is_upper = esc.is_ascii_uppercase();
    let pred: fn(u8) -> bool = match lower {
        b'a' => |b| b.is_ascii_alphabetic(),
        b'c' => |b| b.is_ascii_control(),
        b'd' => |b| b.is_ascii_digit(),
        b'g' => |b| b.is_ascii_graphic(),
        b'l' => |b| b.is_ascii_lowercase(),
        b'p' => |b| b.is_ascii_punctuation(),
        b's' => |b| b.is_ascii_whitespace(),
        b'u' => |b| b.is_ascii_uppercase(),
        b'w' => |b| b.is_ascii_alphanumeric(),
        b'x' => |b| b.is_ascii_hexdigit(),
        b'z' => |b| b == 0,
        _ => return false,
    };
    for b in 0..=255u8 {
        if pred(b) ^ is_upper {
            table[b as usize] = true;
        }
    }
    true
}

// ---- Lightweight Lua Pattern Engine (for string.match / find / gsub / gmatch) ----

#[derive(Clone)]
enum PatNode {
    Atom([bool; 256]),
    Star([bool; 256]),   // greedy *
    Plus([bool; 256]),   // greedy +
    Minus([bool; 256]),  // non-greedy -
    Quest([bool; 256]),  // ?
    CapOpen(usize),
    CapClose(usize),
    EndAnchor,
}

fn compile_lua_pattern(pat: &[u8]) -> (bool, Vec<PatNode>, usize) {
    let mut i = 0;
    let anchored_start = if pat.first() == Some(&b'^') {
        i = 1;
        true
    } else {
        false
    };
    let mut nodes = Vec::new();
    let mut open_stack = Vec::new();
    let mut cap_count = 0usize;

    while i < pat.len() {
        let b = pat[i];
        if b == b'$' && i + 1 == pat.len() {
            nodes.push(PatNode::EndAnchor);
            i += 1;
            continue;
        }
        if b == b'(' {
            let cid = cap_count;
            cap_count += 1;
            open_stack.push(cid);
            nodes.push(PatNode::CapOpen(cid));
            i += 1;
            continue;
        }
        if b == b')' {
            if let Some(cid) = open_stack.pop() {
                nodes.push(PatNode::CapClose(cid));
            }
            i += 1;
            continue;
        }

        let cls = match b {
            b'.' => {
                i += 1;
                [true; 256]
            }
            b'%' if i + 1 < pat.len() => {
                let esc = pat[i + 1];
                i += 2;
                let mut t = [false; 256];
                if !fill_percent_class(esc, &mut t) {
                    t[esc as usize] = true;
                }
                t
            }
            b'[' => {
                let mut j = i + 1;
                if j < pat.len() && pat[j] == b'^' {
                    j += 1;
                }
                if j < pat.len() && pat[j] == b']' {
                    j += 1;
                }
                while j < pat.len() && pat[j] != b']' {
                    if pat[j] == b'%' && j + 1 < pat.len() {
                        j += 2;
                    } else {
                        j += 1;
                    }
                }
                let slice_end = if j < pat.len() { j + 1 } else { pat.len() };
                let cls = parse_single_char_class(&pat[i..slice_end]).unwrap_or([false; 256]);
                i = slice_end;
                cls
            }
            other => {
                i += 1;
                let mut t = [false; 256];
                t[other as usize] = true;
                t
            }
        };

        let node = match pat.get(i) {
            Some(b'*') => {
                i += 1;
                PatNode::Star(cls)
            }
            Some(b'+') => {
                i += 1;
                PatNode::Plus(cls)
            }
            Some(b'-') => {
                i += 1;
                PatNode::Minus(cls)
            }
            Some(b'?') => {
                i += 1;
                PatNode::Quest(cls)
            }
            _ => PatNode::Atom(cls),
        };
        nodes.push(node);
    }

    (anchored_start, nodes, cap_count)
}

fn match_nodes(
    s: &[u8],
    s_pos: usize,
    nodes: &[PatNode],
    n_pos: usize,
    caps: &mut Vec<(Option<usize>, Option<usize>)>,
) -> Option<usize> {
    if n_pos >= nodes.len() {
        return Some(s_pos);
    }
    match &nodes[n_pos] {
        PatNode::EndAnchor => {
            if s_pos == s.len() {
                match_nodes(s, s_pos, nodes, n_pos + 1, caps)
            } else {
                None
            }
        }
        PatNode::CapOpen(cid) => {
            let old = caps[*cid];
            caps[*cid].0 = Some(s_pos);
            if let Some(end) = match_nodes(s, s_pos, nodes, n_pos + 1, caps) {
                Some(end)
            } else {
                caps[*cid] = old;
                None
            }
        }
        PatNode::CapClose(cid) => {
            let old = caps[*cid];
            caps[*cid].1 = Some(s_pos);
            if let Some(end) = match_nodes(s, s_pos, nodes, n_pos + 1, caps) {
                Some(end)
            } else {
                caps[*cid] = old;
                None
            }
        }
        PatNode::Atom(cls) => {
            if s_pos < s.len() && cls[s[s_pos] as usize] {
                match_nodes(s, s_pos + 1, nodes, n_pos + 1, caps)
            } else {
                None
            }
        }
        PatNode::Quest(cls) => {
            if s_pos < s.len() && cls[s[s_pos] as usize] {
                if let Some(end) = match_nodes(s, s_pos + 1, nodes, n_pos + 1, caps) {
                    return Some(end);
                }
            }
            match_nodes(s, s_pos, nodes, n_pos + 1, caps)
        }
        PatNode::Star(cls) => {
            let mut max_p = s_pos;
            while max_p < s.len() && cls[s[max_p] as usize] {
                max_p += 1;
            }
            for p in (s_pos..=max_p).rev() {
                if let Some(end) = match_nodes(s, p, nodes, n_pos + 1, caps) {
                    return Some(end);
                }
            }
            None
        }
        PatNode::Plus(cls) => {
            if s_pos >= s.len() || !cls[s[s_pos] as usize] {
                return None;
            }
            let mut max_p = s_pos + 1;
            while max_p < s.len() && cls[s[max_p] as usize] {
                max_p += 1;
            }
            for p in (s_pos + 1..=max_p).rev() {
                if let Some(end) = match_nodes(s, p, nodes, n_pos + 1, caps) {
                    return Some(end);
                }
            }
            None
        }
        PatNode::Minus(cls) => {
            let mut p = s_pos;
            loop {
                if let Some(end) = match_nodes(s, p, nodes, n_pos + 1, caps) {
                    return Some(end);
                }
                if p < s.len() && cls[s[p] as usize] {
                    p += 1;
                } else {
                    break;
                }
            }
            None
        }
    }
}

pub(crate) fn lua_pattern_search(s: &[u8], pat: &[u8], init: usize) -> Option<(usize, usize, Vec<Vec<u8>>)> {
    let (anchored, nodes, cap_count) = compile_lua_pattern(pat);
    let end_try = if anchored { init } else { s.len() };
    for start in init..=end_try {
        let mut caps = vec![(None, None); cap_count];
        if let Some(end) = match_nodes(s, start, &nodes, 0, &mut caps) {
            let mut out_caps = Vec::with_capacity(cap_count);
            for (a, b) in caps {
                if let (Some(cs), Some(ce)) = (a, b) {
                    out_caps.push(s[cs..ce].to_vec());
                }
            }
            return Some((start, end, out_caps));
        }
    }
    None
}

fn lua_gsub<'h>(
    ev: &mut Evaluator,
    s: &[u8],
    pat: &[u8],
    repl: Val,
    max_n: Option<usize>,
    mut host: Option<&mut (dyn EvalHost + 'h)>,
) -> Result<Vec<Val>, EvalError> {
    let (anchored, nodes, cap_count) = compile_lua_pattern(pat);
    let mut out = Vec::with_capacity(s.len());
    let mut pos = 0usize;
    let mut count = 0usize;
    let mut last_match_end: Option<usize> = None;

    while pos <= s.len() {
        if max_n.is_some_and(|m| count >= m) {
            out.extend_from_slice(&s[pos..]);
            break;
        }
        let mut caps = vec![(None, None); cap_count];
        // Match Lua/Luau `str_gsub`: only skip a zero-length match at the previous match's end
        // (`end == last_match_end`); adjacent non-empty matches (`end > pos`) must still match.
        let matched = match_nodes(s, pos, &nodes, 0, &mut caps)
            .filter(|&end| last_match_end != Some(end));
        if let Some(end) = matched {
            count += 1;
            let whole = &s[pos..end];
            let mut cap_vecs = Vec::with_capacity(cap_count);
            for (a, b) in &caps {
                if let (Some(cs), Some(ce)) = (*a, *b) {
                    cap_vecs.push(s[cs..ce].to_vec());
                }
            }
            match &repl {
                Val::Str(_) | Val::Num(_) => {
                    let rb = repl.to_lua_string();
                    let mut i = 0;
                    while i < rb.len() {
                        if rb[i] == b'%' && i + 1 < rb.len() {
                            let c = rb[i + 1];
                            i += 2;
                            if c == b'%' {
                                out.push(b'%');
                            } else if c == b'0' {
                                out.extend_from_slice(whole);
                            } else if (b'1'..=b'9').contains(&c) {
                                let idx = (c - b'1') as usize;
                                if let Some(cv) = cap_vecs.get(idx) {
                                    out.extend_from_slice(cv);
                                }
                            } else {
                                out.push(c);
                            }
                        } else {
                            out.push(rb[i]);
                            i += 1;
                        }
                    }
                }
                Val::Table(tbl) => {
                    let key = cap_vecs.first().map(|c| c.as_slice()).unwrap_or(whole);
                    let v = tbl.borrow().raw_get_str(key);
                    if v.is_truthy() {
                        out.extend_from_slice(&v.to_lua_string());
                    } else {
                        out.extend_from_slice(whole);
                    }
                }
                Val::Closure(_) | Val::Builtin(_) => {
                    let fargs = if cap_vecs.is_empty() {
                        vec![Val::str_from(whole.to_vec())]
                    } else {
                        cap_vecs.into_iter().map(Val::str_from).collect()
                    };
                    let res = ev.call_val_hosted(repl.clone(), fargs, host.as_deref_mut())?;
                    let v = res.into_iter().next().unwrap_or(Val::Nil);
                    if v.is_truthy() {
                        out.extend_from_slice(&v.to_lua_string());
                    } else {
                        out.extend_from_slice(whole);
                    }
                }
                _ => out.extend_from_slice(whole),
            }
            if end > pos {
                pos = end;
                last_match_end = Some(end);
            } else {
                last_match_end = Some(end);
                if pos < s.len() {
                    out.push(s[pos]);
                }
                pos += 1;
            }
            if anchored {
                out.extend_from_slice(&s[pos.min(s.len())..]);
                break;
            }
        } else {
            if pos < s.len() {
                out.push(s[pos]);
            }
            pos += 1;
            if anchored {
                if pos < s.len() {
                    out.extend_from_slice(&s[pos..]);
                }
                break;
            }
        }
    }
    Ok(vec![Val::str_from(out), Val::Num(count as f64)])
}

fn lua_format(fmt: &[u8], args: &[Val]) -> Result<Vec<u8>, EvalError> {
    let mut out = Vec::new();
    let mut i = 0;
    let mut arg_i = 0;
    while i < fmt.len() {
        if fmt[i] != b'%' {
            out.push(fmt[i]);
            i += 1;
            continue;
        }
        i += 1;
        if i >= fmt.len() {
            break;
        }
        if fmt[i] == b'%' {
            out.push(b'%');
            i += 1;
            continue;
        }
        let mut left_align = false;
        let mut show_sign = false;
        let mut space_sign = false;
        let mut alt_form = false;
        let mut zero_pad = false;
        while i < fmt.len() {
            match fmt[i] {
                b'-' => left_align = true,
                b'+' => show_sign = true,
                b' ' => space_sign = true,
                b'#' => alt_form = true,
                b'0' => zero_pad = true,
                _ => break,
            }
            i += 1;
        }
        let mut width: Option<usize> = None;
        if i < fmt.len() && fmt[i].is_ascii_digit() {
            let mut w: usize = 0;
            while i < fmt.len() && fmt[i].is_ascii_digit() {
                w = w.saturating_mul(10).saturating_add((fmt[i] - b'0') as usize);
                i += 1;
            }
            width = Some(w.min(4096));
        }
        let mut prec: Option<usize> = None;
        if i < fmt.len() && fmt[i] == b'.' {
            i += 1;
            let mut p: usize = 0;
            while i < fmt.len() && fmt[i].is_ascii_digit() {
                p = p.saturating_mul(10).saturating_add((fmt[i] - b'0') as usize);
                i += 1;
            }
            prec = Some(p.min(4096));
        }
        if i >= fmt.len() {
            break;
        }
        let spec = fmt[i];
        i += 1;
        let val = args.get(arg_i).cloned().unwrap_or(Val::Nil);
        arg_i += 1;
        let pad_bytes = |dst: &mut Vec<u8>, bytes: &[u8], prefix: &[u8]| {
            let total = prefix.len() + bytes.len();
            let w = width.unwrap_or(0);
            if total >= w {
                dst.extend_from_slice(prefix);
                dst.extend_from_slice(bytes);
            } else if left_align {
                dst.extend_from_slice(prefix);
                dst.extend_from_slice(bytes);
                for _ in 0..(w - total) {
                    dst.push(b' ');
                }
            } else if zero_pad && prec.is_none() {
                dst.extend_from_slice(prefix);
                for _ in 0..(w - total) {
                    dst.push(b'0');
                }
                dst.extend_from_slice(bytes);
            } else {
                for _ in 0..(w - total) {
                    dst.push(b' ');
                }
                dst.extend_from_slice(prefix);
                dst.extend_from_slice(bytes);
            }
        };
        let pad_int = |dst: &mut Vec<u8>, digits: String, prefix: &[u8]| {
            let mut d = digits;
            if let Some(p) = prec {
                if p == 0 && d == "0" {
                    d.clear();
                } else if d.len() < p {
                    let zeros = "0".repeat(p - d.len());
                    d.insert_str(0, &zeros);
                }
            }
            pad_bytes(dst, d.as_bytes(), prefix);
        };
        match spec {
            b's' => {
                let s = val.to_lua_string();
                let sliced = match prec {
                    Some(p) if p < s.len() => &s[..p],
                    _ => &s[..],
                };
                let w = width.unwrap_or(0);
                if sliced.len() >= w {
                    out.extend_from_slice(sliced);
                } else if left_align {
                    out.extend_from_slice(sliced);
                    for _ in 0..(w - sliced.len()) {
                        out.push(b' ');
                    }
                } else {
                    for _ in 0..(w - sliced.len()) {
                        out.push(b' ');
                    }
                    out.extend_from_slice(sliced);
                }
            }
            b'd' | b'i' => {
                let n = val.as_num().unwrap_or(0.0) as i64;
                let (prefix, mag): (&[u8], u128) = if n < 0 {
                    (b"-", (-(n as i128)) as u128)
                } else if show_sign {
                    (b"+", n as u128)
                } else if space_sign {
                    (b" ", n as u128)
                } else {
                    (b"", n as u128)
                };
                pad_int(&mut out, format!("{}", mag), prefix);
            }
            b'u' => {
                let n = val.as_num().unwrap_or(0.0) as u64;
                pad_int(&mut out, format!("{}", n), b"");
            }
            b'o' => {
                let n = val.as_num().unwrap_or(0.0) as u64;
                let prefix: &[u8] = if alt_form && n != 0 { b"0" } else { b"" };
                pad_int(&mut out, format!("{:o}", n), prefix);
            }
            b'x' => {
                let n = val.as_num().unwrap_or(0.0) as u64;
                let prefix: &[u8] = if alt_form && n != 0 { b"0x" } else { b"" };
                pad_int(&mut out, format!("{:x}", n), prefix);
            }
            b'X' => {
                let n = val.as_num().unwrap_or(0.0) as u64;
                let prefix: &[u8] = if alt_form && n != 0 { b"0X" } else { b"" };
                pad_int(&mut out, format!("{:X}", n), prefix);
            }
            b'f' | b'g' | b'e' | b'G' | b'E' => {
                let n = val.as_num().unwrap_or(0.0);
                let s = match (spec, prec) {
                    (b'f', Some(p)) => format!("{:.*}", p, n),
                    (b'f', None) => format!("{:.6}", n),
                    (b'e', Some(p)) => format!("{:.*e}", p, n),
                    (b'E', Some(p)) => format!("{:.*E}", p, n),
                    (b'e', None) => format!("{:.6e}", n),
                    (b'E', None) => format!("{:.6E}", n),
                    _ => format!("{}", n),
                };
                let (prefix, body) = if let Some(rest) = s.strip_prefix('-') {
                    (b"-".as_slice(), rest.as_bytes())
                } else if show_sign {
                    (b"+".as_slice(), s.as_bytes())
                } else if space_sign {
                    (b" ".as_slice(), s.as_bytes())
                } else {
                    (b"".as_slice(), s.as_bytes())
                };
                let mut saved_prec = prec;
                if matches!(spec, b'f' | b'e' | b'E' | b'g' | b'G') {
                    saved_prec = None;
                }
                let _ = saved_prec;
                let total = prefix.len() + body.len();
                let w = width.unwrap_or(0);
                if total >= w {
                    out.extend_from_slice(prefix);
                    out.extend_from_slice(body);
                } else if left_align {
                    out.extend_from_slice(prefix);
                    out.extend_from_slice(body);
                    for _ in 0..(w - total) {
                        out.push(b' ');
                    }
                } else if zero_pad {
                    out.extend_from_slice(prefix);
                    for _ in 0..(w - total) {
                        out.push(b'0');
                    }
                    out.extend_from_slice(body);
                } else {
                    for _ in 0..(w - total) {
                        out.push(b' ');
                    }
                    out.extend_from_slice(prefix);
                    out.extend_from_slice(body);
                }
            }
            b'c' => {
                let n = val.as_num().unwrap_or(0.0) as u8;
                out.push(n);
            }
            b'q' => {
                out.push(b'"');
                for &b in &val.to_lua_string() {
                    match b {
                        b'"' => out.extend_from_slice(b"\\\""),
                        b'\\' => out.extend_from_slice(b"\\\\"),
                        b'\n' => out.extend_from_slice(b"\\n"),
                        b'\r' => out.extend_from_slice(b"\\r"),
                        b'\0' => out.extend_from_slice(b"\\000"),
                        _ => out.push(b),
                    }
                }
                out.push(b'"');
            }
            _ => out.extend_from_slice(&val.to_lua_string()),
        }
    }
    Ok(out)
}

fn lua_pack(fmt: &[u8], args: &[Val]) -> Result<Vec<u8>, EvalError> {
    let mut out = Vec::new();
    let mut le = true;
    let mut i = 0;
    let mut ai = 0;
    while i < fmt.len() {
        let c = fmt[i];
        i += 1;
        match c {
            b' ' | b'=' => {}
            b'<' => le = true,
            b'>' => le = false,
            b'x' => out.push(0),
            b'b' | b'B' => {
                let v = to_u32(arg_num(args, ai, "string.pack")?) as u8;
                ai += 1;
                out.push(v);
            }
            b'h' | b'H' => {
                let v = to_u32(arg_num(args, ai, "string.pack")?) as u16;
                ai += 1;
                out.extend_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
            }
            b'i' | b'I' | b'l' | b'L' => {
                let sz = parse_opt_size(fmt, &mut i, if matches!(c, b'l' | b'L') { 8 } else { 4 });
                let n = arg_num(args, ai, "string.pack")? as i64;
                ai += 1;
                let bytes = if le { n.to_le_bytes() } else { n.to_be_bytes() };
                if le {
                    out.extend_from_slice(&bytes[..sz.min(8)]);
                } else {
                    out.extend_from_slice(&bytes[8 - sz.min(8)..]);
                }
            }
            b'f' => {
                let v = arg_num(args, ai, "string.pack")? as f32;
                ai += 1;
                out.extend_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
            }
            b'd' | b'n' => {
                let v = arg_num(args, ai, "string.pack")?;
                ai += 1;
                out.extend_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
            }
            b'c' => {
                let sz = parse_opt_size(fmt, &mut i, 0);
                let s = arg_str(args, ai, "string.pack")?;
                ai += 1;
                for k in 0..sz {
                    out.push(*s.get(k).unwrap_or(&0));
                }
            }
            b'z' => {
                let s = arg_str(args, ai, "string.pack")?;
                ai += 1;
                out.extend_from_slice(&s);
                out.push(0);
            }
            other => {
                return Err(EvalError::Runtime(format!(
                    "string.pack: unsupported specifier '{}'",
                    other as char
                )));
            }
        }
    }
    Ok(out)
}

fn lua_unpack(fmt: &[u8], data: &[u8], start: usize) -> Result<Vec<Val>, EvalError> {
    let mut out = Vec::new();
    let mut le = true;
    let mut i = 0;
    let mut pos = start;
    while i < fmt.len() {
        let c = fmt[i];
        i += 1;
        match c {
            b' ' | b'=' => {}
            b'<' => le = true,
            b'>' => le = false,
            b'x' => pos += 1,
            b'b' => {
                let b = *data.get(pos).ok_or_else(|| EvalError::Runtime("string.unpack oob".into()))?;
                pos += 1;
                out.push(Val::Num((b as i8) as f64));
            }
            b'B' => {
                let b = *data.get(pos).ok_or_else(|| EvalError::Runtime("string.unpack oob".into()))?;
                pos += 1;
                out.push(Val::Num(b as f64));
            }
            b'h' | b'H' => {
                let sl: [u8; 2] = data
                    .get(pos..pos + 2)
                    .ok_or_else(|| EvalError::Runtime("string.unpack oob".into()))?
                    .try_into()
                    .unwrap();
                pos += 2;
                let v = if c == b'h' {
                    if le { i16::from_le_bytes(sl) as f64 } else { i16::from_be_bytes(sl) as f64 }
                } else {
                    if le { u16::from_le_bytes(sl) as f64 } else { u16::from_be_bytes(sl) as f64 }
                };
                out.push(Val::Num(v));
            }
            b'i' | b'I' | b'l' | b'L' => {
                let signed = matches!(c, b'i' | b'l');
                let sz = parse_opt_size(fmt, &mut i, if matches!(c, b'l' | b'L') { 8 } else { 4 });
                let sl = data
                    .get(pos..pos + sz)
                    .ok_or_else(|| EvalError::Runtime("string.unpack oob".into()))?;
                pos += sz;
                let mut acc: u64 = 0;
                if le {
                    for (k, &b) in sl.iter().enumerate() {
                        acc |= (b as u64) << (8 * k);
                    }
                } else {
                    for &b in sl {
                        acc = (acc << 8) | (b as u64);
                    }
                }
                let v = if signed && sz < 8 {
                    let sign_bit = 1u64 << (sz * 8 - 1);
                    if acc & sign_bit != 0 {
                        (acc | (!0u64 << (sz * 8))) as i64 as f64
                    } else {
                        acc as f64
                    }
                } else if signed {
                    acc as i64 as f64
                } else {
                    acc as f64
                };
                out.push(Val::Num(v));
            }
            b'f' => {
                let sl: [u8; 4] = data
                    .get(pos..pos + 4)
                    .ok_or_else(|| EvalError::Runtime("string.unpack oob".into()))?
                    .try_into()
                    .unwrap();
                pos += 4;
                let v = if le { f32::from_le_bytes(sl) } else { f32::from_be_bytes(sl) };
                out.push(Val::Num(v as f64));
            }
            b'd' | b'n' => {
                let sl: [u8; 8] = data
                    .get(pos..pos + 8)
                    .ok_or_else(|| EvalError::Runtime("string.unpack oob".into()))?
                    .try_into()
                    .unwrap();
                pos += 8;
                let v = if le { f64::from_le_bytes(sl) } else { f64::from_be_bytes(sl) };
                out.push(Val::Num(v));
            }
            b'c' => {
                let sz = parse_opt_size(fmt, &mut i, 0);
                let sl = data
                    .get(pos..pos + sz)
                    .ok_or_else(|| EvalError::Runtime("string.unpack oob".into()))?;
                pos += sz;
                out.push(Val::str_from(sl.to_vec()));
            }
            b'z' => {
                let nul = data[pos..]
                    .iter()
                    .position(|&b| b == 0)
                    .ok_or_else(|| EvalError::Runtime("string.unpack unterminated z".into()))?;
                out.push(Val::str_from(data[pos..pos + nul].to_vec()));
                pos += nul + 1;
            }
            other => {
                return Err(EvalError::Runtime(format!(
                    "string.unpack: unsupported specifier '{}'",
                    other as char
                )));
            }
        }
    }
    out.push(Val::Num((pos + 1) as f64));
    Ok(out)
}

fn lua_packsize(fmt: &[u8]) -> Result<usize, EvalError> {
    let mut sz = 0usize;
    let mut i = 0;
    while i < fmt.len() {
        let c = fmt[i];
        i += 1;
        match c {
            b' ' | b'=' | b'<' | b'>' => {}
            b'x' | b'b' | b'B' => sz += 1,
            b'h' | b'H' => sz += 2,
            b'i' | b'I' => sz += parse_opt_size(fmt, &mut i, 4),
            b'l' | b'L' => sz += parse_opt_size(fmt, &mut i, 8),
            b'f' => sz += 4,
            b'd' | b'n' => sz += 8,
            b'c' => sz += parse_opt_size(fmt, &mut i, 0),
            other => {
                return Err(EvalError::Runtime(format!(
                    "string.packsize: unsupported '{}'",
                    other as char
                )));
            }
        }
    }
    Ok(sz)
}

fn parse_opt_size(fmt: &[u8], i: &mut usize, default: usize) -> usize {
    let start = *i;
    let mut v = 0usize;
    while *i < fmt.len() && fmt[*i].is_ascii_digit() {
        v = v * 10 + (fmt[*i] - b'0') as usize;
        *i += 1;
    }
    if *i == start { default } else { v }
}
