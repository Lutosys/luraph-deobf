use std::rc::Rc;

#[derive(Debug, Clone, PartialEq)]
pub struct Chunk {
    pub stmts: Vec<Stmt>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FuncBody {
    pub params: Vec<String>,
    pub is_vararg: bool,
    pub body: Vec<Stmt>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompoundOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
    Concat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinOp {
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
    And,
    Or,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnOp {
    Neg,
    Not,
    Len,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TableField {
    KeyVal(Expr, Expr),
    NameVal(String, Expr),
    ArrayVal(Expr),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Nil,
    Bool(bool),
    Num(f64),
    Str(Vec<u8>),
    Vararg,
    Ident(String),
    Table(Vec<TableField>),
    Func(Rc<FuncBody>),
    BinOp {
        op: BinOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    UnOp {
        op: UnOp,
        expr: Box<Expr>,
    },
    Index {
        base: Box<Expr>,
        key: Box<Expr>,
    },
    Field {
        base: Box<Expr>,
        field: String,
    },
    Call {
        func: Box<Expr>,
        args: Vec<Expr>,
    },
    MethodCall {
        base: Box<Expr>,
        method: String,
        args: Vec<Expr>,
    },
    IfExpr {
        cond: Box<Expr>,
        then_expr: Box<Expr>,
        elseifs: Vec<(Expr, Expr)>,
        else_expr: Box<Expr>,
    },
    Paren(Box<Expr>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    Local {
        names: Vec<String>,
        values: Vec<Expr>,
    },
    LocalFunc {
        name: String,
        body: Rc<FuncBody>,
    },
    FuncDecl {
        name: Vec<String>,
        method: Option<String>,
        body: Rc<FuncBody>,
    },
    Assign {
        targets: Vec<Expr>,
        values: Vec<Expr>,
    },
    CompoundAssign {
        target: Expr,
        op: CompoundOp,
        value: Expr,
    },
    Call(Expr),
    Do(Vec<Stmt>),
    While {
        cond: Expr,
        body: Vec<Stmt>,
    },
    Repeat {
        body: Vec<Stmt>,
        cond: Expr,
    },
    If {
        cond: Expr,
        then_body: Vec<Stmt>,
        elseifs: Vec<(Expr, Vec<Stmt>)>,
        else_body: Option<Vec<Stmt>>,
    },
    ForNum {
        var: String,
        start: Expr,
        end: Expr,
        step: Option<Expr>,
        body: Vec<Stmt>,
    },
    ForGen {
        vars: Vec<String>,
        iters: Vec<Expr>,
        body: Vec<Stmt>,
    },
    Return(Vec<Expr>),
    Break,
    Continue,
}

impl Expr {
    pub fn strip_parens(&self) -> &Expr {
        let mut cur = self;
        while let Expr::Paren(inner) = cur {
            cur = inner;
        }
        cur
    }

    pub fn as_num(&self) -> Option<f64> {
        match self.strip_parens() {
            Expr::Num(n) => Some(*n),
            Expr::UnOp { op: UnOp::Neg, expr } => expr.as_num().map(|n| -n),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        let n = self.as_num()?;
        if n.is_finite() && n.fract() == 0.0 && n >= (i64::MIN as f64) && n <= (i64::MAX as f64) {
            Some(n as i64)
        } else {
            None
        }
    }

    pub fn as_ident(&self) -> Option<&str> {
        match self.strip_parens() {
            Expr::Ident(s) => Some(s.as_str()),
            _ => None,
        }
    }
}
