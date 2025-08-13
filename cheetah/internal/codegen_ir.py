from abc import ABC
from dataclasses import dataclass
import enum
from enum import StrEnum, IntEnum
from typing import Optional, Literal
from contextlib import contextmanager
import textwrap


class Type(ABC):
    pass


@dataclass(frozen=True)
class PrimType(Type):
    name: str


class Mutability(StrEnum):
    CONST = enum.auto()
    MUT = enum.auto()
    VOLATILE = enum.auto()


@dataclass(frozen=True)
class PtrType(Type):
    mut: Mutability
    elem: Type


@dataclass(frozen=True)
class TensorType(Type):
    mut: Mutability
    elem: Type


class Expr(ABC):
    pass


@dataclass(frozen=True)
class LitExpr(Expr):
    value: str


@dataclass(frozen=True)
class VarExpr(Expr):
    name: str


class BinOp(StrEnum):
    ADD = enum.auto()
    SUB = enum.auto()
    MUL = enum.auto()
    DIV = enum.auto()
    MOD = enum.auto()
    EQ = enum.auto()
    NE = enum.auto()
    LT = enum.auto()
    LE = enum.auto()
    GT = enum.auto()
    GE = enum.auto()
    BIT_AND = enum.auto()
    BIT_OR = enum.auto()
    BIT_XOR = enum.auto()
    BIT_LSHIFT = enum.auto()
    BIT_RSHIFT = enum.auto()
    LOG_AND = enum.auto()
    LOG_OR = enum.auto()
    ASSIGN = enum.auto()
    ASSIGN_ADD = enum.auto()
    ASSIGN_SUB = enum.auto()
    ASSIGN_MUL = enum.auto()
    ASSIGN_DIV = enum.auto()
    ASSIGN_MOD = enum.auto()
    ASSIGN_BIT_AND = enum.auto()
    ASSIGN_BIT_OR = enum.auto()
    ASSIGN_BIT_XOR = enum.auto()
    ASSIGN_BIT_LSHIFT = enum.auto()
    ASSIGN_BIT_RSHIFT = enum.auto()


@dataclass(frozen=True)
class BinOpExpr(Expr):
    op: BinOp
    lhs: Expr
    rhs: Expr
    # 'lax_associative' means we treat the operator as both left-associative and right-associative.
    lax_associative: bool = False


class UnOp(StrEnum):
    NEG = enum.auto()
    NOT = enum.auto()
    BIT_NOT = enum.auto()
    DEREF = enum.auto()
    ADDR_OF = enum.auto()


@dataclass(frozen=True)
class UnOpExpr(Expr):
    op: UnOp
    expr: Expr


@dataclass(frozen=True)
class IndexExpr(Expr):
    expr: Expr
    index: Expr


class CastKind(StrEnum):
    CONST = enum.auto()
    STATIC = enum.auto()
    REINTERPRET = enum.auto()


@dataclass(frozen=True)
class CastExpr(Expr):
    kind: CastKind
    expr: Expr
    ty: Type


@dataclass(frozen=True)
class RawExpr(Expr):
    code: str


class Stat(ABC):
    pass


@dataclass(frozen=True)
class ExprStat(Stat):
    expr: Expr


@dataclass(frozen=True)
class DeclStat(Stat):
    ty: Type
    var: str
    init: Optional[Expr]


@dataclass(frozen=True)
class DeclArrayStat(Stat):
    ty: Type
    var: str
    size: Expr


@dataclass(frozen=True)
class DeclTensorStat(Stat):
    ty: Type
    var: str
    size: Expr


@dataclass(frozen=True)
class DeclSharedStat(Stat):
    ty: Type
    var: str


@dataclass(frozen=True)
class DeclArraySharedStat(Stat):
    ty: Type
    var: str
    size: Expr


@dataclass(frozen=True)
class DeclExternSharedStat(Stat):
    ty: Type
    var: str


@dataclass(frozen=True)
class BlockStat(Stat):
    stats: list[Stat]


@dataclass(frozen=True)
class IfStat(Stat):
    cond: Expr
    then_stat: Stat
    else_stat: Optional[Stat]


@dataclass(frozen=True)
class ForStat(Stat):
    ty: Type
    var: str
    init: Expr
    cond: Expr
    step: Expr
    body: Stat
    unroll: Optional[int | Literal[True]] = None


@dataclass(frozen=True)
class RetStat(Stat):
    expr: Optional[Expr]


@dataclass(frozen=True)
class RawStat(Stat):
    code: str


@dataclass(frozen=True)
class RawAsmStat(Stat):
    src: str
    out: list[tuple[str, Expr]]
    in_: list[tuple[str, Expr]]
    volatile: bool
    clobbers: list[str]


class Decl(ABC):
    pass


@dataclass(frozen=True)
class FuncDecl(Decl):
    namespaces: tuple[str, ...]
    attrs: list[str]
    name: str
    ret_ty: Type
    params: list[tuple[str, Type]]


@dataclass(frozen=True)
class FuncDef(Decl):
    namespaces: tuple[str, ...]
    attrs: list[str]
    name: str
    ret_ty: Type
    params: list[tuple[str, Type]]
    body: BlockStat


@dataclass(frozen=True)
class RawDecl(Decl):
    code: str


@dataclass(frozen=True)
class Program:
    decls: list[Decl]


class OpPrecedence(IntEnum):
    CONSERVATIVE = enum.auto()
    POSTFIX = enum.auto()
    PREFIX = enum.auto()
    MUL = enum.auto()
    ADD = enum.auto()
    BIT_SHIFT = enum.auto()
    COMPARE = enum.auto()
    BIT_AND = enum.auto()
    BIT_XOR = enum.auto()
    BIT_OR = enum.auto()
    LOG_AND = enum.auto()
    LOG_OR = enum.auto()
    ASSIGN = enum.auto()
    ROOT = enum.auto()


bin_op_precedence = {
    BinOp.MUL: OpPrecedence.MUL,
    BinOp.DIV: OpPrecedence.MUL,
    BinOp.MOD: OpPrecedence.MUL,
    BinOp.ADD: OpPrecedence.ADD,
    BinOp.SUB: OpPrecedence.ADD,
    BinOp.BIT_LSHIFT: OpPrecedence.BIT_SHIFT,
    BinOp.BIT_RSHIFT: OpPrecedence.BIT_SHIFT,
    BinOp.LT: OpPrecedence.COMPARE,
    BinOp.LE: OpPrecedence.COMPARE,
    BinOp.GT: OpPrecedence.COMPARE,
    BinOp.GE: OpPrecedence.COMPARE,
    BinOp.EQ: OpPrecedence.COMPARE,
    BinOp.NE: OpPrecedence.COMPARE,
    BinOp.BIT_AND: OpPrecedence.BIT_AND,
    BinOp.BIT_XOR: OpPrecedence.BIT_XOR,
    BinOp.BIT_OR: OpPrecedence.BIT_OR,
    BinOp.LOG_AND: OpPrecedence.LOG_AND,
    BinOp.LOG_OR: OpPrecedence.LOG_OR,
    BinOp.ASSIGN: OpPrecedence.ASSIGN,
    BinOp.ASSIGN_ADD: OpPrecedence.ASSIGN,
    BinOp.ASSIGN_SUB: OpPrecedence.ASSIGN,
    BinOp.ASSIGN_MUL: OpPrecedence.ASSIGN,
    BinOp.ASSIGN_DIV: OpPrecedence.ASSIGN,
    BinOp.ASSIGN_MOD: OpPrecedence.ASSIGN,
    BinOp.ASSIGN_BIT_AND: OpPrecedence.ASSIGN,
    BinOp.ASSIGN_BIT_OR: OpPrecedence.ASSIGN,
    BinOp.ASSIGN_BIT_XOR: OpPrecedence.ASSIGN,
    BinOp.ASSIGN_BIT_LSHIFT: OpPrecedence.ASSIGN,
    BinOp.ASSIGN_BIT_RSHIFT: OpPrecedence.ASSIGN,
}

bin_op_strs = {
    BinOp.ADD: "+",
    BinOp.SUB: "-",
    BinOp.MUL: "*",
    BinOp.DIV: "/",
    BinOp.MOD: "%",
    BinOp.EQ: "==",
    BinOp.NE: "!=",
    BinOp.LT: "<",
    BinOp.LE: "<=",
    BinOp.GT: ">",
    BinOp.GE: ">=",
    BinOp.BIT_AND: "&",
    BinOp.BIT_OR: "|",
    BinOp.BIT_XOR: "^",
    BinOp.BIT_LSHIFT: "<<",
    BinOp.BIT_RSHIFT: ">>",
    BinOp.LOG_AND: "&&",
    BinOp.LOG_OR: "||",
    BinOp.ASSIGN: "=",
    BinOp.ASSIGN_ADD: "+=",
    BinOp.ASSIGN_SUB: "-=",
    BinOp.ASSIGN_MUL: "*=",
    BinOp.ASSIGN_DIV: "/=",
    BinOp.ASSIGN_MOD: "%=",
    BinOp.ASSIGN_BIT_AND: "&=",
    BinOp.ASSIGN_BIT_OR: "|=",
    BinOp.ASSIGN_BIT_XOR: "^=",
    BinOp.ASSIGN_BIT_LSHIFT: "<<=",
    BinOp.ASSIGN_BIT_RSHIFT: ">>=",
}

un_op_strs = {
    UnOp.NEG: "-",
    UnOp.NOT: "!",
    UnOp.BIT_NOT: "~",
    UnOp.DEREF: "*",
    UnOp.ADDR_OF: "&",
}

cast_kind_strs = {
    CastKind.CONST: "const_cast",
    CastKind.STATIC: "static_cast",
    CastKind.REINTERPRET: "reinterpret_cast",
}


class PrecedenceSide(StrEnum):
    LEFT = enum.auto()
    RIGHT = enum.auto()
    INNER = enum.auto()


@dataclass(frozen=True)
class PrecedenceContext:
    prec: OpPrecedence
    side: PrecedenceSide
    lax_associative: bool = False


def gen_c_string_literal(s: str) -> str:
    parts = []
    parts.append('"')
    for c in s:
        if c == '"':
            parts.append('\\"')
        elif c == "\\":
            parts.append("\\\\")
        elif c == "\n":
            parts.append("\\n")
        elif c == "\r":
            parts.append("\\r")
        elif c == "\t":
            parts.append("\\t")
        elif c < " ":
            parts.append(f"\\{ord(c):03o}")
        else:
            parts.append(c)
    parts.append('"')
    return "".join(parts)


class Codegen:
    tab_size: int
    indent_level: int
    parts: list[str]

    def __init__(self, tab_size=4):
        self.tab_size = tab_size
        self.indent_level = 0
        self.parts = []

    def emit(self, s) -> None:
        self.parts.append(s)

    def emit_newline(self) -> None:
        self.emit("\n" + " " * self.indent_level * self.tab_size)

    @contextmanager
    def indent(self):
        self.indent_level += 1
        yield
        self.indent_level -= 1

    def gen_type(self, ty: Type) -> None:
        match ty:
            case PrimType(name):
                self.emit(name)
            case PtrType(mut, elem):
                self.gen_type(elem)
                if mut == Mutability.CONST:
                    self.emit(" const")
                elif mut == Mutability.VOLATILE:
                    self.emit(" volatile")
                self.emit("*")
            case TensorType(mut, elem):
                self.emit("torch::Tensor")
                if mut == Mutability.CONST:
                    self.emit(" const")

    def gen_expr(
        self,
        expr: Expr,
        outer: PrecedenceContext = PrecedenceContext(
            OpPrecedence.ROOT, PrecedenceSide.INNER
        ),
    ) -> None:
        match expr:
            case LitExpr(value):
                self.emit(value)
            case VarExpr(name):
                self.emit(name)
            case BinOpExpr(op, lhs, rhs, lax_associative):
                needs_parens: bool
                op_prec = bin_op_precedence[op]
                if op_prec < outer.prec:
                    needs_parens = False
                elif op_prec > outer.prec:
                    needs_parens = True
                elif outer.lax_associative and lax_associative:
                    needs_parens = False
                elif (
                    op_prec == OpPrecedence.ASSIGN
                    and outer.side == PrecedenceSide.RIGHT
                ):
                    needs_parens = False
                elif outer.side == PrecedenceSide.LEFT:
                    needs_parens = False
                else:
                    needs_parens = True

                if needs_parens:
                    self.emit("(")
                self.gen_expr(
                    lhs,
                    PrecedenceContext(op_prec, PrecedenceSide.LEFT, lax_associative),
                )
                self.emit(" ")
                self.emit(bin_op_strs[op])
                self.emit(" ")
                self.gen_expr(
                    rhs,
                    PrecedenceContext(op_prec, PrecedenceSide.RIGHT, lax_associative),
                )
                if needs_parens:
                    self.emit(")")
            case UnOpExpr(op, expr):
                needs_parens = outer.prec < OpPrecedence.PREFIX
                if needs_parens:
                    self.emit("(")
                self.emit(un_op_strs[op])
                self.gen_expr(
                    expr, PrecedenceContext(OpPrecedence.PREFIX, PrecedenceSide.INNER)
                )
                if needs_parens:
                    self.emit(")")
            case IndexExpr(expr, index):
                self.gen_expr(
                    expr, PrecedenceContext(OpPrecedence.POSTFIX, PrecedenceSide.INNER)
                )
                self.emit("[")
                self.gen_expr(
                    index, PrecedenceContext(OpPrecedence.ROOT, PrecedenceSide.INNER)
                )
                self.emit("]")
            case CastExpr(kind, expr, ty):
                self.emit(cast_kind_strs[kind])
                self.emit("<")
                self.gen_type(ty)
                self.emit(">(")
                self.gen_expr(
                    expr, PrecedenceContext(OpPrecedence.ROOT, PrecedenceSide.INNER)
                )
                self.emit(")")
            case RawExpr(code):
                needs_parens = outer.prec < OpPrecedence.ROOT
                if needs_parens:
                    self.emit("(")
                self.emit(code)
                if needs_parens:
                    self.emit(")")
            case _:
                raise ValueError(f"Unsupported expression: {expr}")

    def gen_indented_stat(self, stat: Stat) -> None:
        if isinstance(stat, BlockStat):
            self.emit(" ")
            self.gen_stat(stat)
        else:
            with self.indent():
                self.emit_newline()
                self.gen_stat(stat)

    def gen_stat(self, stat: Stat) -> None:
        match stat:
            case ExprStat(expr):
                self.gen_expr(expr)
                self.emit(";")
            case DeclStat(ty, var, init):
                self.gen_type(ty)
                self.emit(" ")
                self.emit(var)
                if init:
                    self.emit(" = ")
                    self.gen_expr(
                        init,
                        PrecedenceContext(OpPrecedence.ASSIGN, PrecedenceSide.RIGHT),
                    )
                self.emit(";")
            case DeclArrayStat(ty, var, size):
                self.gen_type(ty)
                self.emit(" ")
                self.emit(var)
                self.emit("[")
                self.gen_expr(size)
                self.emit("];")
            case DeclSharedStat(ty, var):
                self.emit("__shared__ ")
                self.gen_type(ty)
                self.emit(" ")
                self.emit(var)
                self.emit(";")
            case DeclArraySharedStat(ty, var, size):
                self.emit("__shared__ ")
                self.gen_type(ty)
                self.emit(" ")
                self.emit(var)
                self.emit("[")
                self.gen_expr(size)
                self.emit("];")
            case DeclExternSharedStat(ty, var):
                self.emit("extern __shared__ ")
                self.gen_type(ty)
                self.emit(" ")
                self.emit(var)
                self.emit("[];")

            case DeclTensorStat(ty, var, size):
                self.emit("torch::Tensor ")
                self.emit(var)
                self.emit(" = torch::zeros({")
                self.gen_expr(size)
                self.emit("}, torch::TensorOptions().dtype(")
                self.gen_type(ty)
                self.emit(").device(torch::kCUDA));")
            case BlockStat(stats):
                self.emit("{")
                with self.indent():
                    for s in stats:
                        self.emit_newline()
                        self.gen_stat(s)
                self.emit_newline()
                self.emit("}")
            case IfStat(cond, then_stat, else_stat):
                self.emit("if (")
                self.gen_expr(cond)
                self.emit(")")
                self.gen_indented_stat(then_stat)
                if else_stat:
                    self.emit(" else")
                    self.gen_indented_stat(else_stat)
            case ForStat(ty, var, init, cond, step, body, unroll):
                if unroll is not None:
                    if unroll is True:
                        self.emit("#pragma unroll")
                    else:
                        assert isinstance(unroll, int) and not isinstance(unroll, bool)
                        self.emit(f"#pragma unroll {unroll}")
                    self.emit_newline()
                self.emit("for (")
                self.gen_type(ty)
                self.emit(" ")
                self.emit(var)
                self.emit(" = ")
                self.gen_expr(init)
                self.emit("; ")
                self.gen_expr(cond)
                self.emit("; ")
                self.gen_expr(step)
                self.emit(")")
                self.gen_indented_stat(body)
            case RetStat(expr):
                self.emit("return")
                if expr:
                    self.emit(" ")
                    self.gen_expr(expr)
                self.emit(";")
            case RawStat(code):
                code = textwrap.dedent(code).strip()
                code = textwrap.indent(
                    code, " " * self.indent_level * self.tab_size
                ).strip()
                self.emit(code)
            case RawAsmStat(src, out, in_, volatile, clobbers):
                self.emit("asm")
                if volatile:
                    self.emit(" volatile")
                self.emit(" (")
                lines = src.split("\n")
                if len(lines) > 1:
                    with self.indent():
                        self.emit_newline()
                        for i, line in enumerate(lines):
                            self.emit(gen_c_string_literal(line.lstrip() + "\n"))
                            if i + 1 < len(lines):
                                self.emit_newline()
                else:
                    self.emit(gen_c_string_literal(src))
                self.emit(" :")
                for i, (modifier, expr) in enumerate(out):
                    if i == 0:
                        self.emit(" ")
                    else:
                        self.emit(", ")
                    self.emit(gen_c_string_literal(modifier))
                    self.emit("(")
                    self.gen_expr(expr)
                    self.emit(")")
                self.emit(" :")
                for i, (modifier, expr) in enumerate(in_):
                    if i == 0:
                        self.emit(" ")
                    else:
                        self.emit(", ")
                    self.emit(gen_c_string_literal(modifier))
                    self.emit("(")
                    self.gen_expr(expr)
                    self.emit(")")
                if len(clobbers) > 0:
                    self.emit(" : ")
                    self.emit(
                        ", ".join(gen_c_string_literal(clobber) for clobber in clobbers)
                    )
                self.emit(");")
            case _:
                raise ValueError(f"Unsupported statement: {stat}")

    def gen_namespace_prologue(self, namespaces: tuple[str, ...], pad=True) -> None:
        for namespace in namespaces:
            self.emit("namespace ")
            self.emit(namespace)
            self.emit(" {")
            self.emit_newline()
        if pad and len(namespaces) > 0:
            self.emit_newline()

    def gen_namespace_epilogue(self, namespaces: tuple[str, ...], pad=True) -> None:
        for namespace in reversed(namespaces):
            self.emit("} // namespace ")
            self.emit(namespace)
            self.emit_newline()
        if pad and len(namespaces) > 0:
            self.emit_newline()

    def gen_signature(
        self, attrs: list[str], name: str, ret_ty: Type, params: list[tuple[str, Type]]
    ) -> None:
        for attr in attrs:
            self.emit(attr)
            self.emit_newline()
        self.gen_type(ret_ty)
        self.emit(" ")
        self.emit(name)
        self.emit("(")
        with self.indent():
            for i, (name, ty) in enumerate(params):
                self.emit_newline()
                self.gen_type(ty)
                self.emit(" ")
                self.emit(name)
                if i + 1 < len(params):
                    self.emit(",")
        if len(params) > 0:
            self.emit_newline()
        self.emit(")")

    def gen_func_decl(self, func: FuncDecl) -> None:
        self.gen_signature(
            attrs=func.attrs, name=func.name, ret_ty=func.ret_ty, params=func.params
        )
        self.emit(";")

    def gen_func_def(self, func: FuncDef) -> None:
        self.gen_signature(
            attrs=func.attrs, name=func.name, ret_ty=func.ret_ty, params=func.params
        )
        self.emit(" ")
        func_body: BlockStat
        if isinstance(func.body, BlockStat):
            func_body = func.body
        else:
            func_body = BlockStat([func.body])
        self.gen_stat(func_body)

    def gen_decl(self, decl: Decl) -> None:
        match decl:
            case FuncDecl():
                self.gen_func_decl(decl)
            case FuncDef():
                self.gen_func_def(decl)
            case RawDecl(code):
                code = textwrap.dedent(code).strip()
                code = textwrap.indent(
                    code, " " * self.indent_level * self.tab_size
                ).strip()
                self.emit(code)
            case _:
                raise ValueError(f"Unsupported declaration: {decl}")

    def gen_program(self, prog: Program) -> None:
        namespaces: tuple[str, ...] = ()
        for i, decl in enumerate(prog.decls):
            if i > 0:
                self.emit_newline()
            new_namespaces = get_namespaces(decl)
            common_prefix_len = 0
            for ns1, ns2 in zip(namespaces, new_namespaces):
                if ns1 != ns2:
                    break
                common_prefix_len += 1
            self.gen_namespace_epilogue(namespaces[common_prefix_len:])
            self.gen_namespace_prologue(new_namespaces[common_prefix_len:])
            namespaces = new_namespaces
            self.gen_decl(decl)
            self.emit_newline()
        if len(namespaces) > 0:
            self.emit_newline()
        self.gen_namespace_epilogue(namespaces, pad=False)

    def finish(self) -> str:
        return "".join(self.parts)


def get_namespaces(decl: Decl) -> tuple[str, ...]:
    if isinstance(decl, FuncDecl):
        return decl.namespaces
    elif isinstance(decl, FuncDef):
        return decl.namespaces
    elif isinstance(decl, RawDecl):
        return ()
    else:
        raise ValueError(f"Unsupported declaration: {decl}")


def gen_expr(expr: Expr, conservative_precedence: bool = False) -> str:
    codegen = Codegen()
    prec = OpPrecedence.CONSERVATIVE if conservative_precedence else OpPrecedence.ROOT
    codegen.gen_expr(expr, PrecedenceContext(prec, PrecedenceSide.INNER))
    return codegen.finish()


def gen_program(prog: Program) -> str:
    codegen = Codegen()
    codegen.gen_program(prog)
    return codegen.finish()
