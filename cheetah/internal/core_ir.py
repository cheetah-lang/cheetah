from abc import ABC
from dataclasses import dataclass
import enum
from enum import StrEnum
from typing import TypeAlias, Optional, Literal
from collections import defaultdict

import cheetah.internal.codegen_ir as codegen
from cheetah.internal.handles import UniqueCache, Handle, IdMap


# TypeId: TypeAlias = Handle
class TypeId(Handle):

    def __repr__(self):

        return f"TypeId({type_content(self)})"


class FuncId(Handle):
    def __repr__(self):
        return f"FuncId({self.id})"


class Type(ABC):
    pass


class Prim(StrEnum):
    BOOL = enum.auto()

    I8 = enum.auto()
    I16 = enum.auto()
    I32 = enum.auto()
    I64 = enum.auto()
    I2 = enum.auto()
    I4 = enum.auto()

    U8 = enum.auto()
    U16 = enum.auto()
    U32 = enum.auto()
    U64 = enum.auto()

    BF16 = enum.auto()
    BF162 = enum.auto()
    F16 = enum.auto()
    F32 = enum.auto()
    F322 = enum.auto()
    F64 = enum.auto()


@dataclass(frozen=True)
class PrimType(Type):
    prim: Prim

    def __repr__(self):
        match self.prim:
            case Prim.BOOL:
                return "bool"
            case Prim.I8:
                return "i8"
            case Prim.I16:
                return "i16"
            case Prim.I32:
                return "i32"
            case Prim.I64:
                return "i64"
            case Prim.I2:
                return "i2"
            case Prim.I4:
                return "i4"
            case Prim.U8:
                return "u8"
            case Prim.U16:
                return "u16"
            case Prim.U32:
                return "u32"
            case Prim.U64:
                return "u64"
            case Prim.BF16:
                return "bf16"
            case Prim.BF162:
                return "bf16x2"
            case Prim.F16:
                return "f16"
            case Prim.F32:
                return "f32"
            case Prim.F64:
                return "f64"


@dataclass(frozen=True)
class CustomPrim(Type, codegen.Type):
    name: str


class Mutability(StrEnum):
    CONST = enum.auto()
    MUT = enum.auto()
    VOLATILE = enum.auto()

    def __repr__(self):
        match self:
            case Mutability.CONST:
                return "const"
            case Mutability.MUT:
                return "mut"
            case Mutability.VOLATILE:
                return "volatile"


@dataclass(frozen=True)
class PtrType(Type):
    mut: Mutability
    elem: Optional[TypeId]  # None for void*

    def __repr__(self):
        if self.elem is None:
            elem_ty = "void"
        else:
            elem_ty = type_content(self.elem)
        return f"ptr({self.mut}, {elem_ty})"


@dataclass(frozen=True)
class TensorType(Type):
    mut: Mutability
    elem: TypeId

    def __repr__(self):
        return f"torch::Tensor({self.mut}, {type_content(self.elem)})"


VarId: TypeAlias = int
BlockId: TypeAlias = int


class Expr(ABC):
    pass


@dataclass(frozen=True)
class NullExpr(Expr):
    mutability: Mutability
    elem_ty: Optional[TypeId]


@dataclass(frozen=True)
class IntLit(Expr):
    value: int
    ty: Prim


@dataclass(frozen=True)
class BoolLit(Expr):
    value: bool


@dataclass(frozen=True)
class FloatLit(Expr):
    value: float
    ty: Prim


@dataclass(frozen=True)
class StackAlloc(Expr):
    ty: TypeId
    count: int


@dataclass(frozen=True)
class SharedAlloc(Expr):
    ty: TypeId
    count: int


@dataclass(frozen=True)
class ExternSharedAlloc(Expr):
    ty: TypeId


@dataclass(frozen=True)
class TensorAlloc(Expr):
    ty: TypeId
    count: int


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


@dataclass(frozen=True)
class BinOpExpr(Expr):
    op: BinOp
    lhs: VarId
    rhs: VarId


class UnOp(StrEnum):
    NEG = enum.auto()
    NOT = enum.auto()
    BIT_NOT = enum.auto()


@dataclass(frozen=True)
class UnOpExpr(Expr):
    op: UnOp
    operand: VarId


@dataclass(frozen=True)
class PrimCastExpr(Expr):
    value: VarId
    prim: Prim


@dataclass(frozen=True)
class PtrCastExpr(Expr):
    value: VarId
    mutability: Mutability
    elem_ty: Optional[TypeId]


@dataclass(frozen=True)
class PtrOffsetExpr(Expr):
    ptr: VarId
    offset: VarId


@dataclass(frozen=True)
class PtrReadExpr(Expr):
    ptr: VarId


@dataclass(frozen=True)
class PtrWriteExpr(Expr):
    ptr: VarId
    value: VarId


@dataclass(frozen=True)
class RetExpr(Expr):
    value: Optional[VarId]
    never_ty: Optional[TypeId]


@dataclass(frozen=True)
class IfExpr(Expr):
    cond: VarId
    then_block: BlockId
    else_block: Optional[BlockId]


@dataclass(frozen=True)
class ForExpr(Expr):
    var_ty: TypeId
    var: VarId  # binder for the loop variable
    lo: VarId
    hi: VarId
    step: VarId
    body: BlockId
    unroll: Optional[int | Literal[True]]


@dataclass(frozen=True)
class FuncVoidPtrExpr(Expr):
    func: FuncId


@dataclass(frozen=True)
class FuncCallExpr(Expr):
    func: FuncId
    args: tuple[VarId]


@dataclass(frozen=True)
class ExternVarExpr(Expr):
    name: str
    ty: TypeId


@dataclass(frozen=True)
class RawExpr(Expr):
    parts: tuple[(str | VarId), ...]
    out_ty: Optional[TypeId]


@dataclass(frozen=True)
class RawStat(Expr):
    parts: tuple[(str | VarId), ...]


# modifier specifying if output is write-only or read-write (i.e. "=" or "+")
PtxOutModifier: TypeAlias = Literal["=", "+"]

# type constraint for the output variable (e.g. "r" for 32-bit int, "f" for float, etc.)
PtxTypeConstraint: TypeAlias = Literal["h", "r", "l", "f", "d"]


@dataclass(frozen=True)
class RawAsmOut:
    modifier: PtxOutModifier
    type_constraint: PtxTypeConstraint
    ty: TypeId


@dataclass(frozen=True)
class RawAsmIn:
    type_constraint: PtxTypeConstraint
    var: VarId


@dataclass(frozen=True)
class RawAsmExpr(Expr):
    ptx_str: str
    out: tuple[RawAsmOut, ...]
    in_: tuple[RawAsmIn, ...]
    volatile: bool
    memory_clobber: bool


class BlockRole(StrEnum):
    ROOT = enum.auto()
    IF_THEN = enum.auto()
    IF_ELSE = enum.auto()
    FOR = enum.auto()


@dataclass
class Block:
    role: BlockRole
    instrs: list[
        tuple[tuple[VarId, ...], Expr]
    ]  # newly introduced instructions in this block, in execution order
    ret: Optional[VarId]  # must point to existing instruction in scope


class PendingExpr(ABC):
    pass


@dataclass
class PendingIfExpr(PendingExpr):
    cond: VarId
    then_block: Optional[BlockId]
    else_block: Optional[BlockId]


@dataclass
class PendingForExpr(PendingExpr):
    var_ty: TypeId
    var: VarId
    lo: VarId
    hi: VarId
    step: VarId
    body: BlockId
    unroll: Optional[int | Literal[True]]


@dataclass
class FuncKind(ABC):
    pass


@dataclass
class FuncKindKernel(FuncKind):
    pass


@dataclass
class FuncKindNormal(FuncKind):
    host: bool
    device: bool
    force_inline: bool


class FuncState(StrEnum):
    DECLARED = enum.auto()
    IN_PROGRESS = enum.auto()
    FINISHED = enum.auto()


@dataclass
class Body:
    internal_name: Optional[str]
    kind: FuncKind
    raw_attrs: list[str]
    var_types: list[TypeId]
    var_names: dict[VarId, str]
    blocks: list[Block]
    root: BlockId
    root_args: list[tuple[VarId, TypeId]]
    root_ret_ty: Optional[TypeId]
    pending: list[tuple[PendingExpr, BlockId]]
    in_scope: set[VarId]
    curr_block: Optional[BlockId]
    state: FuncState


class CompilationError(Exception):
    pass


def check_type(
    ty: TypeId,
):
    if ty not in types:
        raise CompilationError(f"Type {ty} not found")


def check_var(
    body: Body,
    in_scope: set[VarId],
    var: VarId,
) -> TypeId:
    if var not in in_scope:
        raise CompilationError(f"Variable {var} not in scope")
    if not isinstance(body.var_types[var], TypeId):
        raise CompilationError(
            f"Variable {var} is not a TypeId, is {body.var_types[var]}"
        )
    return body.var_types[var]


def check_block_ret(
    body: Body,
    in_scope: set[VarId],
    block_id: BlockId,
) -> Optional[TypeId]:
    block = body.blocks[block_id]
    if block.ret is None:
        return None
    return body.var_types[block.ret]


def check_curr_block_id(body: Body) -> BlockId:
    if body.curr_block is None:
        raise CompilationError("No block active")
    return body.curr_block


def check_curr_block(body: Body) -> Block:
    return body.blocks[check_curr_block_id(body)]


def check_pending(body: Body) -> tuple[PendingExpr, BlockId]:
    if not body.pending:
        raise CompilationError("No pending expression")
    return body.pending[-1]


prims_signed_int = {
    Prim.I8,
    Prim.I16,
    Prim.I32,
    Prim.I64,
    Prim.I2,
    Prim.I4,
}

prims_unsigned_int = {
    Prim.U8,
    Prim.U16,
    Prim.U32,
    Prim.U64,
}

prims_int = prims_signed_int | prims_unsigned_int

prims_float = {
    Prim.BF16,
    Prim.BF162,
    Prim.F16,
    Prim.F32,
    Prim.F322,
    Prim.F64,
}

prims_numeric = prims_int | prims_float


def check_binop(
    op: BinOp,
    lhs_prim: Prim,
    rhs_prim: Prim,
) -> Prim:
    match op:
        case BinOp.ADD | BinOp.SUB | BinOp.MUL | BinOp.DIV:
            if lhs_prim in prims_numeric and rhs_prim == lhs_prim:
                return lhs_prim
        case BinOp.MOD:
            if lhs_prim in prims_int and rhs_prim == lhs_prim:
                return lhs_prim
        case BinOp.EQ | BinOp.NE:
            if lhs_prim == rhs_prim:
                return Prim.BOOL
        case BinOp.LT | BinOp.LE | BinOp.GT | BinOp.GE:
            if lhs_prim in prims_numeric and rhs_prim == lhs_prim:
                return Prim.BOOL
        case BinOp.BIT_AND | BinOp.BIT_OR | BinOp.BIT_XOR:
            if lhs_prim in prims_int and rhs_prim == lhs_prim:
                return lhs_prim
        case BinOp.BIT_LSHIFT | BinOp.BIT_RSHIFT:
            if lhs_prim in prims_int and rhs_prim in prims_int:
                return lhs_prim
        case BinOp.LOG_AND | BinOp.LOG_OR:
            if lhs_prim == Prim.BOOL and rhs_prim == Prim.BOOL:
                return Prim.BOOL
    raise CompilationError(
        f"Invalid types for binary operation {op}: {lhs_prim}, {rhs_prim}"
    )


def check_unop(
    op: UnOp,
    operand_prim: Prim,
) -> Prim:
    match op:
        case UnOp.NEG:
            if operand_prim in prims_numeric:
                return operand_prim
        case UnOp.NOT:
            if operand_prim == Prim.BOOL:
                return Prim.BOOL
        case UnOp.BIT_NOT:
            if operand_prim in prims_int:
                return operand_prim
    raise CompilationError(f"Invalid type for unary operation {op}: {operand_prim}")


def add_expr_multi(
    body: Body, expr: Expr, tys: tuple[TypeId, ...]
) -> tuple[VarId, ...]:
    block = check_curr_block(body)
    start_idx = len(body.var_types)
    var_ids = tuple(start_idx + i for i in range(len(tys)))
    for i, ty in enumerate(tys):
        body.var_types.append(ty)
        body.in_scope.add(var_ids[i])
    block.instrs.append((var_ids, expr))
    return var_ids


def add_expr_none(body: Body, expr: Expr) -> None:
    add_expr_multi(body, expr, ())


def add_expr(body: Body, expr: Expr, ty: TypeId) -> VarId:
    result = add_expr_multi(body, expr, (ty,))
    return result[0]


def add_expr_opt(body: Body, expr: Expr, ty: Optional[TypeId]) -> Optional[VarId]:
    if ty is None:
        add_expr_none(body, expr)
        return None
    return add_expr(body, expr, ty)


def is_valid_name(name: str) -> bool:
    return len(name) > 0 and all(c.isalnum() or c == "_" for c in name)


def parse_raw(src: str, vars: dict[str, VarId]) -> tuple[(str | VarId), ...]:
    parts: list[str | VarId] = []
    i = 0
    while i < len(src):
        if src[i] == "$":
            if i + 1 < len(src) and src[i + 1] == "$":
                parts.append("$")
                i += 2
            j = i + 1
            while j < len(src) and (src[j].isalnum() or src[j] == "_"):
                j += 1
            if j == i + 1:
                raise CompilationError(f"Invalid placeholder at index {i}")
            placeholder = src[i + 1 : j]
            if placeholder not in vars:
                raise CompilationError(f"Placeholder not provided: ${placeholder}")
            parts.append(vars[placeholder])
            i = j
        else:
            j = i + 1
            while j < len(src) and src[j] != "$":
                j += 1
            parts.append(src[i:j])
            i = j
    return tuple(parts)


def parse_raw_asm(src: str, out_vars: list[str], in_vars: list[str]) -> str:
    if not set(out_vars).isdisjoint(set(in_vars)):
        raise CompilationError("Output and input variables must be disjoint")

    var_indices: dict[str, int] = {}
    for i, var in enumerate(out_vars):
        var_indices[var] = i
    for i, var in enumerate(in_vars):
        var_indices[var] = i + len(out_vars)

    ptx_parts: list[str] = []
    i = 0
    while i < len(src):
        if src[i] == "$":
            if i + 1 < len(src) and src[i + 1] == "$":
                ptx_parts.append("$")
                i += 2
            else:
                j = i + 1
                while j < len(src) and src[j].isalnum() or src[j] == "_":
                    j += 1
                placeholder = src[i + 1 : j]
                if placeholder in var_indices:
                    ptx_parts.append(f"%{var_indices[placeholder]}")
                else:
                    raise CompilationError(f"Placeholder not provided: ${placeholder}")
                i = j
        elif src[i] == "%":
            ptx_parts.append("%%")
            i += 1
        else:
            ptx_parts.append(src[i])
            i += 1

    return "".join(ptx_parts)


def get_ptx_type_constraint(ty: TypeId) -> PtxTypeConstraint:
    ty_content = type_content(ty)
    if isinstance(ty_content, PrimType):
        match ty_content.prim:
            case Prim.U16 | Prim.I16 | Prim.F16 | Prim.BF16:
                return "h"
            case Prim.U32 | Prim.I32:
                return "r"
            case Prim.U64 | Prim.I64:
                return "l"
            case Prim.F32:
                return "f"
            case Prim.F64:
                return "d"
            case _:
                raise CompilationError(
                    f"Primitive type not supported as inline PTX operand: {ty_content}"
                )
    elif isinstance(ty_content, PtrType):
        return "l"
    else:
        raise CompilationError(f"Unsupported type for inline PTX operand: {ty_content}")


# maps handles for types to Type objects
types = UniqueCache[Type](TypeId)
funcs = IdMap[Body](FuncId)


def prim_type(prim: Prim) -> TypeId:
    return types.get_id(PrimType(prim))


def ptr_type(mut: Mutability, elem_ty: Optional[TypeId]) -> TypeId:
    if elem_ty is not None:
        check_type(elem_ty)
    return types.get_id(PtrType(mut, elem_ty))


def tensor_type(mut: Mutability, elem_ty: TypeId) -> TypeId:
    # no null tensors
    check_type(elem_ty)
    return types.get_id(TensorType(mut, elem_ty))


def type_content(ty: TypeId) -> Type:
    check_type(ty)
    return types[ty]


class Context:
    def __init__(self):
        self.pending_bodies = []

    def _check_body(self) -> Body:
        if not self.pending_bodies:
            raise CompilationError("No function body active")
        return funcs[self.pending_bodies[-1]]

    def set_name(self, var: VarId, name: Optional[str], force: bool = False) -> None:
        body = self._check_body()
        check_var(body, body.in_scope, var)
        if name is None:
            del body.var_names[var]
        else:
            if not is_valid_name(name):
                raise CompilationError(f"Invalid variable name: {name}")
            if var not in body.var_names or force:
                body.var_names[var] = name

    def var_type(self, var: VarId) -> TypeId:
        body = self._check_body()
        return check_var(body, body.in_scope, var)

    def add_null(self, mutability: Mutability, elem_ty: Optional[TypeId]) -> VarId:
        if elem_ty is not None:
            check_type(elem_ty)
        body = self._check_body()
        ty = types.get_id(PtrType(mutability, elem_ty))
        return add_expr(body, NullExpr(mutability, elem_ty), ty)

    def add_int_lit(self, value: int, prim: Prim) -> VarId:
        body = self._check_body()
        if prim not in prims_int:
            raise CompilationError(f"Expected integer type, got {prim}")
        ty = types.get_id(PrimType(prim))
        return add_expr(body, IntLit(value, prim), ty)

    def add_bool_lit(self, value: bool) -> VarId:
        body = self._check_body()
        return add_expr(body, BoolLit(value), types.get_id(PrimType(Prim.BOOL)))

    def add_float_lit(self, value: float, prim: Prim) -> VarId:
        body = self._check_body()
        if prim not in prims_float:
            raise CompilationError(f"Expected float type, got {prim}")
        ty = types.get_id(PrimType(prim))
        return add_expr(body, FloatLit(value, prim), ty)

    def add_stack_alloc(self, ty: TypeId, count: int) -> VarId:
        check_type(ty)
        body = self._check_body()
        return add_expr(body, StackAlloc(ty, count), ptr_type(Mutability.MUT, ty))

    def add_shared_alloc(self, ty: TypeId, count: int) -> VarId:
        check_type(ty)
        body = self._check_body()
        return add_expr(body, SharedAlloc(ty, count), ptr_type(Mutability.MUT, ty))

    def add_extern_shared_alloc(self, ty: TypeId) -> VarId:
        check_type(ty)
        body = self._check_body()
        return add_expr(body, ExternSharedAlloc(ty), ptr_type(Mutability.MUT, ty))

    def add_tensor_alloc(self, ty: TypeId, count: int) -> VarId:
        check_type(ty)
        body = self._check_body()
        return add_expr(body, TensorAlloc(ty, count), tensor_type(Mutability.MUT, ty))

    def add_prim_cast(self, value: VarId, prim: Prim) -> VarId:
        body = self._check_body()
        value_ty = check_var(body, body.in_scope, value)
        value_ty_content = types[value_ty]
        if not isinstance(value_ty_content, PrimType):
            raise CompilationError(f"Expected primitive type, got {value_ty_content}")
        result_ty = types.get_id(PrimType(prim))
        return add_expr(body, PrimCastExpr(value, prim), result_ty)

    def add_ptr_cast(
        self, value: VarId, mutability: Mutability, elem_ty: Optional[TypeId]
    ) -> VarId:
        if elem_ty is not None:
            check_type(elem_ty)
        body = self._check_body()
        value_ty = check_var(body, body.in_scope, value)
        value_ty_content = types[value_ty]
        if not (isinstance(value_ty_content, PtrType)):
            raise CompilationError(
                f"Expected pointer type, got type {type(value_ty_content)}"
            )

        result_ty = types.get_id(PtrType(mutability, elem_ty))
        return add_expr(body, PtrCastExpr(value, mutability, elem_ty), result_ty)

    def add_ptr_offset(self, ptr: VarId, offset: VarId) -> VarId:
        body = self._check_body()
        ptr_ty = check_var(body, body.in_scope, ptr)
        ptr_ty_content = types[ptr_ty]
        if not isinstance(ptr_ty_content, PtrType):
            raise CompilationError(f"Expected pointer type, got {ptr_ty_content}")
        offset_ty = check_var(body, body.in_scope, offset)
        offset_ty_content = types[offset_ty]
        if not isinstance(offset_ty_content, PrimType):
            raise CompilationError(f"Expected primitive type, got {offset_ty_content}")
        if offset_ty_content.prim not in prims_int:
            raise CompilationError(f"Expected integer type, got {offset_ty_content}")
        return add_expr(body, PtrOffsetExpr(ptr, offset), ptr_ty)

    def add_bin_op(self, op: BinOp, lhs: VarId, rhs: VarId) -> VarId:
        body = self._check_body()
        lhs_ty = check_var(body, body.in_scope, lhs)
        rhs_ty = check_var(body, body.in_scope, rhs)
        lhs_ty_content = types[lhs_ty]
        rhs_ty_content = types[rhs_ty]
        if not isinstance(lhs_ty_content, PrimType):
            raise CompilationError(f"Expected primitive type, got {lhs_ty_content}")
        if not isinstance(rhs_ty_content, PrimType):
            raise CompilationError(f"Expected primitive type, got {rhs_ty_content}")
        result_ty = types.get_id(
            PrimType(check_binop(op, lhs_ty_content.prim, rhs_ty_content.prim))
        )
        return add_expr(body, BinOpExpr(op, lhs, rhs), result_ty)

    def add_un_op(self, op: UnOp, operand: VarId) -> VarId:
        body = self._check_body()
        operand_ty = check_var(body, body.in_scope, operand)
        operand_ty_content = types[operand_ty]
        if not isinstance(operand_ty_content, PrimType):
            raise CompilationError(f"Expected primitive type, got {operand_ty_content}")
        result_ty = types.get_id(PrimType(check_unop(op, operand_ty_content.prim)))
        return add_expr(body, UnOpExpr(op, operand), result_ty)

    def add_ptr_read(self, ptr: VarId) -> VarId:
        body = self._check_body()
        ptr_ty = check_var(body, body.in_scope, ptr)
        ptr_ty_content = types[ptr_ty]
        if not isinstance(ptr_ty_content, PtrType):
            raise CompilationError(f"Expected pointer type, got {ptr_ty_content}")
        if ptr_ty_content.elem is None:
            raise CompilationError("Cannot read from a void*")
        return add_expr(body, PtrReadExpr(ptr), ptr_ty_content.elem)

    def add_ptr_write(self, ptr: VarId, value: VarId) -> None:
        body = self._check_body()
        ptr_ty = check_var(body, body.in_scope, ptr)
        ptr_ty_content = types[ptr_ty]
        if not isinstance(ptr_ty_content, PtrType):
            raise CompilationError(f"Expected pointer type, got {ptr_ty_content}")
        if ptr_ty_content.mut == Mutability.CONST:
            raise CompilationError("Cannot write to a const pointer")
        value_ty = check_var(body, body.in_scope, value)
        if value_ty != ptr_ty_content.elem:
            raise CompilationError(
                f"Ptr Elem has type {ptr_ty_content.elem}, tried to set with value of type {value_ty}"
            )
        add_expr_none(body, PtrWriteExpr(ptr, value))

    def add_ret(
        self, value: Optional[VarId], never_ty: Optional[TypeId]
    ) -> Optional[VarId]:
        if never_ty is not None:
            check_type(never_ty)
        body = self._check_body()
        if value is not None:
            value_ty = check_var(body, body.in_scope, value)
            if value_ty != body.root_ret_ty:
                raise CompilationError(
                    f"Expected type {body.root_ret_ty}, got {value_ty}"
                )
        else:
            if body.root_ret_ty is not None:
                raise CompilationError(f"Expected return value, got None")
        return add_expr_opt(body, RetExpr(value, never_ty), never_ty)

    def add_func_void_ptr(self, func: FuncId) -> VarId:
        if func not in funcs:
            raise CompilationError(f"Invalid function id: {func}")
        body = self._check_body()
        return add_expr(
            body,
            FuncVoidPtrExpr(func),
            ptr_type(Mutability.CONST, None),
        )

    def add_func_call(self, func: FuncId, args: list[VarId]):
        if func not in funcs:
            raise CompilationError(f"Invalid function id: {func}")
        body = self._check_body()
        return add_expr(body, FuncCallExpr(func, tuple(args)), funcs[func].root_ret_ty)

    def add_raw_expr(
        self,
        src: str,
        out_ty: Optional[TypeId],
        positional_vars: list[VarId],
        named_vars: dict[str, VarId],
    ) -> Optional[VarId]:
        body = self._check_body()
        vars = dict()
        for i, var in enumerate(positional_vars):
            vars[str(i)] = var
        for name, var in named_vars.items():
            vars[name] = var
        parts = parse_raw(src, vars)
        if out_ty is not None:
            check_type(out_ty)
        return add_expr_opt(body, RawExpr(parts, out_ty), out_ty)

    def add_raw_stat(
        self,
        src: str,
        positional_vars: list[VarId],
        named_vars: dict[str, VarId],
    ) -> None:
        body = self._check_body()
        vars = dict()
        for i, var in enumerate(positional_vars):
            vars[str(i)] = var
        for name, var in named_vars.items():
            vars[name] = var
        parts = parse_raw(src, vars)
        add_expr_none(body, RawStat(parts))

    def add_raw_asm(
        self,
        src: str,
        out_operands: list[tuple[str, PtxOutModifier, TypeId]],
        in_operands: list[tuple[str, VarId]],
        volatile: bool,
        memory_clobber: bool,
    ) -> tuple[VarId, ...]:
        body = self._check_body()
        out_names = [name for name, _, _ in out_operands]
        in_names = [name for name, _ in in_operands]
        ptx = parse_raw_asm(src, out_names, in_names)
        out_info: list[RawAsmOut] = []
        out_types: list[TypeId] = []
        for _name, modifier, ty in out_operands:
            out_info.append(RawAsmOut(modifier, get_ptx_type_constraint(ty), ty))
            out_types.append(ty)
        in_info: list[RawAsmIn] = []
        for _name, var in in_operands:
            in_info.append(
                RawAsmIn(
                    get_ptx_type_constraint(check_var(body, body.in_scope, var)), var
                )
            )
        return add_expr_multi(
            body,
            RawAsmExpr(ptx, tuple(out_info), tuple(in_info), volatile, memory_clobber),
            tuple(out_types),
        )

    def add_thread_idx_x(self) -> VarId:
        body = self._check_body()
        return add_expr(
            body,
            ExternVarExpr("threadIdx.x", prim_type(Prim.U32)),
            prim_type(Prim.U32),
        )

    def add_thread_idx_y(self) -> VarId:
        body = self._check_body()
        return add_expr(
            body,
            ExternVarExpr("threadIdx.y", prim_type(Prim.U32)),
            prim_type(Prim.U32),
        )

    def add_thread_idx_z(self) -> VarId:
        body = self._check_body()
        return add_expr(
            body,
            ExternVarExpr("threadIdx.z", prim_type(Prim.U32)),
            prim_type(Prim.U32),
        )

    def add_block_dim_x(self) -> VarId:
        body = self._check_body()
        return add_expr(
            body,
            ExternVarExpr("blockDim.x", prim_type(Prim.U32)),
            prim_type(Prim.U32),
        )

    def add_block_dim_y(self) -> VarId:
        body = self._check_body()
        return add_expr(
            body,
            ExternVarExpr("blockDim.y", prim_type(Prim.U32)),
            prim_type(Prim.U32),
        )

    def add_block_dim_z(self) -> VarId:
        body = self._check_body()
        return add_expr(
            body,
            ExternVarExpr("blockDim.z", prim_type(Prim.U32)),
            prim_type(Prim.U32),
        )

    def add_block_idx_x(self) -> VarId:
        body = self._check_body()
        return add_expr(
            body,
            ExternVarExpr("blockIdx.x", prim_type(Prim.U32)),
            prim_type(Prim.U32),
        )

    def add_block_idx_y(self) -> VarId:
        body = self._check_body()
        return add_expr(
            body,
            ExternVarExpr("blockIdx.y", prim_type(Prim.U32)),
            prim_type(Prim.U32),
        )

    def add_block_idx_z(self) -> VarId:
        body = self._check_body()
        return add_expr(
            body,
            ExternVarExpr("blockIdx.z", prim_type(Prim.U32)),
            prim_type(Prim.U32),
        )

    def add_grid_dim_x(self) -> VarId:
        body = self._check_body()
        return add_expr(
            body,
            ExternVarExpr("gridDim.x", prim_type(Prim.U32)),
            prim_type(Prim.U32),
        )

    def add_grid_dim_y(self) -> VarId:
        body = self._check_body()
        return add_expr(
            body,
            ExternVarExpr("gridDim.y", prim_type(Prim.U32)),
            prim_type(Prim.U32),
        )

    def add_grid_dim_z(self) -> VarId:
        body = self._check_body()
        return add_expr(
            body,
            ExternVarExpr("gridDim.z", prim_type(Prim.U32)),
            prim_type(Prim.U32),
        )

    def _finish_block(self, ret: Optional[VarId]) -> BlockRole:
        body = self._check_body()
        block = check_curr_block(body)
        if ret is not None:
            check_var(body, body.in_scope, ret)
        block.ret = ret
        for instr in block.instrs:
            if instr[0] is not None:
                for var_id in instr[0]:
                    body.in_scope.remove(var_id)
        body.curr_block = None
        return block.role

    def begin_if(self, cond: VarId) -> None:
        body = self._check_body()
        cond_ty = check_var(body, body.in_scope, cond)
        cond_ty_content = types[cond_ty]
        if (
            not isinstance(cond_ty_content, PrimType)
            or cond_ty_content.prim != Prim.BOOL
        ):
            raise CompilationError(f"Expected bool, got {cond_ty_content}")
        body.pending.append(
            (PendingIfExpr(cond, None, None), check_curr_block_id(body))
        )
        body.curr_block = None

    def begin_if_then(self) -> None:
        body = self._check_body()
        pending, parent = check_pending(body)
        if not isinstance(pending, PendingIfExpr):
            raise CompilationError("Expected 'if' expression")
        if pending.then_block is not None:
            raise CompilationError("Then block already defined")
        then_block_id = len(body.blocks)
        body.blocks.append(Block(BlockRole.IF_THEN, [], None))
        pending.then_block = then_block_id
        body.curr_block = then_block_id

    def finish_if_then(self, value: Optional[VarId] = None) -> None:
        finished = self._finish_block(value)
        if finished != BlockRole.IF_THEN:
            raise CompilationError("Expected to end 'then' block")

    def begin_if_else(self) -> None:
        body = self._check_body()
        pending, parent = check_pending(body)
        if not isinstance(pending, PendingIfExpr):
            raise CompilationError("Expected 'if' expression")
        if pending.else_block is not None:
            raise CompilationError("Else block already defined")
        else_block_id = len(body.blocks)
        body.blocks.append(Block(BlockRole.IF_ELSE, [], None))
        pending.else_block = else_block_id
        body.curr_block = else_block_id

    def finish_if_else(self, value: Optional[VarId] = None) -> None:
        finished = self._finish_block(value)
        if finished != BlockRole.IF_ELSE:
            raise CompilationError("Expected to end 'else' block")

    def finish_if(self) -> Optional[VarId]:
        body = self._check_body()
        pending, parent = check_pending(body)
        if not isinstance(pending, PendingIfExpr):
            raise CompilationError("Expected 'if' expression")
        then_block_id = pending.then_block
        if then_block_id is None:
            raise CompilationError("Missing 'then' block")
        then_ret_ty = check_block_ret(body, body.in_scope, then_block_id)
        else_block_id = pending.else_block
        if else_block_id is None:
            if then_ret_ty is not None:
                raise CompilationError(f"Expected no return value, got {then_ret_ty}")
        else:
            else_ret_ty = check_block_ret(body, body.in_scope, else_block_id)
            if then_ret_ty != else_ret_ty:
                raise CompilationError(
                    f"Mismatched return types from 'if' branches: {then_ret_ty}, {else_ret_ty}"
                )
        body.pending.pop()
        body.curr_block = parent
        return add_expr_opt(
            body, IfExpr(pending.cond, then_block_id, else_block_id), then_ret_ty
        )

    def begin_for(
        self,
        lo: VarId,
        hi: VarId,
        step: VarId,
        unroll: Optional[int | Literal[True]] = None,
    ) -> VarId:
        body = self._check_body()
        lo_ty = check_var(body, body.in_scope, lo)
        hi_ty = check_var(body, body.in_scope, hi)
        step_ty = check_var(body, body.in_scope, step)
        lo_ty_content = types[lo_ty]
        hi_ty_content = types[hi_ty]
        step_ty_content = types[step_ty]
        if not (
            isinstance(lo_ty_content, PrimType) and lo_ty_content.prim in prims_int
        ):
            raise CompilationError(f"Expected integer type, got {lo_ty}")
        if not (
            isinstance(hi_ty_content, PrimType) and hi_ty_content.prim in prims_int
        ):
            raise CompilationError(f"Expected integer type, got {hi_ty}")
        if not (
            isinstance(step_ty_content, PrimType) and step_ty_content.prim in prims_int
        ):
            raise CompilationError(f"Expected integer type, got {step_ty}")
        if not (lo_ty == hi_ty == step_ty):
            raise CompilationError(f"Mismatched types: {lo_ty}, {hi_ty}, {step_ty}")
        ty_id = lo_ty
        var_id = len(body.var_types)
        body.var_types.append(ty_id)
        body.in_scope.add(var_id)
        for_block = len(body.blocks)
        body.blocks.append(Block(BlockRole.FOR, [], None))
        body.pending.append(
            (
                PendingForExpr(ty_id, var_id, lo, hi, step, for_block, unroll),
                check_curr_block_id(body),
            )
        )
        body.curr_block = for_block
        return var_id

    def finish_for(self) -> None:
        body = self._check_body()
        finished = self._finish_block(None)
        if finished != BlockRole.FOR:
            raise CompilationError("Expected to end 'for' block")
        pending, parent = check_pending(body)
        if not isinstance(pending, PendingForExpr):
            raise CompilationError("Expected 'for' expression")
        body.pending.pop()
        body.curr_block = parent
        body.in_scope.remove(pending.var)
        add_expr_none(
            body,
            ForExpr(
                pending.var_ty,
                pending.var,
                pending.lo,
                pending.hi,
                pending.step,
                pending.body,
                pending.unroll,
            ),
        )

    def declare_func(
        self,
        kind: FuncKind,
        args: list[TypeId],
        ret_ty: Optional[TypeId],
        raw_attrs: Optional[list[str]] = None,
    ) -> FuncId:
        if raw_attrs is None:
            raw_attrs = []
        else:
            raw_attrs = list(raw_attrs)
        for arg_ty in args:
            check_type(arg_ty)
        if ret_ty is not None:
            if isinstance(kind, FuncKindKernel):
                raise CompilationError("Kernel functions must return void")
            check_type(ret_ty)

        var_types = list(args)
        blocks: list[Block] = []
        root = len(blocks)
        blocks.append(Block(BlockRole.ROOT, [], None))
        root_args = [(i, arg_ty) for i, arg_ty in enumerate(args)]
        in_scope = set(i for i in range(len(args)))

        body = Body(
            internal_name=None,
            kind=kind,
            raw_attrs=raw_attrs,
            var_types=var_types,
            var_names=dict(),
            blocks=blocks,
            root=root,
            root_args=root_args,
            root_ret_ty=ret_ty,
            pending=[],
            in_scope=in_scope,
            curr_block=root,
            state=FuncState.DECLARED,
        )

        func_id = funcs.insert(body)

        return func_id

    def begin_define_func(self, func: FuncId) -> list[VarId]:
        if func not in funcs:
            raise CompilationError(f"Function with id {func} not found")
        body = funcs[func]
        if body.state != FuncState.DECLARED:
            if body.internal_name is not None:
                raise CompilationError(
                    "Function {!r} (id {}) already defined".format(
                        body.internal_name, func
                    )
                )
            else:
                raise CompilationError(
                    "Function with id {} already defined".format(func)
                )
        body.state = FuncState.IN_PROGRESS
        self.pending_bodies.append(func)
        return [arg_id for arg_id, arg_ty in body.root_args]

    def finish_define_func(self, value: Optional[VarId]) -> None:
        body = self._check_body()
        root_role = self._finish_block(value)
        if root_role != BlockRole.ROOT:
            raise CompilationError("Expected to end root block")
        block_ret_ty = check_block_ret(body, body.in_scope, body.root)
        if block_ret_ty != body.root_ret_ty:
            raise CompilationError(
                f"Mismatched return types: {block_ret_ty}, {body.root_ret_ty}"
            )
        body.state = FuncState.FINISHED
        self.pending_bodies.pop()

    def _check_func(self, func: FuncId) -> Body:
        if func not in funcs:
            raise CompilationError(f"Function {func} not found")
        return funcs[func]

    def set_func_internal_name(self, func_id: FuncId, name: Optional[str]) -> None:
        func = self._check_func(func_id)
        func.internal_name = name
