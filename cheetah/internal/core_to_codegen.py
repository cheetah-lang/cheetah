from abc import ABC
from dataclasses import dataclass
import enum
from enum import StrEnum
from typing import TypeAlias, Optional
from collections import defaultdict

import cheetah.internal.codegen_ir as codegen
import cheetah.internal.core_ir as core

keywords = {
    "alignas",
    "alignof",
    "and",
    "and_eq",
    "asm",
    "atomic_cancel",
    "atomic_commit",
    "atomic_noexcept",
    "auto",
    "bitand",
    "bitor",
    "bool",
    "break",
    "case",
    "catch",
    "char",
    "char8_t",
    "char16_t",
    "char32_t",
    "class",
    "compl",
    "concept",
    "const",
    "consteval",
    "constexpr",
    "constinit",
    "const_cast",
    "continue",
    "co_await",
    "co_return",
    "co_yield",
    "decltype",
    "default",
    "delete",
    "do",
    "double",
    "dynamic_cast",
    "else",
    "enum",
    "explicit",
    "export",
    "extern",
    "false",
    "float",
    "for",
    "friend",
    "goto",
    "if",
    "inline",
    "int",
    "long",
    "mutable",
    "namespace",
    "new",
    "noexcept",
    "not",
    "not_eq",
    "nullptr",
    "operator",
    "or",
    "or_eq",
    "private",
    "protected",
    "public",
    "reflexpr",
    "register",
    "reinterpret_cast",
    "requires",
    "return",
    "short",
    "signed",
    "sizeof",
    "static",
    "static_assert",
    "static_cast",
    "struct",
    "switch",
    "synchronized",
    "template",
    "this",
    "thread_local",
    "throw",
    "true",
    "try",
    "typedef",
    "typeid",
    "typename",
    "union",
    "unsigned",
    "using",
    "virtual",
    "void",
    "volatile",
    "wchar_t",
    "while",
    "xor",
    "xor_eq",
    "final",
    "override",
    "transaction_safe",
    "transaction_safe_dynamic",
    "import",
    "module",
    "threadIdx",
    "blockIdx",
    "blockDim",
    "gridDim",
    "warpSize",
}


def get_var_repr_util(var_id: core.VarId, body) -> str:
    if var_id in body.var_names:
        return f"{body.var_names[var_id]}_{var_id}_"
    else:
        return f"_{var_id}_"


class NameGenerator:
    _next_idx: dict[str, int]
    _reserved: set[str]

    def __init__(self):
        self._next_idx = dict()
        self._reserved = set()

    def reserve(self, name: str) -> None:
        self._reserved.add(name)

    def is_reserved(self, name: str) -> bool:
        return name in keywords or name in self._reserved

    def fresh(
        self, prefix: str, underscore_prefix: str, force_suffix: bool = True
    ) -> str:
        assert core.is_valid_name(prefix)

        # Necessary for correctness: names beginning with underscores may be reserved by the
        # language or stdlib, so we need to escape them.
        if prefix.startswith("_"):
            prefix = underscore_prefix + "_" + prefix

        while True:
            if force_suffix or prefix in self._next_idx:
                idx = self._next_idx.get(prefix, 0)
                if prefix[-1].isdigit():
                    # Not necessary for correctness, but nice for style: don't jam together
                    # uniqueness suffixes with trailing digits belonging to the prefix.
                    candidate = prefix + "_" + str(idx)
                else:
                    candidate = prefix + str(idx)
            else:
                candidate = prefix

            if not self.is_reserved(candidate):
                self._reserved.add(candidate)
                return candidate

            if prefix in self._next_idx:
                self._next_idx[prefix] += 1
            else:
                self._next_idx[prefix] = 0

    def clone(self) -> "NameGenerator":
        result = NameGenerator()
        result._next_idx = dict(self._next_idx)
        result._reserved = set(self._reserved)
        return result


def collect_func_deps(entry_points: list[core.FuncId]) -> set[core.FuncId]:
    """Collects all functions transitively called by the entry points."""
    deps = set(entry_points)
    worklist = list(entry_points)

    while worklist:
        func_id = worklist.pop()
        body = core.funcs[func_id]

        # Scan through all blocks looking for FuncVoidPtrExpr or FuncCallExpr
        for block in body.blocks:
            for _, expr in block.instrs:
                if isinstance(expr, core.FuncVoidPtrExpr):
                    callee_id = expr.func
                    if callee_id not in deps:
                        deps.add(callee_id)
                        worklist.append(callee_id)
                elif isinstance(expr, core.FuncCallExpr):
                    callee_id = expr.func
                    if callee_id not in deps:
                        deps.add(callee_id)
                        worklist.append(callee_id)

    return deps


def gen_func_names(
    func_ids: set[core.FuncId],
    export_names: dict[core.FuncId, str],
) -> tuple[NameGenerator, dict[core.FuncId, tuple[tuple[str, ...], str]]]:
    name_gen = NameGenerator()
    func_names: dict[core.FuncId, tuple[tuple[str, ...], str]] = dict()

    # First pass: reserve export names
    for func_id, export_name in export_names.items():
        if export_name is not None:
            name_gen.reserve(export_name)
            func_names[func_id] = ((), export_name)

    # Second pass: count internal names
    internal_name_counts: defaultdict[str, int] = defaultdict(int)
    for func_id in func_ids:
        body = core.funcs[func_id]
        if func_id not in func_names and body.internal_name is not None:
            internal_name_counts[body.internal_name] += 1

    # Third pass: generate remaining names
    for func_id in func_ids:
        if func_id not in func_names:
            body = core.funcs[func_id]
            prefix: str
            force_suffix: bool
            if body.internal_name is not None:
                prefix = body.internal_name
                force_suffix = internal_name_counts[body.internal_name] > 1
            else:
                prefix = "func"
                force_suffix = True
            func_names[func_id] = (
                ("internal",),
                name_gen.fresh(prefix, "f", force_suffix),
            )
    return name_gen, func_names


class InlineKind(StrEnum):
    PURE = enum.auto()
    READ = enum.auto()
    NO_INLINE = enum.auto()


class InlineState(StrEnum):
    INLINE_UNCLAIMED = enum.auto()
    INLINE_CLAIMED = enum.auto()
    NO_INLINE = enum.auto()


def inline_kind(expr: core.Expr) -> InlineKind:
    match expr:
        case core.NullExpr(_, _):
            return InlineKind.PURE
        case core.IntLit(_, _):
            return InlineKind.PURE
        case core.BoolLit(_):
            return InlineKind.PURE
        case core.FloatLit(_, _):
            return InlineKind.PURE
        case core.StackAlloc(_, _):
            return InlineKind.NO_INLINE
        case core.ExternSharedAlloc(_):
            return InlineKind.NO_INLINE
        case core.TensorAlloc(_, _):
            return InlineKind.NO_INLINE
        case core.SharedAlloc(_):
            return InlineKind.NO_INLINE
        case core.BinOpExpr(_, _, _):
            return InlineKind.PURE
        case core.UnOpExpr(_, _):
            return InlineKind.PURE
        case core.PrimCastExpr(_, _):
            return InlineKind.PURE
        case core.PtrCastExpr(_, _, _):
            return InlineKind.PURE
        case core.PtrOffsetExpr(_, _):
            return InlineKind.PURE
        case core.PtrReadExpr(_):
            return InlineKind.READ
        case core.PtrWriteExpr(_, _):
            return InlineKind.NO_INLINE
        case core.RetExpr(_, _):
            return InlineKind.NO_INLINE
        case core.IfExpr(_, _, _):
            return InlineKind.NO_INLINE
        case core.ForExpr(_, _, _, _, _, _, _):
            return InlineKind.NO_INLINE
        case core.FuncVoidPtrExpr(_):
            return InlineKind.PURE
        case core.FuncCallExpr(_, _):
            return InlineKind.NO_INLINE
        case core.ExternVarExpr(_, _):
            return InlineKind.PURE
        case core.RawExpr(_, _):
            return InlineKind.NO_INLINE
        case core.RawStat(_):
            return InlineKind.NO_INLINE
        case core.RawAsmExpr(_, _, _, _, _):
            return InlineKind.NO_INLINE
        case _:
            raise ValueError("Unexpected expression {!r}".format(type(expr)))


ControlEpoch: TypeAlias = int
MemoryEpoch: TypeAlias = int


@dataclass(frozen=True)
class EpochEffects:
    new_control_epoch: bool = False
    new_memory_epoch: bool = False


trivial = EpochEffects()
all_trivial = (trivial, trivial)


def get_expr_effects(expr: core.Expr) -> tuple[EpochEffects, EpochEffects]:
    match expr:
        case core.NullExpr(_, _):
            return all_trivial
        case core.IntLit(_, _):
            return all_trivial
        case core.BoolLit(_):
            return all_trivial
        case core.FloatLit(_, _):
            return all_trivial
        case core.StackAlloc(_, _):
            return all_trivial
        case core.ExternSharedAlloc(_):
            return all_trivial
        case core.TensorAlloc(_, _):
            return all_trivial
        case core.SharedAlloc(_):
            return all_trivial
        case core.BinOpExpr(_, _, _):
            return all_trivial
        case core.UnOpExpr(_, _):
            return all_trivial
        case core.PrimCastExpr(_, _):
            return all_trivial
        case core.PtrCastExpr(_, _, _):
            return all_trivial
        case core.PtrOffsetExpr(_, _):
            return all_trivial
        case core.PtrReadExpr(_):
            return all_trivial
        case core.PtrWriteExpr(_, _):
            return (trivial, EpochEffects(new_memory_epoch=True))
        case core.RetExpr(_, _):
            return (trivial, EpochEffects(new_control_epoch=True))
        case core.IfExpr(_, _, _):
            return (trivial, EpochEffects(new_control_epoch=True))
        case core.ForExpr(_, _, _, _, _, _, _):
            return (
                EpochEffects(new_memory_epoch=True),
                EpochEffects(new_control_epoch=True),
            )
        case core.FuncVoidPtrExpr(_):
            return all_trivial
        case core.ExternVarExpr(_, _):
            return all_trivial
        case core.RawExpr(_, _):
            return (
                EpochEffects(new_control_epoch=True, new_memory_epoch=True),
                trivial,
            )
        case core.RawStat(_):
            return (
                EpochEffects(new_control_epoch=True, new_memory_epoch=True),
                trivial,
            )
        case core.RawAsmExpr(_, _, _, _, _):
            return (
                trivial,
                EpochEffects(new_control_epoch=True, new_memory_epoch=True),
            )
        case core.FuncCallExpr(_, _):
            return (
                EpochEffects(new_control_epoch=True, new_memory_epoch=True),
                trivial,
            )
        case _:
            raise ValueError("Unexpected expression {!r}".format(type(expr)))


@dataclass(frozen=True)
class Operand:
    var_id: core.VarId
    allow_inline: bool = True


def get_operands_for_inline(expr: core.Expr) -> list[Operand]:
    match expr:
        case core.NullExpr(_, _):
            return []
        case core.IntLit(_, _):
            return []
        case core.BoolLit(_):
            return []
        case core.FloatLit(_, _):
            return []
        case core.StackAlloc(_, _):
            return []
        case core.ExternSharedAlloc(_):
            return []
        case core.TensorAlloc(_, _):
            return []
        case core.SharedAlloc(_):
            return []
        case core.BinOpExpr(op, lhs, rhs):
            if op in {core.BinOp.LOG_AND, core.BinOp.LOG_OR}:
                return [
                    Operand(lhs, allow_inline=False),
                    Operand(rhs, allow_inline=False),
                ]
            else:
                return [Operand(lhs), Operand(rhs)]
        case core.UnOpExpr(_, operand):
            return [Operand(operand)]
        case core.PrimCastExpr(value, _):
            return [Operand(value)]
        case core.PtrCastExpr(value, _, _):
            return [Operand(value)]
        case core.PtrOffsetExpr(ptr, index):
            return [Operand(ptr), Operand(index)]
        case core.PtrReadExpr(ptr):
            return [Operand(ptr)]
        case core.PtrWriteExpr(ptr, value):
            return [Operand(ptr), Operand(value)]
        case core.RetExpr(value, _):
            if value is not None:
                return [Operand(value)]
            return []
        case core.IfExpr(cond, _, _):
            return [Operand(cond)]
        case core.ForExpr(_, _, lo, hi, step, _, _):
            return [Operand(lo), Operand(hi), Operand(step)]
        case core.FuncVoidPtrExpr(_):
            return []
        case core.ExternVarExpr(_, _):
            return []
        case core.FuncCallExpr(_, args):
            return [Operand(arg, allow_inline=False) for arg in args]
        case core.RawExpr(parts, _):
            return [
                Operand(part, allow_inline=False)
                for part in parts
                if isinstance(part, core.VarId)
            ]
        case core.RawStat(parts):
            return [
                Operand(part, allow_inline=False)
                for part in parts
                if isinstance(part, core.VarId)
            ]
        case core.RawAsmExpr(_, _, in_, _, _):
            return [Operand(var.var) for var in in_]
        case _:
            raise ValueError("Unexpected expression")


def mark_inline_exprs(body: core.Body) -> set[core.VarId]:
    # First, just (optimistically) mark expressions as inline if they:
    # 1. Are intrinsically inline-able (i.e. they don't have InlineKind.NO_INLINE)
    # 2. Are used in exactly one place

    debug = False

    states: dict[core.VarId, InlineState] = dict()

    def visit_operands(operands):
        for operand in operands:
            if operand.var_id in states:
                if operand.allow_inline:
                    match states[operand.var_id]:
                        case InlineState.INLINE_UNCLAIMED:
                            states[operand.var_id] = InlineState.INLINE_CLAIMED
                            if debug:
                                print(
                                    f"Marking {get_var_repr_util(operand.var_id, body)} unclaimed"
                                )
                        case InlineState.INLINE_CLAIMED:
                            states[operand.var_id] = InlineState.NO_INLINE
                            if debug:
                                print(
                                    f"{get_var_repr_util(operand.var_id, body)} claimed"
                                )
                        case InlineState.NO_INLINE:
                            if debug:
                                print(
                                    f"{get_var_repr_util(operand.var_id, body)} already marked as not inline"
                                )
                            pass
                        case _:
                            raise ValueError("Unexpected inline state")
                else:
                    states[operand.var_id] = InlineState.NO_INLINE

    for block in body.blocks:
        for var_ids, expr in block.instrs:
            # Only consider single-value expressions for inlining
            if len(var_ids) == 1:
                var_id = var_ids[0]
                match inline_kind(expr):
                    case InlineKind.PURE:
                        states[var_id] = InlineState.INLINE_UNCLAIMED
                    case InlineKind.READ:
                        states[var_id] = InlineState.INLINE_UNCLAIMED
                    case InlineKind.NO_INLINE:
                        states[var_id] = InlineState.NO_INLINE
                    case _:
                        raise ValueError("Unexpected inline kind")

                if debug:
                    print(
                        f"expr {expr} var {get_var_repr_util(var_id, body)} state is {states[var_id]}"
                    )

    for block in body.blocks:
        for var_ids, expr in block.instrs:
            visit_operands(get_operands_for_inline(expr))
        if block.ret is not None:
            visit_operands([Operand(block.ret)])

    to_inline = {
        var_id
        for var_id, state in states.items()
        if state in [InlineState.INLINE_UNCLAIMED, InlineState.INLINE_CLAIMED]
        # if state == InlineState.INLINE_CLAIMED
    }

    # Next, jointly:
    # 1. Compute control and memory epochs for each expression
    # 2. Disable inlining for expressions on the basis of their epochs

    control_epoch: ControlEpoch = 0
    memory_epoch: MemoryEpoch = 0

    control_epochs: dict[core.VarId, ControlEpoch] = dict()
    memory_epochs: dict[core.VarId, MemoryEpoch] = dict()

    for block in body.blocks:
        control_epoch += 1
        memory_epoch += 1
        for var_ids, expr in block.instrs:
            pre_effects, post_effects = get_expr_effects(expr)
            if pre_effects.new_control_epoch:
                control_epoch += 1
            if pre_effects.new_memory_epoch:
                memory_epoch += 1

            operands = get_operands_for_inline(expr)
            for operand in operands:
                if operand.var_id in to_inline and (
                    (
                        operand.var_id in control_epochs
                        and control_epochs[operand.var_id] != control_epoch
                    )
                    or (
                        operand.var_id in memory_epochs
                        and memory_epochs[operand.var_id] != memory_epoch
                    )
                ):
                    if debug:
                        print(
                            f"Removing {get_var_repr_util(operand.var_id, body)} from inlining"
                        )
                    to_inline.remove(operand.var_id)

            contains_inline_read = any(
                operand.var_id in to_inline and operand.var_id in memory_epochs
                for operand in operands
            )

            # Track epochs for all values in multi-value expressions
            for var_id in var_ids:
                control_epochs[var_id] = control_epoch
                if contains_inline_read or inline_kind(expr) == InlineKind.READ:
                    memory_epochs[var_id] = memory_epoch

            if post_effects.new_control_epoch:
                control_epoch += 1
            if post_effects.new_memory_epoch:
                memory_epoch += 1
    # debug print all inline unclaimed vars
    if debug:
        print("Inline unclaimed vars:")
        for var_id, state in states.items():
            if state == InlineState.INLINE_UNCLAIMED:
                print(f"\t{get_var_repr_util(var_id, body)}")

    return to_inline


prim_types = {
    core.Prim.BOOL: "bool",
    core.Prim.I8: "int8_t",
    core.Prim.I16: "int16_t",
    core.Prim.I32: "int32_t",
    core.Prim.I64: "int64_t",
    core.Prim.I2: "int2",
    core.Prim.I4: "int4",
    core.Prim.U8: "uint8_t",
    core.Prim.U16: "uint16_t",
    core.Prim.U32: "uint32_t",
    core.Prim.U64: "uint64_t",
    core.Prim.BF16: "__nv_bfloat16",
    core.Prim.BF162: "__nv_bfloat162",
    core.Prim.F16: "half",
    core.Prim.F32: "float",
    core.Prim.F322: "float2",
    core.Prim.F64: "double",
}

tensor_types = {
    core.Prim.BOOL: "torch::kBool",
    core.Prim.I8: "torch::kInt8",
    core.Prim.I16: "torch::kInt16",
    core.Prim.I32: "torch::kInt32",
    core.Prim.I64: "torch::kInt64",
    core.Prim.U8: "torch::kUInt8",
    core.Prim.U16: "torch::kUInt16",
    core.Prim.U32: "torch::kUInt32",
    core.Prim.U64: "torch::kUInt64",
    core.Prim.BF16: "torch::kBFloat16",
    core.Prim.F16: "torch::kHalf",
    core.Prim.F32: "torch::kFloat",
    core.Prim.F64: "torch::kDouble",
}


def gen_tensor_prim_type(ty_id: core.TypeId) -> codegen.Type:
    match core.types[ty_id]:
        case core.PrimType(prim):
            return codegen.PrimType(tensor_types[prim])
        case _:
            raise ValueError("Expected a primitive type")


def gen_type(ty_id: core.TypeId) -> codegen.Type:
    match core.types[ty_id]:
        case core.PrimType(prim):
            return codegen.PrimType(prim_types[prim])
        case core.CustomPrim(name):
            return codegen.PrimType(name)
        case core.PtrType(mut, elem):
            elem_gen: codegen.Type
            if elem is None:
                elem_gen = codegen.PrimType("void")
            else:
                elem_gen = gen_type(elem)
            mut_gen: codegen.Mutability
            if mut == core.Mutability.CONST:
                mut_gen = codegen.Mutability.CONST
            elif mut == core.Mutability.VOLATILE:
                mut_gen = codegen.Mutability.VOLATILE
            else:
                mut_gen = codegen.Mutability.MUT
            return codegen.PtrType(mut_gen, elem_gen)
        case core.TensorType(mut, elem):
            elem_gen = gen_tensor_prim_type(elem)
            mut_gen: codegen.Mutability
            if mut == core.Mutability.CONST:
                mut_gen = codegen.Mutability.CONST
            else:
                mut_gen = codegen.Mutability.MUT
            return codegen.TensorType(mut_gen, elem_gen)
        case _:
            raise ValueError("Unexpected type")


class CodegenExpr(ABC):
    pass


@dataclass(frozen=True)
class CodegenAtomicExpr(CodegenExpr):
    expr: codegen.Expr


@dataclass(frozen=True)
class CodegenAddrOfExpr(CodegenExpr):
    expr: codegen.Expr


@dataclass(frozen=True)
class CodegenAddrOfArrayExpr(CodegenExpr):
    expr: codegen.Expr


def get_expr(cg_expr: CodegenExpr) -> codegen.Expr:
    match cg_expr:
        case CodegenAtomicExpr(expr):
            return expr
        case CodegenAddrOfExpr(expr):
            return codegen.UnOpExpr(codegen.UnOp.ADDR_OF, expr)
        case CodegenAddrOfArrayExpr(expr):
            return codegen.UnOpExpr(
                codegen.UnOp.ADDR_OF, codegen.IndexExpr(expr, codegen.LitExpr("0"))
            )
        case _:
            raise ValueError("Unexpected codegen expression")


def make_deref_expr(cg_expr: CodegenExpr) -> codegen.Expr:
    match cg_expr:
        case CodegenAtomicExpr(expr):
            return codegen.UnOpExpr(codegen.UnOp.DEREF, expr)
        case CodegenAddrOfExpr(expr):
            return expr
        case CodegenAddrOfArrayExpr(expr):
            return codegen.IndexExpr(expr, codegen.LitExpr("0"))
        case _:
            raise ValueError("Unexpected codegen expression")


def make_offset_expr(cg_expr: CodegenExpr, offset: codegen.Expr) -> CodegenExpr:
    match cg_expr:
        case CodegenAtomicExpr(_) | CodegenAddrOfExpr(_):
            return CodegenAddrOfExpr(codegen.IndexExpr(get_expr(cg_expr), offset))
        case CodegenAddrOfArrayExpr(expr):
            return CodegenAddrOfExpr(codegen.IndexExpr(expr, offset))
        case _:
            raise ValueError("Unexpected codegen expression")


codegen_binops = {
    core.BinOp.ADD: codegen.BinOp.ADD,
    core.BinOp.SUB: codegen.BinOp.SUB,
    core.BinOp.MUL: codegen.BinOp.MUL,
    core.BinOp.DIV: codegen.BinOp.DIV,
    core.BinOp.MOD: codegen.BinOp.MOD,
    core.BinOp.EQ: codegen.BinOp.EQ,
    core.BinOp.NE: codegen.BinOp.NE,
    core.BinOp.LT: codegen.BinOp.LT,
    core.BinOp.LE: codegen.BinOp.LE,
    core.BinOp.GT: codegen.BinOp.GT,
    core.BinOp.GE: codegen.BinOp.GE,
    core.BinOp.BIT_AND: codegen.BinOp.BIT_AND,
    core.BinOp.BIT_OR: codegen.BinOp.BIT_OR,
    core.BinOp.BIT_XOR: codegen.BinOp.BIT_XOR,
    core.BinOp.BIT_LSHIFT: codegen.BinOp.BIT_LSHIFT,
    core.BinOp.BIT_RSHIFT: codegen.BinOp.BIT_RSHIFT,
    core.BinOp.LOG_AND: codegen.BinOp.LOG_AND,
    core.BinOp.LOG_OR: codegen.BinOp.LOG_OR,
}

codegen_unops = {
    core.UnOp.NEG: codegen.UnOp.NEG,
    core.UnOp.NOT: codegen.UnOp.NOT,
    core.UnOp.BIT_NOT: codegen.UnOp.BIT_NOT,
}


def prefix_by_type(
    ty_id: core.TypeId,
) -> str:
    match core.types[ty_id]:
        case core.PrimType(prim):
            if prim in core.prims_int:
                return "i"
            elif prim in core.prims_float:
                return "f"
            else:
                assert prim == core.Prim.BOOL
                return "b"
        case core.PtrType(_, _):
            return "p"
        case _:
            raise ValueError("Unexpected type")


class BlockDestination(ABC):
    pass


@dataclass(frozen=True)
class BlockDestinationVar(BlockDestination):
    var: str


@dataclass(frozen=True)
class BlockDestinationRet(BlockDestination):
    pass


def gen_body(
    func_names: dict[core.FuncId, tuple[tuple[str, ...], str]],
    name_gen: NameGenerator,
    body_id: core.FuncId,
    body: core.Body,
) -> codegen.FuncDef:
    to_inline = mark_inline_exprs(body)

    exprs: dict[core.VarId, CodegenExpr] = dict()

    def gen_expr_inline(expr: core.Expr) -> Optional[CodegenExpr]:
        match expr:
            case core.NullExpr(mut, elem_ty):
                return CodegenAtomicExpr(
                    codegen.CastExpr(
                        codegen.CastKind.STATIC,
                        codegen.LitExpr("nullptr"),
                        gen_type(core.types.get_id(core.PtrType(mut, elem_ty))),
                    )
                )
            case core.IntLit(value, prim):
                # TODO: portability?
                match prim:
                    case core.Prim.I8:
                        prefix = "int8_t{"
                        suffix = "}"
                    case core.Prim.I16:
                        prefix = "int16_t{"
                        suffix = "}"
                    case core.Prim.I32:
                        prefix = ""
                        suffix = ""
                    case core.Prim.I64:
                        prefix = ""
                        suffix = "LL"
                    case core.Prim.U8:
                        prefix = "uint8_t{"
                        suffix = "}"
                    case core.Prim.U16:
                        prefix = "uint16_t{"
                        suffix = "}"
                    case core.Prim.U32:
                        prefix = ""
                        suffix = "U"
                    case core.Prim.U64:
                        prefix = ""
                        suffix = "ULL"
                    case _:
                        raise ValueError("Unexpected primitive type")
                return CodegenAtomicExpr(codegen.LitExpr(f"{prefix}{value}{suffix}"))
            case core.BoolLit(value):
                return CodegenAtomicExpr(codegen.LitExpr("true" if value else "false"))
            case core.FloatLit(value, prim):
                match prim:
                    case core.Prim.BF16:
                        prefix = "__nv_bfloat16{"
                        suffix = "}"
                    case core.Prim.F16:
                        prefix = "half{"
                        suffix = "}"
                    case core.Prim.F32:
                        prefix = ""
                        suffix = "f"
                    case core.Prim.F64:
                        prefix = ""
                        suffix = ""
                    case _:
                        raise ValueError("Unexpected primitive type")
                return CodegenAtomicExpr(codegen.LitExpr(f"{prefix}{value}{suffix}"))
            case core.BinOpExpr(op, lhs, rhs):
                lhs_expr = get_expr(exprs[lhs])
                rhs_expr = get_expr(exprs[rhs])
                ty = core.types[body.var_types[lhs]]
                lax_associative: bool = False
                assert isinstance(ty, core.PrimType)
                if ty.prim in core.prims_int:
                    lax_associative = op in {
                        core.BinOp.ADD,
                        core.BinOp.MUL,
                        core.BinOp.BIT_AND,
                        core.BinOp.BIT_OR,
                        core.BinOp.BIT_XOR,
                    }
                return CodegenAtomicExpr(
                    codegen.BinOpExpr(
                        codegen_binops[op], lhs_expr, rhs_expr, lax_associative
                    )
                )
            case core.UnOpExpr(op, operand):
                operand_expr = get_expr(exprs[operand])
                return CodegenAtomicExpr(
                    codegen.UnOpExpr(codegen_unops[op], operand_expr)
                )
            case core.PrimCastExpr(value, prim):
                value_expr = get_expr(exprs[value])
                return CodegenAtomicExpr(
                    codegen.CastExpr(
                        codegen.CastKind.STATIC,
                        value_expr,
                        gen_type(core.types.get_id(core.PrimType(prim))),
                    )
                )
            case core.PtrCastExpr(value, mutability, elem_ty):
                value_expr = get_expr(exprs[value])
                return CodegenAtomicExpr(
                    codegen.CastExpr(
                        codegen.CastKind.REINTERPRET,
                        value_expr,
                        gen_type(core.types.get_id(core.PtrType(mutability, elem_ty))),
                    )
                )
            case core.PtrOffsetExpr(ptr, offset):
                ptr_cg_expr = exprs[ptr]
                offset_expr = get_expr(exprs[offset])
                return make_offset_expr(ptr_cg_expr, offset_expr)
            case core.PtrReadExpr(ptr):
                ptr_cg_expr = exprs[ptr]
                return CodegenAtomicExpr(make_deref_expr(ptr_cg_expr))
            case core.FuncVoidPtrExpr(func):
                namespaces, func_name = func_names[func]
                func_name_qual = "::".join(namespaces + (func_name,))
                return CodegenAtomicExpr(
                    codegen.CastExpr(
                        codegen.CastKind.REINTERPRET,
                        codegen.UnOpExpr(
                            codegen.UnOp.ADDR_OF, codegen.VarExpr(func_name_qual)
                        ),
                        codegen.PtrType(
                            codegen.Mutability.CONST, codegen.PrimType("void")
                        ),
                    )
                )
            case core.ExternVarExpr(name, _):
                return CodegenAtomicExpr(codegen.VarExpr(name))
            case _:
                return None

    custom_name_count: defaultdict[str, int] = defaultdict(int)
    for name in body.var_names.values():
        custom_name_count[name] += 1

    def fresh_name(var_id: core.VarId) -> str:
        custom_name = body.var_names.get(var_id)
        if custom_name is not None:
            prefix = custom_name
            force_suffix = custom_name_count[custom_name] > 1
        else:
            prefix = prefix_by_type(body.var_types[var_id])
            force_suffix = True
        return name_gen.fresh(prefix, "v", force_suffix)

    def gen_expr(
        block_stat_list: list[codegen.Stat],
        var_ids: tuple[core.VarId, ...],
        expr: core.Expr,
    ) -> None:
        expr_inline = gen_expr_inline(expr)
        if expr_inline is not None:
            assert len(var_ids) == 1
            var_id = var_ids[0]
            if var_id in to_inline:
                exprs[var_id] = expr_inline
            else:
                var_name = fresh_name(var_id)
                block_stat_list.append(
                    codegen.DeclStat(
                        gen_type(body.var_types[var_id]),
                        var_name,
                        get_expr(expr_inline),
                    )
                )
                exprs[var_id] = CodegenAtomicExpr(codegen.VarExpr(var_name))
            return

        match expr:
            case core.StackAlloc(ty, count):
                assert len(var_ids) == 1
                var_id = var_ids[0]
                var_name = fresh_name(var_id)
                if count == 1:
                    block_stat_list.append(
                        codegen.DeclStat(gen_type(ty), var_name, None)
                    )
                    exprs[var_id] = CodegenAddrOfExpr(codegen.VarExpr(var_name))
                else:
                    block_stat_list.append(
                        codegen.DeclArrayStat(
                            gen_type(ty), var_name, codegen.LitExpr(str(count))
                        )
                    )
                    exprs[var_id] = CodegenAddrOfArrayExpr(codegen.VarExpr(var_name))
            case core.TensorAlloc(ty, count):
                assert len(var_ids) == 1
                var_id = var_ids[0]
                var_name = fresh_name(var_id)
                block_stat_list.append(
                    codegen.DeclTensorStat(
                        gen_tensor_prim_type(ty), var_name, codegen.LitExpr(str(count))
                    )
                )
                # TODO: double check
                exprs[var_id] = CodegenAtomicExpr(codegen.VarExpr(var_name))
            case core.SharedAlloc(ty, count):
                assert len(var_ids) == 1
                var_id = var_ids[0]
                var_name = fresh_name(var_id)
                if count == 1:
                    block_stat_list.append(
                        codegen.DeclSharedStat(gen_type(ty), var_name)
                    )
                    exprs[var_id] = CodegenAddrOfExpr(codegen.VarExpr(var_name))
                else:
                    block_stat_list.append(
                        codegen.DeclArraySharedStat(
                            gen_type(ty), var_name, codegen.LitExpr(str(count))
                        )
                    )
                    exprs[var_id] = CodegenAddrOfArrayExpr(codegen.VarExpr(var_name))
            case core.ExternSharedAlloc(ty):
                assert len(var_ids) == 1
                var_id = var_ids[0]
                var_name = fresh_name(var_id)
                block_stat_list.append(
                    codegen.DeclExternSharedStat(gen_type(ty), var_name)
                )
                exprs[var_id] = CodegenAtomicExpr(codegen.VarExpr(var_name))
            case core.PtrWriteExpr(ptr, value):
                assert not var_ids  # Empty tuple for no return values
                ptr_cg_expr = exprs[ptr]
                value_expr = get_expr(exprs[value])
                block_stat_list.append(
                    codegen.ExprStat(
                        codegen.BinOpExpr(
                            codegen.BinOp.ASSIGN,
                            make_deref_expr(ptr_cg_expr),
                            value_expr,
                        )
                    )
                )
            case core.RetExpr(value, never_ty):
                if value is not None:
                    value_expr = get_expr(exprs[value])
                    block_stat_list.append(codegen.RetStat(value_expr))
                else:
                    block_stat_list.append(codegen.RetStat(None))
                if never_ty is not None:
                    assert len(var_ids) == 1
                    var_id = var_ids[0]
                    var_name = fresh_name(var_id)
                    block_stat_list.append(
                        codegen.DeclStat(gen_type(never_ty), var_name, None)
                    )
                    exprs[var_id] = CodegenAtomicExpr(codegen.VarExpr(var_name))
            case core.IfExpr(cond, then_block_id, else_block_id):
                if var_ids:  # If there are return values
                    assert len(var_ids) == 1  # IfExpr still only returns one value
                    var_id = var_ids[0]
                    if_var_name = fresh_name(var_id)
                    block_stat_list.append(
                        codegen.DeclStat(
                            gen_type(body.var_types[var_id]), if_var_name, None
                        )
                    )
                    exprs[var_id] = CodegenAtomicExpr(codegen.VarExpr(if_var_name))
                    if_block_dst = BlockDestinationVar(if_var_name)
                else:
                    if_var_name = None
                    if_block_dst = None
                cond_expr = get_expr(exprs[cond])
                then_block = codegen.BlockStat(gen_block(then_block_id, if_block_dst))
                if else_block_id is not None:
                    else_block = codegen.BlockStat(
                        gen_block(else_block_id, if_block_dst)
                    )
                else:
                    else_block = None
                block_stat_list.append(
                    codegen.IfStat(cond_expr, then_block, else_block)
                )
            case core.ForExpr(var_ty, loop_var, lo, hi, step, body_block_id, unroll):
                assert not var_ids  # ForExpr doesn't return values
                var_name = fresh_name(loop_var)
                exprs[loop_var] = CodegenAtomicExpr(codegen.VarExpr(var_name))
                init_expr = get_expr(exprs[lo])
                cond_expr = codegen.BinOpExpr(
                    codegen.BinOp.LT, codegen.VarExpr(var_name), get_expr(exprs[hi])
                )
                step_expr = codegen.BinOpExpr(
                    codegen.BinOp.ASSIGN_ADD,
                    codegen.VarExpr(var_name),
                    get_expr(exprs[step]),
                )
                loop_block = codegen.BlockStat(gen_block(body_block_id, None))
                block_stat_list.append(
                    codegen.ForStat(
                        gen_type(var_ty),
                        var_name,
                        init_expr,
                        cond_expr,
                        step_expr,
                        loop_block,
                        unroll,
                    )
                )
            case core.RawExpr(parts, _):
                rendered_parts = []
                for part in parts:
                    if isinstance(part, str):
                        rendered_parts.append(part)
                    else:
                        assert isinstance(part, core.VarId)
                        rendered_parts.append(
                            codegen.gen_expr(
                                get_expr(exprs[part]), conservative_precedence=True
                            )
                        )
                code = "".join(rendered_parts)
                if var_ids:  # If there are return values
                    assert len(var_ids) == 1  # RawExpr still only returns one value
                    var_id = var_ids[0]
                    var_name = fresh_name(var_id)
                    block_stat_list.append(
                        codegen.DeclStat(
                            gen_type(body.var_types[var_id]),
                            var_name,
                            codegen.RawExpr(code),
                        )
                    )
                    exprs[var_id] = CodegenAtomicExpr(codegen.VarExpr(var_name))
                else:
                    block_stat_list.append(codegen.ExprStat(codegen.RawExpr(code)))
            case core.RawStat(parts):
                assert not var_ids  # RawStat doesn't return values
                rendered_parts = []
                for part in parts:
                    if isinstance(part, str):
                        rendered_parts.append(part)
                    else:
                        assert isinstance(part, core.VarId)
                        rendered_parts.append(
                            codegen.gen_expr(
                                get_expr(exprs[part]), conservative_precedence=True
                            )
                        )
                code = "".join(rendered_parts)
                block_stat_list.append(codegen.RawStat(code))
            case core.RawAsmExpr(src, out, in_, volatile, memory_clobber):
                assert len(var_ids) == len(out)
                out_operands: list[tuple[str, codegen.Expr]] = []
                for out_info, var_id in zip(out, var_ids):
                    out_name = fresh_name(var_id)
                    asm_modifier = out_info.modifier + out_info.type_constraint
                    block_stat_list.append(
                        codegen.DeclStat(gen_type(out_info.ty), out_name, None)
                    )
                    exprs[var_id] = CodegenAtomicExpr(codegen.VarExpr(out_name))
                    out_operands.append((asm_modifier, codegen.VarExpr(out_name)))
                in_operands: list[tuple[str, codegen.Expr]] = []
                for in_info in in_:
                    in_operands.append(
                        (in_info.type_constraint, get_expr(exprs[in_info.var]))
                    )
                clobbers: list[str] = []
                if memory_clobber:
                    clobbers.append("memory")
                block_stat_list.append(
                    codegen.RawAsmStat(
                        src, out_operands, in_operands, volatile, clobbers
                    )
                )
            case core.FuncCallExpr(func, args):
                # should return an ExprStat or DeclStat
                # var_ids it the return type
                namespaces, func_name = func_names[func]
                func_name_qual = "::".join(namespaces + (func_name,))

                # Generate arguments expressions
                arg_exprs = [get_expr(exprs[arg]) for arg in args]

                # Create function call expression
                func_call = codegen.RawExpr(
                    f"{func_name_qual}({', '.join(codegen.gen_expr(arg, conservative_precedence=True) for arg in arg_exprs)})"
                )

                if (
                    var_ids and body.var_types[var_ids[0]] is not None
                ):  # If there are return values
                    assert len(var_ids) == 1  # FuncCallExpr returns only one value
                    var_id = var_ids[0]
                    var_name = fresh_name(var_id)
                    block_stat_list.append(
                        codegen.DeclStat(
                            gen_type(body.var_types[var_id]),
                            var_name,
                            func_call,
                        )
                    )
                    exprs[var_id] = CodegenAtomicExpr(codegen.VarExpr(var_name))
                else:
                    # Function call with no return value
                    block_stat_list.append(codegen.ExprStat(func_call))
            case _:
                raise ValueError("Unexpected expression {!r}".format(type(expr)))

    def gen_block(
        block_id: core.BlockId, dst: Optional[BlockDestination]
    ) -> list[codegen.Stat]:

        debug = False
        result: list[codegen.Stat] = []
        block = body.blocks[block_id]
        for var_ids, expr in block.instrs:
            var_dbg = []
            for var_id in var_ids:
                inline_var = var_id in to_inline
                var_dbg.append(
                    (
                        (f"{body.var_names[var_id]}_{var_id}_", inline_var)
                        if var_id in body.var_names
                        else (f"_{var_id}_", inline_var)
                    )
                )
            if debug:
                print(
                    block_id,
                    block.role,
                    expr,
                    var_dbg,
                )
            gen_expr(result, var_ids, expr)
        if block.ret is not None:
            assert dst is not None
            match dst:
                case BlockDestinationVar(dst_var):
                    result.append(
                        codegen.ExprStat(
                            codegen.BinOpExpr(
                                codegen.BinOp.ASSIGN,
                                codegen.VarExpr(dst_var),
                                get_expr(exprs[block.ret]),
                            )
                        )
                    )
                case BlockDestinationRet():
                    result.append(codegen.RetStat(get_expr(exprs[block.ret])))
                case _:
                    raise ValueError("Unexpected block destination")
        return result

    arg_names = [fresh_name(arg_id) for arg_id, _ in body.root_args]
    for arg_id, _ in body.root_args:
        exprs[arg_id] = CodegenAtomicExpr(codegen.VarExpr(arg_names[arg_id]))

    root_stats = gen_block(body.root, BlockDestinationRet())

    attrs: list[str] = []
    for attr in body.raw_attrs:
        attrs.append(attr)
    match body.kind:
        case core.FuncKindKernel():
            attrs.append("__global__")
        case core.FuncKindNormal(
            host=is_host, device=is_device, force_inline=is_force_inline
        ):
            if is_host:
                attrs.append("__host__")
            if is_device:
                attrs.append("__device__")
            if is_force_inline:
                attrs.append("__forceinline__")
        case _:
            raise ValueError("Unexpected function kind")

    params = [
        (arg_name, gen_type(arg_ty))
        for arg_name, (_, arg_ty) in zip(arg_names, body.root_args)
    ]

    namespaces, func_name = func_names[body_id]

    return codegen.FuncDef(
        namespaces=namespaces,
        attrs=attrs,
        ret_ty=(
            gen_type(body.root_ret_ty)
            if body.root_ret_ty is not None
            else codegen.PrimType("void")
        ),
        name=func_name,
        params=params,
        body=codegen.BlockStat(root_stats),
    )


def render(
    entry_points: list[tuple[core.FuncId, Optional[str]]],
    headers: list[str] = [],
    bind=False,
    bind_name: Optional[str] = None,
) -> str:
    # Extract just the func IDs for dependency collection
    func_ids = collect_func_deps([func_id for func_id, _ in entry_points])

    name_gen, func_names = gen_func_names(
        func_ids, {func_id: name for func_id, name in entry_points if name is not None}
    )
    func_defs = [
        gen_body(func_names, name_gen.clone(), func_id, core.funcs[func_id])
        for func_id in sorted(func_ids)  # Sort for deterministic output
    ]

    # Generate the program
    program: list[codegen.Decl] = []
    header_str = "\n".join([f"#include <{header}>" for header in headers])
    # Only emit headers block if non-empty to avoid leading blank lines
    if header_str:
        program.append(codegen.RawDecl(header_str))
    program.append(codegen.RawDecl("// prototypes"))
    for func_def in func_defs:
        program.append(
            codegen.FuncDecl(
                namespaces=func_def.namespaces,
                attrs=func_def.attrs,
                name=func_def.name,
                ret_ty=func_def.ret_ty,
                params=func_def.params,
            )
        )
    program.append(codegen.RawDecl("// definitions"))
    program.extend(func_defs)
    if bind:
        assert bind_name is not None
        bind_str = f"""
        PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){{
            m.def(\"{bind_name}\", &{func_names[entry_points[0][0]][1]}, \"\");
        }}
        """
        program.append(codegen.RawDecl(bind_str))
    else:
        assert bind_name is None
    return codegen.gen_program(codegen.Program(program))
