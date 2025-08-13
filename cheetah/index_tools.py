from dataclasses import dataclass
from typing import TypeAlias, Optional, Literal, Protocol, TypeVar, Any, overload
from enum import StrEnum
import enum
from collections import deque, defaultdict
from fractions import Fraction
from contextlib import contextmanager
import warnings
from copy import deepcopy

import cheetah.api as ch
from cheetah.api import ty


@dataclass(frozen=True)
class DimName:
    """A handle representing a named dimension within a specific Dims object."""

    _id: int
    _dims: "Dims"  # Using string to handle forward reference
    _name: Optional[str] = None

    def __deepcopy__(self, memo):
        return self

    def __str__(self) -> str:
        if self._name is not None:
            return self._name
        else:
            return f"<dim {self._id}>"

    def __repr__(self) -> str:
        if self._name is not None:
            return f"DimName(id={self._id}, name={self._name})"
        else:
            return f"DimName(id={self._id})"


@dataclass(frozen=True)
class Scope:
    _id: int
    _dims: "Dims"


def _set_expr_name(expr: ch.Expr, name: Optional[str]) -> None:
    if name is not None:
        ch.set_name(name, expr)


# integer DimSpecs represent stride
# cannot be be used to find information about other DimSpecs
DimSpec: TypeAlias = DimName | int
Equation: TypeAlias = tuple[tuple[DimSpec, ...], tuple[DimSpec, ...]]


@dataclass
class _SolverEquation:
    """
    Represents the equation `x_1^(m_1) * ... * x_n^(m_n) = k`.

    `unknowns` holds the `x_i` and their exponents, while `known` holds `k`.
    """

    unknowns: dict[DimName, int]
    known: Fraction

    def __init__(self, lhs: tuple[DimSpec, ...], rhs: tuple[DimSpec, ...]):
        self.unknowns = dict()
        self.known = Fraction(1)
        for term in lhs:
            if isinstance(term, int):
                self.known /= term
            else:
                self.unknowns[term] = self.unknowns.get(term, 0) + 1
        for term in rhs:
            if isinstance(term, int):
                self.known *= term
            else:
                self.unknowns[term] = self.unknowns.get(term, 0) - 1
        for var in list(self.unknowns.keys()):
            if self.unknowns[var] == 0:
                del self.unknowns[var]


class DimsError(Exception):
    pass


def _render_term(term: DimSpec) -> str:
    if isinstance(term, DimName):
        return "size(" + str(term) + ")"
    else:
        return str(term)


def _render_eq(eq: Equation) -> str:
    lhs, rhs = eq
    return (
        " * ".join(map(_render_term, lhs)) + " = " + " * ".join(map(_render_term, rhs))
    )


def _subst_eq(eq: Equation, values: dict[DimName, int]) -> Equation:
    lhs, rhs = eq
    new_lhs = tuple(
        values.get(term, term) if isinstance(term, DimName) else term for term in lhs
    )
    new_rhs = tuple(
        values.get(term, term) if isinstance(term, DimName) else term for term in rhs
    )
    return new_lhs, new_rhs


def _render_index_term(term: DimSpec) -> str:
    if isinstance(term, DimName):
        return str(term)
    else:
        return "..."


def _render_index_eq(eq: Equation) -> str:
    lhs, rhs = eq
    return "linearize({}) = linearize({})".format(
        ", ".join(map(_render_index_term, lhs)),
        ", ".join(map(_render_index_term, rhs)),
    )


# exact integer root, without floating point imprecision
def int_root(n: int, r: int) -> Optional[int]:
    if r == 1:
        return n
    lo = 0
    hi = n + 1
    while lo < hi:
        mid = (lo + hi) // 2
        if mid**r == n:
            return mid
        elif mid**r < n:
            lo = mid + 1
        else:
            hi = mid
    return None


def _decompose_groups(
    values: dict[DimName, int], eqs: list[Equation]
) -> list[Equation]:
    """
    For each equation, check if it can be cleanly split into multiple parts.
    TODO: for more powerful solvers, we will perform more types of equation processing
    values is dict that maps DimName to sizes
    eqs is a list of all equations in the scope.
    """
    grouped_eqs: list[Equation] = []
    for eq in eqs:
        # get all available size information for eq
        lhs_values, rhs_values = _subst_eq(eq, values)
        lhs, rhs = eq
        # prune DimSpecs that are either 1 or DimNames of size 1
        lhs = tuple(term for i, term in enumerate(lhs) if lhs_values[i] != 1)
        rhs = tuple(term for i, term in enumerate(rhs) if rhs_values[i] != 1)
        if len(lhs) == 0:
            assert len(rhs) == 0
            continue
        # similarly prune size information
        lhs_values = tuple(term for term in lhs_values if term != 1)
        rhs_values = tuple(term for term in rhs_values if term != 1)
        # iterate through equations
        total_lhs = 1
        total_rhs = 1
        prev_i = 0
        prev_j = 0
        i = 0
        j = 0
        for _ in range(len(lhs) + len(rhs) + 1):
            if total_lhs > 1 and total_lhs == total_rhs:
                assert i > prev_i
                assert j > prev_j
                grouped_eqs.append((lhs[prev_i:i], rhs[prev_j:j]))
                total_lhs = 1
                total_rhs = 1
                prev_i = i
                prev_j = j
            elif total_lhs < total_rhs:
                assert i < len(lhs)
                term_lhs = lhs_values[i]
                if isinstance(term_lhs, DimName):
                    raise DimsError(
                        f"Size of {lhs[i]} is unsolved, for eq {eq}. Check that you did not initialize Indices early."
                    )
                assert isinstance(
                    term_lhs, int
                ), f"Size of {lhs[i]} is {term_lhs}, expected int, got {type(term_lhs)}, for eq {eq}"
                total_lhs *= term_lhs
                i += 1
            else:
                assert j < len(rhs)
                term_rhs = rhs_values[j]
                if isinstance(term_rhs, DimName):
                    raise DimsError(
                        f"Size of {rhs[j]} is unsolved, for eq {eq}. Check that you did not initialize Indices early."
                    )
                assert isinstance(
                    term_rhs, int
                ), f"Size of {rhs[j]} is {term_rhs}, expected int, got {type(term_rhs)}, for eq {eq}"
                total_rhs *= term_rhs
                j += 1
        assert total_lhs == total_rhs == 1
        assert prev_i == i and prev_j == j
        assert i == len(lhs) and j == len(rhs)
    return grouped_eqs


def _is_index_seq_solved(
    indices_solved: dict[DimName, ch.Expr], seq: tuple[DimSpec, ...]
) -> bool:
    return all(isinstance(term, DimName) and term in indices_solved for term in seq)


def _is_index_seq_saturated(
    indices_solved: dict[DimName, ch.Expr], seq: tuple[DimSpec, ...]
) -> bool:
    return all(isinstance(term, int) or term in indices_solved for term in seq)


@dataclass
class ScopeInfo:
    eqs: list[Equation]
    children: list[Scope]
    # used for debugging
    name: str
    full_name: str
    parent: Optional[Scope] = None

    def __repr__(self):
        return f"ScopeInfo(name={self.full_name})"


class Dims:
    root_scope: Scope
    scopes: dict[Scope, ScopeInfo]
    size_cache: Optional[dict[DimName, int]]
    _next_dim_id: int
    _next_scope_id: int
    curr_scope: Scope

    def __init__(self):
        self.root_scope = Scope(0, self)
        self.scopes = {
            self.root_scope: ScopeInfo(
                eqs=[], children=[], name="root", full_name="root"
            )
        }
        self.size_cache = None
        self._next_dim_id = 0
        self._next_scope_id = 1
        self.curr_scope = self.root_scope

    def _get_scope(self, scope: Scope) -> ScopeInfo:
        if scope._dims is not self:
            raise DimsError("Scope belongs to a different Dims object")
        return self.scopes[scope]

    def new_dim(self, *args: int | str) -> DimName:
        str_name = None
        size = None
        for arg in args:
            if isinstance(arg, str):
                if str_name is not None:
                    raise ValueError("Only one string argument allowed")
                str_name = arg
            elif isinstance(arg, int):
                if size is not None:
                    raise ValueError("Only one integer argument allowed")
                size = arg
            else:
                raise ValueError(f"Invalid argument: {arg}")
        dim = DimName(self._next_dim_id, self, str_name)
        self._next_dim_id += 1
        if size is not None:
            self.eq(dim, size)
        return dim

    def new_scope(self, name: Optional[str] = None) -> Scope:
        """Create a new child scope under the current scope.

        If no name is provided, a default base name "scope" is used and a
        unique suffix is added among siblings.
        """
        scope = Scope(self._next_scope_id, self)
        self._next_scope_id += 1
        found_unique_name = False
        name_counter = 0
        base_name = name if name is not None else "scope"
        while not found_unique_name:
            unique_name = f"{base_name}_{name_counter}"
            for sibling_scope in self.scopes[self.curr_scope].children:
                if self.scopes[sibling_scope].name == unique_name:
                    name_counter += 1
                    break
            else:
                found_unique_name = True
        self.scopes[scope] = ScopeInfo(
            eqs=[],
            children=[],
            name=unique_name,
            full_name=f"{self.scopes[self.curr_scope].full_name}.{unique_name}",
            parent=self.curr_scope,
        )
        self.scopes[self.curr_scope].children.append(scope)
        return scope

    @contextmanager
    def scope(self, scope: Scope):
        if scope._dims is not self:
            raise DimsError("Scope belongs to a different Dims object")
        if scope not in self.scopes[self.curr_scope].children:
            raise DimsError(
                "Scope {!r} is not a child of {!r}".format(
                    self.scopes[scope], self.scopes[self.curr_scope]
                )
            )
        prev_scope = self.curr_scope
        self.curr_scope = scope
        yield
        self.curr_scope = prev_scope

    def eq(
        self, lhs: tuple[DimSpec, ...] | DimSpec, rhs: tuple[DimSpec, ...] | DimSpec
    ):
        if isinstance(lhs, (DimName, int)):
            lhs = (lhs,)
        if isinstance(rhs, (DimName, int)):
            rhs = (rhs,)

        # Validate all DimNames belong to this Dims object
        for dim in (*lhs, *rhs):
            if isinstance(dim, DimName) and dim._dims is not self:
                raise DimsError(f"Dimension {dim} belongs to a different Dims object")

        self._get_scope(self.curr_scope).eqs.append((lhs, rhs))
        self.size_cache = None

    def eq_idempotent(
        self, lhs: tuple[DimSpec, ...] | DimSpec, rhs: tuple[DimSpec, ...] | DimSpec
    ):
        scope = self._get_scope(self.curr_scope)
        exists = False
        for eq in scope.eqs:
            if eq[0] == lhs and eq[1] == rhs:
                exists = True
                break
        if exists:
            return
        self.eq(lhs, rhs)

    # add new_dim with eq
    def new_dim_with_eq(self, name: str, rhs: tuple[DimSpec, ...] | DimSpec):
        dim = self.new_dim(name)
        self.eq(dim, rhs)
        return dim

    # TODO: This is not a complete solver.
    def _solve_sizes(self, debug: bool = False) -> dict[DimName, int]:
        if self.size_cache is not None:
            return self.size_cache

        # Track which scope each equation came from
        raw_eqs_with_scope = []
        for scope, scope_info in self.scopes.items():
            for eq in scope_info.eqs:
                raw_eqs_with_scope.append((eq, scope_info))
            if debug:
                print(f"adding equations from scope {scope_info.full_name}")

        eqs = [
            _SolverEquation(lhs, rhs)
            for lhs, rhs in (eq for eq, _ in raw_eqs_with_scope)
        ]
        values: dict[DimName, int] = dict()

        eqs_by_var: defaultdict[DimName, set[int]] = defaultdict(set)
        for eq_idx, eq in enumerate(eqs):
            for var in eq.unknowns.keys():
                eqs_by_var[var].add(eq_idx)

        fringe: deque[int] = deque()
        fringe.extend(range(len(eqs)))

        while fringe:
            curr_eq_idx = fringe.popleft()
            curr_eq = eqs[curr_eq_idx]
            curr_scope_info = raw_eqs_with_scope[curr_eq_idx][1]
            scope_name = curr_scope_info.full_name

            if len(curr_eq.unknowns) == 0:
                if curr_eq.known != 1:
                    raise DimsError(
                        "Could not solve equation in scope '{}':\n{}\n(reduced to {})".format(
                            scope_name,
                            _render_eq(raw_eqs_with_scope[curr_eq_idx][0]),
                            _render_eq(
                                _subst_eq(raw_eqs_with_scope[curr_eq_idx][0], values)
                            ),
                        )
                    )
            elif len(curr_eq.unknowns) == 1:
                var, exp = curr_eq.unknowns.popitem()
                value = curr_eq.known
                if exp < 0:
                    value = 1 / value
                    exp *= -1
                if value.denominator != 1:
                    if exp > 1:
                        raise DimsError(
                            "Found fractional value for size of dimension {!r} in scope '{}' from equation {} : ({}/{})**(1/{})".format(
                                var,
                                scope_name,
                                _render_eq(raw_eqs_with_scope[curr_eq_idx][0]),
                                value.numerator,
                                value.denominator,
                                exp,
                            )
                        )
                    else:
                        raise DimsError(
                            "Found fractional value for size of dimension {!r} in scope '{}' from equation {} : ({}/{})".format(
                                var,
                                scope_name,
                                _render_eq(raw_eqs_with_scope[curr_eq_idx][0]),
                                value.numerator,
                                value.denominator,
                            )
                        )
                root = int_root(value.numerator, exp)
                if root is None:
                    raise DimsError(
                        "Found fractional value for size of dimension {!r} in scope '{}' from equation {}: {}**(1/{})".format(
                            var,
                            scope_name,
                            _render_eq(raw_eqs_with_scope[curr_eq_idx][0]),
                            value.numerator,
                            exp,
                        )
                    )
                values[var] = root
                curr_eq.known = Fraction(1)
                for next_eq_idx in list(eqs_by_var[var]):
                    if next_eq_idx == curr_eq_idx:
                        continue
                    next_eq = eqs[next_eq_idx]
                    next_eq.known /= Fraction(value) ** next_eq.unknowns[var]
                    del next_eq.unknowns[var]
                    if len(next_eq.unknowns) in (0, 1):
                        fringe.append(next_eq_idx)

        for orig_eq, scope_info in raw_eqs_with_scope:
            scope_name = scope_info.full_name
            lhs, rhs = orig_eq
            for term in lhs + rhs:
                if isinstance(term, DimName) and term not in values:
                    raise DimsError(
                        "Could not fully solve equation in scope '{}':\n{}\n(reduced to {})".format(
                            scope_name,
                            _render_eq(orig_eq),
                            _render_eq(_subst_eq(orig_eq, values)),
                        )
                    )

        self.size_cache = values
        return values

    def size(
        self, name: DimName, error_on_missing: bool = True, debug: bool = False
    ) -> int:
        sizes = self._solve_sizes(debug=debug)
        if name not in sizes and error_on_missing:
            raise DimsError(
                "Size for dimension {!r} is not yet determined".format(name)
            )
        elif name not in sizes:
            return None
        return sizes[name]

    def solve(self) -> "Indices":
        warnings.warn(
            "The 'Dims.solve' function has been renamed to 'Dims.init'",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.init()

    def init(self) -> "Indices":
        sizes = self._solve_sizes()

        eqs = [eq for scope in self.scopes.values() for eq in scope.eqs]
        for eq in eqs:
            lhs, rhs = eq
            for term in lhs + rhs:
                if isinstance(term, DimName) and term not in sizes:
                    raise DimsError(
                        "Could not fully solve equation:\n{}\n(reduced to {})".format(
                            _render_eq(eq),
                            _render_eq(_subst_eq(eq, sizes)),
                        )
                    )

        indices = Indices(sizes, self.scopes, self.root_scope)
        return indices


class _InformationFlow(StrEnum):
    LEFT_TO_RIGHT = enum.auto()
    RIGHT_TO_LEFT = enum.auto()


@dataclass
class _IndexState:
    curr_scope: Scope
    eq_flows: dict[int, _InformationFlow]
    indices_partial: dict[
        DimName, Optional[int]
    ]  # value denotes originating equation index, or 'None' if set externally
    indices_solved: dict[DimName, ch.Expr]
    eqs: list[Equation]
    eqs_by_var: defaultdict[DimName, set[int]]


class Indices:
    sizes: dict[DimName, int]
    scopes: dict[Scope, ScopeInfo]
    state: _IndexState

    def __init__(
        self,
        sizes: dict[DimName, int],
        scopes: dict[Scope, ScopeInfo],
        root_scope: Scope,
    ):
        self.sizes = sizes
        self.scopes = scopes
        self.root_scope = root_scope
        eqs = _decompose_groups(sizes, scopes[root_scope].eqs)
        eqs_by_var: defaultdict[DimName, set[int]] = defaultdict(set)
        for eq_idx, (lhs, rhs) in enumerate(eqs):
            for var in lhs + rhs:
                if isinstance(var, DimName):
                    eqs_by_var[var].add(eq_idx)
        self.state = _IndexState(
            curr_scope=root_scope,
            eq_flows=dict(),
            indices_partial=dict(),
            indices_solved=dict(),
            eqs=list(eqs),
            eqs_by_var=eqs_by_var,
        )
        for var, size in sizes.items():
            if size == 1:
                zero_expr = ch.const(0, ty.i32)
                _set_expr_name(zero_expr, var._name)
                self.state.indices_partial[var] = None
                self.state.indices_solved[var] = zero_expr

    def why_partial(self, name: DimName) -> str:
        if name not in self.state.indices_partial:
            return "Dimension {!r} is not constrained".format(name)
        eq_idx = self.state.indices_partial[name]
        return "Dimension {!r} is constrained by:\n{}".format(
            name, _render_index_eq(self.state.eqs[eq_idx])
        )

    def why_solved(self, name: DimName) -> str:
        if name not in self.state.indices_solved:
            return "Dimension {!r} is not solved".format(name)
        eq_idx = self.state.indices_partial[name]
        if eq_idx is None:
            return "Dimension {!r} is set externally".format(name)
        return "Dimension {!r} is solved by:\n{}".format(
            name, _render_index_eq(self.state.eqs[eq_idx])
        )

    def _mark_partial(
        self, new_state: _IndexState, fringe: deque[tuple[Optional[int], DimName]]
    ) -> None:
        visited: set[DimName] = set()
        scope_name = self.scopes[new_state.curr_scope].full_name
        while fringe:
            orig_eq_idx, var = fringe.popleft()
            if var in new_state.indices_partial:
                if new_state.indices_partial[var] != orig_eq_idx:
                    raise DimsError(
                        "Variable {!r} is contrained by two equations in scope {!r}:\n{}\n{}".format(
                            var,
                            scope_name,
                            _render_index_eq(new_state.eqs[orig_eq_idx]),
                            _render_index_eq(
                                new_state.eqs[new_state.indices_partial[var]]
                            ),
                        )
                    )
            if var in visited:
                continue
            visited.add(var)
            new_state.indices_partial[var] = orig_eq_idx
            for eq_idx in new_state.eqs_by_var[var]:
                if orig_eq_idx == eq_idx:
                    continue
                eq = new_state.eqs[eq_idx]

                def raise_overconstrained():
                    raise DimsError(
                        "Overconstrained equation in scope {!r}:\n{}".format(
                            scope_name, _render_index_eq(eq)
                        )
                    )

                lhs, rhs = new_state.eqs[eq_idx]
                flow: Optional[_InformationFlow] = None
                for term in lhs:
                    if term == var:
                        flow = _InformationFlow.LEFT_TO_RIGHT
                for term in rhs:
                    if term == var:
                        if flow is not None:
                            var_eq = new_state.indices_partial[var]
                            raise DimsError(
                                "Both sides of equation {} in scope {!r} have variable var:\n".format(
                                    _render_index_eq(eq),
                                    scope_name,
                                    var,
                                )
                            )
                        flow = _InformationFlow.RIGHT_TO_LEFT
                assert flow is not None
                prev_flow = new_state.eq_flows.get(eq_idx)
                if prev_flow is not None and prev_flow != flow:
                    var_eq = new_state.indices_partial[var]
                    debug_str = ""
                    if flow == _InformationFlow.LEFT_TO_RIGHT:
                        for term in rhs:
                            if (
                                term in new_state.indices_partial
                                and new_state.indices_partial[term] is not None
                            ):
                                debug_str += "{} from {}\n".format(
                                    term,
                                    _render_index_eq(
                                        new_state.eqs[new_state.indices_partial[term]]
                                    ),
                                )
                    else:
                        for term in lhs:
                            if (
                                term in new_state.indices_partial
                                and new_state.indices_partial[term] is not None
                            ):
                                debug_str += "{} from {}\n".format(
                                    term,
                                    _render_index_eq(
                                        new_state.eqs[new_state.indices_partial[term]]
                                    ),
                                )
                    raise DimsError(
                        "Both sides of equation {} in scope {!r} have information:\n{} new from {}\n{}".format(
                            _render_index_eq(eq),
                            scope_name,
                            var,
                            (
                                _render_index_eq(new_state.eqs[var_eq])
                                if var_eq is not None
                                else "set_index (?)"
                            ),
                            debug_str,
                        )
                    )

                new_state.eq_flows[eq_idx] = flow
                # var_eq = new_state.indices_partial[var]
                # var_str = (
                #     _render_index_eq(new_state.eqs[var_eq])
                #     if var_eq is not None
                #     else "set_index (?)"
                # )
                # print(
                #     "setting flow {} for eq {}\n in scope {}\n due to {} in {}\n".format(
                #         flow,
                #         _render_index_eq(new_state.eqs[eq_idx]),
                #         scope_name,
                #         var,
                #         var_str,
                #     )
                # )
                match flow:
                    case _InformationFlow.LEFT_TO_RIGHT:
                        for term in rhs:
                            if isinstance(term, DimName):
                                fringe.append((eq_idx, term))
                    case _InformationFlow.RIGHT_TO_LEFT:
                        for term in lhs:
                            if isinstance(term, DimName):
                                fringe.append((eq_idx, term))

    def _size(self, term: DimSpec) -> int:
        if isinstance(term, int):
            return term
        else:
            return self.sizes[term]

    def _strides(self, terms: tuple[DimSpec, ...]) -> tuple[int, ...]:
        total = 1
        strides_rev = list()
        for term in reversed(terms):
            strides_rev.append(total)
            total *= self._size(term)
        return tuple(reversed(strides_rev))

    def _linearize(self, new_state: _IndexState, terms: tuple[DimSpec, ...]) -> ch.Expr:
        # calculates the runtime integer value
        # (represented as a ch.Expr)
        # of one side of an equation.
        # sum of all runtime values of terms times their stride in the equation
        # integers raise an error
        assert len(terms) > 0
        strides = self._strides(terms)
        result: Optional[ch.Expr] = None
        for stride, term in zip(strides, terms):
            assert isinstance(term, DimName)
            term_expr = new_state.indices_solved[term]
            if stride != 1:
                term_expr *= stride
            if result is None:
                result = term_expr
            else:
                result += term_expr
        assert result is not None
        return result

    def _unlinearize(
        self, new_state: _IndexState, lin_expr: ch.Expr, terms: tuple[DimSpec, ...]
    ) -> None:

        # takes a linearized expr (runtime int)
        # and uses it to solve for the values of all other terms
        # integer DimSpecs aren't solved for

        strides = self._strides(terms)
        for i, (stride, term) in enumerate(zip(strides, terms)):
            if not isinstance(term, DimName):
                continue
            term_expr = lin_expr
            if stride != 1:
                term_expr //= stride
            if i != 0:
                term_expr %= self.sizes[term]
            try:
                _set_expr_name(term_expr, term._name)
            except Exception as e:
                print(
                    f"Error setting expr name for {term._name} in scope {self.scopes[new_state.curr_scope]}: {e}"
                )
                print(
                    "You likely are seeting this variable to a value defined in another if/for block"
                )
                raise e
            assert term not in new_state.indices_solved
            new_state.indices_solved[term] = term_expr

    def _visit_equation_solve(
        self, new_state: _IndexState, eq_idx: int, fringe: deque[DimName]
    ) -> None:
        scope_name = self.scopes[new_state.curr_scope].full_name
        lhs, rhs = new_state.eqs[eq_idx]
        lhs_solved = _is_index_seq_solved(new_state.indices_solved, lhs)
        rhs_solved = _is_index_seq_solved(new_state.indices_solved, rhs)
        lhs_saturated = _is_index_seq_saturated(new_state.indices_solved, lhs)
        rhs_saturated = _is_index_seq_saturated(new_state.indices_solved, rhs)
        solved_side: Optional[tuple[DimSpec, ...]] = None
        incomplete_side: Optional[tuple[DimSpec, ...]] = None
        if lhs_solved and not rhs_saturated:
            solved_side = lhs
            incomplete_side = rhs
            if new_state.eq_flows[eq_idx] != _InformationFlow.LEFT_TO_RIGHT:
                raise DimsError(
                    "Inconsistent flow for equation in scope {!r}:\n{}".format(
                        scope_name, _render_index_eq(new_state.eqs[eq_idx])
                    )
                )
        if rhs_solved and not lhs_saturated:
            solved_side = rhs
            incomplete_side = lhs
            if new_state.eq_flows[eq_idx] != _InformationFlow.RIGHT_TO_LEFT:
                raise DimsError(
                    "Inconsistent flow for equation in scope {!r}:\n{}".format(
                        scope_name, _render_index_eq(new_state.eqs[eq_idx])
                    )
                )
        if solved_side is not None:
            assert incomplete_side is not None
            lin_expr = self._linearize(new_state, solved_side)
            self._unlinearize(new_state, lin_expr, incomplete_side)
            for term in incomplete_side:
                if isinstance(term, DimName):
                    fringe.append(term)

    def _solve(self, new_state: _IndexState, fringe: deque[DimName]) -> None:
        while fringe:
            var = fringe.popleft()
            assert var in new_state.indices_solved
            for eq_idx in new_state.eqs_by_var[var]:
                self._visit_equation_solve(new_state, eq_idx, fringe)

    def _new_state(self) -> _IndexState:
        return _IndexState(
            curr_scope=self.state.curr_scope,
            eq_flows=dict(self.state.eq_flows),
            indices_partial=dict(self.state.indices_partial),
            indices_solved=dict(self.state.indices_solved),
            eqs=list(self.state.eqs),
            eqs_by_var=deepcopy(self.state.eqs_by_var),
        )

    def set_index(self, name: DimName, expr: ch.Expr) -> None:
        if self.sizes[name] == 1:
            return

        if name in self.state.indices_solved:
            raise DimsError(
                "Dimension {!r} is already set by {}".format(
                    name, self.state.indices_solved[name]
                )
            )
        if name in self.state.indices_partial:
            constraining_eq_str = _render_index_eq(
                self.state.eqs[self.state.indices_partial[name]]
            )
            raise DimsError(
                "Dimension {!r} is already constrained:\nConstrained by: {}".format(
                    name, constraining_eq_str
                )
            )

        new_state = self._new_state()

        new_state.indices_solved[name] = expr
        _set_expr_name(expr, name._name)
        self._mark_partial(new_state, deque([(None, name)]))
        self._solve(new_state, deque([name]))

        self.state = new_state

    def _add_eq(self, eq: Equation) -> None:
        new_state = self._new_state()
        eq_idx = len(new_state.eqs)
        new_state.eqs.append(eq)
        lhs, rhs = eq

        for term in lhs + rhs:
            if isinstance(term, DimName):
                new_state.eqs_by_var[term].add(eq_idx)

        mark_partial_fringe: deque[tuple[Optional[int], DimName]] = deque()
        for term in lhs + rhs:
            if isinstance(term, DimName) and term in new_state.indices_partial:
                mark_partial_fringe.append((new_state.indices_partial[term], term))
        self._mark_partial(new_state, mark_partial_fringe)

        solve_fringe: deque[DimName] = deque()
        self._visit_equation_solve(new_state, eq_idx, solve_fringe)
        self._solve(new_state, solve_fringe)

        self.state = new_state

    def _enter_scope(self, scope: Scope) -> None:
        if scope not in self.scopes:
            raise DimsError("Scope {!r} not recognized".format(self.scopes[scope]))
        # check if shared ancestor
        # TODO: think about this harder
        new_scope_parent = self.scopes[scope].parent
        ancestor = self.state.curr_scope
        while ancestor != self.root_scope:
            if ancestor == new_scope_parent:
                break
            ancestor = self.scopes[ancestor].parent
        if ancestor != new_scope_parent:
            raise DimsError(
                "Scope {!r} is not a child of {!r}".format(
                    self.scopes[scope],
                    self.scopes[self.state.curr_scope],
                )
            )
        self.state = self._new_state()
        self.state.curr_scope = scope
        for eq in _decompose_groups(self.sizes, self.scopes[scope].eqs):
            self._add_eq(eq)

    @contextmanager
    def scope(self, scope: Optional[Scope] = None):
        state = self.state
        if scope is not None:
            self._enter_scope(scope)
        yield
        self.state = state

    @contextmanager
    def loop(self, name: DimName, unroll: Optional[int | Literal[True]] = None):
        if name not in self.sizes:
            raise DimsError("Dimension name {!r} not recognized".format(name))
        with self.scope():
            with ch.for_(self.sizes[name], unroll=unroll) as idx:
                self.set_index(name, idx)
                yield

    @contextmanager
    def vectorize(self, name: DimName, size: int):
        if size != self.size(name):
            raise DimsError(
                "Dimension {!r} for 'vectorize' does not have size {}".format(
                    name, size
                )
            )
        with self.scope():
            self.set_index(name, ch.const(0, ty.i32))
            yield

    def debug_check(self, dims_to_check: list[DimName]) -> None:
        for dim in dims_to_check:
            print(f"debug_check called for {dim}")
            if dim not in self.sizes:
                raise DimsError("Dimension name {!r} not recognized".format(dim))
            if dim in self.state.indices_solved:
                print(self.why_solved(dim))
            elif dim in self.state.indices_partial:
                print(self.why_partial(dim))
            else:
                print(self._debug_associated_vars(dim))

    def size(self, name: DimName) -> int:
        if name not in self.sizes:
            raise DimsError("Dimension name {!r} not recognized".format(name))
        return self.sizes[name]

    def has_dim(self, dim: DimName) -> bool:
        return dim in self.sizes

    def _debug_associated_vars(self, name: DimName) -> str:
        if name not in self.sizes:
            raise DimsError("Dimension name {!r} not recognized".format(name))
        associated_vars = set()
        for eq_id in self.state.eqs_by_var[name]:
            lhs, rhs = self.state.eqs[eq_id]
            for var in lhs + rhs:
                associated_vars.add(var)
        debug_str = "Solution state of associated vars:\n"
        for var in associated_vars:
            debug_str += f"{var}: {var in self.state.indices_solved}\n"
        return debug_str

    def __getitem__(self, name: DimName) -> ch.Expr:
        if name not in self.sizes:
            raise DimsError("Dimension name {!r} not recognized".format(name))
        if name not in self.state.indices_solved:
            # find all indices in an equation with this index
            associated_vars = set()
            for eq_id in self.state.eqs_by_var[name]:
                lhs, rhs = self.state.eqs[eq_id]
                for var in lhs + rhs:
                    associated_vars.add(var)
            debug_str = "Solution state of associated vars:\n"
            for var in associated_vars:
                debug_str += f"{var}: {var in self.state.indices_solved}\n"
            raise DimsError(
                "Index for dimension {!r} not yet resolved in scope {}\n{}".format(
                    name, self.scopes[self.state.curr_scope].full_name, debug_str
                )
            )
        return self.state.indices_solved[name]

    def __repr__(self):
        return "Indices(sizes=" + repr(self.sizes) + ")"


def scope_fn(setup_fn, name: Optional[str] = None):
    def setup_wrapper(dims, *args, **kwargs):
        s = dims.new_scope(name if name is not None else setup_fn.__name__)
        with dims.scope(s):
            generate_fn = setup_fn(dims, *args, **kwargs)

        def generate_wrapper(ix, *args, **kwargs):
            with ix.scope(s):
                return generate_fn(ix, *args, **kwargs)

        return generate_wrapper

    return setup_wrapper


# T = TypeVar('T')  # Return type
#
# SetupArgs = TypeVar('SetupArgs', contravariant=True)
# GenerateArgs = TypeVar('GenerateArgs', contravariant=True)
#
# class ScopeFnProtocol(Protocol[SetupArgs, GenerateArgs, T]):
#     def setup(self, *args: SetupArgs, **kwargs: Any) -> None: ...
#     def generate(self, ix: Indices, *args: GenerateArgs, **kwargs: Any) -> T: ...
#
# class ScopeFn:
#
#     @overload
#     def __init__(self: 'ScopeFnProtocol[SetupArgs, GenerateArgs, T]', dims: Dims, *args: SetupArgs, **kwargs: Any) -> None: ...
#
#
#     def __init__(self, dims, *args: Any, **kwargs: Any):
#         self.dims = dims
#         self.scope = dims.new_scope(self.__class__.__name__)
#         with dims.scope(self.scope):
#             self.setup(*args, **kwargs)
#
#     @overload
#     def __call__(self: 'ScopeFnProtocol[SetupArgs, GenerateArgs, T]', ix: Any, *args: GenerateArgs, **kwargs: Any) -> T: ...
#
#     def __call__(self, ix, *args, **kwargs):
#         with ix.scope(self.scope):
#             return self.generate(ix, *args, **kwargs)


class ScopeFn:
    def __init__(self, dims: Dims, *args, **kwargs):
        self.dims = dims
        self.scope = dims.new_scope(self.__class__.__name__)
        with dims.scope(self.scope):
            self.setup(*args, **kwargs)

    def __call__(self, ix: Indices, *args, **kwargs):
        with ix.scope(self.scope):
            return self.generate(ix, *args, **kwargs)
