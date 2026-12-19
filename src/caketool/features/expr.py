"""A small, safe, portable expression language for feature definitions.

Expressions are parsed with the standard library's ``ast`` into caketool's own node
tree, never evaluated as Python. Every engine compiles the same tree (pandas here, SQL
dialects in `caketool.features.sql`), so a feature means the same thing everywhere.

Grammar:

- columns by name (``AMT_CREDIT``), or ``col("any name")`` for other names;
- numbers, strings, ``True``/``False``/``None``;
- ``+ - * /`` (division by zero gives a missing value) and unary ``-``;
- ``== != < <= > >=`` (chains allowed), ``x in [..]``, ``x not in [..]``;
- ``and``, ``or``, ``not`` with SQL three-valued logic (missing stays missing);
- ``a if cond else b``;
- functions: ``abs log log1p exp sqrt floor ceil isnull notnull coalesce least
  greatest clip where`` (``where(cond, a, b)`` is ``a if cond else b``).

Missing values propagate as in SQL: an operation on a missing value is missing, a
comparison with a missing value is missing, and a missing condition counts as false.

Examples
--------
>>> parse_expr("AMT_CREDIT / AMT_INCOME_TOTAL").columns()
{'AMT_CREDIT', 'AMT_INCOME_TOTAL'}
"""

import ast
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from caketool.core.errors import ConfigError

FUNCTIONS = {
    # name: (min args, max args)
    "abs": (1, 1),
    "log": (1, 1),
    "log1p": (1, 1),
    "exp": (1, 1),
    "sqrt": (1, 1),
    "floor": (1, 1),
    "ceil": (1, 1),
    "isnull": (1, 1),
    "notnull": (1, 1),
    "coalesce": (2, 16),
    "least": (2, 16),
    "greatest": (2, 16),
    "clip": (3, 3),
    "where": (3, 3),
}

_BIN_OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
_CMP_OPS = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}


class Expr:
    """Base node."""

    def columns(self) -> set[str]:
        out: set[str] = set()
        for child in self.children():
            out |= child.columns()
        return out

    def children(self) -> tuple["Expr", ...]:
        return ()


@dataclass(frozen=True)
class Col(Expr):
    name: str

    def columns(self) -> set[str]:
        return {self.name}


@dataclass(frozen=True)
class Lit(Expr):
    value: Any


@dataclass(frozen=True)
class Neg(Expr):
    x: Expr

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)


@dataclass(frozen=True)
class Not(Expr):
    x: Expr

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)


@dataclass(frozen=True)
class Bin(Expr):
    op: str
    left: Expr
    right: Expr

    def children(self) -> tuple[Expr, ...]:
        return (self.left, self.right)


@dataclass(frozen=True)
class Cmp(Expr):
    op: str
    left: Expr
    right: Expr

    def children(self) -> tuple[Expr, ...]:
        return (self.left, self.right)


@dataclass(frozen=True)
class BoolOp(Expr):
    op: str  # "and" | "or"
    items: tuple[Expr, ...]

    def children(self) -> tuple[Expr, ...]:
        return self.items


@dataclass(frozen=True)
class IsIn(Expr):
    x: Expr
    values: tuple[Any, ...]
    negate: bool = False

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)


@dataclass(frozen=True)
class Cond(Expr):
    cond: Expr
    then: Expr
    other: Expr

    def children(self) -> tuple[Expr, ...]:
        return (self.cond, self.then, self.other)


@dataclass(frozen=True)
class Call(Expr):
    fn: str
    args: tuple[Expr, ...]

    def children(self) -> tuple[Expr, ...]:
        return self.args


# -- parsing ----------------------------------------------------------------------------


def _literal(node: ast.AST, text: str) -> Any:
    if isinstance(node, ast.Constant) and (node.value is None or isinstance(node.value, (bool, int, float, str))):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        value = node.operand.value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return -value
    raise ConfigError(f"Expression {text!r}: 'in' needs a list of literal values")


def _convert(node: ast.AST, text: str) -> Expr:
    if isinstance(node, ast.Name):
        return Col(node.id)
    if isinstance(node, ast.Constant):
        if node.value is None or isinstance(node.value, (bool, int, float, str)):
            return Lit(node.value)
    elif isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            operand = _convert(node.operand, text)
            if isinstance(operand, Lit) and isinstance(operand.value, (int, float)):
                return Lit(-operand.value)
            return Neg(operand)
        if isinstance(node.op, ast.UAdd):
            return _convert(node.operand, text)
        if isinstance(node.op, ast.Not):
            return Not(_convert(node.operand, text))
    elif isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return Bin(_BIN_OPS[type(node.op)], _convert(node.left, text), _convert(node.right, text))
    elif isinstance(node, ast.BoolOp):
        op = "and" if isinstance(node.op, ast.And) else "or"
        return BoolOp(op, tuple(_convert(v, text) for v in node.values))
    elif isinstance(node, ast.Compare):
        parts: list[Expr] = []
        left = node.left
        for op, right in zip(node.ops, node.comparators, strict=True):
            if isinstance(op, (ast.In, ast.NotIn)):
                if not isinstance(right, (ast.List, ast.Tuple, ast.Set)):
                    raise ConfigError(f"Expression {text!r}: 'in' needs a list of literal values")
                values = tuple(_literal(e, text) for e in right.elts)
                parts.append(IsIn(_convert(left, text), values, negate=isinstance(op, ast.NotIn)))
            elif type(op) in _CMP_OPS:
                parts.append(Cmp(_CMP_OPS[type(op)], _convert(left, text), _convert(right, text)))
            else:
                raise ConfigError(f"Expression {text!r}: operator {type(op).__name__} is not allowed")
            left = right
        return parts[0] if len(parts) == 1 else BoolOp("and", tuple(parts))
    elif isinstance(node, ast.IfExp):
        return Cond(_convert(node.test, text), _convert(node.body, text), _convert(node.orelse, text))
    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise ConfigError(f"Expression {text!r}: only plain calls of known functions are allowed")
        name = node.func.id
        if name == "col":
            if (
                len(node.args) != 1
                or not isinstance(node.args[0], ast.Constant)
                or not isinstance(node.args[0].value, str)
            ):
                raise ConfigError(f"Expression {text!r}: col() takes one string, the column name")
            return Col(node.args[0].value)
        if name not in FUNCTIONS:
            raise ConfigError(f"Expression {text!r}: unknown function {name!r}. Known: {', '.join(sorted(FUNCTIONS))}")
        lo, hi = FUNCTIONS[name]
        if not lo <= len(node.args) <= hi:
            raise ConfigError(f"Expression {text!r}: {name}() takes {lo}–{hi} arguments, got {len(node.args)}")
        args = tuple(_convert(a, text) for a in node.args)
        if name == "where":
            return Cond(*args)
        return Call(name, args)
    raise ConfigError(f"Expression {text!r}: {type(node).__name__} is not allowed")


def parse_expr(text: str) -> Expr:
    """Parse an expression into caketool's node tree.

    Raises
    ------
    ConfigError
        On a syntax error or anything outside the grammar (attributes, subscripts,
        lambdas, unknown functions, ...).
    """
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as e:
        raise ConfigError(f"Expression {text!r} is not valid: {e.msg}") from e
    return _convert(tree.body, text)


# -- pandas evaluation ------------------------------------------------------------------


def _as_series(value: Any, index: pd.Index) -> pd.Series:
    if isinstance(value, pd.Series):
        return value
    return pd.Series([value] * len(index), index=index, dtype=object if isinstance(value, str) else None)


def _missing(s: pd.Series) -> pd.Series:
    return s.isna()


def _numeric(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.astype("Float64").astype(float)
    if str(s.dtype) == "boolean":
        return s.astype("Float64").astype(float)
    return s


def _bool(s: pd.Series) -> pd.Series:
    """Nullable boolean (Kleene logic) from any series."""
    if str(s.dtype) == "boolean":
        return s
    missing = s.isna()
    out = s.where(~missing, False).astype(bool).astype("boolean")
    out[missing] = pd.NA
    return out


def evaluate(expr: Expr, df: pd.DataFrame) -> pd.Series:
    """Evaluate ``expr`` row by row over ``df``; returns a Series aligned with ``df``.

    Comparisons and boolean operators return pandas' nullable ``boolean`` dtype.

    Raises
    ------
    ConfigError
        If the expression uses a column ``df`` does not have.
    """
    missing = sorted(expr.columns() - set(df.columns))
    if missing:
        raise ConfigError(f"Expression uses columns that do not exist: {missing}")
    return _as_series(_eval(expr, df), df.index)


def _eval(e: Expr, df: pd.DataFrame) -> Any:
    idx = df.index
    if isinstance(e, Col):
        return df[e.name]
    if isinstance(e, Lit):
        return _as_series(np.nan if e.value is None else e.value, idx)
    if isinstance(e, Neg):
        return -_numeric(_eval(e.x, df))
    if isinstance(e, Not):
        return ~_bool(_eval(e.x, df))
    if isinstance(e, Bin):
        left, right = _numeric(_eval(e.left, df)), _numeric(_eval(e.right, df))
        if e.op == "+":
            return left + right
        if e.op == "-":
            return left - right
        if e.op == "*":
            return left * right
        return left.astype(float) / right.astype(float).where(right != 0)
    if isinstance(e, Cmp):
        left, right = _eval(e.left, df), _eval(e.right, df)
        result = {
            "==": lambda: left == right,
            "!=": lambda: left != right,
            "<": lambda: left < right,
            "<=": lambda: left <= right,
            ">": lambda: left > right,
            ">=": lambda: left >= right,
        }[e.op]()
        out = result.astype(bool).astype("boolean")
        out[_missing(left) | _missing(right)] = pd.NA
        return out
    if isinstance(e, BoolOp):
        items = [_bool(_eval(i, df)) for i in e.items]
        out = items[0]
        for item in items[1:]:
            out = (out & item) if e.op == "and" else (out | item)
        return out
    if isinstance(e, IsIn):
        x = _eval(e.x, df)
        values = [v for v in e.values if v is not None]
        out = x.isin(values).astype("boolean")
        if e.negate:
            out = ~out
        out[_missing(x)] = pd.NA
        return out
    if isinstance(e, Cond):
        cond = _bool(_eval(e.cond, df)).fillna(False).astype(bool)
        then, other = _eval(e.then, df), _eval(e.other, df)
        if str(then.dtype) == "boolean" or str(other.dtype) == "boolean":
            then, other = _numeric(then), _numeric(other)
        return then.where(cond, other)
    assert isinstance(e, Call)
    args = [_eval(a, df) for a in e.args]
    fn = e.fn
    if fn == "isnull":
        return args[0].isna().astype("boolean")
    if fn == "notnull":
        return args[0].notna().astype("boolean")
    if fn == "coalesce":
        out = args[0]
        for a in args[1:]:
            out = out.where(out.notna(), a)
        return out
    nums = [_numeric(a).astype(float) for a in args]
    if fn in ("least", "greatest"):
        stacked = pd.concat(nums, axis=1)
        # SQL semantics: any missing argument makes the result missing.
        result = stacked.min(axis=1) if fn == "least" else stacked.max(axis=1)
        return result.where(stacked.notna().all(axis=1))
    x = nums[0]
    if fn == "abs":
        return x.abs()
    if fn == "log":
        return np.log(x.where(x > 0))
    if fn == "log1p":
        return np.log1p(x.where(x > -1))
    if fn == "exp":
        return np.exp(x)
    if fn == "sqrt":
        return np.sqrt(x.where(x >= 0))
    if fn == "floor":
        return np.floor(x)
    if fn == "ceil":
        return np.ceil(x)
    assert fn == "clip"
    lo, hi = nums[1], nums[2]
    return x.clip(lower=lo, upper=hi, axis=0).where(lo.notna() & hi.notna())


def to_feature(values: pd.Series) -> pd.Series:
    """A derived value as a model feature: booleans become 0/1 floats, infinities missing."""
    if str(values.dtype) == "boolean" or pd.api.types.is_bool_dtype(values):
        return values.astype("Float64").astype(float)
    if pd.api.types.is_numeric_dtype(values):
        return values.astype(float).replace([np.inf, -np.inf], np.nan)
    return values


def to_mask(values: pd.Series) -> np.ndarray:
    """A condition as a row mask: missing counts as false."""
    return _bool(values).fillna(False).to_numpy(dtype=bool)
