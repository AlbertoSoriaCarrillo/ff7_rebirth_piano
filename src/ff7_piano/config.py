from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable, TypeVar

CONFIG_PATH = Path("ff7_piano.properties")
_CACHE: dict[str, str] | None = None
T = TypeVar("T")


def _load_properties() -> dict[str, str]:
    global _CACHE
    if _CACHE is not None:
        return _CACHE

    props: dict[str, str] = {}
    if CONFIG_PATH.exists():
        for raw_line in CONFIG_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith(";"):
                continue
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            props[key.strip()] = value.strip()
    _CACHE = props
    return props


def _coerce(name: str, default: T, parser: Callable[[str], T]) -> T:
    value = _load_properties().get(name)
    if value is None or value == "":
        return default
    try:
        return parser(value)
    except Exception:
        return default


def prop_str(name: str, default: str) -> str:
    return _coerce(name, default, str)


def prop_int(name: str, default: int) -> int:
    return _coerce(name, default, int)


def prop_float(name: str, default: float) -> float:
    return _coerce(name, default, float)


def prop_bool(name: str, default: bool) -> bool:
    true_vals = {"1", "true", "yes", "on"}
    false_vals = {"0", "false", "no", "off"}
    value = _load_properties().get(name)
    if value is None:
        return default
    norm = value.strip().lower()
    if norm in true_vals:
        return True
    if norm in false_vals:
        return False
    return default


def _prop_tuple(name: str, default: tuple[T, ...], parser: Callable[[str], T]) -> tuple[T, ...]:
    raw = _load_properties().get(name)
    if raw is None:
        return default
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != len(default):
        return default
    try:
        return tuple(parser(p) for p in parts)
    except Exception:
        return default


def prop_tuple_int(name: str, default: tuple[int, ...]) -> tuple[int, ...]:
    return _prop_tuple(name, default, int)


def prop_tuple_float(name: str, default: tuple[float, ...]) -> tuple[float, ...]:
    return _prop_tuple(name, default, float)


def prop_int_list(name: str, default: Iterable[int]) -> tuple[int, ...]:
    base = tuple(default)
    raw = _load_properties().get(name)
    if raw is None:
        return base
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        return base
    try:
        return tuple(int(p) for p in parts)
    except Exception:
        return base
