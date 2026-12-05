"""Deterministic diagnostic-to-constraint mapper for Algorithm 1 feedback."""

from __future__ import annotations

from typing import Iterable

from schemas import DiagnosticItem, Severity


def _detail(item: DiagnosticItem, key: str, default: str) -> str:
    value = item.details.get(key, default)
    return str(value) if value not in {None, ""} else default


def TOCONSTRAINTS(diagnostics: Iterable[DiagnosticItem]) -> list[str]:
    constraints: list[str] = []
    for item in diagnostics:
        line = item.line
        column = item.column
        if item.error_code == "SYNTAX_ERROR":
            node_type = _detail(item, "node_type", item.node_type or "unknown node")
            language = item.language or "target"
            constraints.append(
                f"Line {line}, column {column}: syntax error at {node_type}; emit valid {language} syntax."
            )
            continue
        if item.error_code == "MISSING_MODULE":
            package = _detail(item, "module", "unknown package")
            constraints.append(
                f"Line {line}: package '{package}' cannot be found; use only installed packages in E."
            )
            continue
        if item.error_code == "MISSING_SYMBOL":
            symbol = _detail(item, "symbol", "unknown symbol")
            constraints.append(
                f"Line {line}: symbol '{symbol}' is unavailable in the target environment."
            )
            continue
        if item.error_code == "BAD_SIGNATURE":
            symbol = _detail(item, "symbol", "unknown callable")
            expected = _detail(item, "expected", "a compatible signature")
            actual = _detail(item, "actual", "0")
            constraints.append(
                f"Line {line}: {symbol} expects {expected} args, got {actual}."
            )
            continue
        if item.error_code == "UNVERIFIED":
            symbol = _detail(item, "symbol", "dynamic expression")
            constraints.append(
                f"Line {line}: dynamic call '{symbol}' is unverified; avoid relying on runtime reflection."
            )
            continue
        if item.error_code.startswith("TEST_"):
            constraints.append(f"Line {line}: {item.error_code} failed: {item.message}")
            continue
        constraints.append(f"Line {line}: {item.error_code}: {item.message}")
    return constraints


def append_constraints(
    existing: Iterable[str],
    diagnostics: Iterable[DiagnosticItem],
) -> list[str]:
    result = list(existing)
    seen = set(result)
    for constraint in TOCONSTRAINTS(diagnostics):
        if constraint in seen:
            continue
        seen.add(constraint)
        result.append(constraint)
    return result


def format_constraints(constraints: Iterable[str]) -> str:
    items = list(constraints)
    if not items:
        return "No deterministic constraints."
    return "\n".join(f"{index}. {item}" for index, item in enumerate(items, start=1))


def is_blocking(diagnostics: Iterable[DiagnosticItem]) -> bool:
    return any(item.severity is Severity.BLOCKING for item in diagnostics)


__all__ = [
    "TOCONSTRAINTS",
    "append_constraints",
    "format_constraints",
    "is_blocking",
]
