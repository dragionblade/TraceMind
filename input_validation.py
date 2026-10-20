"""Local validation for user-supplied runtime errors and stack traces."""

from __future__ import annotations

import re


_ANSI_ESCAPE = re.compile(r"\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
_PYTHON_TRACEBACK = re.compile(
    r"Traceback \(most recent call last\):|File ['\"].+['\"], line \d+",
    re.IGNORECASE,
)
_JAVASCRIPT_FRAME = re.compile(r"\bat\s+(?:.+\s+\()?[^()\s]+:\d+:\d+\)?")
_JVM_FRAME = re.compile(r"(?m)^\s*at\s+[\w.$<>]+\([^)]*\)")
_RUNTIME_SIGNATURE = re.compile(
    r"\b(?:panic:|goroutine\s+\d+\s+\[[^\]]+\]|"
    r"Exception in thread|thread panicked at)",
    re.IGNORECASE,
)
_EXPLICIT_ERROR = re.compile(
    r"^(?:[A-Za-z_$][\w$]*(?:Error|Exception|Panic|Fault)|"
    r"(?:error|fatal|panic))\s*:\s*\S.+$",
    re.IGNORECASE,
)


def normalize_runtime_input(raw_input: str) -> str:
    """Remove terminal formatting and normalize whitespace for inspection."""
    without_ansi = _ANSI_ESCAPE.sub("", raw_input or "")
    return "\n".join(line.rstrip() for line in without_ansi.strip().splitlines())


def validate_runtime_input(raw_input: str) -> tuple[bool, str, str]:
    """Return ``(is_valid, normalized_input, reason)`` without external calls."""
    normalized = normalize_runtime_input(raw_input)
    if len(normalized) < 12:
        return False, normalized, "Enter a runtime error or stack trace with more detail."

    lines = [line for line in normalized.splitlines() if line.strip()]
    if _EXPLICIT_ERROR.fullmatch(normalized):
        return True, normalized, ""

    has_python_trace = bool(_PYTHON_TRACEBACK.search(normalized))
    has_javascript_trace = bool(_JAVASCRIPT_FRAME.search(normalized))
    has_runtime_signature = bool(_RUNTIME_SIGNATURE.search(normalized))
    has_jvm_trace = bool(_JVM_FRAME.search(normalized))
    if (
        has_runtime_signature
        or (
            len(lines) >= 2
            and (has_python_trace or has_javascript_trace or has_jvm_trace)
        )
    ):
        return True, normalized, ""

    return (
        False,
        normalized,
        "The input was not recognized as a runtime crash or stack trace. "
        "Include an error class, traceback frame, file/line location, or panic signature.",
    )
