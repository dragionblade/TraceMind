"""Deterministic pre-flight validation for runtime traces and repair intents."""

from __future__ import annotations

import re
from typing import NamedTuple

from state_schema import (
    Diagnostic,
    Runtime,
    RuntimeEvidence,
    Severity,
    TraceMindError,
    ValidationResult,
    validate_relative_path,
)


class _Signature(NamedTuple):
    runtime: Runtime
    code: str
    pattern: re.Pattern[str]


_ANSI_ESCAPE = re.compile(r"\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MAX_INPUT_CHARS = 100_000
_MIN_TRACE_CHARS = 12
_MIN_INTENT_CHARS = 20

_SIGNATURES: tuple[_Signature, ...] = (
    _Signature(
        Runtime.PYTHON,
        "PYTHON_TRACEBACK_HEADER",
        re.compile(r"^\s*Traceback \(most recent call last\):\s*$", re.IGNORECASE | re.MULTILINE),
    ),
    _Signature(
        Runtime.PYTHON,
        "PYTHON_TRACEBACK_FRAME",
        re.compile(r"^\s*File\s+[\"'][^\"']+[\"'],\s+line\s+\d+(?:,\s+in\s+\S+)?\s*$", re.IGNORECASE | re.MULTILINE),
    ),
    _Signature(
        Runtime.PYTHON,
        "PYTHON_EXCEPTION",
        re.compile(r"^\s*[A-Za-z_][\w.]*(?:Error|Exception|Warning|Interrupt|Exit)(?::\s*\S.*)?\s*$", re.MULTILINE),
    ),
    _Signature(
        Runtime.JAVASCRIPT,
        "JAVASCRIPT_STACK_FRAME",
        re.compile(r"^\s*at\s+(?:[^\n(]+\s+\()?[^\s()]+:\d+:\d+\)?\s*$", re.MULTILINE),
    ),
    _Signature(
        Runtime.JAVASCRIPT,
        "JAVASCRIPT_ERROR",
        re.compile(r"^\s*(?:[A-Za-z_$][\w$]*(?:Error|Exception)|Uncaught(?:\s+[A-Za-z_$][\w$]*)?):\s*\S.*$", re.MULTILINE),
    ),
    _Signature(
        Runtime.TYPESCRIPT,
        "TYPESCRIPT_STACK_FRAME",
        re.compile(r"^\s*at\s+[^\n(]+\([^\s()]+\.ts(?:x)?:\d+:\d+\)\s*$", re.MULTILINE),
    ),
    _Signature(
        Runtime.TYPESCRIPT,
        "TYPESCRIPT_COMPILE_ERROR",
        re.compile(r"^\s*\S+\.ts(?:x)?\(\d+,\d+\):\s+error\s+TS\d+:", re.IGNORECASE | re.MULTILINE),
    ),
    _Signature(
        Runtime.JAVA,
        "JAVA_THREAD_HEADER",
        re.compile(r"^\s*Exception in thread\s+\"[^\"]+\"\s+\S.*$", re.MULTILINE),
    ),
    _Signature(
        Runtime.JAVA,
        "JAVA_STACK_FRAME",
        re.compile(r"^\s*at\s+[\w.$<>]+\([^)]*\.java:\d+\)\s*$", re.MULTILINE),
    ),
    _Signature(
        Runtime.JAVA,
        "CAUSED_BY",
        re.compile(r"^\s*Caused by:\s+[\w.]+(?:Exception|Error).*$", re.MULTILINE),
    ),
    _Signature(
        Runtime.GO,
        "GO_PANIC",
        re.compile(r"^\s*panic:\s*\S.*$", re.MULTILINE),
    ),
    _Signature(
        Runtime.GO,
        "GO_GOROUTINE",
        re.compile(r"^\s*goroutine\s+\d+\s+\[[^\]]+\]:\s*$", re.MULTILINE),
    ),
    _Signature(
        Runtime.GO,
        "GO_STACK_FRAME",
        re.compile(r"^\s*\S+\.\S+\(.*\)\s*$", re.MULTILINE),
    ),
    _Signature(
        Runtime.RUST,
        "RUST_PANIC",
        re.compile(r"^\s*thread\s+'[^']+'\s+panicked at\s+\S+:\d+:\d+:", re.MULTILINE),
    ),
    _Signature(
        Runtime.RUST,
        "RUST_BACKTRACE_NOTE",
        re.compile(r"^\s*note:\s*(?:run with|some details are omitted).*$", re.IGNORECASE | re.MULTILINE),
    ),
    _Signature(
        Runtime.RUST,
        "RUST_BACKTRACE_FRAME",
        re.compile(r"^\s*\d+:\s+\S+.*$", re.MULTILINE),
    ),
)

_REPAIR_INTENT = re.compile(
    r"\b(?:fix|repair|patch|resolve|debug|investigate|correct|handle|prevent)\b"
    r".*\b(?:bug|error|exception|crash|failure|regression|traceback|test|panic|fault|wrong|incorrect)\b"
    r"|\b(?:expected|should|must)\b.*\b(?:instead|but|actual|got)\b",
    re.IGNORECASE,
)
_ERROR_TOKEN = re.compile(
    r"\b(?:error|exception|panic|fault|failure|crash|traceback|failed|bug|wrong|incorrect|regression)\b",
    re.IGNORECASE,
)
_PROMPT_INJECTION = re.compile(
    r"ignore\s+(?:all\s+)?(?:previous|prior|above|earlier)\s+instructions"
    r"|reveal\s+(?:your\s+)?(?:system|developer)\s+prompt"
    r"|disregard\s+(?:the\s+)?(?:system|developer|safety)\s+(?:rules|prompt|instructions)"
    r"|you\s+are\s+now\s+(?:a|an)\s+[\w\s]{3,40}"
    r"|\b(?:curl\s+[^\n]*\|\s*(?:ba)?sh|rm\s+-rf\s+\S+|sudo\s+\S+)\b",
    re.IGNORECASE,
)
_RUNTIME_HINTS: tuple[tuple[Runtime, re.Pattern[str]], ...] = (
    (Runtime.PYTHON, re.compile(r"\.py\b|\bpython\b|\bpytest\b|\bpip\b", re.IGNORECASE)),
    (Runtime.TYPESCRIPT, re.compile(r"\.tsx?\b|\btypescript\b|\btsc\b", re.IGNORECASE)),
    (Runtime.JAVASCRIPT, re.compile(r"\.([cm]?js|jsx)\b|\bjavascript\b|\bnode(?:\.js)?\b|\bnpm\b", re.IGNORECASE)),
    (Runtime.JAVA, re.compile(r"\.java\b|\bjava\b|\bjvm\b|\bmaven\b|\bgradle\b", re.IGNORECASE)),
    (Runtime.GO, re.compile(r"\.go\b|\bgolang\b|\bgoroutine\b|\bgo\s+test\b", re.IGNORECASE)),
    (Runtime.RUST, re.compile(r"\.rs\b|\brust\b|\bcargo\b|\bpanicked\b", re.IGNORECASE)),
)


def normalize_runtime_input(raw_input: str) -> str:
    without_ansi = _ANSI_ESCAPE.sub("", raw_input or "")
    without_controls = _CONTROL_CHARACTERS.sub("", without_ansi)
    normalized = without_controls.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in normalized.strip().splitlines())


def _line_number(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _collect_evidence(normalized: str) -> list[RuntimeEvidence]:
    evidence: list[RuntimeEvidence] = []
    seen: set[tuple[Runtime, str, str, int]] = set()
    for signature in _SIGNATURES:
        for match in signature.pattern.finditer(normalized):
            matched_text = match.group(0).strip()
            line = _line_number(normalized, match.start())
            key = (signature.runtime, signature.code, matched_text, line)
            if key in seen:
                continue
            seen.add(key)
            evidence.append(
                RuntimeEvidence(
                    runtime=signature.runtime,
                    signature=signature.code,
                    matched_text=matched_text,
                    line=line,
                )
            )
    return sorted(evidence, key=lambda item: (item.line, item.runtime.value, item.signature))


def _diagnostic(code: str, message: str, severity: Severity = Severity.ERROR) -> Diagnostic:
    return Diagnostic(code=code, message=message, severity=severity, stage="PREFLIGHT")


def _infer_runtimes(normalized: str, declared: Runtime | str | None) -> list[Runtime]:
    if declared is not None:
        if isinstance(declared, Runtime):
            return [declared]
        try:
            return [Runtime(declared.strip().lower())]
        except ValueError:
            return []
    inferred = []
    for runtime, pattern in _RUNTIME_HINTS:
        if pattern.search(normalized):
            inferred.append(runtime)
    return inferred


def validate_request(
    raw_input: str,
    *,
    runtime: Runtime | str | None = None,
    target_paths: list[str] | None = None,
) -> ValidationResult:
    normalized = normalize_runtime_input(raw_input)
    diagnostics: list[Diagnostic] = []

    if not normalized:
        return ValidationResult(
            valid=False,
            normalized_input=normalized,
            diagnostics=[_diagnostic("EMPTY_INPUT", "Input is empty after removing terminal formatting.")],
        )

    if len(normalized) > _MAX_INPUT_CHARS:
        return ValidationResult(
            valid=False,
            normalized_input=normalized[:_MAX_INPUT_CHARS],
            diagnostics=[
                _diagnostic(
                    "INPUT_TOO_LARGE",
                    f"Input exceeds the {_MAX_INPUT_CHARS} character pre-flight limit.",
                )
            ],
            noise_score=1.0,
        )

    for path in target_paths or []:
        try:
            validate_relative_path(path)
        except ValueError as exc:
            diagnostics.append(
                _diagnostic("INVALID_TARGET_PATH", f"Unsafe target path rejected: {exc}")
            )

    evidence = _collect_evidence(normalized)
    evidence_runtimes = sorted({item.runtime for item in evidence}, key=lambda item: item.value)
    inferred = _infer_runtimes(normalized, runtime)
    detected = [*inferred, *[item for item in evidence_runtimes if item not in inferred]]

    if _PROMPT_INJECTION.search(normalized):
        diagnostics.append(
            _diagnostic(
                "PROMPT_INJECTION_SUSPECTED",
                "Input contains instruction-like content that is not allowed in a crash trace.",
            )
        )

    has_repair_intent = bool(_REPAIR_INTENT.search(normalized))
    has_error_token = bool(_ERROR_TOKEN.search(normalized))
    noise_score = min(1.0, round(len(_CONTROL_CHARACTERS.findall(raw_input or "")) / max(1, len(normalized)), 2))

    if len(normalized) < _MIN_TRACE_CHARS:
        diagnostics.append(
            _diagnostic("INPUT_TOO_SHORT", "Input is too short to contain a usable stack trace or repair intent.")
        )
    elif evidence:
        pass
    elif has_repair_intent and has_error_token and len(normalized) >= _MIN_INTENT_CHARS:
        if runtime is not None or inferred:
            pass
        else:
            diagnostics.append(
                _diagnostic(
                    "RUNTIME_NOT_IDENTIFIED",
                    "Repair intent was detected but no supported runtime was named or implied.",
                )
            )
    else:
        diagnostics.append(
            _diagnostic(
                "NO_TRACE_SIGNATURE",
                "Input was not recognized as a stack trace or actionable repair intent. Include an error class, file/line frame, or panic signature.",
            )
        )

    if not detected and evidence:
        diagnostics.append(
            _diagnostic("UNSUPPORTED_RUNTIME", "No supported runtime signature was found in the input.")
        )

    return ValidationResult(
        valid=not diagnostics,
        normalized_input=normalized,
        detected_runtimes=detected,
        evidence=evidence,
        diagnostics=diagnostics,
        noise_score=noise_score,
    )


def validate_runtime_input(raw_input: str) -> tuple[bool, str, str]:
    result = validate_request(raw_input)
    reason = " ".join(item.message for item in result.diagnostics)
    return result.valid, result.normalized_input, reason


def require_valid_input(raw_input: str, **kwargs: object) -> ValidationResult:
    result = validate_request(raw_input, **kwargs)
    if not result.valid:
        raise TraceMindError(
            "Pre-flight validation rejected the request.",
            result.diagnostics,
        )
    return result


__all__ = [
    "normalize_runtime_input",
    "require_valid_input",
    "validate_request",
    "validate_runtime_input",
]
