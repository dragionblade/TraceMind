"""Pydantic v2 contracts for the deterministic Module 2 validation graph."""

from __future__ import annotations

import hashlib
import json
import operator
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal, Mapping, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Language = Literal["python", "javascript", "java", "go", "rust"]


class Severity(str, Enum):
    BLOCKING = "BLOCKING"
    WARNING = "WARNING"


class DiagnosticItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    error_code: str
    severity: Severity
    message: str
    line: int = Field(default=1, ge=1)
    column: int = Field(default=1, ge=1)
    language: Language | None = None
    node_type: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)

    @property
    def code(self) -> str:
        return self.error_code

    def render(self) -> str:
        location = f"{self.line}:{self.column}"
        return f"[{self.severity.value}] {self.error_code} {location} {self.message}"


class ImportedSymbol(BaseModel):
    model_config = ConfigDict(extra="forbid")

    module: str
    alias: str | None = None
    symbols: list[str] = Field(default_factory=list)
    line: int = Field(default=1, ge=1)
    column: int = Field(default=1, ge=1)
    raw: str = ""

    @property
    def binding(self) -> str:
        return self.alias or self.module.split(".")[0].split("/")[0].split("::")[0]


class DefinitionSymbol(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    kind: str
    line: int = Field(default=1, ge=1)
    column: int = Field(default=1, ge=1)
    parameters: list[str] = Field(default_factory=list)


class CallArgument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["positional", "keyword", "variadic"]
    name: str | None = None
    expression: str = ""


class CallSite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    qualified_name: str
    receiver: str | None = None
    arguments: list[CallArgument] = Field(default_factory=list)
    line: int = Field(default=1, ge=1)
    column: int = Field(default=1, ge=1)
    dynamic: bool = False
    raw: str = ""


class AttributeChain(BaseModel):
    model_config = ConfigDict(extra="forbid")

    root: str
    parts: list[str]
    line: int = Field(default=1, ge=1)
    column: int = Field(default=1, ge=1)

    @property
    def dotted(self) -> str:
        return ".".join([self.root, *self.parts])


class ExtractedSymbols(BaseModel):
    model_config = ConfigDict(extra="forbid")

    imports: list[ImportedSymbol] = Field(default_factory=list)
    definitions: list[DefinitionSymbol] = Field(default_factory=list)
    calls: list[CallSite] = Field(default_factory=list)
    attributes: list[AttributeChain] = Field(default_factory=list)


class SignatureSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    qualified_name: str
    positional: list[str] = Field(default_factory=list)
    keyword_only: list[str] = Field(default_factory=list)
    required_positional: int = Field(default=0, ge=0)
    required_keywords: list[str] = Field(default_factory=list)
    variadic_positional: str | None = None
    variadic_keyword: str | None = None

    @property
    def expected(self) -> str:
        parts = list(self.positional)
        if self.variadic_positional:
            parts.append(f"*{self.variadic_positional}")
        if self.keyword_only:
            parts.append("*")
            parts.extend(self.keyword_only)
        if self.variadic_keyword:
            parts.append(f"**{self.variadic_keyword}")
        return f"{self.qualified_name}({', '.join(parts)})"

    def validate_arguments(self, call: CallSite) -> tuple[bool, str]:
        positional = [arg for arg in call.arguments if arg.kind in {"positional", "variadic"}]
        keywords = [arg for arg in call.arguments if arg.kind == "keyword"]
        positional_count = len(positional) - sum(1 for arg in positional if arg.kind == "variadic")
        actual = len(call.arguments)
        accepted_positional = len(self.positional)
        accepted_keywords = set(self.positional) | set(self.keyword_only)

        if positional_count < self.required_positional:
            return False, (
                f"{self.qualified_name} expects at least {self.required_positional} "
                f"positional args, got {positional_count}."
            )
        if self.variadic_positional is None and positional_count > accepted_positional:
            return False, (
                f"{self.qualified_name} expects {accepted_positional} positional args, "
                f"got {positional_count}."
            )
        if self.variadic_keyword is None:
            unexpected = [arg.name for arg in keywords if arg.name not in accepted_keywords]
            if unexpected:
                return False, (
                    f"{self.qualified_name} does not accept keyword "
                    f"{', '.join(sorted(str(name) for name in unexpected))}."
                )
        missing = [name for name in self.required_keywords if name not in {arg.name for arg in keywords}]
        if missing:
            return False, f"{self.qualified_name} requires keyword {', '.join(missing)}."
        if self.variadic_keyword is None and self.variadic_positional is None and actual > accepted_positional + len(self.keyword_only):
            return False, f"{self.qualified_name} expects {self.expected}, got {actual} args."
        return True, ""


class EnvironmentContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    language: Language
    installed_modules: dict[str, str] = Field(default_factory=dict)
    standard_library: list[str] = Field(default_factory=list)
    module_symbols: dict[str, list[str]] = Field(default_factory=dict)
    signatures: dict[str, SignatureSpec] = Field(default_factory=dict)
    project_symbols: list[str] = Field(default_factory=list)
    project_files: list[str] = Field(default_factory=list)
    manifest_paths: dict[str, str] = Field(default_factory=dict)
    strict: bool = True

    def known_module(self, module: str) -> bool:
        cleaned = module.strip().strip("`\"'")
        root = cleaned.split(".", 1)[0].split("/", 1)[0].split("::", 1)[0]
        known = {
            *self.standard_library,
            *self.installed_modules.keys(),
            *self.module_symbols.keys(),
            *[
                item.replace("\\", "/").rstrip("/").split("/")[-1].rsplit(".", 1)[0]
                for item in self.project_files
            ],
        }
        lowered = {item.lower() for item in known}
        return cleaned in known or cleaned.lower() in lowered or root in known or root.lower() in lowered

    def symbols_for(self, module: str) -> set[str]:
        for key, symbols in self.module_symbols.items():
            if key == module or key.startswith(f"{module}.") or key.startswith(f"{module}::"):
                return set(symbols)
        return set()


class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: str
    language: Language
    env: EnvironmentContext
    previous_code: str = ""
    constraints: list[str] = Field(default_factory=list)
    iteration: int = Field(default=0, ge=0)
    max_iterations: int = Field(default=3, ge=0)


class TestFailureDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    test_name: str
    message: str
    framework: str = "unknown"
    file_path: str | None = None
    line: int | None = Field(default=None, ge=1)
    column: int | None = Field(default=None, ge=1)


class SandboxResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    exit_code: int | None = None
    timed_out: bool = False
    duration_ms: int = Field(default=0, ge=0)
    stdout: str = ""
    stderr: str = ""
    diagnostics: list[DiagnosticItem] = Field(default_factory=list)
    failures: list[TestFailureDetail] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class ValidationGraphState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: str
    language: Language
    env: EnvironmentContext
    candidate_code: str = ""
    iteration: int = Field(default=0, ge=0)
    max_iterations: int = Field(default=3, ge=0)
    diagnostics: list[DiagnosticItem] = Field(default_factory=list)
    constraints: Annotated[list[str], operator.add] = Field(default_factory=list)
    status: Literal["PENDING", "VALIDATED", "UNRESOLVED"] = "PENDING"
    extracted: ExtractedSymbols | None = None
    ast_ok: bool | None = None
    sandbox_passed: bool | None = None
    diagnostic_history: Annotated[list[list[DiagnosticItem]], operator.add] = Field(default_factory=list)
    final_code: str | None = None


class Generator(Protocol):
    def __call__(self, request: GenerationRequest) -> str: ...


class SandboxRunner(Protocol):
    def __call__(
        self,
        code: str,
        env: EnvironmentContext,
        symbols: ExtractedSymbols | None = None,
    ) -> SandboxResult: ...


def blocking_diagnostics(diagnostics: list[DiagnosticItem]) -> list[DiagnosticItem]:
    return [item for item in diagnostics if item.severity is Severity.BLOCKING]


def syntax_diagnostics(diagnostics: list[DiagnosticItem]) -> list[DiagnosticItem]:
    return [item for item in diagnostics if item.error_code == "SYNTAX_ERROR"]


def utc_iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def canonical_digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def text_digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class AuditBlock(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    incident_id: str
    timestamp_iso: str = Field(default_factory=utc_iso_now)
    prev_hash: str
    pre_hash: str
    post_hash: str
    diff_hash: str
    diagnostics_hash: str
    reviewer_id: str
    verdict: str = "PASS"
    pushed: bool = False
    hash: str = ""

    @field_validator("reviewer_id")
    @classmethod
    def _reviewer_required(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("A reviewer identity is required for an audit block.")
        return value.strip()

    @classmethod
    def payload_fields(cls, data: Mapping[str, Any]) -> list[str]:
        return [
            str(data["index"]),
            str(data["timestamp_iso"]),
            str(data["prev_hash"]),
            str(data["pre_hash"]),
            str(data["post_hash"]),
            str(data["diff_hash"]),
            str(data["diagnostics_hash"]),
            str(data["reviewer_id"]),
        ]

    @classmethod
    def canonical_payload(cls, data: Mapping[str, Any]) -> str:
        return "|".join(f"{len(field)}:{field}" for field in cls.payload_fields(data))

    @classmethod
    def compute_hash_for(cls, data: Mapping[str, Any]) -> str:
        return text_digest(cls.canonical_payload(data))

    @model_validator(mode="before")
    @classmethod
    def _derive_hash(cls, data: Any) -> Any:
        if isinstance(data, dict):
            record = dict(data)
            record.setdefault("timestamp_iso", utc_iso_now())
            record.setdefault("pushed", False)
            record.setdefault("hash", cls.compute_hash_for(record))
            return record
        return data

    @property
    def short_hash(self) -> str:
        return self.hash[:12]

    def canonical_string(self) -> str:
        return self.canonical_payload(self.model_dump())

    def compute_hash(self) -> str:
        return self.compute_hash_for(self.model_dump())


class ApprovalPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["VALIDATED"] = "VALIDATED"
    incident_id: str
    target_path: str
    pre_content: str
    post_content: str
    unified_diff: str
    reviewer_id: str
    diagnostics: list[DiagnosticItem] = Field(default_factory=list)
    verdict: str = "PASS"
    root_cause_summary: str = ""
    base_branch: str = "main"

    @field_validator("reviewer_id")
    @classmethod
    def _reviewer_required(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("A reviewer identity is required after HITL approval.")
        return value.strip()

    @field_validator("target_path")
    @classmethod
    def _relative_target(cls, value: str) -> str:
        path = Path(value)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Approved target_path must be relative to the repository root.")
        return path.as_posix()

    @property
    def diagnostics_payload(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "diagnostics": [item.model_dump(mode="json") for item in self.diagnostics],
        }


class AuditChainIntegrity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    valid: bool
    block_count: int = Field(ge=0)
    diagnostics: list[DiagnosticItem] = Field(default_factory=list)


class PRDeliveryResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    branch_name: str
    commit_sha: str
    block_hash: str
    block_index: int = Field(ge=0)
    pr_number: int | None = None
    pr_url: str = ""
    delivered: bool = True
    diagnostics: list[DiagnosticItem] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


__all__ = [
    "ApprovalPayload",
    "AuditBlock",
    "AuditChainIntegrity",
    "AttributeChain",
    "CallArgument",
    "CallSite",
    "DefinitionSymbol",
    "DiagnosticItem",
    "EnvironmentContext",
    "ExtractedSymbols",
    "GenerationRequest",
    "Generator",
    "ImportedSymbol",
    "Language",
    "PRDeliveryResult",
    "SandboxResult",
    "SandboxRunner",
    "Severity",
    "SignatureSpec",
    "TestFailureDetail",
    "ValidationGraphState",
    "blocking_diagnostics",
    "canonical_digest",
    "syntax_diagnostics",
    "text_digest",
    "utc_iso_now",
]
