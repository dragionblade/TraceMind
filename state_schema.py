"""Core Pydantic v2 data contracts shared by all TraceMind subsystems."""

from __future__ import annotations

import difflib
import hashlib
import json
import operator
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Callable, Mapping, Protocol, TypedDict

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Runtime(str, Enum):
    PYTHON = "python"
    JAVASCRIPT = "javascript"
    TYPESCRIPT = "typescript"
    JAVA = "java"
    GO = "go"
    RUST = "rust"


class PipelineStatus(str, Enum):
    PENDING = "pending"
    VALIDATING = "validating"
    GENERATING = "generating"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    SANDBOXED = "sandboxed"
    AWAITING_APPROVAL = "awaiting_approval"
    APPROVED = "approved"
    EDITED = "edited"
    AUDITED = "audited"
    DELIVERED = "delivered"
    FAILED = "failed"


class ValidationStage(str, Enum):
    GENERATE = "GENERATE"
    ASTCHECK = "ASTCHECK"
    DEPCHECK = "DEPCHECK"
    BUILDFEEDBACK = "BUILDFEEDBACK"
    ACCEPT = "ACCEPT"
    REJECT = "REJECT"


class ApprovalAction(str, Enum):
    APPROVE = "approve"
    EDIT = "edit"
    REJECT = "reject"


class Verdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    ERROR = "error"


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


RUNTIME_BY_EXTENSION: dict[str, Runtime] = {
    ".py": Runtime.PYTHON,
    ".js": Runtime.JAVASCRIPT,
    ".jsx": Runtime.JAVASCRIPT,
    ".mjs": Runtime.JAVASCRIPT,
    ".cjs": Runtime.JAVASCRIPT,
    ".ts": Runtime.TYPESCRIPT,
    ".tsx": Runtime.TYPESCRIPT,
    ".java": Runtime.JAVA,
    ".go": Runtime.GO,
    ".rs": Runtime.RUST,
}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _json_default(value: Any) -> str:
    if isinstance(value, datetime):
        return value.isoformat().replace("+00:00", "Z")
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    return str(value)


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_json_default,
    )


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_text(payload: str) -> str:
    return sha256_bytes(payload.encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def unified_diff_text(
    original: str,
    patched: str,
    file_path: str = "target",
) -> str:
    return "\n".join(
        difflib.unified_diff(
            original.splitlines(),
            patched.splitlines(),
            fromfile=f"a/{file_path}",
            tofile=f"b/{file_path}",
            lineterm="",
        )
    )


class Diagnostic(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str
    message: str
    severity: Severity = Severity.ERROR
    stage: str | None = None
    file_path: str | None = None
    line: int | None = Field(default=None, ge=1)
    column: int | None = Field(default=None, ge=0)
    node_type: str | None = None
    expected: str | None = None
    actual: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)

    def render(self) -> str:
        location = ""
        if self.file_path:
            location = self.file_path
            if self.line is not None:
                location += f":{self.line}"
            if self.column is not None:
                location += f":{self.column}"
        prefix = f"[{self.code}]"
        if location:
            prefix += f" {location}"
        return f"{prefix} {self.message}"


class TraceMindError(Exception):
    def __init__(self, message: str, diagnostics: list[Diagnostic] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.diagnostics = diagnostics or []


class RuntimeEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    runtime: Runtime
    signature: str
    matched_text: str
    line: int = Field(ge=1)


class ValidationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    valid: bool
    normalized_input: str
    detected_runtimes: list[Runtime] = Field(default_factory=list)
    evidence: list[RuntimeEvidence] = Field(default_factory=list)
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    noise_score: float = Field(default=0.0, ge=0.0, le=1.0)


class EnvironmentMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    runtime: Runtime
    runtime_version: str | None = None
    repository_url: str | None = None
    base_branch: str = "main"
    test_command: str | None = None
    installed_modules: dict[str, str] = Field(default_factory=dict)
    available_symbols: list[str] = Field(default_factory=list)
    symbol_signatures: dict[str, str] = Field(default_factory=dict)
    strict_dependencies: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("available_symbols")
    @classmethod
    def _deduplicate_symbols(cls, value: list[str]) -> list[str]:
        return sorted(set(value))


class SourceFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    language: Runtime
    content: str
    sha256: str = ""

    @model_validator(mode="before")
    @classmethod
    def _derive_hash(cls, data: Any) -> Any:
        if isinstance(data, dict):
            record = dict(data)
            record.setdefault("sha256", sha256_text(str(record.get("content", ""))))
            return record
        return data

    @field_validator("path")
    @classmethod
    def _safe_path(cls, value: str) -> str:
        return validate_relative_path(value)


def validate_relative_path(value: str) -> str:
    path = Path(value.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or not value.strip():
        raise ValueError(f"Path must be a non-empty repository-relative path: {value!r}")
    return path.as_posix()


class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: str
    normalized_trace: str
    target_file: SourceFile
    environment: EnvironmentMetadata
    feedback: list[str] = Field(default_factory=list)
    retry_count: int = Field(default=0, ge=0)
    max_retries: int = Field(default=0, ge=0)


class PatchCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: str
    file_path: str
    language: Runtime
    original_content: str
    patched_content: str
    root_cause_summary: str = ""
    model: str = ""
    generation_attempt: int = Field(default=0, ge=0)
    diff: str = ""
    pre_patch_hash: str = ""
    post_patch_hash: str = ""
    diff_hash: str = ""

    @model_validator(mode="before")
    @classmethod
    def _derive_patch_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            record = dict(data)
            original = str(record.get("original_content", ""))
            patched = str(record.get("patched_content", ""))
            record.setdefault("pre_patch_hash", sha256_text(original))
            record.setdefault("post_patch_hash", sha256_text(patched))
            if not record.get("diff"):
                record["diff"] = unified_diff_text(original, patched, str(record.get("file_path", "target")))
            record.setdefault("diff_hash", sha256_text(str(record["diff"])))
            return record
        return data

    @field_validator("file_path")
    @classmethod
    def _safe_path(cls, value: str) -> str:
        return validate_relative_path(value)

    def revised(self, patched_content: str) -> PatchCandidate:
        return PatchCandidate.model_validate(
            {
                **self.model_dump(exclude={"diff", "pre_patch_hash", "post_patch_hash", "diff_hash"}),
                "patched_content": patched_content,
            }
        )


class ValidationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage: ValidationStage
    passed: bool
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    checked_at: datetime = Field(default_factory=utc_now)
    summary: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class FeedbackEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attempt: int = Field(ge=0)
    stage: ValidationStage
    template: str
    diagnostics: list[Diagnostic] = Field(default_factory=list)


class SandboxConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image: str = "tracemind-sandbox:latest"
    dockerfile_dir: str | None = None
    test_command: str
    timeout_seconds: int = Field(default=120, ge=1, le=3600)
    cpu_limit: float = Field(default=1.0, gt=0, le=32)
    memory_limit: str = "512m"
    pids_limit: int = Field(default=256, ge=16, le=4096)
    tmpfs_size: str = "256m"
    network_mode: str = "none"
    read_only: bool = True
    environment: dict[str, str] = Field(default_factory=dict)

    @field_validator("network_mode")
    @classmethod
    def _network_must_be_disabled(cls, value: str) -> str:
        if value != "none":
            raise ValueError("Sandbox network_mode must be 'none'")
        return value

    @field_validator("read_only")
    @classmethod
    def _root_must_be_read_only(cls, value: bool) -> bool:
        if not value:
            raise ValueError("Sandbox root filesystem must be read-only")
        return value


class SandboxReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Verdict
    exit_code: int | None
    stdout: str
    stderr: str
    command: str
    image: str
    duration_seconds: float = Field(ge=0.0)
    timed_out: bool = False
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    log_hash: str = ""

    @model_validator(mode="before")
    @classmethod
    def _derive_log_hash(cls, data: Any) -> Any:
        if isinstance(data, dict):
            record = dict(data)
            record.setdefault(
                "log_hash",
                sha256_text(
                    canonical_json(
                        {
                            "stdout": record.get("stdout", ""),
                            "stderr": record.get("stderr", ""),
                            "exit_code": record.get("exit_code"),
                            "timed_out": record.get("timed_out", False),
                            "verdict": record.get("verdict"),
                        }
                    )
                ),
            )
            return record
        return data


class ApprovalPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: str
    candidate: PatchCandidate
    ast_report: ValidationReport
    dep_report: ValidationReport
    sandbox_report: SandboxReport
    reviewer_hint: str = ""
    created_at: datetime = Field(default_factory=utc_now)


class HumanReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: ApprovalAction
    reviewer: str
    decided_at: datetime = Field(default_factory=utc_now)
    edited_content: str | None = None
    feedback: str = ""

    @field_validator("reviewer")
    @classmethod
    def _reviewer_required(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Reviewer identity is required")
        return value.strip()


class AuditBlock(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    incident_id: str
    created_at: datetime = Field(default_factory=utc_now)
    pre_patch_hash: str
    post_patch_hash: str
    diff_hash: str
    sandbox_verdict: Verdict
    test_log_hash: str
    reviewer: str
    review_timestamp: datetime
    prev_hash: str
    hash: str = ""

    @model_validator(mode="before")
    @classmethod
    def _derive_hash(cls, data: Any) -> Any:
        if isinstance(data, dict):
            record = dict(data)
            record.setdefault("created_at", utc_now())
            record.setdefault("hash", sha256_text(canonical_json(cls._payload(record))))
            return record
        return data

    @classmethod
    def _payload(cls, data: Mapping[str, Any]) -> dict[str, Any]:
        fields = (
            "index",
            "incident_id",
            "created_at",
            "pre_patch_hash",
            "post_patch_hash",
            "diff_hash",
            "sandbox_verdict",
            "test_log_hash",
            "reviewer",
            "review_timestamp",
            "prev_hash",
        )
        return {field: data.get(field) for field in fields}

    def payload(self) -> dict[str, Any]:
        return self._payload(self.model_dump())

    def compute_hash(self) -> str:
        return sha256_text(canonical_json(self.payload()))


class ChainIntegrity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    valid: bool
    block_count: int = Field(ge=0)
    diagnostics: list[Diagnostic] = Field(default_factory=list)


class DeliveryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: str
    repo_path: str
    candidate: PatchCandidate
    audit_block: AuditBlock
    sandbox_report: SandboxReport
    reviewer: str
    base_branch: str = "main"
    pr_title: str | None = None
    pr_body: str | None = None


class PullRequestResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    branch_name: str
    commit_sha: str = ""
    pr_number: int | None = None
    pr_url: str = ""
    delivered: bool
    diagnostics: list[Diagnostic] = Field(default_factory=list)


class GeneratorCallable(Protocol):
    def __call__(self, request: GenerationRequest) -> str | PatchCandidate | Mapping[str, Any]: ...


class TraceMindState(TypedDict, total=False):
    incident_id: str
    normalized_trace: str
    environment: EnvironmentMetadata
    target_file: SourceFile
    max_retries: int
    attempt: int
    candidate: PatchCandidate
    ast_report: ValidationReport
    dep_report: ValidationReport
    validation_status: PipelineStatus
    feedback_history: list[FeedbackEntry]
    diagnostics: Annotated[list[Diagnostic], operator.add]
    requires_reverification: bool
    patched_workspace: str
    sandbox_report: SandboxReport
    approval_payload: ApprovalPayload
    human_review: HumanReview
    audit_block: AuditBlock
    delivery: PullRequestResult
    status: PipelineStatus


class TraceMindStateModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: str
    normalized_trace: str
    environment: EnvironmentMetadata
    target_file: SourceFile
    max_retries: int = Field(default=3, ge=0, le=10)
    attempt: int = Field(default=0, ge=0)
    candidate: PatchCandidate | None = None
    ast_report: ValidationReport | None = None
    dep_report: ValidationReport | None = None
    validation_status: PipelineStatus = PipelineStatus.PENDING
    feedback_history: list[FeedbackEntry] = Field(default_factory=list)
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    requires_reverification: bool = False
    patched_workspace: str | None = None
    sandbox_report: SandboxReport | None = None
    approval_payload: ApprovalPayload | None = None
    human_review: HumanReview | None = None
    audit_block: AuditBlock | None = None
    delivery: PullRequestResult | None = None
    status: PipelineStatus = PipelineStatus.PENDING


def validate_graph_state(state: Mapping[str, Any]) -> TraceMindStateModel:
    return TraceMindStateModel.model_validate(state)


def graph_state_from_model(model: TraceMindStateModel) -> dict[str, Any]:
    return model.model_dump(mode="python", exclude_none=True)


__all__ = [
    "ApprovalAction",
    "ApprovalPayload",
    "AuditBlock",
    "ChainIntegrity",
    "DeliveryRequest",
    "Diagnostic",
    "EnvironmentMetadata",
    "FeedbackEntry",
    "GenerationRequest",
    "GeneratorCallable",
    "HumanReview",
    "PatchCandidate",
    "PipelineStatus",
    "PullRequestResult",
    "Runtime",
    "RuntimeEvidence",
    "RUNTIME_BY_EXTENSION",
    "SandboxConfig",
    "SandboxReport",
    "Severity",
    "SourceFile",
    "TraceMindError",
    "TraceMindState",
    "TraceMindStateModel",
    "ValidationResult",
    "ValidationStage",
    "ValidationReport",
    "Verdict",
    "canonical_json",
    "graph_state_from_model",
    "sha256_bytes",
    "sha256_file",
    "sha256_text",
    "unified_diff_text",
    "utc_now",
    "validate_graph_state",
    "validate_relative_path",
]
