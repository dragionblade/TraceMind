"""End-to-end TraceMind orchestration graph with a HITL approval boundary."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field, field_validator

from approval_interface import approval_gate
from blockchain_audit import BlockchainAuditLedger
from git_pr_automation import GitPRAutomation
from input_validation import validate_request
from sandbox_verifier import DockerSandboxVerifier, suggest_test_command
from state_schema import (
    ApprovalAction,
    DeliveryRequest,
    Diagnostic,
    EnvironmentMetadata,
    GenerationRequest,
    GeneratorCallable,
    PipelineStatus,
    Runtime,
    SandboxConfig,
    SandboxReport,
    Severity,
    SourceFile,
    TraceMindError,
    TraceMindState,
    Verdict,
    validate_relative_path,
)
from validation_graph import ParserFactory, run_validation_graph


class PipelineRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: str
    raw_trace: str
    repo_path: str
    target_path: str
    environment: EnvironmentMetadata
    runtime_hint: Runtime | None = None
    max_retries: int = Field(default=3, ge=0, le=10)
    test_command: str | None = None
    timeout_seconds: int = Field(default=120, ge=1, le=3600)
    cpu_limit: float = Field(default=1.0, gt=0, le=32)
    memory_limit: str = "512m"
    ledger_path: str
    repo_slug: str | None = None
    base_branch: str = "main"
    reviewer: str
    thread_id: str = "tracemind-pipeline"

    @field_validator("target_path")
    @classmethod
    def _safe_target_path(cls, value: str) -> str:
        return validate_relative_path(value)

    @field_validator("reviewer")
    @classmethod
    def _reviewer_required(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("A reviewer identity is required for HITL approval.")
        return value.strip()


@dataclass
class PipelineDependencies:
    generator: GeneratorCallable
    sandbox_verifier: DockerSandboxVerifier | None = None
    audit_ledger: BlockchainAuditLedger | None = None
    git_automation: GitPRAutomation | None = None
    parser_factory: ParserFactory | None = None
    graph: Any | None = None


def _diagnostic(code: str, message: str, severity: Severity = Severity.ERROR) -> Diagnostic:
    return Diagnostic(code=code, message=message, severity=severity, stage="PIPELINE")


def _initial_state(request: PipelineRequest) -> TraceMindState:
    repo_path = Path(request.repo_path).expanduser().resolve()
    target_path = repo_path / request.target_path
    if not target_path.is_file():
        raise TraceMindError(
            f"Target file does not exist: {target_path}",
            [_diagnostic("TARGET_FILE_MISSING", f"Target file does not exist: {target_path}")],
        )
    environment = request.environment.model_copy(deep=True)
    environment.metadata["reviewer"] = request.reviewer
    return {
        "incident_id": request.incident_id,
        "normalized_trace": "",
        "environment": environment,
        "target_file": SourceFile(
            path=request.target_path,
            language=environment.runtime,
            content=target_path.read_text(encoding="utf-8"),
        ),
        "max_retries": request.max_retries,
        "attempt": 0,
        "diagnostics": [],
        "status": PipelineStatus.PENDING,
    }


def _make_preflight(request: PipelineRequest):
    def preflight(state: TraceMindState) -> dict[str, Any]:
        try:
            result = validate_request(
                request.raw_trace,
                runtime=request.runtime_hint or state["environment"].runtime,
                target_paths=[request.target_path],
            )
            if not result.valid:
                return {
                    "status": PipelineStatus.FAILED,
                    "diagnostics": result.diagnostics,
                }
            environment = state["environment"]
            if request.runtime_hint is not None:
                environment.runtime = request.runtime_hint
            return {
                "normalized_trace": result.normalized_input,
                "environment": environment,
                "target_file": state["target_file"].model_copy(
                    update={"language": environment.runtime}
                ),
                "diagnostics": result.diagnostics,
                "status": PipelineStatus.VALIDATING,
            }
        except Exception as exc:
            return {
                "status": PipelineStatus.FAILED,
                "diagnostics": [_diagnostic("PREFLIGHT_FAILED", f"Pre-flight validation failed: {exc}")],
            }

    return preflight


def _make_validate(request: PipelineRequest, dependencies: PipelineDependencies):
    def validate(state: TraceMindState) -> dict[str, Any]:
        candidate = state.get("candidate")
        editing = bool(state.get("requires_reverification")) and candidate is not None
        generator: GeneratorCallable
        if editing:
            generator = lambda _: str(candidate.patched_content)
        else:
            generator = dependencies.generator
        source = state["target_file"]
        if editing and candidate is not None:
            source = SourceFile(
                path=candidate.file_path,
                language=candidate.language,
                content=candidate.original_content,
            )
        generation_request = GenerationRequest(
            incident_id=state["incident_id"],
            normalized_trace=state["normalized_trace"],
            target_file=source,
            environment=state["environment"],
            max_retries=request.max_retries,
        )
        try:
            result, typed = run_validation_graph(
                generation_request,
                generator,
                parser_factory=dependencies.parser_factory,
                thread_id=f"{request.thread_id}-validation",
            )
            if typed.validation_status != PipelineStatus.ACCEPTED or typed.candidate is None:
                return {
                    "status": PipelineStatus.FAILED,
                    "validation_status": typed.validation_status,
                    "diagnostics": list(typed.diagnostics) or [
                        _diagnostic("VALIDATION_REJECTED", "Validation graph did not accept a candidate.")
                    ],
                }
            return {
                "candidate": typed.candidate,
                "ast_report": typed.ast_report,
                "dep_report": typed.dep_report,
                "validation_status": PipelineStatus.ACCEPTED,
                "requires_reverification": False,
                "attempt": int(result.get("attempt", 0)),
                "diagnostics": list(typed.diagnostics),
                "status": PipelineStatus.VALIDATING,
            }
        except TraceMindError as exc:
            return {"status": PipelineStatus.FAILED, "diagnostics": exc.diagnostics}
        except Exception as exc:
            return {
                "status": PipelineStatus.FAILED,
                "diagnostics": [_diagnostic("VALIDATION_FAILED", f"Validation graph failed: {type(exc).__name__}: {exc}")],
            }

    return validate


def _prepare_workspace(repo_path: Path, target_path: str, patched_content: str) -> Path:
    workspace = Path(tempfile.mkdtemp(prefix="tracemind-sandbox-"))
    ignore = shutil.ignore_patterns(".git", "node_modules", "__pycache__", ".venv", "venv")
    shutil.copytree(repo_path, workspace, dirs_exist_ok=True, ignore=ignore)
    destination = workspace / target_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(patched_content, encoding="utf-8")
    return workspace


def _make_sandbox(request: PipelineRequest, dependencies: PipelineDependencies):
    def sandbox(state: TraceMindState) -> dict[str, Any]:
        candidate = state.get("candidate")
        if candidate is None:
            return {
                "status": PipelineStatus.FAILED,
                "diagnostics": [_diagnostic("SANDBOX_PRECONDITION_FAILED", "No candidate is available for sandboxing.")],
            }
        verifier = dependencies.sandbox_verifier or DockerSandboxVerifier()
        command = request.test_command or state["environment"].test_command or suggest_test_command(
            candidate.language,
            Path(request.repo_path),
        )
        config = SandboxConfig(
            image="tracemind-sandbox:latest",
            test_command=command,
            timeout_seconds=request.timeout_seconds,
            cpu_limit=request.cpu_limit,
            memory_limit=request.memory_limit,
        )
        workspace: Path | None = None
        report: SandboxReport | None = None
        try:
            workspace = _prepare_workspace(Path(request.repo_path), candidate.file_path, candidate.patched_content)
            report = verifier.verify(workspace, config)
        except Exception as exc:
            return {
                "status": PipelineStatus.FAILED,
                "diagnostics": [_diagnostic("SANDBOX_PREPARATION_FAILED", f"Sandbox preparation failed: {exc}")],
            }
        finally:
            if workspace is not None:
                try:
                    shutil.rmtree(workspace, ignore_errors=False)
                except Exception as exc:
                    warning = _diagnostic(
                        "SANDBOX_WORKSPACE_CLEANUP_FAILED",
                        f"Temporary sandbox workspace cleanup failed: {exc}",
                        Severity.WARNING,
                    )
                    if report is not None:
                        report.diagnostics.append(warning)

        if report.verdict != Verdict.PASS:
            return {
                "sandbox_report": report,
                "status": PipelineStatus.FAILED,
                "diagnostics": report.diagnostics,
            }
        return {
            "sandbox_report": report,
            "status": PipelineStatus.SANDBOXED,
            "diagnostics": report.diagnostics,
        }

    return sandbox


def _make_audit(request: PipelineRequest, dependencies: PipelineDependencies):
    def audit(state: TraceMindState) -> dict[str, Any]:
        review = state.get("human_review")
        candidate = state.get("candidate")
        report = state.get("sandbox_report")
        if review is None or candidate is None or report is None:
            return {
                "status": PipelineStatus.FAILED,
                "diagnostics": [_diagnostic("AUDIT_PRECONDITION_FAILED", "Approval and verification artifacts are required.")],
            }
        ledger = dependencies.audit_ledger or BlockchainAuditLedger(request.ledger_path)
        try:
            block = ledger.append(
                incident_id=request.incident_id,
                candidate=candidate,
                sandbox_report=report,
                review=review,
            )
            return {
                "audit_block": block,
                "status": PipelineStatus.AUDITED,
                "diagnostics": [
                    Diagnostic(
                        code="AUDIT_SEALED",
                        message=f"Audit block {block.index} sealed with hash {block.hash}.",
                        severity=Severity.INFO,
                        stage="AUDIT",
                    )
                ],
            }
        except TraceMindError as exc:
            return {"status": PipelineStatus.FAILED, "diagnostics": exc.diagnostics}
        except Exception as exc:
            return {
                "status": PipelineStatus.FAILED,
                "diagnostics": [_diagnostic("AUDIT_FAILED", f"Audit append failed: {exc}")],
            }

    return audit


def _make_delivery(request: PipelineRequest, dependencies: PipelineDependencies):
    def deliver(state: TraceMindState) -> dict[str, Any]:
        candidate = state.get("candidate")
        report = state.get("sandbox_report")
        block = state.get("audit_block")
        if candidate is None or report is None or block is None:
            return {
                "status": PipelineStatus.FAILED,
                "diagnostics": [_diagnostic("DELIVERY_PRECONDITION_FAILED", "Patch, sandbox report, and audit block are required.")],
            }
        automation = dependencies.git_automation or GitPRAutomation(
            request.repo_path,
            repo_slug=request.repo_slug,
            base_branch=request.base_branch,
        )
        delivery_request = DeliveryRequest(
            incident_id=request.incident_id,
            repo_path=request.repo_path,
            candidate=candidate,
            audit_block=block,
            sandbox_report=report,
            reviewer=request.reviewer,
            base_branch=request.base_branch,
        )
        try:
            result = automation.deliver(delivery_request)
            return {
                "delivery": result,
                "status": PipelineStatus.DELIVERED,
                "diagnostics": result.diagnostics,
            }
        except TraceMindError as exc:
            return {"status": PipelineStatus.FAILED, "diagnostics": exc.diagnostics}
        except Exception as exc:
            return {
                "status": PipelineStatus.FAILED,
                "diagnostics": [_diagnostic("DELIVERY_FAILED", f"Delivery failed: {exc}")],
            }

    return deliver


def build_pipeline_graph(request: PipelineRequest, dependencies: PipelineDependencies) -> Any:
    builder = StateGraph(TraceMindState)
    builder.add_node("PREFLIGHT", _make_preflight(request))
    builder.add_node("VALIDATE", _make_validate(request, dependencies))
    builder.add_node("SANDBOX", _make_sandbox(request, dependencies))
    builder.add_node("APPROVAL", approval_gate)
    builder.add_node("AUDIT", _make_audit(request, dependencies))
    builder.add_node("DELIVERY", _make_delivery(request, dependencies))
    builder.add_edge(START, "PREFLIGHT")
    builder.add_conditional_edges(
        "PREFLIGHT",
        lambda state: "VALIDATE" if state.get("status") != PipelineStatus.FAILED else END,
        {"VALIDATE": "VALIDATE", END: END},
    )
    builder.add_conditional_edges(
        "VALIDATE",
        lambda state: "SANDBOX" if state.get("status") == PipelineStatus.VALIDATING else END,
        {"SANDBOX": "SANDBOX", END: END},
    )
    builder.add_conditional_edges(
        "SANDBOX",
        lambda state: "APPROVAL" if state.get("status") == PipelineStatus.SANDBOXED else END,
        {"APPROVAL": "APPROVAL", END: END},
    )
    builder.add_conditional_edges(
        "APPROVAL",
        lambda state: _approval_route(state),
        {
            "VALIDATE": "VALIDATE",
            "AUDIT": "AUDIT",
            END: END,
        },
    )
    builder.add_conditional_edges(
        "AUDIT",
        lambda state: "DELIVERY" if state.get("status") == PipelineStatus.AUDITED else END,
        {"DELIVERY": "DELIVERY", END: END},
    )
    builder.add_edge("DELIVERY", END)
    return builder.compile(checkpointer=MemorySaver())


def _approval_route(state: TraceMindState) -> str:
    review = state.get("human_review")
    if review is None:
        return END
    if review.action == ApprovalAction.REJECT:
        return END
    if state.get("requires_reverification"):
        return "VALIDATE"
    return "AUDIT"


def _get_graph(request: PipelineRequest, dependencies: PipelineDependencies) -> Any:
    if dependencies.graph is None:
        dependencies.graph = build_pipeline_graph(request, dependencies)
    return dependencies.graph


def run_pipeline(
    request: PipelineRequest,
    dependencies: PipelineDependencies,
    *,
    command: Command | None = None,
    thread_id: str | None = None,
) -> dict[str, Any]:
    graph = _get_graph(request, dependencies)
    config = {"configurable": {"thread_id": thread_id or request.thread_id}}
    payload: Any = command if command is not None else _initial_state(request)
    result = graph.invoke(payload, config=config)
    return dict(result)


def stream_pipeline(
    request: PipelineRequest,
    dependencies: PipelineDependencies,
    *,
    command: Command | None = None,
    thread_id: str | None = None,
) -> Iterator[dict[str, Any]]:
    graph = _get_graph(request, dependencies)
    config = {"configurable": {"thread_id": thread_id or request.thread_id}}
    payload: Any = command if command is not None else _initial_state(request)
    for state in graph.stream(payload, config=config, stream_mode="values"):
        yield dict(state)


__all__ = [
    "PipelineDependencies",
    "PipelineRequest",
    "build_pipeline_graph",
    "run_pipeline",
    "stream_pipeline",
]
