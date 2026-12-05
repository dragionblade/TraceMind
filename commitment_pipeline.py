from pathlib import Path
from typing import Protocol

from schemas import ApprovalPayload, AuditBlock as AuditBlockV2, PRDeliveryResult, blocking_diagnostics
from state_schema import Diagnostic, Severity, TraceMindError

__all__ = [
    "CommitmentError",
    "execute_approved_commitment",
    "run_commitment_pipeline",
]


class CommitmentError(TraceMindError):
    pass


class AuditLedgerV2(Protocol):
    def seal_approved_patch(
        self,
        repo_path: str | Path,
        approval: ApprovalPayload,
    ) -> AuditBlockV2: ...

    def mark_pushed(self, block_hash: str) -> None: ...


class DeliveryEngineV2(Protocol):
    def deliver_approved(
        self,
        approval: ApprovalPayload,
        block: AuditBlockV2,
    ) -> PRDeliveryResult: ...


def _commitment_error(code: str, message: str) -> CommitmentError:
    return CommitmentError(
        message,
        [Diagnostic(code=code, message=message, severity=Severity.ERROR, stage="COMMITMENT")],
    )


def _validate_approval(approval: ApprovalPayload) -> None:
    if approval.status != "VALIDATED":
        raise _commitment_error("APPROVAL_REQUIRED", "Explicit VALIDATED approval is required before commitment.")
    if not approval.reviewer_id.strip():
        raise _commitment_error("REVIEWER_REQUIRED", "A reviewer identity is required before commitment.")
    if approval.verdict.upper() != "PASS":
        raise _commitment_error("VERDICT_NOT_PASS", "Only PASS verdicts may be committed.")
    blockers = blocking_diagnostics(approval.diagnostics)
    if blockers:
        codes = ", ".join(sorted({item.error_code for item in blockers}))
        raise _commitment_error("BLOCKING_DIAGNOSTICS", f"Approved patch contains blocking diagnostics: {codes}")


def execute_approved_commitment(
    approval: ApprovalPayload,
    repo_path: str | Path,
    ledger: AuditLedgerV2,
    delivery: DeliveryEngineV2,
) -> PRDeliveryResult:
    _validate_approval(approval)
    root = Path(repo_path).expanduser().resolve()
    if not root.is_dir():
        raise _commitment_error("REPO_MISSING", f"Repository root does not exist: {root}")
    block = ledger.seal_approved_patch(root, approval)
    result = delivery.deliver_approved(approval, block)
    ledger.mark_pushed(block.hash)
    return result


def run_commitment_pipeline(
    approval: ApprovalPayload,
    repo_path: str | Path,
    ledger: AuditLedgerV2,
    delivery: DeliveryEngineV2,
) -> PRDeliveryResult:
    return execute_approved_commitment(approval, repo_path, ledger, delivery)
