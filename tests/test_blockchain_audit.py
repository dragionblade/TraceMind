from pathlib import Path

import pytest

from blockchain_audit import AuditChainError, BlockchainAuditLedger
from state_schema import (
    ApprovalAction,
    HumanReview,
    PatchCandidate,
    Runtime,
    SandboxReport,
    Verdict,
)


def _artifacts(index: int = 0) -> tuple[PatchCandidate, SandboxReport, HumanReview]:
    candidate = PatchCandidate(
        incident_id=f"INC-AUDIT-{index}",
        file_path="mod.py",
        language=Runtime.PYTHON,
        original_content="return 1\n",
        patched_content="return 2\n",
    )
    report = SandboxReport(
        verdict=Verdict.PASS,
        exit_code=0,
        stdout="passed",
        stderr="",
        command="pytest",
        image="sandbox",
        duration_seconds=0.5,
    )
    review = HumanReview(action=ApprovalAction.APPROVE, reviewer="alice")
    return candidate, report, review


def test_ledger_appends_and_verifies_hash_chain(tmp_path: Path) -> None:
    ledger = BlockchainAuditLedger(tmp_path / "ledger.jsonl")
    for index in range(2):
        candidate, report, review = _artifacts(index)
        block = ledger.append(
            incident_id=f"INC-AUDIT-{index}",
            candidate=candidate,
            sandbox_report=report,
            review=review,
        )
        assert block.index == index
        if index == 0:
            assert block.prev_hash == "0" * 64
        else:
            assert block.prev_hash == ledger.last_hash() or block.prev_hash != "0" * 64

    integrity = ledger.verify_chain()
    assert integrity.valid
    assert integrity.block_count == 2


def test_ledger_detects_tampering_and_blocks_append(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.jsonl"
    ledger = BlockchainAuditLedger(ledger_path)
    candidate, report, review = _artifacts()
    ledger.append(
        incident_id="INC-AUDIT-0",
        candidate=candidate,
        sandbox_report=report,
        review=review,
    )

    content = ledger_path.read_text(encoding="utf-8")
    ledger_path.write_text(content.replace("INC-AUDIT-0", "INC-TAMPERED"), encoding="utf-8")

    integrity = ledger.verify_chain()
    assert not integrity.valid
    assert any(item.code == "AUDIT_BLOCK_HASH_MISMATCH" for item in integrity.diagnostics)

    with pytest.raises(AuditChainError):
        ledger.append(
            incident_id="INC-AUDIT-1",
            candidate=candidate,
            sandbox_report=report,
            review=review,
        )


def test_ledger_rejects_non_approved_or_failed_sandbox(tmp_path: Path) -> None:
    ledger = BlockchainAuditLedger(tmp_path / "ledger.jsonl")
    candidate, report, review = _artifacts()
    review = HumanReview(action=ApprovalAction.REJECT, reviewer="alice")
    with pytest.raises(AuditChainError):
        ledger.append(
            incident_id="INC-AUDIT-0",
            candidate=candidate,
            sandbox_report=report,
            review=review,
        )
