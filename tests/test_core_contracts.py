import pytest
from pydantic import ValidationError

from state_schema import (
    ApprovalAction,
    AuditBlock,
    HumanReview,
    PatchCandidate,
    Runtime,
    SandboxConfig,
    Verdict,
    canonical_json,
    sha256_text,
    utc_now,
)


def test_patch_candidate_derives_hashes_and_diff() -> None:
    candidate = PatchCandidate(
        incident_id="INC-1",
        file_path="pkg/mod.py",
        language=Runtime.PYTHON,
        original_content="def add(a, b):\n    return a - b\n",
        patched_content="def add(a, b):\n    return a + b\n",
    )
    assert candidate.pre_patch_hash == sha256_text(candidate.original_content)
    assert candidate.post_patch_hash == sha256_text(candidate.patched_content)
    assert candidate.diff_hash == sha256_text(candidate.diff)
    assert "-    return a - b" in candidate.diff
    assert "+    return a + b" in candidate.diff


def test_audit_block_hash_is_deterministic_and_detects_payload_tampering() -> None:
    timestamp = utc_now()
    common = {
        "index": 0,
        "incident_id": "INC-1",
        "created_at": timestamp,
        "pre_patch_hash": "a" * 64,
        "post_patch_hash": "b" * 64,
        "diff_hash": "c" * 64,
        "sandbox_verdict": Verdict.PASS,
        "test_log_hash": "d" * 64,
        "reviewer": "alice",
        "review_timestamp": timestamp,
        "prev_hash": "0" * 64,
    }
    first = AuditBlock(**common)
    second = AuditBlock(**common)
    assert first.hash == second.hash == sha256_text(canonical_json(first.payload()))
    tampered = AuditBlock(**{**common, "pre_patch_hash": "e" * 64, "hash": first.hash})
    assert tampered.compute_hash() != tampered.hash


def test_human_review_requires_reviewer() -> None:
    with pytest.raises(ValidationError):
        HumanReview(action=ApprovalAction.APPROVE, reviewer="   ")


def test_sandbox_config_rejects_insecure_constraints() -> None:
    with pytest.raises(ValidationError):
        SandboxConfig(test_command="pytest", network_mode="bridge")
    with pytest.raises(ValidationError):
        SandboxConfig(test_command="pytest", read_only=False)
