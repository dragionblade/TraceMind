import pytest

import approval_interface as ai
from state_schema import (
    ApprovalAction,
    ApprovalPayload,
    PatchCandidate,
    Runtime,
    SandboxReport,
    TraceMindState,
    ValidationReport,
    ValidationStage,
    Verdict,
)


def _state() -> TraceMindState:
    candidate = PatchCandidate(
        incident_id="INC-APPROVAL",
        file_path="mod.py",
        language=Runtime.PYTHON,
        original_content="return 1\n",
        patched_content="return 2\n",
        root_cause_summary="wrong constant",
    )
    return {
        "incident_id": "INC-APPROVAL",
        "candidate": candidate,
        "ast_report": ValidationReport(stage=ValidationStage.ASTCHECK, passed=True, summary="clean"),
        "dep_report": ValidationReport(stage=ValidationStage.DEPCHECK, passed=True, summary="resolved"),
        "sandbox_report": SandboxReport(
            verdict=Verdict.PASS,
            exit_code=0,
            stdout="ok",
            stderr="",
            command="pytest",
            image="sandbox",
            duration_seconds=1.0,
        ),
        "diagnostics": [],
    }


def _payload() -> ApprovalPayload:
    state = _state()
    return ai.build_approval_payload(state, reviewer_hint="alice")


def test_parse_review_decision_supports_approve_edit_reject() -> None:
    payload = _payload()
    assert ai.parse_review_decision(True, payload).action == ApprovalAction.APPROVE
    assert ai.parse_review_decision("reject", payload).action == ApprovalAction.REJECT
    edited = ai.parse_review_decision(
        {"action": "edit", "reviewer": "bob", "edited_content": "return 3\n"},
        payload,
    )
    assert edited.action == ApprovalAction.EDIT
    assert edited.edited_content == "return 3\n"


def test_parse_review_decision_requires_identity_and_edit_content() -> None:
    payload = ApprovalPayload(**{**_payload().model_dump(), "reviewer_hint": ""})
    with pytest.raises(Exception, match="reviewer identity"):
        ai.parse_review_decision(True, payload)
    with pytest.raises(Exception, match="edited patch content"):
        ai.parse_review_decision({"action": "edit", "reviewer": "alice"}, payload)


def test_approval_gate_approve_resumes_with_review(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ai, "interrupt", lambda _: {"action": "approve", "reviewer": "alice"})
    result = ai.approval_gate(_state())
    assert result["status"] == "approved"
    assert result["human_review"].reviewer == "alice"


def test_approval_gate_edit_requires_reverification(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        ai,
        "interrupt",
        lambda _: {"action": "edit", "reviewer": "bob", "edited_content": "return 9\n"},
    )
    result = ai.approval_gate(_state())
    assert result["status"] == "edited"
    assert result["requires_reverification"] is True
    assert result["candidate"].patched_content == "return 9\n"


def test_render_color_diff_html_marks_additions_and_deletions() -> None:
    rendered = ai.render_color_diff_html("--- a/x\n+++ b/x\n-return 1\n+return 2\n")
    assert "tm-add" in rendered
    assert "tm-del" in rendered
    assert "&lt;" in ai.render_color_diff_html("-return <bad>\n")
