"""Human-in-the-loop approval boundaries: LangGraph interrupt and Streamlit card."""

from __future__ import annotations

import html
from collections.abc import Callable
from typing import Any, Protocol

from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict
import streamlit as st

from state_schema import (
    ApprovalAction,
    ApprovalPayload,
    Diagnostic,
    HumanReview,
    Severity,
    TraceMindError,
    TraceMindState,
    utc_now,
)


class ApprovalCallbacks(Protocol):
    def on_approve(self, edited_content: str) -> None: ...

    def on_edit(self, edited_content: str) -> None: ...

    def on_reject(self) -> None: ...


class ApprovalCardData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: str
    file_path: str
    original_content: str
    patched_content: str
    diff: str
    ast_summary: str
    dep_summary: str
    sandbox_summary: str
    reviewer_hint: str = ""


def _escape_diff_line(line: str) -> str:
    return html.escape(line)


def render_color_diff_html(diff: str) -> str:
    if not diff:
        return "<pre class='tm-diff'>No changes</pre>"
    rendered: list[str] = []
    for line in diff.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            css_class = "tm-file"
        elif line.startswith("@@"):
            css_class = "tm-hunk"
        elif line.startswith("+"):
            css_class = "tm-add"
        elif line.startswith("-"):
            css_class = "tm-del"
        else:
            css_class = "tm-context"
        rendered.append(f"<span class='{css_class}'>{_escape_diff_line(line)}</span>")
    return (
        "<style>"
        ".tm-diff{background:#0d1117;color:#c9d1d9;padding:12px;border-radius:6px;overflow:auto;}"
        ".tm-add{color:#3fb950;display:block;}.tm-del{color:#f85149;display:block;}"
        ".tm-hunk{color:#79c0ff;display:block;}.tm-file{color:#d2a8ff;display:block;}"
        ".tm-context{color:#c9d1d9;display:block;}"
        "</style>"
        f"<pre class='tm-diff'>{''.join(rendered)}</pre>"
    )


def _render_status_block(label: str, passed: bool, summary: str) -> None:
    if passed:
        st.success(f"**{label}: PASS** — {summary}")
    else:
        st.error(f"**{label}: FAIL** — {summary}")


def render_approval_card(
    data: ApprovalCardData,
    callbacks: ApprovalCallbacks | None = None,
) -> ApprovalAction | None:
    key = data.incident_id.replace("-", "_")
    with st.container(border=True):
        st.subheader("Action Approval Card")
        st.caption(f"Incident: {data.incident_id}")
        st.caption(f"Target: {data.file_path}")
        st.markdown(render_color_diff_html(data.diff), unsafe_allow_html=True)
        _render_status_block("ASTCHECK", bool(data.ast_summary.startswith("PASS")), data.ast_summary)
        _render_status_block("DEPCHECK", bool(data.dep_summary.startswith("PASS")), data.dep_summary)
        _render_status_block("SANDBOX", bool(data.sandbox_summary.startswith("PASS")), data.sandbox_summary)

        edited_content = st.text_area(
            "Verified patch (editable)",
            value=data.patched_content,
            height=260,
            key=f"approval_editor_{key}",
        )
        approve_clicked = st.button("Approve", type="primary", key=f"approval_approve_{key}")
        edit_clicked = st.button("Edit", key=f"approval_edit_{key}")
        reject_clicked = st.button("Reject", key=f"approval_reject_{key}")

    if reject_clicked:
        if callbacks is not None:
            callbacks.on_reject()
        return ApprovalAction.REJECT
    if edit_clicked:
        if not edited_content.strip():
            st.error("Edited patch cannot be empty.")
            return None
        if callbacks is not None:
            callbacks.on_edit(edited_content)
        return ApprovalAction.EDIT
    if approve_clicked:
        if edited_content != data.patched_content:
            if callbacks is not None:
                callbacks.on_edit(edited_content)
            return ApprovalAction.EDIT
        if callbacks is not None:
            callbacks.on_approve(edited_content)
        return ApprovalAction.APPROVE
    return None


def approval_payload_to_card(payload: ApprovalPayload) -> ApprovalCardData:
    sandbox = payload.sandbox_report
    sandbox_summary = (
        f"{'PASS' if sandbox.verdict.value == 'pass' else 'FAIL'} — "
        f"exit={sandbox.exit_code}, duration={sandbox.duration_seconds:.2f}s"
    )
    return ApprovalCardData(
        incident_id=payload.incident_id,
        file_path=payload.candidate.file_path,
        original_content=payload.candidate.original_content,
        patched_content=payload.candidate.patched_content,
        diff=payload.candidate.diff,
        ast_summary=f"{'PASS' if payload.ast_report.passed else 'FAIL'} — {payload.ast_report.summary}",
        dep_summary=f"{'PASS' if payload.dep_report.passed else 'FAIL'} — {payload.dep_report.summary}",
        sandbox_summary=sandbox_summary,
        reviewer_hint=payload.reviewer_hint,
    )


def _require_reviewer(value: object, payload: ApprovalPayload) -> str:
    reviewer = ""
    if isinstance(value, str) and value.strip():
        reviewer = value.strip()
    elif isinstance(value, dict):
        for key in ("reviewer", "identity", "user", "reviewer_id"):
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                reviewer = candidate.strip()
                break
    reviewer = reviewer or payload.reviewer_hint.strip()
    if not reviewer:
        raise TraceMindError(
            "Human review requires a reviewer identity.",
            [
                Diagnostic(
                    code="REVIEWER_REQUIRED",
                    message="Supply reviewer identity in the interrupt response or environment metadata.",
                    severity=Severity.ERROR,
                    stage="APPROVAL",
                )
            ],
        )
    return reviewer


def parse_review_decision(decision: object, payload: ApprovalPayload) -> HumanReview:
    if isinstance(decision, HumanReview):
        return decision
    if decision is True:
        action = ApprovalAction.APPROVE
        values: dict[str, Any] = {}
    elif decision is False:
        action = ApprovalAction.REJECT
        values = {}
    elif isinstance(decision, ApprovalAction):
        action = decision
        values = {}
    elif isinstance(decision, str):
        normalized = decision.strip().lower()
        if normalized in {"approve", "approved", "yes", "true"}:
            action = ApprovalAction.APPROVE
        elif normalized in {"edit", "edited", "revise"}:
            action = ApprovalAction.EDIT
        elif normalized in {"reject", "rejected", "no", "false"}:
            action = ApprovalAction.REJECT
        else:
            raise TraceMindError(
                f"Unknown approval action: {decision!r}",
                [Diagnostic(code="REVIEW_ACTION_INVALID", message=f"Unknown approval action: {decision!r}", stage="APPROVAL")],
            )
        values = {}
    elif isinstance(decision, dict):
        values = dict(decision)
        raw_action = values.get("action")
        if raw_action is None:
            approved = values.get("approved", True)
            if isinstance(approved, bool):
                action = ApprovalAction.APPROVE if approved else ApprovalAction.REJECT
            else:
                action = ApprovalAction.APPROVE
        else:
            try:
                action = ApprovalAction(str(raw_action).strip().lower())
            except ValueError as exc:
                raise TraceMindError(
                    f"Unknown approval action: {raw_action!r}",
                    [Diagnostic(code="REVIEW_ACTION_INVALID", message=f"Unknown approval action: {raw_action!r}", stage="APPROVAL")],
                ) from exc
    else:
        raise TraceMindError(
            f"Unsupported approval response type: {type(decision).__name__}",
            [Diagnostic(code="REVIEW_RESPONSE_INVALID", message="Interrupt response must be a decision mapping or string.", stage="APPROVAL")],
        )

    reviewer = _require_reviewer(decision, payload)
    edited = values.get("edited_content", values.get("new_snippet"))
    if edited is not None and not isinstance(edited, str):
        raise TraceMindError(
            "Edited patch content must be a string.",
            [Diagnostic(code="REVIEW_EDIT_INVALID", message="edited_content must be a string.", stage="APPROVAL")],
        )
    if action == ApprovalAction.EDIT and (edited is None or not str(edited).strip()):
        raise TraceMindError(
            "Edit approvals require edited patch content.",
            [Diagnostic(code="REVIEW_EDIT_REQUIRED", message="Provide edited_content when action is 'edit'.", stage="APPROVAL")],
        )

    feedback = values.get("feedback", "")
    return HumanReview(
        action=action,
        reviewer=reviewer,
        decided_at=utc_now(),
        edited_content=str(edited) if edited is not None else None,
        feedback=str(feedback) if feedback else "",
    )


def build_approval_payload(
    state: TraceMindState,
    *,
    reviewer_hint: str = "",
) -> ApprovalPayload:
    candidate = state.get("candidate")
    ast_report = state.get("ast_report")
    dep_report = state.get("dep_report")
    sandbox_report = state.get("sandbox_report")
    if candidate is None or ast_report is None or dep_report is None or sandbox_report is None:
        raise TraceMindError(
            "Approval payload requires an accepted, statically verified, sandboxed candidate.",
            [Diagnostic(code="APPROVAL_PRECONDITION_FAILED", message="Missing validation or sandbox report.", stage="APPROVAL")],
        )
    return ApprovalPayload(
        incident_id=state["incident_id"],
        candidate=candidate,
        ast_report=ast_report,
        dep_report=dep_report,
        sandbox_report=sandbox_report,
        reviewer_hint=reviewer_hint,
    )


def approval_gate(state: TraceMindState) -> dict[str, Any]:
    hint = ""
    environment = state.get("environment")
    if environment is not None:
        raw_hint = environment.metadata.get("reviewer")
        if isinstance(raw_hint, str):
            hint = raw_hint
    payload = build_approval_payload(state, reviewer_hint=hint)
    decision = interrupt(payload.model_dump(mode="json"))
    review = parse_review_decision(decision, payload)

    if review.action == ApprovalAction.REJECT:
        return {
            "human_review": review,
            "status": "rejected",
            "diagnostics": [
                Diagnostic(
                    code="HUMAN_REJECTED",
                    message=f"Patch rejected by reviewer {review.reviewer}.",
                    stage="APPROVAL",
                )
            ],
        }
    if review.action == ApprovalAction.EDIT:
        candidate = payload.candidate.revised(str(review.edited_content))
        return {
            "human_review": review,
            "candidate": candidate,
            "requires_reverification": True,
            "validation_status": "pending",
            "status": "edited",
            "diagnostics": [
                Diagnostic(
                    code="HUMAN_EDITED",
                    message=f"Patch edited by reviewer {review.reviewer}; re-verification required.",
                    severity=Severity.INFO,
                    stage="APPROVAL",
                )
            ],
        }
    return {
        "human_review": review,
        "requires_reverification": False,
        "status": "approved",
        "diagnostics": [
            Diagnostic(
                code="HUMAN_APPROVED",
                message=f"Patch approved by reviewer {review.reviewer}.",
                severity=Severity.INFO,
                stage="APPROVAL",
            )
        ],
    }


__all__ = [
    "ApprovalCallbacks",
    "ApprovalCardData",
    "approval_gate",
    "approval_payload_to_card",
    "build_approval_payload",
    "parse_review_decision",
    "render_approval_card",
    "render_color_diff_html",
]
