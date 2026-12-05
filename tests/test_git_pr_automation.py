from pathlib import Path
from typing import Any

import git

from git_pr_automation import GitPRAutomation
from state_schema import (
    ApprovalAction,
    AuditBlock,
    DeliveryRequest,
    HumanReview,
    PatchCandidate,
    Runtime,
    SandboxReport,
    Verdict,
    utc_now,
)


class FakeResponse:
    def __init__(self, status_code: int, payload: Any) -> None:
        self.status_code = status_code
        self.payload = payload
        self.text = str(payload)

    def json(self) -> Any:
        return self.payload


class FakeSession:
    def __init__(self) -> None:
        self.get_calls: list[str] = []
        self.post_calls: list[dict[str, Any]] = []

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.get_calls.append(url)
        return FakeResponse(200, [])

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.post_calls.append(dict(kwargs["json"]))
        return FakeResponse(201, {"number": 7, "html_url": "https://github.com/o/r/pull/7"})


def _request(repo_path: Path, base_branch: str, content: str) -> DeliveryRequest:
    candidate = PatchCandidate(
        incident_id="INC-123",
        file_path="mod.py",
        language=Runtime.PYTHON,
        original_content=content,
        patched_content=content.replace("a - b", "a + b"),
        root_cause_summary="operator was inverted",
    )
    timestamp = utc_now()
    audit_block = AuditBlock(
        index=0,
        incident_id="INC-123",
        created_at=timestamp,
        pre_patch_hash=candidate.pre_patch_hash,
        post_patch_hash=candidate.post_patch_hash,
        diff_hash=candidate.diff_hash,
        sandbox_verdict=Verdict.PASS,
        test_log_hash="a" * 64,
        reviewer="alice",
        review_timestamp=timestamp,
        prev_hash="0" * 64,
    )
    sandbox_report = SandboxReport(
        verdict=Verdict.PASS,
        exit_code=0,
        stdout="1 passed",
        stderr="",
        command="pytest",
        image="sandbox",
        duration_seconds=1.0,
    )
    return DeliveryRequest(
        incident_id="INC-123",
        repo_path=str(repo_path),
        candidate=candidate,
        audit_block=audit_block,
        sandbox_report=sandbox_report,
        reviewer="alice",
        base_branch=base_branch,
    )


def test_delivery_creates_branch_commits_pushes_and_opens_pr(tmp_path: Path) -> None:
    repo_path = tmp_path / "repo"
    repo_path.mkdir()
    remote_path = tmp_path / "remote.git"
    repo = git.Repo.init(repo_path)
    repo.git.config("user.email", "tracemind@example.invalid")
    repo.git.config("user.name", "TraceMind Test")
    content = "def add(a, b):\n    return a - b\n"
    (repo_path / "mod.py").write_text(content, encoding="utf-8")
    repo.index.add(["mod.py"])
    repo.index.commit("initial")
    base_branch = repo.active_branch.name
    git.Repo.init(remote_path, bare=True)
    repo.create_remote("origin", str(remote_path))

    request = _request(repo_path, base_branch, content)
    session = FakeSession()
    automation = GitPRAutomation(
        repo_path,
        github_token="token",
        repo_slug="o/r",
        base_branch=base_branch,
        session=session,
    )
    result = automation.deliver(request)

    branch_name = "tracemind/fix-INC-123"
    assert result.delivered
    assert result.commit_sha
    assert result.pr_number == 7
    assert branch_name in repo.heads
    assert request.audit_block.hash in repo.git.log("-1", "--format=%B")
    assert "a + b" in (repo_path / "mod.py").read_text(encoding="utf-8")
    assert session.post_calls[0]["head"] == branch_name
    assert request.audit_block.hash in session.post_calls[0]["body"]
