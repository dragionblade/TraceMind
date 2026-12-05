from pathlib import Path
from typing import Any

import git
from langgraph.types import Command

from pipeline import PipelineDependencies, PipelineRequest, run_pipeline
from state_schema import (
    EnvironmentMetadata,
    GenerationRequest,
    PipelineStatus,
    PullRequestResult,
    Runtime,
    SandboxReport,
    Verdict,
)


ORIGINAL = "def add(a, b):\n    return a - b\n"
PATCHED = "import os\n\ndef add(a, b):\n    return len([a, b]) + (1 if os.name else 0)\n"


class FakeSandboxVerifier:
    def __init__(self) -> None:
        self.workspaces: list[Path] = []
        self.recorded_sources: dict[str, str] = {}

    def verify(self, workspace: Path, config: Any) -> SandboxReport:
        self.workspaces.append(Path(workspace))
        self.recorded_sources["mod.py"] = (Path(workspace) / "mod.py").read_text(encoding="utf-8")
        return SandboxReport(
            verdict=Verdict.PASS,
            exit_code=0,
            stdout="1 passed",
            stderr="",
            command=config.test_command,
            image=config.image,
            duration_seconds=0.1,
        )


class FakeGitAutomation:
    def deliver(self, request: Any) -> PullRequestResult:
        return PullRequestResult(
            branch_name=f"tracemind/fix-{request.incident_id}",
            commit_sha="abc123",
            pr_number=1,
            pr_url="https://github.com/o/r/pull/1",
            delivered=True,
        )


def _generator(request: GenerationRequest) -> str:
    return (
        "ROOT_CAUSE: arithmetic was inverted\n"
        "<<<PATCHED_FILE>>>\n"
        f"{PATCHED}\n"
        "<<<END_PATCHED_FILE>>>"
    )


def _request(tmp_path: Path) -> PipelineRequest:
    repo_path = tmp_path / "repo"
    repo_path.mkdir()
    repo = git.Repo.init(repo_path)
    repo.git.config("user.email", "tracemind@example.invalid")
    repo.git.config("user.name", "TraceMind Test")
    (repo_path / "mod.py").write_text(ORIGINAL, encoding="utf-8")
    repo.index.add(["mod.py"])
    repo.index.commit("initial")
    return PipelineRequest(
        incident_id="INC-PIPE",
        raw_trace='Traceback (most recent call last):\n  File "mod.py", line 2, in add\nTypeError: bad\n',
        repo_path=str(repo_path),
        target_path="mod.py",
        environment=EnvironmentMetadata(
            runtime=Runtime.PYTHON,
            installed_modules={"pytest": "8.0"},
        ),
        test_command="python -m pytest -q",
        ledger_path=str(tmp_path / "ledger.jsonl"),
        reviewer="alice",
    )


def test_pipeline_interrupts_for_approval_then_delivers_after_resume(tmp_path: Path) -> None:
    request = _request(tmp_path)
    sandbox = FakeSandboxVerifier()
    dependencies = PipelineDependencies(
        generator=_generator,
        sandbox_verifier=sandbox,
        audit_ledger=None,
        git_automation=FakeGitAutomation(),
    )

    paused = run_pipeline(request, dependencies)
    assert paused["status"] == PipelineStatus.SANDBOXED
    assert paused["sandbox_report"].verdict == Verdict.PASS
    assert "__interrupt__" in paused
    assert len(sandbox.workspaces) == 1
    assert "len([a, b])" in sandbox.recorded_sources["mod.py"]

    final = run_pipeline(
        request,
        dependencies,
        command=Command(resume={"action": "approve", "reviewer": "alice"}),
    )
    assert final["status"] == PipelineStatus.DELIVERED
    assert final["audit_block"].prev_hash == "0" * 64
    assert final["delivery"].delivered is True
    assert final["human_review"].reviewer == "alice"
