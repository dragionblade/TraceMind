import shutil
import tempfile
from pathlib import Path
from typing import Any

import pytest
from requests.exceptions import ReadTimeout

from sandbox_verifier import (
    DockerSandboxVerifier,
    SandboxConfig,
    SandboxResult,
    parse_test_failures,
    run_sandbox_check,
    snapshot_repository,
)
from schemas import DiagnosticItem, EnvironmentContext, Severity
from validation_graph import run_validation_graph_v2


class FakeContainer:
    def __init__(
        self,
        status: int = 0,
        wait_error: Exception | None = None,
        stdout: bytes = b"tests passed",
        stderr: bytes = b"",
    ) -> None:
        self.status = status
        self.wait_error = wait_error
        self.stdout = stdout
        self.stderr = stderr
        self.removed = False
        self.killed = False

    def wait(self, timeout: int) -> dict[str, int]:
        if self.wait_error is not None:
            raise self.wait_error
        return {"StatusCode": self.status}

    def logs(self, **kwargs: Any) -> tuple[bytes, bytes]:
        return self.stdout, self.stderr

    def kill(self) -> None:
        self.killed = True

    def remove(self, force: bool = False) -> None:
        self.removed = True


class FakeContainers:
    def __init__(self, container: FakeContainer, recorder: dict[str, Any] | None = None) -> None:
        self.container = container
        self.kwargs: dict[str, Any] = {}
        self.recorder = recorder if recorder is not None else {}

    def run(self, **kwargs: Any) -> FakeContainer:
        self.kwargs = kwargs
        self.recorder.update(kwargs)
        return self.container


class FakeImages:
    def get(self, image: str) -> object:
        return object()


class FakeClient:
    def __init__(self, container: FakeContainer, recorder: dict[str, Any] | None = None) -> None:
        self.images = FakeImages()
        self.containers = FakeContainers(container, recorder)

    def ping(self) -> None:
        return None


def test_sandbox_config_enforces_hardening() -> None:
    config = SandboxConfig(test_command="pytest -q")
    assert config.network_mode == "none"
    assert config.read_only is True
    assert config.memswap_limit == config.memory_limit
    assert config.pids_limit == 128
    assert int(config.cpu_limit * config.cpu_period) == 100_000
    with pytest.raises(ValueError):
        SandboxConfig(test_command="pytest", network_mode="bridge")
    with pytest.raises(ValueError):
        SandboxConfig(test_command="pytest", read_only=False)


def test_run_sandbox_check_stages_repo_applies_patch_and_hardens_container() -> None:
    repo = Path(tempfile.mkdtemp(prefix="tracemind-repo-"))
    try:
        (repo / "app").mkdir()
        (repo / "app" / "math.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        (repo / "tests").mkdir()
        (repo / "tests" / "test_math.py").write_text("def test_add():\n    assert True\n", encoding="utf-8")

        recorder: dict[str, Any] = {}
        client = FakeClient(FakeContainer(), recorder)
        result = run_sandbox_check(
            repo,
            "app/math.py",
            "def add(a, b):\n    return a + b\n",
            language="python",
            client_factory=lambda: client,
        )
        workspace = Path(next(iter(recorder["volumes"])))
        assert not workspace.exists()
        assert recorder["network_mode"] == "none"
        assert recorder["read_only"] is True
        assert "/tmp" in recorder["tmpfs"]
        assert "size=256m" in recorder["tmpfs"]["/tmp"]
        assert recorder["mem_limit"] == recorder["memswap_limit"] == "512m"
        assert recorder["nano_cpus"] == 1_000_000_000
        assert recorder["cpu_quota"] == 100_000
        assert recorder["pids_limit"] == 128
        assert recorder["cap_drop"] == ["ALL"]
        assert result.passed is True
        assert result.exit_code == 0
        assert result.duration_ms >= 0
    finally:
        shutil.rmtree(repo, ignore_errors=True)


def test_sandbox_timeout_kills_container_and_emits_test_timeout() -> None:
    container = FakeContainer(wait_error=ReadTimeout("read timed out"))
    client = FakeClient(container)
    verifier = DockerSandboxVerifier(client_factory=lambda: client)
    repo = Path(tempfile.mkdtemp(prefix="tracemind-timeout-repo-"))
    try:
        (repo / "mod.py").write_text("x = 1\n", encoding="utf-8")
        result = verifier.verify_candidate(
            repo,
            "mod.py",
            "x = 2\n",
            SandboxConfig(test_command="pytest -q", timeout_seconds=2),
        )
    finally:
        shutil.rmtree(repo, ignore_errors=True)
    assert result.passed is False
    assert result.timed_out is True
    assert result.exit_code == 124
    assert container.killed is True
    assert container.removed is True
    assert any(item.error_code == "TEST_TIMEOUT" for item in result.diagnostics)


def test_parse_test_failures_extracts_locations() -> None:
    failures = parse_test_failures(
        "FAILED tests/test_math.py::test_add - AssertionError: expected 3\n"
        'File "app/math.py", line 12, in add\n',
        "",
    )
    failure = failures[0]
    assert failure.framework == "pytest"
    assert failure.file_path == "app/math.py"
    assert failure.line == 12
    assert failure.test_name == "tests/test_math.py::test_add"


def test_run_sandbox_check_result_feeds_algorithm1_feedback() -> None:
    failure = DiagnosticItem(
        error_code="TEST_FAILURE",
        severity=Severity.BLOCKING,
        message="test_add: AssertionError",
        line=2,
        column=1,
        language="python",
    )
    failing = SandboxResult(passed=False, diagnostics=[failure], exit_code=1)

    def generator(request):
        return "def add(a, b):\n    return a + b\n"

    result = run_validation_graph_v2(
        "fix add",
        "python",
        EnvironmentContext(language="python"),
        generator,
        max_iterations=1,
        sandbox_runner=lambda code, env, symbols: failing,
    )
    assert result.status == "UNRESOLVED"
    assert any("TEST_FAILURE" in item for item in result.constraints)


def test_snapshot_repository_never_mutates_source(tmp_path: Path) -> None:
    source = tmp_path / "repo"
    source.mkdir()
    target = source / "mod.py"
    target.write_text("x = 1\n", encoding="utf-8")
    staging = tmp_path / "staging"

    snapshot_repository(source, staging, "mod.py", "x = 2\n")
    assert target.read_text(encoding="utf-8") == "x = 1\n"
    assert (staging / "mod.py").read_text(encoding="utf-8") == "x = 2\n"
