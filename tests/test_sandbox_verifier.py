from pathlib import Path
from typing import Any

from requests.exceptions import ReadTimeout

from sandbox_verifier import DockerSandboxVerifier, suggest_test_command
from state_schema import Runtime, SandboxConfig, Verdict


class FakeContainer:
    def __init__(self, status: int = 0, wait_error: Exception | None = None) -> None:
        self.status = status
        self.wait_error = wait_error
        self.removed = False

    def wait(self, timeout: int) -> dict[str, int]:
        if self.wait_error is not None:
            raise self.wait_error
        return {"StatusCode": self.status}

    def logs(self, **kwargs: Any) -> tuple[bytes, bytes]:
        return b"tests passed", b""

    def remove(self, force: bool = False) -> None:
        self.removed = True


class FakeContainers:
    def __init__(self, container: FakeContainer) -> None:
        self.container = container
        self.kwargs: dict[str, Any] = {}

    def run(self, **kwargs: Any) -> FakeContainer:
        self.kwargs = kwargs
        return self.container


class FakeImages:
    def get(self, image: str) -> object:
        return object()


class FakeClient:
    def __init__(self, container: FakeContainer) -> None:
        self.images = FakeImages()
        self.containers = FakeContainers(container)

    def ping(self) -> None:
        return None


def _config() -> SandboxConfig:
    return SandboxConfig(test_command="python -m pytest -q", timeout_seconds=5, cpu_limit=0.5)


def test_sandbox_enforces_hard_constraints(tmp_path: Path) -> None:
    container = FakeContainer(status=0)
    client = FakeClient(container)
    verifier = DockerSandboxVerifier(client_factory=lambda: client)
    report = verifier.verify(tmp_path, _config())

    assert report.verdict == Verdict.PASS
    assert report.exit_code == 0
    assert report.stdout == "tests passed"
    kwargs = client.containers.kwargs
    assert kwargs["network_mode"] == "none"
    assert kwargs["read_only"] is True
    assert "/tmp" in kwargs["tmpfs"]
    assert kwargs["nano_cpus"] == 500_000_000
    assert kwargs["mem_limit"] == "512m"
    assert kwargs["cap_drop"] == ["ALL"]
    assert container.removed is True


def test_sandbox_reports_timeout_as_error(tmp_path: Path) -> None:
    container = FakeContainer(wait_error=ReadTimeout("read timed out"))
    client = FakeClient(container)
    verifier = DockerSandboxVerifier(client_factory=lambda: client)
    report = verifier.verify(tmp_path, _config())

    assert report.verdict == Verdict.ERROR
    assert report.timed_out is True
    assert report.exit_code == 124
    assert any(item.code == "SANDBOX_TIMEOUT" for item in report.diagnostics)
    assert container.removed is True


def test_sandbox_reports_missing_workspace_without_docker(tmp_path: Path) -> None:
    verifier = DockerSandboxVerifier(client_factory=lambda: FakeClient(FakeContainer()))
    report = verifier.verify(tmp_path / "missing", _config())
    assert report.verdict == Verdict.ERROR
    assert any(item.code == "SANDBOX_WORKSPACE_INVALID" for item in report.diagnostics)


def test_suggest_test_command_prefers_runtime_over_files(tmp_path: Path) -> None:
    assert suggest_test_command(Runtime.GO, tmp_path) == "go test ./..."
