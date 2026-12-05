"""Isolated Docker sandbox verifier for candidate patches.

Example flow::

    result = run_sandbox_check(
        repo_path="/srv/app",
        target_path="app/service.py",
        candidate_code=candidate_code,
        env=environment_context,
    )

    def sandbox_runner(code, env, symbols):
        return result

    run_validation_graph_v2(
        intent, "python", environment_context, generator,
        sandbox_runner=sandbox_runner,
    )

The graph routes zero-blocking `DEPCHECK` results into this runner, then to
`BUILDFEEDBACK` on failure or `VALIDATED` on success.
"""

from __future__ import annotations

import re
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from schemas import (
    DiagnosticItem,
    EnvironmentContext,
    Language as LanguageLiteral,
    SandboxResult,
    Severity,
    TestFailureDetail,
)
from state_schema import (
    Diagnostic,
    Runtime,
    SandboxConfig as LegacySandboxConfig,
    SandboxReport,
    Severity as LegacySeverity,
    Verdict,
    canonical_json,
    sha256_text,
    validate_relative_path,
)

ClientFactory = Callable[[], Any]

_DIFF_HEADER = "@@"
_FAILURE_PATTERNS = (
    ("pytest", re.compile(r"^FAILED\s+(?P<test>\S+)\s+-\s+(?P<message>.+)$")),
    ("unittest", re.compile(r"^(?:FAIL|ERROR):\s+(?P<test>\S+)")),
    ("jest", re.compile(r"^\s*●\s+(?P<test>.+)$")),
    ("go", re.compile(r"^---\s+FAIL:\s+(?P<test>\S+)")),
    ("rust", re.compile(r"^test\s+(?P<test>.+?)\s+\.\.\.\s+FAILED")),
    ("maven", re.compile(r"^\[ERROR\]\s+(?P<test>[\w.$#]+)\s+(?:FAILED|<<< FAILURE!)")),
)

_LOCATION_PATTERNS = (
    re.compile(
        r'(?P<file>[^\s"\']+\.(?:py|js|jsx|ts|tsx|java|go|rs)):(?P<line>\d+)(?::(?P<column>\d+))?'
    ),
    re.compile(r'File\s+"(?P<file>[^"]+)",\s+line\s+(?P<line>\d+)'),
    re.compile(
        r"at\s+(?:.*?\()?(?P<file>[^\s()]+):(?P<line>\d+):(?P<column>\d+)\)?"
    ),
)

_IGNORED_SNAPSHOT_NAMES = shutil.ignore_patterns(
    ".git", "node_modules", "__pycache__", ".venv", "venv", "target", "dist", "build"
)


class SandboxConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image: str = "tracemind-sandbox:latest"
    dockerfile_dir: str | None = None
    test_command: str | None = None
    language: LanguageLiteral | None = None
    timeout_seconds: int = Field(default=120, ge=1, le=3600)
    overall_timeout_seconds: int | None = Field(default=None, ge=1, le=3600)
    per_test_timeout_seconds: int | None = Field(default=None, ge=1, le=3600)
    cpu_limit: float = Field(default=1.0, gt=0, le=32)
    cpu_period: int = Field(default=100_000, ge=1000, le=1_000_000)
    memory_limit: str = "512m"
    memswap_limit: str | None = None
    pids_limit: int = Field(default=128, ge=16, le=4096)
    tmpfs_size: str = "256m"
    tmpfs_inodes: int | None = Field(default=None, ge=128)
    network_mode: str = "none"
    read_only: bool = True
    workspace_mode: str = "rw"
    environment: dict[str, str] = Field(default_factory=dict)
    cap_drop: list[str] = Field(default_factory=lambda: ["ALL"])
    security_opt: list[str] = Field(default_factory=lambda: ["no-new-privileges:true"])
    output_limit: int = Field(default=20_000, ge=512, le=1_000_000)

    @field_validator("network_mode")
    @classmethod
    def _network_must_be_disabled(cls, value: str) -> str:
        if value != "none":
            raise ValueError("Sandbox network_mode must be 'none'")
        return value

    @field_validator("read_only")
    @classmethod
    def _root_must_be_read_only(cls, value: bool) -> bool:
        if not value:
            raise ValueError("Sandbox root filesystem must be read-only")
        return value

    @field_validator("workspace_mode")
    @classmethod
    def _workspace_mode_valid(cls, value: str) -> str:
        if value not in {"ro", "rw"}:
            raise ValueError("Sandbox workspace_mode must be 'ro' or 'rw'")
        return value

    @model_validator(mode="after")
    def _derive_limits(self) -> SandboxConfig:
        if self.memswap_limit is None:
            self.memswap_limit = self.memory_limit
        return self


def _default_client_factory() -> Any:
    import docker

    client = docker.from_env()
    client.ping()
    return client


def _decode_logs(container: Any) -> tuple[str, str]:
    try:
        logs = container.logs(stdout=True, stderr=True, demux=True)
        if isinstance(logs, tuple) and len(logs) == 2:
            stdout_raw, stderr_raw = logs
            return (
                stdout_raw.decode("utf-8", errors="replace") if isinstance(stdout_raw, bytes) else str(stdout_raw or ""),
                stderr_raw.decode("utf-8", errors="replace") if isinstance(stderr_raw, bytes) else str(stderr_raw or ""),
            )
    except TypeError:
        pass
    logs = container.logs(stdout=True, stderr=True)
    if isinstance(logs, bytes):
        return logs.decode("utf-8", errors="replace"), ""
    return str(logs), ""


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    marker = f"\n... truncated {len(text) - limit} characters ...\n"
    tail_size = max(0, limit // 2)
    head_size = max(0, limit - tail_size - len(marker))
    return f"{text[:head_size]}{marker}{text[-tail_size:]}"


def _language_value(runtime: Runtime | LanguageLiteral | str | None) -> str:
    if runtime is None:
        return ""
    return str(getattr(runtime, "value", runtime)).lower()


def suggest_test_command(runtime: Runtime | LanguageLiteral | str | None, workspace: str | Path) -> str:
    root = Path(workspace)
    value = _language_value(runtime)
    if value in {"python", "py"} or (root / "requirements.txt").exists() or (root / "pyproject.toml").exists():
        return "python -m pytest -q"
    if value in {"javascript", "typescript", "js", "jsx", "ts", "tsx"} or (root / "package.json").exists():
        return "npm test -- --watchAll=false"
    if value == "java" or (root / "pom.xml").exists():
        return "mvn -o test"
    if value == "go" or (root / "go.mod").exists():
        return "go test ./..."
    if value == "rust" or (root / "Cargo.toml").exists():
        return "cargo test --offline"
    return "true"


def _normalize_config(config: SandboxConfig | LegacySandboxConfig | Any) -> SandboxConfig:
    if isinstance(config, SandboxConfig):
        return config.model_copy(deep=True)
    if isinstance(config, LegacySandboxConfig):
        return SandboxConfig(
            image=config.image,
            dockerfile_dir=config.dockerfile_dir,
            test_command=config.test_command,
            timeout_seconds=config.timeout_seconds,
            cpu_limit=config.cpu_limit,
            memory_limit=config.memory_limit,
            memswap_limit=config.memory_limit,
            pids_limit=config.pids_limit,
            tmpfs_size=config.tmpfs_size,
            network_mode=config.network_mode,
            read_only=config.read_only,
            environment=dict(config.environment),
        )
    return SandboxConfig.model_validate(config)


def _apply_unified_diff(original: str, diff: str) -> str:
    hunk_pattern = re.compile(
        r"^@@ -(?P<old>\d+)(?:,(?P<old_count>\d+))? \+(?P<new>\d+)(?:,\d+)? @@.*$",
        re.MULTILINE,
    )
    matches = list(hunk_pattern.finditer(diff))
    if not matches:
        raise ValueError("Candidate patch contains no unified diff hunks")
    lines = original.splitlines()
    result: list[str] = []
    cursor = 0
    for index, match in enumerate(matches):
        block_end = matches[index + 1].start() if index + 1 < len(matches) else len(diff)
        old_lines: list[str] = []
        new_lines: list[str] = []
        for body_line in diff[match.end():block_end].splitlines():
            if not body_line:
                continue
            marker, content = body_line[0], body_line[1:]
            if marker == " ":
                old_lines.append(content)
                new_lines.append(content)
            elif marker == "-":
                old_lines.append(content)
            elif marker == "+":
                new_lines.append(content)
            elif marker == "\\":
                continue
            else:
                raise ValueError(f"Unsupported unified diff line: {body_line!r}")
        start = min(len(lines), max(0, int(match.group("old")) - 1))
        result.extend(lines[cursor:start])
        cursor = start
        found_at = -1
        for position in range(cursor, len(lines) - len(old_lines) + 1):
            if lines[position:position + len(old_lines)] == old_lines:
                found_at = position
                break
        if found_at < 0 and not old_lines:
            found_at = min(cursor, len(lines))
        if found_at < 0:
            raise ValueError(f"Unified diff hunk at line {match.group('old')} does not match target file")
        result.extend(lines[cursor:found_at])
        result.extend(new_lines)
        cursor = found_at + len(old_lines)
    result.extend(lines[cursor:])
    return "\n".join(result) + ("\n" if original.endswith("\n") and result else "")


def snapshot_repository(
    repo_path: str | Path,
    destination: str | Path,
    target_path: str,
    candidate_code: str,
    *,
    patch_format: Literal["full_file", "unified_diff"] = "full_file",
) -> Path:
    source = Path(repo_path).expanduser().resolve()
    target_dir = Path(destination).expanduser().resolve()
    if not source.is_dir():
        raise ValueError(f"Repository path is not a directory: {source}")
    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target_dir, dirs_exist_ok=True, ignore=_IGNORED_SNAPSHOT_NAMES)
    relative = validate_relative_path(target_path)
    staged_file = target_dir / relative
    staged_file.parent.mkdir(parents=True, exist_ok=True)
    if patch_format == "unified_diff":
        original = staged_file.read_text(encoding="utf-8") if staged_file.is_file() else ""
        staged_file.write_text(_apply_unified_diff(original, candidate_code), encoding="utf-8")
    else:
        staged_file.write_text(candidate_code, encoding="utf-8")
    return staged_file


def _failure_locations(text: str) -> list[dict[str, int | str]]:
    locations: list[dict[str, int | str]] = []
    seen: set[tuple[str, int, int]] = set()
    for pattern in _LOCATION_PATTERNS:
        for match in pattern.finditer(text):
            file_path = match.group("file")
            line = int(match.group("line"))
            column = int(match.groupdict().get("column") or 1)
            key = (file_path, line, column)
            if key in seen:
                continue
            seen.add(key)
            locations.append({"file_path": file_path, "line": line, "column": column})
    return locations


def parse_test_failures(stdout: str, stderr: str) -> list[TestFailureDetail]:
    text = "\n".join([stdout, stderr])
    locations = _failure_locations(text)
    failures: list[TestFailureDetail] = []
    seen: set[tuple[str, str]] = set()
    for raw_line in text.splitlines():
        line = raw_line.strip()
        for framework, pattern in _FAILURE_PATTERNS:
            match = pattern.match(line)
            if match is None:
                continue
            test_name = match.group("test").strip()
            message = (match.groupdict().get("message") or line).strip()
            key = (test_name, message)
            if key in seen:
                break
            seen.add(key)
            location = next(
                (
                    item
                    for item in locations
                    if test_name.split(".")[-1] in str(item["file_path"])
                    or test_name.split("::")[-1] in str(item["file_path"])
                ),
                locations[0] if locations else None,
            )
            failures.append(
                TestFailureDetail(
                    test_name=test_name,
                    message=message,
                    framework=framework,
                    file_path=str(location["file_path"]) if location else None,
                    line=int(location["line"]) if location and isinstance(location["line"], int) else None,
                    column=int(location["column"]) if location and isinstance(location["column"], int) else None,
                )
            )
            break
    if not failures:
        tail = "\n".join([line.strip() for line in text.splitlines() if line.strip()][-12:]) or "Test command failed."
        failures.append(
            TestFailureDetail(
                test_name="test_suite",
                message=tail,
                framework="unknown",
                file_path=str(locations[0]["file_path"]) if locations else None,
                line=int(locations[0]["line"]) if locations and isinstance(locations[0]["line"], int) else None,
                column=int(locations[0]["column"]) if locations and isinstance(locations[0]["column"], int) else None,
            )
        )
    return failures


def _diagnostic(
    code: str,
    message: str,
    severity: Severity,
    language: LanguageLiteral | None = None,
    **details: Any,
) -> DiagnosticItem:
    return DiagnosticItem(
        error_code=code,
        severity=severity,
        message=message,
        language=language,
        details=details,
    )


def _failure_diagnostics(
    failures: list[TestFailureDetail],
    language: LanguageLiteral | None,
) -> list[DiagnosticItem]:
    return [
        DiagnosticItem(
            error_code="TEST_FAILURE",
            severity=Severity.BLOCKING,
            message=f"{item.test_name}: {item.message}",
            line=item.line or 1,
            column=item.column or 1,
            language=language,
            details={
                "test_name": item.test_name,
                "framework": item.framework,
                "file_path": item.file_path,
            },
        )
        for item in failures
    ]


def _timeout_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return "timeout" in text or "timed out" in text


class DockerSandboxVerifier:
    def __init__(
        self,
        *,
        client_factory: ClientFactory | None = None,
        dockerfile_dir: str | Path | None = None,
    ) -> None:
        self._client_factory = client_factory or _default_client_factory
        self._dockerfile_dir = Path(dockerfile_dir) if dockerfile_dir else Path(__file__).resolve().parent / "docker"

    def verify(self, workspace: str | Path, config: SandboxConfig | LegacySandboxConfig | Any) -> SandboxReport:
        normalized = _normalize_config(config)
        workspace_path = Path(workspace).expanduser().resolve()
        if not workspace_path.is_dir():
            result = SandboxResult(
                passed=False,
                exit_code=None,
                diagnostics=[
                    _diagnostic(
                        "SANDBOX_WORKSPACE_INVALID",
                        f"Workspace is not a directory: {workspace_path}",
                        Severity.BLOCKING,
                        normalized.language,
                    )
                ],
                details={"command": normalized.test_command or "", "image": normalized.image},
            )
            return self._to_report(result, normalized)
        return self._to_report(self._execute(workspace_path, normalized), normalized)

    def verify_candidate(
        self,
        repo_path: str | Path,
        target_path: str,
        candidate_code: str,
        config: SandboxConfig | LegacySandboxConfig | Any,
        *,
        patch_format: Literal["full_file", "unified_diff"] = "full_file",
    ) -> SandboxResult:
        normalized = _normalize_config(config)
        if normalized.test_command is None:
            normalized = normalized.model_copy(
                update={
                    "test_command": suggest_test_command(normalized.language, repo_path),
                }
            )
        staging: Path | None = None
        try:
            staging = Path(tempfile.mkdtemp(prefix="tracemind-sandbox-"))
            snapshot_repository(
                repo_path,
                staging,
                target_path,
                candidate_code,
                patch_format=patch_format,
            )
            return self._execute(staging, normalized)
        except Exception as exc:
            return SandboxResult(
                passed=False,
                exit_code=None,
                diagnostics=[
                    _diagnostic(
                        "SANDBOX_ERROR",
                        f"Failed to stage sandbox workspace: {type(exc).__name__}: {exc}",
                        Severity.BLOCKING,
                        normalized.language,
                    )
                ],
                details={"command": normalized.test_command or "", "image": normalized.image},
            )
        finally:
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)

    def _execute(self, workspace: Path, config: SandboxConfig) -> SandboxResult:
        started = time.monotonic()
        command = config.test_command or suggest_test_command(config.language, workspace)
        details: dict[str, Any] = {
            "command": command,
            "image": config.image,
            "workspace": str(workspace),
            "network_mode": config.network_mode,
            "read_only": config.read_only,
        }
        diagnostics: list[DiagnosticItem] = []
        container: Any = None
        exit_code: int | None = None
        timed_out = False
        stdout = ""
        stderr = ""
        infrastructure_error = False

        try:
            client = self._client_factory()
            client.ping()
        except Exception as exc:
            return SandboxResult(
                passed=False,
                exit_code=None,
                diagnostics=[
                    _diagnostic(
                        "SANDBOX_ERROR",
                        f"Docker sandbox is unavailable: {type(exc).__name__}: {exc}",
                        Severity.BLOCKING,
                        config.language,
                    )
                ],
                details=details,
                duration_ms=int((time.monotonic() - started) * 1000),
            )

        if not self._ensure_image(client, config, diagnostics):
            return SandboxResult(
                passed=False,
                exit_code=None,
                diagnostics=diagnostics,
                details=details,
                duration_ms=int((time.monotonic() - started) * 1000),
            )

        timeout = config.overall_timeout_seconds or config.timeout_seconds
        tmpfs = f"rw,nosuid,nodev,noexec,size={config.tmpfs_size}"
        if config.tmpfs_inodes is not None:
            tmpfs = f"{tmpfs},nr_inodes={config.tmpfs_inodes}"
        environment = dict(config.environment)
        if config.per_test_timeout_seconds is not None:
            environment["TRACEMIND_TEST_TIMEOUT"] = str(config.per_test_timeout_seconds)

        try:
            container = client.containers.run(
                image=config.image,
                command=["sh", "-c", command],
                volumes={str(workspace): {"bind": "/workspace", "mode": config.workspace_mode}},
                working_dir="/workspace",
                detach=True,
                network_mode=config.network_mode,
                read_only=config.read_only,
                tmpfs={"/tmp": tmpfs},
                mem_limit=config.memory_limit,
                memswap_limit=config.memswap_limit,
                nano_cpus=int(config.cpu_limit * 1_000_000_000),
                cpu_period=config.cpu_period,
                cpu_quota=int(config.cpu_limit * config.cpu_period),
                pids_limit=config.pids_limit,
                cap_drop=list(config.cap_drop),
                security_opt=list(config.security_opt),
                environment=environment,
                stdin_open=False,
                tty=False,
                auto_remove=False,
            )
            wait_result = container.wait(timeout=timeout)
            if isinstance(wait_result, dict):
                exit_code = int(wait_result.get("StatusCode", 1))
            else:
                exit_code = int(wait_result)
            stdout, stderr = _decode_logs(container)
        except Exception as exc:
            timed_out = _timeout_error(exc)
            infrastructure_error = not timed_out
            exit_code = 124 if timed_out else 1
            if timed_out:
                diagnostics.append(
                    _diagnostic(
                        "TEST_TIMEOUT",
                        f"Sandbox test command exceeded {timeout} seconds.",
                        Severity.BLOCKING,
                        config.language,
                    )
                )
                diagnostics.append(
                    _diagnostic(
                        "SANDBOX_TIMEOUT",
                        f"Sandbox execution exceeded {timeout} seconds.",
                        Severity.BLOCKING,
                        config.language,
                    )
                )
            else:
                diagnostics.append(
                    _diagnostic(
                        "SANDBOX_ERROR",
                        f"Sandbox execution failed: {type(exc).__name__}: {exc}",
                        Severity.BLOCKING,
                        config.language,
                    )
                )
            if container is not None:
                if timed_out:
                    try:
                        container.kill()
                    except Exception:
                        pass
                try:
                    stdout, stderr = _decode_logs(container)
                except Exception:
                    stdout, stderr = "", ""
        finally:
            if container is not None:
                try:
                    container.remove(force=True)
                except Exception as exc:
                    diagnostics.append(
                        _diagnostic(
                            "SANDBOX_CLEANUP_FAILED",
                            f"Container cleanup failed: {exc}",
                            Severity.WARNING,
                            config.language,
                        )
                    )
                    diagnostics.append(
                        _diagnostic(
                            "SANDBOX_ERROR",
                            f"Sandbox teardown failed: {exc}",
                            Severity.BLOCKING,
                            config.language,
                        )
                    )
                    infrastructure_error = True

        failures: list[TestFailureDetail] = []
        if exit_code is not None and exit_code != 0 and not timed_out:
            failures = parse_test_failures(stdout, stderr)
            diagnostics.extend(_failure_diagnostics(failures, config.language))
            diagnostics.append(
                _diagnostic(
                    "SANDBOX_TESTS_FAILED",
                    f"Test command exited with status {exit_code}.",
                    Severity.BLOCKING,
                    config.language,
                )
            )

        stdout = _truncate(stdout, config.output_limit)
        stderr = _truncate(stderr, config.output_limit)
        passed = exit_code == 0 and not timed_out and not infrastructure_error
        return SandboxResult(
            passed=passed,
            exit_code=exit_code,
            timed_out=timed_out,
            duration_ms=int((time.monotonic() - started) * 1000),
            stdout=stdout,
            stderr=stderr,
            diagnostics=diagnostics,
            failures=failures,
            details=details,
        )

    def _ensure_image(self, client: Any, config: SandboxConfig, diagnostics: list[DiagnosticItem]) -> bool:
        import docker

        try:
            client.images.get(config.image)
            return True
        except docker.errors.ImageNotFound:
            dockerfile_dir = config.dockerfile_dir or str(self._dockerfile_dir)
            try:
                client.images.build(
                    path=dockerfile_dir,
                    dockerfile="Dockerfile.sandbox",
                    tag=config.image,
                    rm=True,
                )
                return True
            except Exception as exc:
                diagnostics.append(
                    _diagnostic(
                        "SANDBOX_ERROR",
                        f"Failed to build sandbox image: {type(exc).__name__}: {exc}",
                        Severity.BLOCKING,
                        config.language,
                    )
                )
                return False
        except Exception as exc:
            diagnostics.append(
                _diagnostic(
                    "SANDBOX_ERROR",
                    f"Failed to inspect sandbox image: {type(exc).__name__}: {exc}",
                    Severity.BLOCKING,
                    config.language,
                )
            )
            return False

    def _to_report(self, result: SandboxResult, config: SandboxConfig) -> SandboxReport:
        legacy_diagnostics = [
            Diagnostic(
                code=item.error_code,
                message=item.message,
                severity=(
                    LegacySeverity.ERROR if item.severity is Severity.BLOCKING else LegacySeverity.WARNING
                ),
                stage="SANDBOX",
                file_path=str(item.details.get("file_path")) if item.details.get("file_path") else None,
                line=item.line,
                column=item.column,
                node_type=item.node_type,
                details=dict(item.details),
            )
            for item in result.diagnostics
        ]
        infrastructure_codes = {
            "SANDBOX_ERROR",
            "SANDBOX_WORKSPACE_INVALID",
            "SANDBOX_UNAVAILABLE",
            "SANDBOX_IMAGE_BUILD_FAILED",
        }
        verdict = Verdict.PASS if result.passed else (
            Verdict.ERROR if result.timed_out or any(
                item.error_code in infrastructure_codes for item in result.diagnostics
            ) else Verdict.FAIL
        )
        payload = {
            "verdict": verdict,
            "exit_code": result.exit_code,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "command": str(result.details.get("command", config.test_command or "")),
            "image": config.image,
            "duration_seconds": result.duration_ms / 1000.0,
            "timed_out": result.timed_out,
            "diagnostics": legacy_diagnostics,
        }
        payload["log_hash"] = sha256_text(canonical_json(payload))
        return SandboxReport.model_validate(payload)


def run_sandbox_check(
    repo_path: str | Path,
    target_path: str,
    candidate_code: str,
    *,
    env: EnvironmentContext | None = None,
    config: SandboxConfig | LegacySandboxConfig | Any | None = None,
    language: LanguageLiteral | None = None,
    client_factory: ClientFactory | None = None,
    dockerfile_dir: str | Path | None = None,
    patch_format: Literal["full_file", "unified_diff"] = "full_file",
) -> SandboxResult:
    selected_language = language or (env.language if env else None)
    sandbox_config = _normalize_config(config) if config is not None else SandboxConfig(language=selected_language)
    if sandbox_config.test_command is None:
        sandbox_config = sandbox_config.model_copy(
            update={"test_command": suggest_test_command(selected_language, repo_path)}
        )
    if sandbox_config.language is None and selected_language is not None:
        sandbox_config = sandbox_config.model_copy(update={"language": selected_language})
    verifier = DockerSandboxVerifier(client_factory=client_factory, dockerfile_dir=dockerfile_dir)
    return verifier.verify_candidate(
        repo_path,
        target_path,
        candidate_code,
        sandbox_config,
        patch_format=patch_format,
    )


__all__ = [
    "ClientFactory",
    "DockerSandboxVerifier",
    "SandboxConfig",
    "SandboxResult",
    "TestFailureDetail",
    "parse_test_failures",
    "run_sandbox_check",
    "snapshot_repository",
    "suggest_test_command",
]
