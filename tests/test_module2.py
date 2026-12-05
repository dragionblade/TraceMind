from pathlib import Path

import pytest

from ast_checker import TREESITTERPARSE
from dep_checker import EnvironmentLoader, verify_dependencies
from feedback_builder import TOCONSTRAINTS
from schemas import (
    DiagnosticItem,
    EnvironmentContext,
    SandboxResult,
    Severity,
    SignatureSpec,
)
from validation_graph import run_validation_graph_v2


def test_ast_check_reports_one_indexed_syntax_diagnostic() -> None:
    result = TREESITTERPARSE("def broken(:\n    pass\n", "python")
    assert not result.ok
    diagnostic = result.diagnostics[0]
    assert diagnostic.error_code == "SYNTAX_ERROR"
    assert diagnostic.severity is Severity.BLOCKING
    assert diagnostic.line == 1
    assert diagnostic.column == 12


@pytest.mark.parametrize(
    ("language", "code", "module", "definition", "call"),
    [
        (
            "python",
            'import os\n\ndef add(a, b):\n    return os.path.join(str(a), str(b))\n',
            "os",
            "add",
            "os.path.join",
        ),
        (
            "javascript",
            'import fs from "fs";\nfunction add(a, b) { return fs.existsSync("x"); }\n',
            "fs",
            "add",
            "fs.existsSync",
        ),
        (
            "java",
            "import java.util.List;\nclass A { int add(int a, int b) { return Integer.sum(a, b); } }\n",
            "java.util.List",
            "add",
            "Integer.sum",
        ),
        (
            "go",
            'package main\nimport "fmt"\nfunc add(a int, b int) int { fmt.Println(a, b); return a + b }\n',
            "fmt",
            "add",
            "fmt.Println",
        ),
        (
            "rust",
            "use std::collections::HashMap;\nfn add(a: i32, b: i32) -> i32 { let mut m = HashMap::new(); a + b }\n",
            "std",
            "add",
            "HashMap.new",
        ),
    ],
)
def test_unified_extraction_covers_five_languages(
    language: str,
    code: str,
    module: str,
    definition: str,
    call: str,
) -> None:
    parsed = TREESITTERPARSE(code, language)
    assert parsed.ok, parsed.diagnostics
    assert any(item.module == module for item in parsed.symbols.imports)
    assert any(item.name == definition for item in parsed.symbols.definitions)
    assert any(item.qualified_name == call for item in parsed.symbols.calls)


def test_depcheck_reports_missing_module_and_symbol() -> None:
    parsed = TREESITTERPARSE("import totally_missing_module\n\nx = 1\n", "python")
    result = verify_dependencies(parsed.symbols, EnvironmentContext(language="python"))
    assert any(
        item.error_code == "MISSING_MODULE" and item.severity is Severity.BLOCKING
        for item in result.diagnostics
    )

    parsed = TREESITTERPARSE("from numpy import fake\n\nx = fake\n", "python")
    env = EnvironmentContext(language="python", module_symbols={"numpy": ["array"]})
    result = verify_dependencies(parsed.symbols, env)
    assert any(item.error_code == "MISSING_SYMBOL" for item in result.diagnostics)


def test_depcheck_reports_bad_signature_and_ignores_dynamic_reflection() -> None:
    parsed = TREESITTERPARSE("def add(a, b):\n    return a + b\n\nadd(1)\n", "python")
    env = EnvironmentContext(
        language="python",
        signatures={
            "add": SignatureSpec(qualified_name="add", positional=["a", "b"], required_positional=2)
        },
    )
    result = verify_dependencies(parsed.symbols, env)
    bad_signature = next(item for item in result.diagnostics if item.error_code == "BAD_SIGNATURE")
    assert bad_signature.details["actual"] == 1

    parsed = TREESITTERPARSE('value = getattr(obj, "name")\n', "python")
    result = verify_dependencies(parsed.symbols, EnvironmentContext(language="python"))
    assert any(item.error_code == "UNVERIFIED" and item.severity is Severity.WARNING for item in result.diagnostics)
    assert not result.blocking


def test_environment_loader_reads_python_manifest(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text("requests==2.31.0\npyyaml>=6.0\n", encoding="utf-8")
    env = EnvironmentLoader().load(tmp_path, "python")
    assert "requests" in env.installed_modules
    assert "yaml" in env.installed_modules
    assert "requirements.txt" in env.manifest_paths


def test_feedback_builder_maps_diagnostics_to_rigid_templates() -> None:
    diagnostics = [
        DiagnosticItem(
            error_code="MISSING_MODULE",
            severity=Severity.BLOCKING,
            message="missing",
            line=3,
            column=1,
            details={"module": "requests"},
        ),
        DiagnosticItem(
            error_code="BAD_SIGNATURE",
            severity=Severity.BLOCKING,
            message="bad",
            line=7,
            column=5,
            details={"symbol": "send", "expected": "send(to, body)", "actual": 1},
        ),
    ]
    assert TOCONSTRAINTS(diagnostics) == [
        "Line 3: package 'requests' cannot be found; use only installed packages in E.",
        "Line 7: send expects send(to, body) args, got 1.",
    ]


def test_algorithm1_accepts_candidate_after_ast_retry() -> None:
    calls: list[int] = []
    sandbox_calls: list[str] = []

    def generator(request):
        calls.append(request.iteration)
        if request.iteration == 0:
            return "def broken(:\n    pass\n"
        return "def add(a, b):\n    return a + b\n"

    def sandbox(code, env, symbols):
        sandbox_calls.append(code)
        return SandboxResult(passed=True)

    result = run_validation_graph_v2(
        "fix add",
        "python",
        EnvironmentContext(language="python"),
        generator,
        max_iterations=2,
        sandbox_runner=sandbox,
    )
    assert calls == [0, 1]
    assert sandbox_calls == ["def add(a, b):\n    return a + b"]
    assert result.status == "VALIDATED"
    assert result.iteration == 1
    assert result.final_code == "def add(a, b):\n    return a + b"
    assert len(result.constraints) == 1
    assert "valid python syntax" in result.constraints[0]


def test_algorithm1_marks_unresolved_when_budget_exhausted() -> None:
    calls: list[int] = []

    def generator(request):
        calls.append(request.iteration)
        return "def broken(:\n    pass\n"

    result = run_validation_graph_v2(
        "fix add",
        "python",
        EnvironmentContext(language="python"),
        generator,
        max_iterations=1,
    )
    assert calls == [0, 1]
    assert result.status == "UNRESOLVED"
    assert result.iteration == 1
    assert result.final_code == "def broken(:\n    pass"
    assert result.sandbox_passed is None


def test_algorithm1_feeds_sandbox_failures_back_to_generation() -> None:
    attempts: list[int] = []
    sandbox_calls: list[int] = []

    def generator(request):
        attempts.append(request.iteration)
        return "def add(a, b):\n    return a + b\n"

    def sandbox(code, env, symbols):
        sandbox_calls.append(len(attempts))
        if len(sandbox_calls) == 1:
            return SandboxResult(
                passed=False,
                diagnostics=[
                    DiagnosticItem(
                        error_code="TEST_FAILURE",
                        severity=Severity.BLOCKING,
                        message="assertEquals failed",
                        line=2,
                        column=1,
                        language="python",
                    )
                ],
            )
        return SandboxResult(passed=True)

    result = run_validation_graph_v2(
        "fix add",
        "python",
        EnvironmentContext(language="python"),
        generator,
        max_iterations=2,
        sandbox_runner=sandbox,
    )
    assert attempts == [0, 1]
    assert sandbox_calls == [1, 2]
    assert result.status == "VALIDATED"
    assert any("TEST_FAILURE failed" in item for item in result.constraints)
