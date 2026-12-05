from state_schema import (
    EnvironmentMetadata,
    GenerationRequest,
    PipelineStatus,
    Runtime,
    SourceFile,
)
from validation_graph import run_validation_graph


ORIGINAL = "def add(a, b):\n    return a - b\n"
VALID_PATCH = "import os\n\ndef add(a, b):\n    return len([a, b]) + (1 if os.name else 0)\n"


def _request(max_retries: int) -> GenerationRequest:
    return GenerationRequest(
        incident_id="INC-VALIDATION",
        normalized_trace='Traceback (most recent call last):\n  File "mod.py", line 2, in add\nTypeError: bad\n',
        target_file=SourceFile(path="mod.py", language=Runtime.PYTHON, content=ORIGINAL),
        environment=EnvironmentMetadata(
            runtime=Runtime.PYTHON,
            installed_modules={"pytest": "8.0"},
        ),
        max_retries=max_retries,
    )


def _tagged(content: str) -> str:
    return f"ROOT_CAUSE: arithmetic was inverted\n<<<PATCHED_FILE>>>\n{content}\n<<<END_PATCHED_FILE>>>"


def test_validation_graph_accepts_tree_sitter_and_dependency_valid_patch() -> None:
    result, typed = run_validation_graph(_request(2), lambda _: _tagged(VALID_PATCH))
    assert typed.validation_status == PipelineStatus.ACCEPTED
    assert typed.candidate is not None
    assert typed.candidate.patched_content.strip() == VALID_PATCH.strip()
    assert typed.ast_report is not None and typed.ast_report.passed
    assert typed.dep_report is not None and typed.dep_report.passed
    assert result["status"] is not None


def test_validation_graph_uses_deterministic_feedback_then_accepts() -> None:
    calls: list[int] = []

    def generator(request: GenerationRequest) -> str:
        calls.append(request.retry_count)
        if request.retry_count == 0:
            return _tagged("def broken(:\n    pass\n")
        return _tagged(VALID_PATCH)

    result, typed = run_validation_graph(_request(1), generator)
    assert calls == [0, 1]
    assert typed.validation_status == PipelineStatus.ACCEPTED
    assert len(typed.feedback_history) == 1
    assert "AST_SYNTAX_ERROR" in typed.feedback_history[0].template
    assert "mod.py:1:11" in typed.feedback_history[0].template


def test_validation_graph_rejects_missing_module_without_retry() -> None:
    patched = "import totally_missing_module\n\ndef add(a, b):\n    return a + b\n"
    result, typed = run_validation_graph(_request(0), lambda _: _tagged(patched))
    assert typed.validation_status == PipelineStatus.REJECTED
    assert any(item.code == "MISSING_MODULE" for item in typed.diagnostics)
    assert any(item.code == "VALIDATION_RETRIES_EXHAUSTED" for item in result.get("diagnostics", []))
