"""Bounded LangGraph validation state machine backed by Tree-sitter."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Protocol

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict

from ast_checker import TREESITTERPARSE
from dep_checker import VERIFYDEPS
from feedback_builder import TOCONSTRAINTS
from schemas import (
    DiagnosticItem as AlgorithmDiagnosticItem,
    EnvironmentContext as AlgorithmEnvironmentContext,
    ExtractedSymbols as AlgorithmExtractedSymbols,
    GenerationRequest as AlgorithmGenerationRequest,
    Generator as AlgorithmGenerator,
    Language as AlgorithmLanguage,
    SandboxResult as AlgorithmSandboxResult,
    SandboxRunner as AlgorithmSandboxRunner,
    ValidationGraphState as AlgorithmValidationGraphState,
    blocking_diagnostics as algorithm_blocking_diagnostics,
)
from state_schema import (
    Diagnostic,
    EnvironmentMetadata,
    FeedbackEntry,
    GenerationRequest,
    GeneratorCallable,
    PatchCandidate,
    PipelineStatus,
    Runtime,
    TraceMindError,
    TraceMindState,
    ValidationReport,
    ValidationStage,
    canonical_json,
    validate_graph_state,
)


LANGUAGE_NAMES: dict[Runtime, str] = {
    Runtime.PYTHON: "python",
    Runtime.JAVASCRIPT: "javascript",
    Runtime.TYPESCRIPT: "typescript",
    Runtime.JAVA: "java",
    Runtime.GO: "go",
    Runtime.RUST: "rust",
}

_GENERATED_FILE = re.compile(
    r"(?:<<<PATCHED_FILE>>>|<patched_file>)\s*\n(?P<code>.*?)\n(?:<<<END_PATCHED_FILE>>>|</patched_file>)",
    re.DOTALL,
)
_FENCED_CODE = re.compile(r"```(?P<language>[\w+-]+)?\s*\n(?P<code>.*?)```", re.DOTALL)
_UNIFIED_HEADER = re.compile(r"^---\s+(?P<old>\S+).*\n\+\+\+\s+(?P<new>\S+).*$", re.MULTILINE)

_DEFINITION_TYPES = {
    "function_definition",
    "class_definition",
    "method_definition",
    "function_declaration",
    "class_declaration",
    "method_declaration",
    "function_item",
    "struct_item",
    "enum_item",
    "trait_item",
    "impl_item",
}

_STDLIB_MODULES: dict[Runtime, set[str]] = {
    Runtime.PYTHON: {
        "abc", "argparse", "collections", "contextlib", "copy", "dataclasses", "datetime",
        "difflib", "enum", "errors", "functools", "hashlib", "io", "itertools", "json",
        "logging", "math", "os", "pathlib", "random", "re", "shutil", "string", "sys",
        "tempfile", "time", "typing", "unittest", "uuid",
    },
    Runtime.JAVASCRIPT: {
        "assert", "buffer", "child_process", "console", "crypto", "events", "fs", "http",
        "https", "module", "net", "os", "path", "process", "querystring", "stream", "url", "util",
    },
    Runtime.TYPESCRIPT: {
        "assert", "buffer", "child_process", "console", "crypto", "events", "fs", "http",
        "https", "module", "net", "os", "path", "process", "querystring", "stream", "url", "util",
    },
    Runtime.JAVA: {"java", "javax", "org", "com", "sun"},
    Runtime.GO: {
        "bytes", "context", "encoding", "errors", "fmt", "io", "math", "net", "os", "sort",
        "strconv", "strings", "sync", "testing", "time",
    },
    Runtime.RUST: {"alloc", "core", "std", "test"},
}

_BUILTIN_SYMBOLS: dict[Runtime, set[str]] = {
    Runtime.PYTHON: {
        "abs", "all", "any", "assert", "bool", "dict", "enumerate", "Exception", "float",
        "getattr", "hasattr", "int", "isinstance", "len", "list", "max", "min", "open", "print",
        "range", "reversed", "RuntimeError", "set", "setattr", "sorted", "str", "sum", "super",
        "tuple", "type", "TypeError", "ValueError", "zip",
    },
    Runtime.JAVASCRIPT: {
        "Array", "Boolean", "console", "Date", "Error", "JSON", "Map", "Math", "Number",
        "Object", "Promise", "RegExp", "Set", "String", "Symbol", "TypeError", "decodeURI",
        "encodeURI", "parseFloat", "parseInt", "require", "setInterval", "setTimeout",
    },
    Runtime.TYPESCRIPT: {
        "Array", "Boolean", "console", "Date", "Error", "JSON", "Map", "Math", "Number",
        "Object", "Promise", "RegExp", "Set", "String", "Symbol", "TypeError", "decodeURI",
        "encodeURI", "parseFloat", "parseInt", "require", "setInterval", "setTimeout",
    },
    Runtime.JAVA: {
        "ArrayList", "Boolean", "Double", "HashMap", "Integer", "List", "Long", "Map", "Math",
        "Object", "Objects", "Optional", "String", "StringBuilder", "System", "Thread",
    },
    Runtime.GO: {
        "append", "bool", "byte", "cap", "close", "complex", "copy", "delete", "error", "false",
        "float64", "int", "int64", "len", "make", "new", "nil", "panic", "print", "println",
        "recover", "string", "true", "uint",
    },
    Runtime.RUST: {
        "assert", "assert_eq", "bool", "char", "f32", "f64", "format", "i32", "i64", "println",
        "String", "Some", "None", "Ok", "Err", "Option", "Result", "str", "u32", "usize", "vec",
    },
}


class GeneratedPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str
    root_cause_summary: str = ""


class NodeProtocol(Protocol):
    type: str
    has_error: bool

    @property
    def start_point(self) -> tuple[int, int]: ...

    @property
    def end_point(self) -> tuple[int, int]: ...

    @property
    def text(self) -> bytes | str: ...

    @property
    def children(self) -> list[NodeProtocol]: ...

    @property
    def named_children(self) -> list[NodeProtocol]: ...

    def child_by_field_name(self, name: str) -> NodeProtocol | None: ...


class TreeProtocol(Protocol):
    @property
    def root_node(self) -> NodeProtocol: ...


class ParserProtocol(Protocol):
    def parse(self, source: bytes) -> TreeProtocol: ...


ParserFactory = Callable[[Runtime], ParserProtocol]


def _default_parser_factory(runtime: Runtime) -> ParserProtocol:
    try:
        from tree_sitter_language_pack import get_parser
    except ImportError:
        from tree_sitter_languages import get_parser
    return get_parser(LANGUAGE_NAMES[runtime])


def _node_text(node: NodeProtocol) -> str:
    value = node.text
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _node_name(node: NodeProtocol) -> str:
    field = node.child_by_field_name("name")
    if field is not None:
        return _node_text(field).strip()
    for child in node.named_children:
        if child.type in {"identifier", "property_identifier", "name", "type_identifier"}:
            return _node_text(child).strip()
    return ""


def _walk(node: NodeProtocol) -> Iterable[NodeProtocol]:
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.children))


def _apply_unified_diff(original: str, diff: str) -> str:
    lines = original.splitlines()
    result: list[str] = []
    cursor = 0
    hunk_pattern = re.compile(r"^@@ -(?P<old>\d+)(?:,(?P<old_count>\d+))? \+(?P<new>\d+)(?:,\d+)? @@.*$", re.MULTILINE)
    hunk_matches = list(hunk_pattern.finditer(diff))
    if not hunk_matches:
        raise ValueError("Unified diff contains no hunks")
    _UNIFIED_HEADER.search(diff)

    for index, match in enumerate(hunk_matches):
        block_end = hunk_matches[index + 1].start() if index + 1 < len(hunk_matches) else len(diff)
        hunk_body = diff[match.end():block_end]
        old_lines: list[str] = []
        new_lines: list[str] = []
        for body_line in hunk_body.splitlines():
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
        result.extend(lines[cursor:min(len(lines), max(0, int(match.group("old")) - 1))])
        cursor = min(len(lines), max(0, int(match.group("old")) - 1))
        found_at = -1
        for position in range(cursor, len(lines) - len(old_lines) + 1):
            if lines[position:position + len(old_lines)] == old_lines:
                found_at = position
                break
        if found_at < 0 and old_lines == []:
            found_at = min(cursor, len(lines))
        if found_at < 0:
            raise ValueError(f"Unified diff hunk at line {match.group('old')} does not match the target file")
        result.extend(lines[cursor:found_at])
        result.extend(new_lines)
        cursor = found_at + len(old_lines)
    result.extend(lines[cursor:])
    return "\n".join(result) + ("\n" if original.endswith("\n") and result else "")


def _language_tag(language: Runtime) -> set[str]:
    aliases = {
        Runtime.PYTHON: {"python", "py"},
        Runtime.JAVASCRIPT: {"javascript", "js", "jsx", "node"},
        Runtime.TYPESCRIPT: {"typescript", "ts", "tsx"},
        Runtime.JAVA: {"java"},
        Runtime.GO: {"go", "golang"},
        Runtime.RUST: {"rust", "rs"},
    }
    return aliases[language]


def parse_generation_output(output: str | PatchCandidate | Mapping[str, Any], request: GenerationRequest) -> GeneratedPatch:
    if isinstance(output, PatchCandidate):
        return GeneratedPatch(content=output.patched_content, root_cause_summary=output.root_cause_summary)
    if isinstance(output, Mapping):
        content = output.get("patched_content") or output.get("content")
        if not isinstance(content, str):
            raise TraceMindError(
                "Generator mapping must contain 'patched_content' or 'content'.",
                [Diagnostic(code="GENERATOR_OUTPUT_INVALID", message="Missing patched file content.")],
            )
        return GeneratedPatch(
            content=content,
            root_cause_summary=str(output.get("root_cause_summary", "")),
        )
    if not isinstance(output, str):
        raise TraceMindError(
            "Generator returned an unsupported output type.",
            [Diagnostic(code="GENERATOR_OUTPUT_INVALID", message=f"Unsupported type: {type(output).__name__}")],
        )

    tagged = _GENERATED_FILE.search(output)
    if tagged:
        return GeneratedPatch(content=tagged.group("code").strip("\n"), root_cause_summary=_extract_summary(output))

    fenced = list(_FENCED_CODE.finditer(output))
    preferred = next(
        (item for item in fenced if (item.group("language") or "").lower() in _language_tag(request.target_file.language)),
        None,
    )
    if preferred is not None:
        return GeneratedPatch(content=preferred.group("code").strip("\n"), root_cause_summary=_extract_summary(output))
    if fenced:
        return GeneratedPatch(content=fenced[0].group("code").strip("\n"), root_cause_summary=_extract_summary(output))

    if _UNIFIED_HEADER.search(output) and "@@" in output:
        try:
            patched = _apply_unified_diff(request.target_file.content, output)
            return GeneratedPatch(content=patched, root_cause_summary=_extract_summary(output))
        except ValueError as exc:
            raise TraceMindError(
                "Generator returned an invalid unified diff.",
                [Diagnostic(code="PATCH_APPLY_FAILED", message=str(exc), stage=ValidationStage.GENERATE.value)],
            ) from exc

    return GeneratedPatch(content=output.strip("\n"), root_cause_summary=_extract_summary(output))


def _extract_summary(output: str) -> str:
    match = re.search(r"(?:ROOT_CAUSE|Root cause|root cause)\s*:\s*(?P<summary>[^\n]+)", output)
    return match.group("summary").strip() if match else ""


def build_generation_prompt(request: GenerationRequest) -> str:
    numbered = "\n".join(
        f"{index:>4} | {line}"
        for index, line in enumerate(request.target_file.content.splitlines(), start=1)
    )
    environment = canonical_json(
        {
            "runtime": request.environment.runtime.value,
            "runtime_version": request.environment.runtime_version,
            "installed_modules": request.environment.installed_modules,
            "available_symbols": request.environment.available_symbols,
        }
    )
    feedback = "\n".join(f"- {entry}" for entry in request.feedback) or "- none"
    return (
        "You are TraceMind's deterministic patch generator.\n"
        f"Incident: {request.incident_id}\n"
        f"Runtime: {request.environment.runtime.value}\n"
        "Crash trace:\n"
        f"{request.normalized_trace}\n"
        f"Target file: {request.target_file.path}\n"
        "Target file content:\n"
        f"{numbered}\n"
        f"Environment: {environment}\n"
        f"Attempt: {request.retry_count}/{request.max_retries}\n"
        f"Prior deterministic feedback:\n{feedback}\n"
        "Return a ROOT_CAUSE line followed by the complete patched file wrapped in "
        "<<<PATCHED_FILE>>> and <<<END_PATCHED_FILE>>>. Do not return prose inside the file markers."
    )


def _make_generate(generator: GeneratorCallable) -> Callable[[TraceMindState], dict[str, Any]]:
    def generate(state: TraceMindState) -> dict[str, Any]:
        request = GenerationRequest(
            incident_id=state["incident_id"],
            normalized_trace=state["normalized_trace"],
            target_file=state["target_file"],
            environment=state["environment"],
            feedback=[entry.template for entry in state.get("feedback_history", [])],
            retry_count=int(state.get("attempt", 0)),
            max_retries=int(state.get("max_retries", 0)),
        )
        try:
            generated = parse_generation_output(generator(request), request)
            candidate = PatchCandidate(
                incident_id=request.incident_id,
                file_path=request.target_file.path,
                language=request.target_file.language,
                original_content=request.target_file.content,
                patched_content=generated.content,
                root_cause_summary=generated.root_cause_summary,
                model="injected-generator",
                generation_attempt=request.retry_count,
            )
            return {
                "candidate": candidate,
                "validation_status": PipelineStatus.GENERATING,
                "status": PipelineStatus.VALIDATING,
            }
        except TraceMindError as exc:
            return {"diagnostics": exc.diagnostics, "status": PipelineStatus.FAILED}
        except Exception as exc:
            diagnostic = Diagnostic(
                code="GENERATOR_FAILED",
                message=f"Patch generation failed: {type(exc).__name__}: {exc}",
                stage=ValidationStage.GENERATE.value,
            )
            return {"diagnostics": [diagnostic], "status": PipelineStatus.FAILED}

    return generate


def _make_astcheck(parser_factory: ParserFactory) -> Callable[[TraceMindState], dict[str, Any]]:
    def astcheck(state: TraceMindState) -> dict[str, Any]:
        candidate = state["candidate"]
        diagnostics: list[Diagnostic] = []
        try:
            parser = parser_factory(candidate.language)
            tree = parser.parse(candidate.patched_content.encode("utf-8"))
            root = tree.root_node
            error_nodes: list[NodeProtocol] = []
            if root.has_error:
                for node in _walk(root):
                    if node.type == "ERROR" or bool(getattr(node, "is_missing", False)):
                        error_nodes.append(node)
                if not error_nodes:
                    error_nodes.append(root)
            for node in error_nodes:
                row, column = node.start_point
                snippet = _node_text(node).splitlines()
                diagnostics.append(
                    Diagnostic(
                        code="AST_SYNTAX_ERROR",
                        message="Tree-sitter reported a syntax error.",
                        stage=ValidationStage.ASTCHECK.value,
                        file_path=candidate.file_path,
                        line=row + 1,
                        column=column,
                        node_type=node.type,
                        actual=snippet[0][:200] if snippet else "",
                        details={"end_line": node.end_point[0] + 1},
                    )
                )
            details = {"error_count": len(diagnostics), "has_error": bool(root.has_error)}
        except Exception as exc:
            diagnostics.append(
                Diagnostic(
                    code="AST_PARSER_FAILED",
                    message=f"Tree-sitter parsing failed: {type(exc).__name__}: {exc}",
                    stage=ValidationStage.ASTCHECK.value,
                    file_path=candidate.file_path,
                )
            )
            details = {"error_count": 1, "has_error": True}
        report = ValidationReport(
            stage=ValidationStage.ASTCHECK,
            passed=not diagnostics,
            diagnostics=diagnostics,
            summary="Tree-sitter parsed the patched file with zero syntax errors."
            if not diagnostics
            else f"Tree-sitter found {len(diagnostics)} syntax error(s).",
            details=details,
        )
        return {"ast_report": report, "diagnostics": diagnostics}

    return astcheck


def _import_modules_for_python(node: NodeProtocol) -> list[str]:
    text = _node_text(node)
    if node.type == "import_from_statement":
        match = re.match(r"\s*from\s+([\w.]+)\s+import\s+(.+)", text)
        return [match.group(1)] if match else []
    match = re.match(r"\s*import\s+(.+)", text)
    if not match:
        return []
    return [item.strip().split()[0] for item in match.group(1).split(",") if item.strip()]


def _import_modules_for_js(node: NodeProtocol, runtime: Runtime) -> list[str]:
    text = _node_text(node)
    if node.type == "call_expression":
        match = re.search(r"require\(\s*[\"']([^\"']+)[\"']\s*\)", text)
        return [match.group(1)] if match else []
    match = re.search(r"from\s+[\"']([^\"']+)[\"']|import\s+[\"']([^\"']+)[\"']", text)
    module = match.group(1) or match.group(2) if match else ""
    return [module] if module else []


def _import_modules_for_java(node: NodeProtocol) -> list[str]:
    match = re.match(r"\s*import\s+(?:static\s+)?([\w.]+)\s*;", _node_text(node))
    return [match.group(1)] if match else []


def _import_modules_for_go(node: NodeProtocol) -> list[str]:
    modules: list[str] = []
    for child in node.named_children:
        if child.type == "import_spec":
            path_node = child.child_by_field_name("path")
            raw = _node_text(path_node) if path_node is not None else _node_text(child)
            module = raw.strip().strip('`"')
            if module:
                modules.append(module)
    return modules


def _import_modules_for_rust(node: NodeProtocol) -> list[str]:
    text = _node_text(node)
    match = re.match(r"\s*(?:use|extern\s+crate)\s+([\w:]+)", text)
    if not match:
        return []
    segments = [segment for segment in match.group(1).split("::") if segment]
    return [segments[0]] if segments else []


def _import_modules(node: NodeProtocol, runtime: Runtime) -> list[str]:
    if runtime == Runtime.PYTHON:
        return _import_modules_for_python(node)
    if runtime in {Runtime.JAVASCRIPT, Runtime.TYPESCRIPT}:
        return _import_modules_for_js(node, runtime)
    if runtime == Runtime.JAVA:
        return _import_modules_for_java(node)
    if runtime == Runtime.GO:
        return _import_modules_for_go(node)
    if runtime == Runtime.RUST:
        return _import_modules_for_rust(node)
    return []


def _import_node_types(runtime: Runtime) -> set[str]:
    mapping = {
        Runtime.PYTHON: {"import_statement", "import_from_statement"},
        Runtime.JAVASCRIPT: {"import_statement", "call_expression"},
        Runtime.TYPESCRIPT: {"import_statement", "call_expression"},
        Runtime.JAVA: {"import_declaration"},
        Runtime.GO: {"import_declaration"},
        Runtime.RUST: {"use_declaration", "extern_crate_declaration"},
    }
    return mapping[runtime]


def _call_symbol(node: NodeProtocol, runtime: Runtime) -> str:
    if node.type == "method_invocation":
        name_node = node.child_by_field_name("name")
        return _node_text(name_node).strip() if name_node is not None else ""
    function_node = node.child_by_field_name("function")
    if function_node is None:
        for child in node.named_children:
            if child.type in {"identifier", "property_identifier", "field_expression"}:
                function_node = child
                break
    return _node_text(function_node).strip() if function_node is not None else ""


def _local_module_names(environment: EnvironmentMetadata) -> set[str]:
    project_files = environment.metadata.get("project_files", [])
    names: set[str] = set()
    if not isinstance(project_files, list):
        return names
    for entry in project_files:
        if not isinstance(entry, str):
            continue
        path = entry.replace("\\", "/").rstrip("/")
        parts = [part for part in path.split("/") if part and part not in {".", ".."}]
        if not parts:
            continue
        names.add(parts[-1].rsplit(".", 1)[0])
        if len(parts) > 1:
            names.add(parts[-2])
    return names


def _module_root(module: str) -> str:
    cleaned = re.sub(r"^node:", "", module)
    for separator in (".", "/", "::"):
        if separator in cleaned:
            return cleaned.split(separator)[0]
    return cleaned


def _normalize_signature(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _make_depcheck(parser_factory: ParserFactory) -> Callable[[TraceMindState], dict[str, Any]]:
    def depcheck(state: TraceMindState) -> dict[str, Any]:
        candidate = state["candidate"]
        environment = state["environment"]
        diagnostics: list[Diagnostic] = []
        imports: list[tuple[str, int]] = []
        calls: list[tuple[str, int]] = []
        definitions: set[str] = set()

        try:
            parser = parser_factory(candidate.language)
            tree = parser.parse(candidate.patched_content.encode("utf-8"))
            root = tree.root_node
            import_types = _import_node_types(candidate.language)
            call_types = {"call_expression", "method_invocation"}
            for node in _walk(root):
                row = node.start_point[0] + 1
                if node.type in import_types:
                    for module in _import_modules(node, candidate.language):
                        imports.append((module, row))
                if node.type in call_types:
                    symbol = _call_symbol(node, candidate.language)
                    if symbol:
                        calls.append((symbol, row))
                if node.type in _DEFINITION_TYPES:
                    name = _node_name(node)
                    if name:
                        definitions.add(name)

            catalog = {key.lower() for key in environment.installed_modules}
            symbols = set(environment.available_symbols) | definitions
            allowed_modules = _STDLIB_MODULES[candidate.language] | _local_module_names(environment)
            expected_signatures = environment.symbol_signatures

            if environment.strict_dependencies and not catalog and any(
                _module_root(module) not in allowed_modules for module, _ in imports
            ):
                diagnostics.append(
                    Diagnostic(
                        code="DEPENDENCY_CATALOG_EMPTY",
                        message="Strict dependency checking is enabled but no installed modules were supplied.",
                        stage=ValidationStage.DEPCHECK.value,
                        file_path=candidate.file_path,
                        details={"hint": "Populate EnvironmentMetadata.installed_modules."},
                    )
                )

            for module, line in imports:
                root_name = _module_root(module)
                if (
                    root_name in catalog
                    or module.lower() in catalog
                    or root_name in allowed_modules
                    or module in allowed_modules
                ):
                    continue
                diagnostics.append(
                    Diagnostic(
                        code="MISSING_MODULE",
                        message=f"Imported module '{module}' is not present in the target environment.",
                        stage=ValidationStage.DEPCHECK.value,
                        file_path=candidate.file_path,
                        line=line,
                        expected=module,
                    )
                )

            builtins = _BUILTIN_SYMBOLS[candidate.language]
            for symbol, line in calls:
                if "." in symbol:
                    continue
                if symbol in symbols or symbol in builtins:
                    continue
                diagnostics.append(
                    Diagnostic(
                        code="MISSING_SYMBOL",
                        message=f"Referenced symbol '{symbol}' is not defined or available.",
                        stage=ValidationStage.DEPCHECK.value,
                        file_path=candidate.file_path,
                        line=line,
                        expected=symbol,
                    )
                )

            for symbol, expected_signature in expected_signatures.items():
                matching = [
                    node
                    for node in _walk(root)
                    if node.type in _DEFINITION_TYPES and _node_name(node) == symbol
                ]
                if not matching:
                    diagnostics.append(
                        Diagnostic(
                            code="MISSING_SIGNATURE_SYMBOL",
                            message=f"Expected symbol '{symbol}' was not defined in the patched file.",
                            stage=ValidationStage.DEPCHECK.value,
                            file_path=candidate.file_path,
                            expected=expected_signature,
                        )
                    )
                    continue
                actual_signature = _normalize_signature(_node_text(matching[0]).split("{")[0].split(":")[0])
                if _normalize_signature(expected_signature) != actual_signature:
                    row = matching[0].start_point[0] + 1
                    diagnostics.append(
                        Diagnostic(
                            code="SIGNATURE_MISMATCH",
                            message=f"Signature for '{symbol}' does not match the target environment.",
                            stage=ValidationStage.DEPCHECK.value,
                            file_path=candidate.file_path,
                            line=row,
                            expected=expected_signature,
                            actual=actual_signature,
                        )
                    )
        except Exception as exc:
            diagnostics.append(
                Diagnostic(
                    code="DEPENDENCY_PARSER_FAILED",
                    message=f"Dependency analysis failed: {type(exc).__name__}: {exc}",
                    stage=ValidationStage.DEPCHECK.value,
                    file_path=candidate.file_path,
                )
            )

        report = ValidationReport(
            stage=ValidationStage.DEPCHECK,
            passed=not diagnostics,
            diagnostics=diagnostics,
            summary="All imports, referenced symbols, and signatures resolved."
            if not diagnostics
            else f"Dependency validation found {len(diagnostics)} issue(s).",
            details={
                "imports": sorted({module for module, _ in imports}),
                "called_symbols": sorted({symbol for symbol, _ in calls}),
                "defined_symbols": sorted(definitions),
            },
        )
        return {"dep_report": report, "diagnostics": diagnostics}

    return depcheck


def build_feedback_template(
    state: TraceMindState,
    stage: ValidationStage,
    diagnostics: list[Diagnostic],
) -> str:
    attempt = int(state.get("attempt", 0))
    max_retries = int(state.get("max_retries", 0))
    rendered = "\n".join(f"- {item.render()}" for item in diagnostics) or "- no diagnostics supplied"
    return (
        "DETERMINISTIC VALIDATION FEEDBACK\n"
        f"Stage: {stage.value}\n"
        f"Attempt: {attempt}/{max_retries}\n"
        "Diagnostics:\n"
        f"{rendered}\n"
        "Required corrections:\n"
        "1. Fix every diagnostic exactly as reported.\n"
        "2. Preserve all unrelated code and public interfaces.\n"
        "3. Return the complete patched file between <<<PATCHED_FILE>>> and <<<END_PATCHED_FILE>>>."
    )


def _feedback_node(state: TraceMindState) -> dict[str, Any]:
    ast_report = state.get("ast_report")
    dep_report = state.get("dep_report")
    failed_stage = ValidationStage.ASTCHECK if ast_report is not None and not ast_report.passed else ValidationStage.DEPCHECK
    report = ast_report if failed_stage == ValidationStage.ASTCHECK else dep_report
    diagnostics = list(report.diagnostics) if report is not None else list(state.get("diagnostics", []))
    attempt = int(state.get("attempt", 0))
    max_retries = int(state.get("max_retries", 0))
    template = build_feedback_template(state, failed_stage, diagnostics)
    entry = FeedbackEntry(
        attempt=attempt,
        stage=failed_stage,
        template=template,
        diagnostics=diagnostics,
    )
    if attempt >= max_retries:
        rejection = Diagnostic(
            code="VALIDATION_RETRIES_EXHAUSTED",
            message=f"Validation failed after {attempt} of {max_retries} allowed retries.",
            stage=ValidationStage.REJECT.value,
            file_path=state["candidate"].file_path if state.get("candidate") else None,
        )
        return {
            "feedback_history": [entry],
            "diagnostics": [rejection],
            "validation_status": PipelineStatus.REJECTED,
            "status": PipelineStatus.REJECTED,
        }
    return {
        "feedback_history": [entry],
        "attempt": attempt + 1,
        "validation_status": PipelineStatus.GENERATING,
        "status": PipelineStatus.VALIDATING,
    }


def _accept_node(state: TraceMindState) -> dict[str, Any]:
    return {"validation_status": PipelineStatus.ACCEPTED, "status": PipelineStatus.VALIDATING}


def _reject_node(state: TraceMindState) -> dict[str, Any]:
    candidate = state.get("candidate")
    diagnostics = list(state.get("diagnostics", []))
    if not diagnostics:
        diagnostics.append(
            Diagnostic(
                code="VALIDATION_REJECTED",
                message="Validation graph terminated without an accepted candidate.",
                stage=ValidationStage.REJECT.value,
                file_path=candidate.file_path if candidate else None,
            )
        )
    return {
        "validation_status": PipelineStatus.REJECTED,
        "status": PipelineStatus.REJECTED,
        "diagnostics": diagnostics,
    }


def build_validation_graph(
    generator: GeneratorCallable,
    parser_factory: ParserFactory | None = None,
) -> Any:
    parser = parser_factory or _default_parser_factory
    builder = StateGraph(TraceMindState)
    builder.add_node("GENERATE", _make_generate(generator))
    builder.add_node("ASTCHECK", _make_astcheck(parser))
    builder.add_node("DEPCHECK", _make_depcheck(parser))
    builder.add_node("BUILDFEEDBACK", _feedback_node)
    builder.add_node("ACCEPT", _accept_node)
    builder.add_node("REJECT", _reject_node)
    builder.add_edge(START, "GENERATE")
    builder.add_conditional_edges(
        "GENERATE",
        lambda state: "ASTCHECK" if state.get("candidate") is not None else "REJECT",
        {"ASTCHECK": "ASTCHECK", "REJECT": "REJECT"},
    )
    builder.add_conditional_edges(
        "ASTCHECK",
        lambda state: "DEPCHECK" if state.get("ast_report", ValidationReport(stage=ValidationStage.ASTCHECK, passed=False)).passed else "BUILDFEEDBACK",
        {"DEPCHECK": "DEPCHECK", "BUILDFEEDBACK": "BUILDFEEDBACK"},
    )
    builder.add_conditional_edges(
        "DEPCHECK",
        lambda state: "ACCEPT" if state.get("dep_report", ValidationReport(stage=ValidationStage.DEPCHECK, passed=False)).passed else "BUILDFEEDBACK",
        {"ACCEPT": "ACCEPT", "BUILDFEEDBACK": "BUILDFEEDBACK"},
    )
    builder.add_conditional_edges(
        "BUILDFEEDBACK",
        lambda state: "GENERATE" if state.get("validation_status") != PipelineStatus.REJECTED else "REJECT",
        {"GENERATE": "GENERATE", "REJECT": "REJECT"},
    )
    builder.add_edge("ACCEPT", END)
    builder.add_edge("REJECT", END)
    return builder.compile()


def run_validation_graph(
    request: GenerationRequest,
    generator: GeneratorCallable,
    *,
    parser_factory: ParserFactory | None = None,
    thread_id: str = "validation",
) -> tuple[dict[str, Any], Any]:
    graph = build_validation_graph(generator, parser_factory)
    initial: TraceMindState = {
        "incident_id": request.incident_id,
        "normalized_trace": request.normalized_trace,
        "environment": request.environment,
        "target_file": request.target_file,
        "max_retries": request.max_retries,
        "attempt": 0,
        "diagnostics": [],
        "status": PipelineStatus.PENDING,
    }
    result = graph.invoke(initial, config={"configurable": {"thread_id": thread_id}})
    return result, validate_graph_state(result)


def _algorithm_as_dict(state: Any) -> dict[str, Any]:
    if isinstance(state, AlgorithmValidationGraphState):
        return state.model_dump()
    if isinstance(state, Mapping):
        return dict(state)
    return dict(state)


def _algorithm_extract_code(output: Any) -> str:
    if isinstance(output, Mapping):
        for key in ("candidate_code", "patched_content", "content", "code"):
            value = output.get(key)
            if isinstance(value, str):
                return value.strip("\n")
        raise ValueError("Generator mapping must contain candidate_code, patched_content, content, or code.")
    if not isinstance(output, str):
        raise TypeError(f"Generator returned unsupported output type: {type(output).__name__}")
    text = output.strip()
    fenced = _FENCED_CODE.search(text)
    if fenced:
        return fenced.group("code").strip("\n")
    return text.strip("\n")


def _algorithm_symbols(value: Any) -> AlgorithmExtractedSymbols:
    if isinstance(value, AlgorithmExtractedSymbols):
        return value
    return AlgorithmExtractedSymbols.model_validate(value or {})


def _algorithm_merge_diagnostics(existing: Any, incoming: Any) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in [*list(existing or []), *list(incoming or [])]:
        item = AlgorithmDiagnosticItem.model_validate(raw)
        key = item.model_dump_json()
        if key in seen:
            continue
        seen.add(key)
        merged.append(item.model_dump())
    return merged


def _algorithm_default_sandbox_runner(
    code: str,
    env: AlgorithmEnvironmentContext,
    symbols: AlgorithmExtractedSymbols | None = None,
) -> AlgorithmSandboxResult:
    return AlgorithmSandboxResult(passed=True, diagnostics=[], details={"hook": "default-noop"})


def _algorithm_make_generate(generator: AlgorithmGenerator) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def generate(state: dict[str, Any]) -> dict[str, Any]:
        state = _algorithm_as_dict(state)
        request = AlgorithmGenerationRequest(
            intent=state["intent"],
            language=state["language"],
            env=AlgorithmEnvironmentContext.model_validate(state["env"]),
            previous_code=state.get("candidate_code", "") if state.get("iteration", 0) > 0 else "",
            constraints=list(state.get("constraints", [])),
            iteration=int(state.get("iteration", 0)),
            max_iterations=int(state.get("max_iterations", 0)),
        )
        candidate = _algorithm_extract_code(generator(request))
        return {"candidate_code": candidate, "status": "PENDING"}

    return generate


def _algorithm_astcheck(state: dict[str, Any]) -> dict[str, Any]:
    state = _algorithm_as_dict(state)
    parsed = TREESITTERPARSE(state["candidate_code"], state["language"])
    diagnostics = [item.model_dump() for item in parsed.diagnostics]
    return {
        "ast_ok": parsed.ok,
        "extracted": parsed.symbols.model_dump(),
        "diagnostics": diagnostics,
        "diagnostic_history": [diagnostics],
    }


def _algorithm_depcheck(state: dict[str, Any]) -> dict[str, Any]:
    state = _algorithm_as_dict(state)
    env = AlgorithmEnvironmentContext.model_validate(state["env"])
    result = VERIFYDEPS(_algorithm_symbols(state.get("extracted")), env)
    diagnostics = [item.model_dump() for item in result.diagnostics]
    return {
        "diagnostics": diagnostics,
        "diagnostic_history": [diagnostics],
    }


def _algorithm_sandbox(
    runner: AlgorithmSandboxRunner,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def sandbox(state: dict[str, Any]) -> dict[str, Any]:
        state = _algorithm_as_dict(state)
        env = AlgorithmEnvironmentContext.model_validate(state["env"])
        result = runner(
            state["candidate_code"],
            env,
            _algorithm_symbols(state.get("extracted")),
        )
        if not isinstance(result, AlgorithmSandboxResult):
            result = AlgorithmSandboxResult.model_validate(result)
        diagnostics = _algorithm_merge_diagnostics(
            state.get("diagnostics", []),
            [item.model_dump() for item in result.diagnostics],
        )
        return {
            "sandbox_passed": result.passed,
            "diagnostics": diagnostics,
            "diagnostic_history": [diagnostics],
            "status": "VALIDATED" if result.passed else "PENDING",
            "final_code": state["candidate_code"] if result.passed else None,
        }

    return sandbox


def _algorithm_check_budget(state: dict[str, Any]) -> dict[str, Any]:
    state = _algorithm_as_dict(state)
    if int(state.get("iteration", 0)) >= int(state.get("max_iterations", 0)):
        return {"status": "UNRESOLVED", "final_code": state.get("candidate_code", "")}
    return {}


def _algorithm_build_feedback(state: dict[str, Any]) -> dict[str, Any]:
    state = _algorithm_as_dict(state)
    diagnostics = [AlgorithmDiagnosticItem.model_validate(item) for item in state.get("diagnostics", [])]
    generated = TOCONSTRAINTS(diagnostics)
    known = set(state.get("constraints", []))
    fresh = [item for item in generated if item not in known]
    return {
        "constraints": fresh,
        "iteration": int(state.get("iteration", 0)) + 1,
        "status": "PENDING",
    }


def _algorithm_route_ast(state: dict[str, Any]) -> str:
    state = _algorithm_as_dict(state)
    return "DEPCHECK" if bool(state.get("ast_ok")) else "CHECK_BUDGET"


def _algorithm_route_dep(state: dict[str, Any]) -> str:
    state = _algorithm_as_dict(state)
    diagnostics = [AlgorithmDiagnosticItem.model_validate(item) for item in state.get("diagnostics", [])]
    return "SANDBOX" if not algorithm_blocking_diagnostics(diagnostics) else "CHECK_BUDGET"


def _algorithm_route_sandbox(state: dict[str, Any]) -> str:
    state = _algorithm_as_dict(state)
    return END if bool(state.get("sandbox_passed")) else "CHECK_BUDGET"


def _algorithm_route_budget(state: dict[str, Any]) -> str:
    state = _algorithm_as_dict(state)
    if int(state.get("iteration", 0)) >= int(state.get("max_iterations", 0)):
        return END
    return "BUILDFEEDBACK"


def _algorithm_request_state(
    request: AlgorithmGenerationRequest | Mapping[str, Any],
) -> AlgorithmValidationGraphState:
    parsed = (
        request
        if isinstance(request, AlgorithmGenerationRequest)
        else AlgorithmGenerationRequest.model_validate(request)
    )
    return AlgorithmValidationGraphState(
        intent=parsed.intent,
        language=parsed.language,
        env=parsed.env,
        candidate_code="",
        iteration=parsed.iteration,
        max_iterations=parsed.max_iterations,
        constraints=list(parsed.constraints),
        status="PENDING",
    )


def build_algorithm1_validation_graph(
    generator: AlgorithmGenerator,
    sandbox_runner: AlgorithmSandboxRunner | None = None,
    *,
    checkpointer: Any | None = None,
) -> Any:
    runner = sandbox_runner or _algorithm_default_sandbox_runner
    builder = StateGraph(AlgorithmValidationGraphState)
    builder.add_node("GENERATE", _algorithm_make_generate(generator))
    builder.add_node("ASTCHECK", _algorithm_astcheck)
    builder.add_node("DEPCHECK", _algorithm_depcheck)
    builder.add_node("SANDBOX", _algorithm_sandbox(runner))
    builder.add_node("CHECK_BUDGET", _algorithm_check_budget)
    builder.add_node("BUILDFEEDBACK", _algorithm_build_feedback)
    builder.add_edge(START, "GENERATE")
    builder.add_edge("GENERATE", "ASTCHECK")
    builder.add_conditional_edges(
        "ASTCHECK",
        _algorithm_route_ast,
        {"DEPCHECK": "DEPCHECK", "CHECK_BUDGET": "CHECK_BUDGET"},
    )
    builder.add_conditional_edges(
        "DEPCHECK",
        _algorithm_route_dep,
        {"SANDBOX": "SANDBOX", "CHECK_BUDGET": "CHECK_BUDGET"},
    )
    builder.add_conditional_edges(
        "SANDBOX",
        _algorithm_route_sandbox,
        {END: END, "CHECK_BUDGET": "CHECK_BUDGET"},
    )
    builder.add_conditional_edges(
        "CHECK_BUDGET",
        _algorithm_route_budget,
        {END: END, "BUILDFEEDBACK": "BUILDFEEDBACK"},
    )
    builder.add_edge("BUILDFEEDBACK", "GENERATE")
    return builder.compile(checkpointer=checkpointer)


def run_algorithm1_validation(
    request: AlgorithmGenerationRequest | Mapping[str, Any],
    generator: AlgorithmGenerator,
    *,
    sandbox_runner: AlgorithmSandboxRunner | None = None,
    checkpointer: Any | None = None,
    thread_id: str = "module2-validation",
) -> AlgorithmValidationGraphState:
    graph = build_algorithm1_validation_graph(generator, sandbox_runner, checkpointer=checkpointer)
    initial = _algorithm_request_state(request).model_dump()
    result = graph.invoke(initial, config={"configurable": {"thread_id": thread_id}})
    return AlgorithmValidationGraphState.model_validate(result)


def run_validation_graph_v2(
    intent: str,
    language: AlgorithmLanguage,
    env: AlgorithmEnvironmentContext,
    generator: AlgorithmGenerator,
    *,
    previous_code: str = "",
    constraints: list[str] | None = None,
    max_iterations: int = 3,
    sandbox_runner: AlgorithmSandboxRunner | None = None,
) -> AlgorithmValidationGraphState:
    request = AlgorithmGenerationRequest(
        intent=intent,
        language=language,
        env=env,
        previous_code=previous_code,
        constraints=constraints or [],
        max_iterations=max_iterations,
    )
    return run_algorithm1_validation(request, generator, sandbox_runner=sandbox_runner)


__all__ = [
    "AlgorithmEnvironmentContext",
    "AlgorithmGenerationRequest",
    "AlgorithmValidationGraphState",
    "GeneratedPatch",
    "LANGUAGE_NAMES",
    "build_algorithm1_validation_graph",
    "build_feedback_template",
    "build_generation_prompt",
    "build_validation_graph",
    "parse_generation_output",
    "run_algorithm1_validation",
    "run_validation_graph",
    "run_validation_graph_v2",
]
