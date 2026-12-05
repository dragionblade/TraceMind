"""Unified Tree-sitter AST parsing and symbol extraction for five target languages."""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from typing import Any

from tree_sitter import Language, Parser, Query, QueryCursor

from schemas import (
    AttributeChain,
    CallArgument,
    CallSite,
    DefinitionSymbol,
    DiagnosticItem,
    ExtractedSymbols,
    ImportedSymbol,
    Language as LanguageLiteral,
    Severity,
)

_MODULE_NAMES: dict[LanguageLiteral, str] = {
    "python": "tree_sitter_python",
    "javascript": "tree_sitter_javascript",
    "java": "tree_sitter_java",
    "go": "tree_sitter_go",
    "rust": "tree_sitter_rust",
}

_QUERIES: dict[LanguageLiteral, str] = {
    "python": """
        (import_statement) @import.statement
        (import_from_statement) @import.statement
        (function_definition) @definition.function
        (class_definition) @definition.class
        (call) @call.site
        (attribute) @attribute.chain
    """,
    "javascript": """
        (import_statement) @import.statement
        (call_expression) @call.site
        (function_declaration) @definition.function
        (class_declaration) @definition.class
        (method_definition) @definition.method
        (member_expression) @attribute.chain
    """,
    "java": """
        (import_declaration) @import.statement
        (method_invocation) @call.site
        (class_declaration) @definition.class
        (method_declaration) @definition.method
        (field_access) @attribute.chain
    """,
    "go": """
        (import_declaration) @import.statement
        (call_expression) @call.site
        (function_declaration) @definition.function
        (method_declaration) @definition.method
        (selector_expression) @attribute.chain
    """,
    "rust": """
        (use_declaration) @import.statement
        (extern_crate_declaration) @import.statement
        (call_expression) @call.site
        (function_item) @definition.function
        (struct_item) @definition.struct
        (enum_item) @definition.enum
        (field_expression) @attribute.chain
    """,
}

_DYNAMIC_PATTERNS = (
    re.compile(r"(?:^|\.)(?:getattr|setattr|eval|exec|__import__)$"),
    re.compile(r"(?:importlib\s*\.\s*import_module|Class\s*\.\s*forName)$"),
    re.compile(r"(?:getDeclaredMethod|getMethod|invoke|ValueOf)$"),
    re.compile(r"(?:std\s*::\s*mem\s*::\s*transmute|dyn\s+)$"),
)

_PARAMETER_TYPES = {
    "parameters",
    "parameter_list",
    "formal_parameters",
    "lambda_parameters",
}

_KEYWORD_ARGUMENT_TYPES = {
    "keyword_argument",
    "keyword_argument_with_default",
    "assignment_expression",
    "named_argument",
    "argument_with_name",
}

_VARIADIC_TYPES = {"spread_element", "rest_argument", "list_splat", "dictionary_splat"}


@dataclass(frozen=True)
class ParseResult:
    diagnostics: list[DiagnosticItem]
    symbols: ExtractedSymbols
    ok: bool

    @property
    def syntax_errors(self) -> list[DiagnosticItem]:
        return [item for item in self.diagnostics if item.error_code == "SYNTAX_ERROR"]


def _language_for(language: LanguageLiteral) -> Language:
    module_name = _MODULE_NAMES[language]
    try:
        module = importlib.import_module(module_name)
        return Language(module.language())
    except (ImportError, OSError):
        from tree_sitter_language_pack import get_parser

        return get_parser(language).language


def get_parser(language: LanguageLiteral) -> Parser:
    return Parser(_language_for(language))


def _node_text(node: Any) -> str:
    value = node.text
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _point(node: Any) -> tuple[int, int]:
    row, column = node.start_point
    return row + 1, column + 1


def _walk(node: Any):
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.children))


def _field_text(node: Any, field: str) -> str:
    child = node.child_by_field_name(field)
    return _node_text(child).strip() if child is not None else ""


def _unique(items: list[Any]) -> list[Any]:
    seen: set[Any] = set()
    result: list[Any] = []
    for item in items:
        key = item if isinstance(item, str) else item.model_dump_json()
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def _syntax_diagnostics(root: Any, language: LanguageLiteral) -> list[DiagnosticItem]:
    found: list[DiagnosticItem] = []
    keys: set[tuple[int, int, str]] = set()
    nodes = [node for node in _walk(root) if node.type == "ERROR" or getattr(node, "is_missing", False)]
    if root.has_error and not nodes:
        nodes = [root]
    for node in nodes:
        line, column = _point(node)
        key = (line, column, node.type)
        if key in keys:
            continue
        keys.add(key)
        snippet = _node_text(node).splitlines()
        found.append(
            DiagnosticItem(
                error_code="SYNTAX_ERROR",
                severity=Severity.BLOCKING,
                message=(
                    f"Tree-sitter reported a syntax error at {node.type}: "
                    f"{snippet[0][:160] if snippet else '<empty node>'}"
                ),
                line=line,
                column=column,
                language=language,
                node_type=node.type,
                details={"end_line": node.end_point[0] + 1, "end_column": node.end_point[1] + 1},
            )
        )
    return found


def _parse_parameter_names(node: Any, language: LanguageLiteral) -> list[str]:
    parameter_node: Any | None = None
    for candidate in node.children:
        if candidate.type in _PARAMETER_TYPES:
            parameter_node = candidate
            break
    if parameter_node is None:
        parameter_node = node.child_by_field_name("parameters")
    text = _node_text(parameter_node) if parameter_node is not None else ""
    if not text:
        return []
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)
    ignored = {
        "self", "mut", "ref", "impl", "dyn", "const", "var", "final", "String", "str",
        "int", "i32", "i64", "u32", "usize", "bool", "float", "double", "void", "any",
    }
    return [token for token in tokens if token not in ignored]


def _parse_import(node: Any, language: LanguageLiteral) -> list[ImportedSymbol]:
    text = _node_text(node).strip()
    line, column = _point(node)
    results: list[ImportedSymbol] = []

    if language == "python":
        if text.startswith("from "):
            match = re.match(r"from\s+([\w.]+)\s+import\s+(.+)", text)
            if not match:
                return []
            module = match.group(1)
            for raw in match.group(2).split(","):
                parts = raw.strip().split()
                if not parts:
                    continue
                name = parts[0]
                alias = parts[2] if len(parts) >= 3 and parts[1] == "as" else None
                results.append(
                    ImportedSymbol(module=module, alias=alias, symbols=[name], line=line, column=column, raw=text)
                )
            return results
        match = re.match(r"import\s+(.+)", text)
        if not match:
            return []
        for raw in match.group(1).split(","):
            parts = raw.strip().split()
            if not parts:
                continue
            module = parts[0]
            alias = parts[2] if len(parts) >= 3 and parts[1] == "as" else None
            results.append(
                ImportedSymbol(module=module, alias=alias, line=line, column=column, raw=text)
            )
        return results

    if language == "javascript":
        require_match = re.search(r"require\s*\(\s*['\"]([^'\"]+)['\"]\s*\)", text)
        if require_match:
            return [ImportedSymbol(module=require_match.group(1), line=line, column=column, raw=text)]
        source_match = re.search(r"from\s*['\"]([^'\"]+)['\"]|import\s*['\"]([^'\"]+)['\"]", text)
        if not source_match:
            return []
        module = source_match.group(1) or source_match.group(2)
        named = re.search(r"\{([^}]*)\}", text)
        symbols: list[str] = []
        if named:
            for raw in named.group(1).split(","):
                parts = raw.strip().split()
                if parts:
                    symbols.append(parts[0])
        default = re.match(r"import\s+([A-Za-z_$][\w$]*)\s*(?:,|from)", text)
        alias = default.group(1) if default else None
        return [
            ImportedSymbol(module=module, alias=alias, symbols=symbols, line=line, column=column, raw=text)
        ]

    if language == "java":
        match = re.match(r"import\s+(?:static\s+)?([\w.]+)\s*;", text)
        if not match:
            return []
        qualified = match.group(1)
        symbols = [qualified.rsplit(".", 1)[-1]]
        return [
            ImportedSymbol(module=qualified, alias=symbols[0], symbols=symbols, line=line, column=column, raw=text)
        ]

    if language == "go":
        for child in node.named_children:
            if child.type != "import_spec":
                continue
            path_node = child.child_by_field_name("path")
            module = _node_text(path_node).strip().strip('`"') if path_node is not None else ""
            if not module:
                continue
            alias = _field_text(child, "name") or None
            results.append(
                ImportedSymbol(module=module, alias=alias, line=line, column=column, raw=text)
            )
        if results:
            return results
        match = re.search(r"['\"]([^'\"]+)['\"]", text)
        if match:
            results.append(
                ImportedSymbol(module=match.group(1), line=line, column=column, raw=text)
            )
        return results

    if language == "rust":
        match = re.match(r"(?:use|extern\s+crate)\s+([^;]+)", text)
        if not match:
            return []
        body = match.group(1).strip().rstrip(";")
        root = body.split("::", 1)[0]
        nested = re.search(r"::\{([^}]*)\}", body)
        symbols: list[str] = []
        if nested:
            for raw in nested.group(1).split(","):
                parts = raw.strip().split()
                if parts:
                    symbols.append(parts[0])
        elif "::" in body:
            symbols.append(body.rsplit("::", 1)[-1].split()[0])
        alias_match = re.search(r"\bas\s+([A-Za-z_][\w]*)", body)
        return [
            ImportedSymbol(
                module=root,
                alias=alias_match.group(1) if alias_match else None,
                symbols=symbols,
                line=line,
                column=column,
                raw=text,
            )
        ]

    return results


def _parse_definition(node: Any, language: LanguageLiteral) -> DefinitionSymbol | None:
    name = _field_text(node, "name")
    if not name:
        for child in node.named_children:
            if child.type in {"identifier", "property_identifier", "name", "type_identifier"}:
                name = _node_text(child).strip()
                break
    if not name:
        return None
    line, column = _point(node)
    return DefinitionSymbol(
        name=name,
        kind=node.type,
        line=line,
        column=column,
        parameters=_parse_parameter_names(node, language),
    )


def _argument_node(node: Any) -> Any | None:
    for field in ("arguments", "argument_list", "parameters"):
        child = node.child_by_field_name(field)
        if child is not None:
            return child
    for child in node.named_children:
        if child.type in {"argument_list", "arguments"}:
            return child
    return None


def _parse_arguments(node: Any) -> list[CallArgument]:
    container = _argument_node(node)
    if container is None:
        return []
    arguments: list[CallArgument] = []
    for child in container.named_children:
        text = _node_text(child).strip()
        if not text or child.type in {"comment", "line_comment", "block_comment"}:
            continue
        if child.type in _VARIADIC_TYPES:
            arguments.append(CallArgument(kind="variadic", expression=text))
            continue
        if child.type in _KEYWORD_ARGUMENT_TYPES:
            match = re.match(r"([A-Za-z_]\w*)\s*[=:]", text)
            if match:
                arguments.append(CallArgument(kind="keyword", name=match.group(1), expression=text))
                continue
        arguments.append(CallArgument(kind="positional", expression=text))
    return arguments


def _parse_call(node: Any, language: LanguageLiteral) -> CallSite | None:
    if language == "java":
        name = _field_text(node, "name")
        receiver = _field_text(node, "object")
    else:
        callee_field = node.child_by_field_name("function")
        raw = _node_text(callee_field).strip() if callee_field is not None else ""
        if not raw:
            for child in node.named_children:
                if child.type in {"identifier", "property_identifier", "attribute", "member_expression", "selector_expression", "field_expression"}:
                    raw = _node_text(child).strip()
                    break
        if "::" in raw:
            receiver, name = raw.rsplit("::", 1)
        elif "." in raw:
            receiver, name = raw.rsplit(".", 1)
        else:
            receiver, name = "", raw
    if not name:
        return None
    qualified = f"{receiver}.{name}" if receiver else name
    line, column = _point(node)
    raw_text = _node_text(node)
    dynamic = any(pattern.search(qualified) or pattern.search(raw_text) for pattern in _DYNAMIC_PATTERNS)
    return CallSite(
        name=name,
        qualified_name=qualified,
        receiver=receiver or None,
        arguments=_parse_arguments(node),
        line=line,
        column=column,
        dynamic=dynamic,
        raw=raw_text.strip(),
    )


def _parse_attribute(node: Any) -> AttributeChain | None:
    text = _node_text(node).strip()
    if not text:
        return None
    normalized = text.replace("::", ".").replace(" ", "")
    parts = [part for part in normalized.split(".") if part]
    if len(parts) < 2:
        return None
    line, column = _point(node)
    return AttributeChain(root=parts[0], parts=parts[1:], line=line, column=column)


def extract_symbols(code: str, language: LanguageLiteral) -> ExtractedSymbols:
    source = code.encode("utf-8")
    parser = get_parser(language)
    tree = parser.parse(source)
    query = Query(parser.language, _QUERIES[language])
    captures = QueryCursor(query).captures(tree.root_node)

    imports: list[ImportedSymbol] = []
    definitions: list[DefinitionSymbol] = []
    calls: list[CallSite] = []
    attributes: list[AttributeChain] = []

    for node in captures.get("import.statement", []):
        imports.extend(_parse_import(node, language))
    for node in captures.get("definition.function", []) + captures.get("definition.class", []) + captures.get("definition.method", []) + captures.get("definition.struct", []) + captures.get("definition.enum", []):
        definition = _parse_definition(node, language)
        if definition is not None:
            definitions.append(definition)
    for node in captures.get("call.site", []):
        call = _parse_call(node, language)
        if call is not None:
            calls.append(call)
    for node in captures.get("attribute.chain", []):
        attribute = _parse_attribute(node)
        if attribute is not None:
            attributes.append(attribute)

    return ExtractedSymbols(
        imports=_unique(imports),
        definitions=_unique(definitions),
        calls=_unique(calls),
        attributes=_unique(attributes),
    )


def TREESITTERPARSE(code: str, language: LanguageLiteral) -> ParseResult:
    source = code.encode("utf-8")
    tree = get_parser(language).parse(source)
    diagnostics = _syntax_diagnostics(tree.root_node, language)
    symbols = ExtractedSymbols()
    if not diagnostics:
        symbols = extract_symbols(code, language)
    return ParseResult(diagnostics=diagnostics, symbols=symbols, ok=not diagnostics)


__all__ = ["ParseResult", "TREESITTERPARSE", "extract_symbols", "get_parser"]
