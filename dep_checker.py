"""Deterministic dependency, symbol, and signature verification for Module 2."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ast_checker import extract_symbols
from schemas import (
    AttributeChain,
    CallSite,
    DiagnosticItem,
    EnvironmentContext,
    ExtractedSymbols,
    ImportedSymbol,
    Language as LanguageLiteral,
    Severity,
    SignatureSpec,
)

_STDLIB: dict[LanguageLiteral, set[str]] = {
    "python": {
        "abc", "argparse", "ast", "asyncio", "base64", "collections", "contextlib", "copy",
        "csv", "dataclasses", "datetime", "decimal", "difflib", "enum", "errno", "functools",
        "gettext", "glob", "hashlib", "heapq", "hmac", "html", "http", "importlib", "inspect",
        "io", "itertools", "json", "logging", "math", "mimetypes", "operator", "os", "pathlib",
        "pickle", "platform", "pprint", "queue", "random", "re", "shlex", "shutil", "signal",
        "socket", "sqlite3", "statistics", "string", "struct", "subprocess", "sys", "tempfile",
        "textwrap", "threading", "time", "timeit", "tomllib", "traceback", "types", "typing",
        "unicodedata", "unittest", "urllib", "uuid", "warnings", "weakref", "xml", "zipfile",
    },
    "javascript": {
        "assert", "async_hooks", "buffer", "child_process", "cluster", "console", "constants",
        "crypto", "dgram", "diagnostics_channel", "dns", "domain", "events", "fs", "http",
        "http2", "https", "inspector", "module", "net", "os", "path", "perf_hooks", "process",
        "punycode", "querystring", "readline", "repl", "stream", "string_decoder", "timers",
        "tls", "trace_events", "tty", "url", "util", "v8", "vm", "worker_threads", "zlib",
    },
    "java": {"java", "javax", "jdk", "sun", "com.sun", "org.w3c", "org.xml"},
    "go": {
        "archive", "bufio", "bytes", "cmp", "compress", "container", "context", "crypto",
        "database", "debug", "embed", "encoding", "errors", "expvar", "flag", "fmt", "go",
        "hash", "html", "image", "index", "io", "log", "maps", "math", "mime", "net", "os",
        "path", "plugin", "reflect", "regexp", "runtime", "slices", "sort", "strconv",
        "strings", "sync", "syscall", "testing", "text", "time", "unicode", "unsafe",
    },
    "rust": {"alloc", "core", "std", "test"},
}

_BUILTINS: dict[LanguageLiteral, set[str]] = {
    "python": {
        "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "getattr",
        "hasattr", "int", "isinstance", "len", "list", "map", "max", "min", "next", "object",
        "open", "print", "range", "repr", "reversed", "set", "setattr", "sorted", "str",
        "sum", "super", "tuple", "type", "zip",
    },
    "javascript": {
        "Array", "Boolean", "Date", "Error", "JSON", "Map", "Math", "Number", "Object",
        "Promise", "RegExp", "Set", "String", "Symbol", "TypeError", "console", "decodeURI",
        "encodeURI", "parseFloat", "parseInt", "require", "setInterval", "setTimeout",
    },
    "java": {
        "ArrayList", "Boolean", "Double", "HashMap", "Integer", "List", "Long", "Map", "Math",
        "Object", "Objects", "Optional", "String", "StringBuilder", "System", "Thread",
    },
    "go": {
        "append", "bool", "byte", "cap", "close", "complex", "copy", "delete", "error", "false",
        "float64", "int", "int64", "len", "make", "new", "nil", "panic", "print", "println",
        "recover", "string", "true", "uint",
    },
    "rust": {
        "Some", "None", "Ok", "Err", "Option", "Result", "String", "assert", "assert_eq",
        "bool", "char", "f32", "f64", "format", "i32", "i64", "println", "str", "u32",
        "usize", "vec",
    },
}

_STDLIB_SYMBOLS: dict[LanguageLiteral, set[str]] = {
    "python": {
        "os.path.join", "os.path.exists", "os.name", "os.environ", "json.dumps", "json.loads",
        "pathlib.Path", "collections.Counter", "typing.Any", "datetime.datetime",
    },
    "javascript": {
        "fs.readFileSync", "fs.writeFileSync", "fs.existsSync", "console.log", "console.error",
        "path.join", "path.resolve", "process.env",
    },
    "java": {
        "java.util.List", "java.util.Map", "java.util.ArrayList", "java.util.HashMap",
        "java.lang.Integer.sum", "java.lang.String.valueOf", "java.lang.System.out",
    },
    "go": {"fmt.Println", "fmt.Sprintf", "fmt.Errorf", "strings.Split", "strings.Join", "strconv.Itoa"},
    "rust": {"HashMap.new", "Vec.new", "String.from", "println"},
}

_DYNAMIC_NAMES = {
    "getattr", "setattr", "eval", "exec", "__import__", "importlib.import_module",
    "Class.forName", "getDeclaredMethod", "getMethod", "invoke", "reflect.ValueOf",
    "std::mem::transmute",
}

_PYTHON_MODULE_ALIASES = {
    "pyyaml": "yaml",
    "pillow": "PIL",
    "beautifulsoup4": "bs4",
    "scikit-learn": "sklearn",
    "python-dateutil": "dateutil",
    "opencv-python": "cv2",
}

_MANIFEST_PATTERNS: dict[LanguageLiteral, tuple[str, ...]] = {
    "python": ("requirements.txt", "pyproject.toml", "Pipfile", "poetry.lock"),
    "javascript": ("package.json", "package-lock.json", "yarn.lock"),
    "java": ("pom.xml", "build.gradle", "build.gradle.kts"),
    "go": ("go.mod", "go.sum"),
    "rust": ("Cargo.toml", "Cargo.lock"),
}

_SOURCE_SUFFIXES: dict[LanguageLiteral, tuple[str, ...]] = {
    "python": (".py",),
    "javascript": (".js", ".jsx", ".mjs", ".cjs"),
    "java": (".java",),
    "go": (".go",),
    "rust": (".rs",),
}

_IGNORED_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "target", "dist", "build"}


@dataclass(frozen=True)
class VerificationResult:
    diagnostics: list[DiagnosticItem]
    ok: bool

    @property
    def blocking(self) -> list[DiagnosticItem]:
        return [item for item in self.diagnostics if item.severity is Severity.BLOCKING]


def _diagnostic(
    error_code: str,
    severity: Severity,
    message: str,
    subject: AttributeChain | CallSite | ImportedSymbol,
    language: LanguageLiteral,
    **details: Any,
) -> DiagnosticItem:
    return DiagnosticItem(
        error_code=error_code,
        severity=severity,
        message=message,
        line=getattr(subject, "line", 1),
        column=getattr(subject, "column", 1),
        language=language,
        node_type=type(subject).__name__,
        details=details,
    )


class SideEffectFreeInspector:
    """Inspects Python module exports from source ASTs in an isolated interpreter."""

    def __init__(self, timeout_seconds: float = 5.0) -> None:
        self.timeout_seconds = timeout_seconds

    def inspect(self, module: str, language: LanguageLiteral) -> list[str]:
        if language != "python":
            return []
        script = """
import ast
import importlib.util
import json
import pathlib
import sys

name = sys.argv[1]
try:
    spec = importlib.util.find_spec(name)
except Exception:
    print("[]")
    raise SystemExit(0)
origin = getattr(spec, "origin", None)
if not origin or origin in {"built-in", "frozen"}:
    print("[]")
    raise SystemExit(0)
path = pathlib.Path(origin)
if path.suffix != ".py" or not path.is_file():
    print("[]")
    raise SystemExit(0)
try:
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
except Exception:
    print("[]")
    raise SystemExit(0)
names = []
for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        names.append(node.name)
    elif isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name):
                names.append(target.id)
    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        names.append(node.target.id)
print(json.dumps(sorted(set(names))))
"""
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONNOUSERSITE": "1"}
        try:
            completed = subprocess.run(
                [sys.executable, "-I", "-c", script, module],
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                env=env,
                check=False,
            )
            if completed.returncode != 0:
                return []
            payload = json.loads(completed.stdout.strip() or "[]")
            return sorted(str(item) for item in payload) if isinstance(payload, list) else []
        except (OSError, subprocess.SubprocessError, ValueError):
            return []


def _parse_requirements(path: Path) -> dict[str, str]:
    modules: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        cleaned = line.split("#", 1)[0].strip()
        if not cleaned or cleaned.startswith("-"):
            continue
        match = re.match(r"^([A-Za-z0-9_.\-]+)(?:\[[^\]]+\])?\s*(?:[=<>!~].*)?$", cleaned)
        if not match:
            continue
        name = match.group(1)
        module = _PYTHON_MODULE_ALIASES.get(name.lower(), name.replace("-", "_"))
        version = re.sub(r"^[=<>!~]+", "", cleaned[len(name):]).strip() or "*"
        modules[module] = version
    return modules


def _parse_pyproject(path: Path) -> dict[str, str]:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    modules: dict[str, str] = {}
    for requirement in data.get("project", {}).get("dependencies", []) or []:
        match = re.match(r"^([A-Za-z0-9_.\-]+)", str(requirement).strip())
        if match:
            name = match.group(1)
            modules[_PYTHON_MODULE_ALIASES.get(name.lower(), name.replace("-", "_"))] = "*"
    for name in (data.get("tool", {}).get("poetry", {}).get("dependencies", {}) or {}):
        if name.lower() == "python":
            continue
        modules[_PYTHON_MODULE_ALIASES.get(name.lower(), name.replace("-", "_"))] = "*"
    return modules


def _parse_package_json(path: Path) -> dict[str, str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return {}
    modules: dict[str, str] = {}
    for section in ("dependencies", "devDependencies", "peerDependencies"):
        for name, version in (data.get(section) or {}).items():
            if isinstance(name, str):
                modules[name] = str(version)
    return modules


def _parse_pom(path: Path) -> dict[str, str]:
    modules: dict[str, str] = {}
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return modules
    namespace = {"m": root.tag.split("}")[0].strip("{")} if "}" in root.tag else {}
    query = ".//m:dependency" if namespace else ".//dependency"
    for element in root.findall(query, namespace):
        group = element.findtext("m:groupId", default="", namespaces=namespace) if namespace else element.findtext("groupId", default="")
        artifact = element.findtext("m:artifactId", default="", namespaces=namespace) if namespace else element.findtext("artifactId", default="")
        version = element.findtext("m:version", default="*", namespaces=namespace) if namespace else element.findtext("version", default="*")
        if artifact:
            modules[f"{group}.{artifact}" if group else artifact] = version or "*"
    return modules


def _parse_gradle(path: Path) -> dict[str, str]:
    modules: dict[str, str] = {}
    pattern = re.compile(r"(?:implementation|api|compile|testImplementation)\s+['\"]([^'\"]+)['\"]")
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = pattern.search(line)
        if not match:
            continue
        parts = match.group(1).split(":")
        modules[".".join(parts[:2])] = parts[2] if len(parts) > 2 else "*"
    return modules


def _parse_go_mod(path: Path) -> dict[str, str]:
    modules: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        cleaned = line.split("//", 1)[0].strip()
        match = re.match(r"^([\w./\-]+)\s+(v[^\s]+)", cleaned)
        if match:
            modules[match.group(1)] = match.group(2)
    return modules


def _parse_cargo(path: Path) -> dict[str, str]:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    modules: dict[str, str] = {}
    for section in ("dependencies", "dev-dependencies", "build-dependencies"):
        for name, value in (data.get(section) or {}).items():
            version = value.get("version", "*") if isinstance(value, dict) else str(value)
            modules[name.replace("-", "_")] = str(version)
    return modules


_PARSERS: dict[str, Any] = {
    "requirements.txt": _parse_requirements,
    "pyproject.toml": _parse_pyproject,
    "package.json": _parse_package_json,
    "pom.xml": _parse_pom,
    "build.gradle": _parse_gradle,
    "build.gradle.kts": _parse_gradle,
    "go.mod": _parse_go_mod,
    "Cargo.toml": _parse_cargo,
}


class EnvironmentLoader:
    def __init__(self, inspector: SideEffectFreeInspector | None = None) -> None:
        self.inspector = inspector or SideEffectFreeInspector()

    def load(
        self,
        repo_path: str | Path,
        language: LanguageLiteral,
        *,
        extra_modules: dict[str, str] | None = None,
        extra_symbols: list[str] | None = None,
        extra_signatures: dict[str, SignatureSpec] | None = None,
    ) -> EnvironmentContext:
        root = Path(repo_path).expanduser().resolve()
        installed: dict[str, str] = dict(extra_modules or {})
        manifest_paths: dict[str, str] = {}
        for name in _MANIFEST_PATTERNS[language]:
            path = root / name
            if not path.is_file():
                continue
            manifest_paths[name] = str(path)
            parser = _PARSERS.get(name)
            if parser is not None:
                for module, version in parser(path).items():
                    installed.setdefault(module, version)

        module_symbols: dict[str, list[str]] = {}
        if language == "python":
            for module in list(installed)[:40]:
                symbols = self.inspector.inspect(module.split(".")[0], language)
                if symbols:
                    module_symbols[module] = symbols

        project_files: list[str] = []
        project_symbols: set[str] = set(extra_symbols or [])
        suffixes = _SOURCE_SUFFIXES[language]
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix not in suffixes:
                continue
            if any(part in _IGNORED_DIRS for part in path.parts):
                continue
            try:
                relative = path.relative_to(root).as_posix()
            except ValueError:
                continue
            project_files.append(relative)
            try:
                extracted = extract_symbols(path.read_text(encoding="utf-8", errors="replace"), language)
            except Exception:
                continue
            project_symbols.update(item.name for item in extracted.definitions)

        return EnvironmentContext(
            language=language,
            installed_modules=installed,
            standard_library=sorted(_STDLIB[language]),
            module_symbols=module_symbols,
            signatures=dict(extra_signatures or {}),
            project_symbols=sorted(project_symbols),
            project_files=project_files,
            manifest_paths=manifest_paths,
        )


def _is_known_stdlib_symbol(language: LanguageLiteral, module: str, symbol: str) -> bool:
    qualified = f"{module}.{symbol}"
    known = _STDLIB_SYMBOLS[language]
    return qualified in known or symbol in known or module in _STDLIB[language]


def _is_dynamic(call: CallSite) -> bool:
    if call.dynamic:
        return True
    return call.qualified_name in _DYNAMIC_NAMES or call.name in _DYNAMIC_NAMES


def verify_dependencies(symbols: ExtractedSymbols, env: EnvironmentContext) -> VerificationResult:
    diagnostics: list[DiagnosticItem] = []
    if not env.standard_library:
        env = env.model_copy(update={"standard_library": sorted(_STDLIB[env.language])})
    language = env.language
    bindings = {item.binding: item.module for item in symbols.imports}
    definitions = {item.name for item in symbols.definitions}
    known_symbols = set(env.project_symbols) | _BUILTINS[language]

    for imported in symbols.imports:
        if not env.known_module(imported.module):
            diagnostics.append(
                _diagnostic(
                    "MISSING_MODULE",
                    Severity.BLOCKING,
                    f"Module '{imported.module}' is absent from the target environment manifests and standard library.",
                    imported,
                    language,
                    module=imported.module,
                )
            )
            continue
        known_symbols.add(imported.binding)
        available = env.symbols_for(imported.module)
        for name in imported.symbols:
            known_symbols.add(name)
            if available and name not in available and not _is_known_stdlib_symbol(language, imported.module, name):
                diagnostics.append(
                    _diagnostic(
                        "MISSING_SYMBOL",
                        Severity.BLOCKING,
                        f"Symbol '{name}' is not exported by module '{imported.module}'.",
                        imported,
                        language,
                        module=imported.module,
                        symbol=name,
                    )
                )

    for attribute in symbols.attributes:
        module = bindings.get(attribute.root)
        if module is None or not attribute.parts:
            continue
        symbol = attribute.parts[0]
        available = env.symbols_for(module)
        if available and symbol not in available and not _is_known_stdlib_symbol(language, module, symbol):
            diagnostics.append(
                _diagnostic(
                    "MISSING_SYMBOL",
                    Severity.BLOCKING,
                    f"Attribute '{attribute.dotted}' cannot be resolved in module '{module}'.",
                    attribute,
                    language,
                    module=module,
                    symbol=symbol,
                )
            )

    for call in symbols.calls:
        if _is_dynamic(call):
            diagnostics.append(
                _diagnostic(
                    "UNVERIFIED",
                    Severity.WARNING,
                    f"Dynamic reflection call '{call.qualified_name}' cannot be statically verified.",
                    call,
                    language,
                    symbol=call.qualified_name,
                )
            )
            continue

        root = call.qualified_name.split(".", 1)[0]
        signatures = [
            env.signatures.get(call.qualified_name),
            env.signatures.get(call.name),
        ]
        signature = next((item for item in signatures if item is not None), None)

        if root in bindings:
            module = bindings[root]
            available = env.symbols_for(module)
            if available and call.name not in available and not _is_known_stdlib_symbol(language, module, call.name):
                diagnostics.append(
                    _diagnostic(
                        "MISSING_SYMBOL",
                        Severity.BLOCKING,
                        f"Callable '{call.name}' is not exported by module '{module}'.",
                        call,
                        language,
                        module=module,
                        symbol=call.name,
                    )
                )
        elif "." in call.qualified_name:
            if call.name not in known_symbols and not _is_known_stdlib_symbol(language, root, call.name):
                diagnostics.append(
                    _diagnostic(
                        "UNVERIFIED",
                        Severity.WARNING,
                        f"Receiver '{root}' could not be resolved statically; call '{call.name}' is unverified.",
                        call,
                        language,
                        symbol=call.qualified_name,
                    )
                )
        elif call.name not in known_symbols and call.name not in definitions:
            diagnostics.append(
                _diagnostic(
                    "MISSING_SYMBOL",
                    Severity.BLOCKING,
                    f"Callable '{call.name}' is neither defined locally nor available in the target environment.",
                    call,
                    language,
                    symbol=call.name,
                )
            )

        if signature is not None:
            valid, reason = signature.validate_arguments(call)
            if not valid:
                actual = len(call.arguments)
                diagnostics.append(
                    _diagnostic(
                        "BAD_SIGNATURE",
                        Severity.BLOCKING,
                        reason,
                        call,
                        language,
                        symbol=call.qualified_name,
                        expected=signature.expected,
                        actual=actual,
                    )
                )

    return VerificationResult(diagnostics=diagnostics, ok=not any(
        item.severity is Severity.BLOCKING for item in diagnostics
    ))


def VERIFYDEPS(symbols: ExtractedSymbols, env: EnvironmentContext) -> VerificationResult:
    return verify_dependencies(symbols, env)


__all__ = [
    "EnvironmentLoader",
    "SideEffectFreeInspector",
    "VERIFYDEPS",
    "VerificationResult",
    "verify_dependencies",
]
