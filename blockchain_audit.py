"""Tamper-evident SHA-256 audit ledger for approved TraceMind patches."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from schemas import (
    ApprovalPayload,
    AuditBlock as AuditBlockV2,
    AuditChainIntegrity,
    DiagnosticItem,
    Severity as SchemaSeverity,
    canonical_digest,
    text_digest,
)
from state_schema import (
    AuditBlock,
    ChainIntegrity,
    Diagnostic,
    HumanReview,
    PatchCandidate,
    SandboxReport,
    Severity,
    TraceMindError,
    Verdict,
    canonical_json,
    validate_relative_path,
)


GENESIS_HASH = "0" * 64


class AuditChainError(TraceMindError):
    pass


class DiskIntegrityError(TraceMindError):
    pass


def _audit_error(code: str, message: str) -> AuditChainError:
    return AuditChainError(
        message,
        [Diagnostic(code=code, message=message, severity=Severity.ERROR, stage="AUDIT")],
    )


class BlockchainAuditLedger:
    def __init__(self, ledger_path: str | Path) -> None:
        self.ledger_path = Path(ledger_path).expanduser().resolve()
        self.chain_path = self.ledger_path.with_suffix(".v2.jsonl")
        self.lock_path = self.ledger_path.with_name(f"{self.ledger_path.name}.lock")

    @contextmanager
    def _exclusive_lock(self) -> Iterator[None]:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+b") as handle:
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\x00")
                handle.flush()
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _read_blocks(self, diagnostics: list[Diagnostic]) -> list[AuditBlock]:
        if not self.ledger_path.exists():
            return []
        blocks: list[AuditBlock] = []
        for line_number, line in enumerate(self.ledger_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                blocks.append(AuditBlock.model_validate_json(line))
            except Exception as exc:
                diagnostics.append(
                    Diagnostic(
                        code="AUDLEDGER_PARSE_ERROR",
                        message=f"Ledger line {line_number} is not a valid audit block: {exc}",
                        severity=Severity.ERROR,
                        stage="AUDIT",
                        details={"line": line_number},
                    )
                )
        return blocks

    def _verify_blocks(self, blocks: list[AuditBlock], diagnostics: list[Diagnostic]) -> ChainIntegrity:
        previous_hash = GENESIS_HASH
        for index, block in enumerate(blocks):
            if block.index != index:
                diagnostics.append(
                    Diagnostic(
                        code="AUDIT_INDEX_MISMATCH",
                        message=f"Ledger block at position {index} declares index {block.index}.",
                        stage="AUDIT",
                        details={"position": index, "declared_index": block.index},
                    )
                )
            if block.prev_hash != previous_hash:
                diagnostics.append(
                    Diagnostic(
                        code="AUDIT_PREV_HASH_MISMATCH",
                        message=f"Ledger block {index} does not chain from the previous block.",
                        stage="AUDIT",
                        details={"expected": previous_hash, "actual": block.prev_hash},
                    )
                )
            computed = block.compute_hash()
            if computed != block.hash:
                diagnostics.append(
                    Diagnostic(
                        code="AUDIT_BLOCK_HASH_MISMATCH",
                        message=f"Ledger block {index} hash does not match its canonical payload.",
                        stage="AUDIT",
                        expected=computed,
                        actual=block.hash,
                    )
                )
            previous_hash = block.hash
        return ChainIntegrity(valid=not diagnostics, block_count=len(blocks), diagnostics=diagnostics)

    def verify_chain(self) -> ChainIntegrity:
        diagnostics: list[Diagnostic] = []
        blocks = self._read_blocks(diagnostics)
        return self._verify_blocks(blocks, diagnostics)

    def last_hash(self) -> str:
        diagnostics: list[Diagnostic] = []
        blocks = self._read_blocks(diagnostics)
        return blocks[-1].hash if blocks else GENESIS_HASH

    def _build_block(
        self,
        *,
        index: int,
        previous_hash: str,
        incident_id: str,
        candidate: PatchCandidate,
        sandbox_report: SandboxReport,
        review: HumanReview,
    ) -> AuditBlock:
        return AuditBlock(
            index=index,
            incident_id=incident_id,
            pre_patch_hash=candidate.pre_patch_hash,
            post_patch_hash=candidate.post_patch_hash,
            diff_hash=candidate.diff_hash,
            sandbox_verdict=sandbox_report.verdict,
            test_log_hash=sandbox_report.log_hash,
            reviewer=review.reviewer,
            review_timestamp=review.decided_at,
            prev_hash=previous_hash,
        )

    def append(
        self,
        *,
        incident_id: str,
        candidate: PatchCandidate,
        sandbox_report: SandboxReport,
        review: HumanReview,
    ) -> AuditBlock:
        if review.action.value != "approve":
            raise _audit_error("AUDIT_APPROVAL_REQUIRED", "Only approved patches may be written to the audit ledger.")
        if sandbox_report.verdict != Verdict.PASS:
            raise _audit_error("AUDIT_SANDBOX_FAILED", "Only sandbox-verified patches may be written to the audit ledger.")
        with self._exclusive_lock():
            diagnostics: list[Diagnostic] = []
            blocks = self._read_blocks(diagnostics)
            integrity = self._verify_blocks(blocks, diagnostics)
            if not integrity.valid:
                raise AuditChainError("Audit ledger integrity check failed before append.", diagnostics)
            block = self._build_block(
                index=len(blocks),
                previous_hash=blocks[-1].hash if blocks else GENESIS_HASH,
                incident_id=incident_id,
                candidate=candidate,
                sandbox_report=sandbox_report,
                review=review,
            )
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with self.ledger_path.open("a", encoding="utf-8") as handle:
                handle.write(block.model_dump_json() + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        return block

    def seal_preview(
        self,
        *,
        incident_id: str,
        candidate: PatchCandidate,
        sandbox_report: SandboxReport,
        review: HumanReview,
    ) -> dict[str, Any]:
        blocks = self._read_blocks([])
        block = self._build_block(
            index=len(blocks),
            previous_hash=blocks[-1].hash if blocks else GENESIS_HASH,
            incident_id=incident_id,
            candidate=candidate,
            sandbox_report=sandbox_report,
            review=review,
        )
        return {"block": block.model_dump(mode="json"), "canonical_payload": canonical_json(block.payload())}


    def _schema_diagnostic(
        self,
        code: str,
        message: str,
        **details: Any,
    ) -> DiagnosticItem:
        return DiagnosticItem(
            error_code=code,
            severity=SchemaSeverity.BLOCKING,
            message=message,
            details=details,
        )

    def _read_blocks_v2(self, diagnostics: list[DiagnosticItem]) -> list[AuditBlockV2]:
        if not self.chain_path.exists():
            return []
        blocks: list[AuditBlockV2] = []
        for line_number, line in enumerate(self.chain_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                blocks.append(AuditBlockV2.model_validate_json(line))
            except Exception as exc:
                diagnostics.append(
                    self._schema_diagnostic(
                        "AUDLEDGER_PARSE_ERROR",
                        f"Ledger line {line_number} is not a valid audit block: {exc}",
                        line=line_number,
                    )
                )
        return blocks

    def _verify_blocks_v2(
        self,
        blocks: list[AuditBlockV2],
        diagnostics: list[DiagnosticItem],
    ) -> AuditChainIntegrity:
        previous_hash = GENESIS_HASH
        for position, block in enumerate(blocks):
            if block.index != position:
                diagnostics.append(
                    self._schema_diagnostic(
                        "AUDIT_INDEX_MISMATCH",
                        f"Ledger block at position {position} declares index {block.index}.",
                        position=position,
                        declared_index=block.index,
                    )
                )
            if block.prev_hash != previous_hash:
                diagnostics.append(
                    self._schema_diagnostic(
                        "AUDIT_PREV_HASH_MISMATCH",
                        f"Ledger block {position} does not chain from the previous block.",
                        expected=previous_hash,
                        actual=block.prev_hash,
                    )
                )
            computed = block.compute_hash()
            if computed != block.hash:
                diagnostics.append(
                    self._schema_diagnostic(
                        "AUDIT_BLOCK_HASH_MISMATCH",
                        f"Ledger block {position} hash does not match its canonical payload.",
                        expected=computed,
                        actual=block.hash,
                    )
                )
            previous_hash = block.hash
        return AuditChainIntegrity(valid=not diagnostics, block_count=len(blocks), diagnostics=diagnostics)

    def verify_chain_v2(self) -> AuditChainIntegrity:
        diagnostics: list[DiagnosticItem] = []
        blocks = self._read_blocks_v2(diagnostics)
        return self._verify_blocks_v2(blocks, diagnostics)

    def last_hash_v2(self) -> str:
        diagnostics: list[DiagnosticItem] = []
        blocks = self._read_blocks_v2(diagnostics)
        return blocks[-1].hash if blocks else GENESIS_HASH

    def _build_block_v2(
        self,
        *,
        index: int,
        previous_hash: str,
        approval: ApprovalPayload,
    ) -> AuditBlockV2:
        return AuditBlockV2(
            index=index,
            incident_id=approval.incident_id,
            prev_hash=previous_hash,
            pre_hash=text_digest(approval.pre_content),
            post_hash=text_digest(approval.post_content),
            diff_hash=text_digest(approval.unified_diff),
            diagnostics_hash=canonical_digest(approval.diagnostics_payload),
            reviewer_id=approval.reviewer_id,
            verdict=approval.verdict,
        )

    def apply_patch_and_verify(
        self,
        repo_path: str | Path,
        approval: ApprovalPayload,
    ) -> Path:
        root = Path(repo_path).expanduser().resolve()
        relative = validate_relative_path(approval.target_path)
        target = root / relative
        existed = target.is_file()
        original = target.read_text(encoding="utf-8") if existed else ""
        expected_hash = text_digest(approval.post_content)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(approval.post_content, encoding="utf-8")
            disk_hash = text_digest(target.read_text(encoding="utf-8"))
            if disk_hash != expected_hash:
                raise DiskIntegrityError(
                    "Post-write file hash does not match the approved patch.",
                    [
                        Diagnostic(
                            code="DISK_INTEGRITY_MISMATCH",
                            message="Re-read file hash differs from h(f_post).",
                            severity=Severity.ERROR,
                            stage="AUDIT",
                            file_path=relative,
                            expected=expected_hash,
                            actual=disk_hash,
                        )
                    ],
                )
        except Exception:
            if existed:
                target.write_text(original, encoding="utf-8")
            elif target.exists():
                target.unlink()
            raise
        return target

    def _revert_patch(self, repo_path: str | Path, approval: ApprovalPayload) -> None:
        root = Path(repo_path).expanduser().resolve()
        target = root / validate_relative_path(approval.target_path)
        if target.is_file():
            target.write_text(approval.pre_content, encoding="utf-8")

    def seal_approved_patch(
        self,
        repo_path: str | Path,
        approval: ApprovalPayload,
    ) -> AuditBlockV2:
        with self._exclusive_lock():
            diagnostics: list[DiagnosticItem] = []
            blocks = self._read_blocks_v2(diagnostics)
            integrity = self._verify_blocks_v2(blocks, diagnostics)
            if not integrity.valid:
                raise AuditChainError(
                    "Audit ledger integrity check failed before append.",
                    [
                        Diagnostic(
                            code=item.error_code,
                            message=item.message,
                            severity=Severity.ERROR,
                            stage="AUDIT",
                            details=dict(item.details),
                        )
                        for item in integrity.diagnostics
                    ],
                )
            block = self._build_block_v2(
                index=len(blocks),
                previous_hash=blocks[-1].hash if blocks else GENESIS_HASH,
                approval=approval,
            )
            try:
                self.apply_patch_and_verify(repo_path, approval)
                self.chain_path.parent.mkdir(parents=True, exist_ok=True)
                with self.chain_path.open("a", encoding="utf-8") as handle:
                    handle.write(block.model_dump_json() + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
            except Exception:
                self._revert_patch(repo_path, approval)
                raise
            return block

    def mark_pushed(self, block_hash: str) -> None:
        with self._exclusive_lock():
            diagnostics: list[DiagnosticItem] = []
            blocks = self._read_blocks_v2(diagnostics)
            target = next((item for item in blocks if item.hash == block_hash), None)
            if target is None:
                raise _audit_error("AUDIT_BLOCK_MISSING", f"Audit block {block_hash} is not present in the ledger.")
            target.pushed = True
            self.chain_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.chain_path.with_suffix(".tmp")
            with temporary.open("w", encoding="utf-8") as handle:
                for block in blocks:
                    handle.write(block.model_dump_json() + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.chain_path)


__all__ = [
    "AuditChainError",
    "BlockchainAuditLedger",
    "DiskIntegrityError",
    "GENESIS_HASH",
]
