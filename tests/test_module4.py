import json
from pathlib import Path
from typing import Any, cast

import git
import pytest

import blockchain_audit
from blockchain_audit import BlockchainAuditLedger, DiskIntegrityError, GENESIS_HASH
from commitment_pipeline import CommitmentError, execute_approved_commitment
from git_pr_automation import GITHUB_BODY_LIMIT, GitPRAutomation, build_pr_body_v2
from schemas import ApprovalPayload, AuditBlock as AuditBlockV2


class FakeResponse:
    def __init__(self, status_code: int, payload: Any) -> None:
        self.status_code = status_code
        self.payload = payload
        self.text = str(payload)

    def json(self) -> Any:
        return self.payload


class FakeSession:
    def __init__(self) -> None:
        self.get_calls: list[str] = []
        self.post_calls: list[dict[str, Any]] = []

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.get_calls.append(url)
        return FakeResponse(200, [])

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.post_calls.append(dict(kwargs["json"]))
        return FakeResponse(201, {"number": 7, "html_url": "https://github.com/o/r/pull/7"})


def _approval(
    repo_path: Path,
    base_branch: str,
    pre_content: str,
    post_content: str,
    *,
    diff: str | None = None,
) -> ApprovalPayload:
    return ApprovalPayload(
        incident_id="INC-M4",
        target_path="mod.py",
        pre_content=pre_content,
        post_content=post_content,
        unified_diff=diff or "--- a/mod.py\n+++ b/mod.py\n@@ -1,2 +1,2 @@\n-old\n+new\n",
        reviewer_id="alice",
        root_cause_summary="operator was inverted",
        base_branch=base_branch,
    )


def _block(approval: ApprovalPayload, index: int = 0, prev_hash: str = GENESIS_HASH) -> AuditBlockV2:
    return AuditBlockV2(
        index=index,
        incident_id=approval.incident_id,
        prev_hash=prev_hash,
        pre_hash=blockchain_audit.text_digest(approval.pre_content),
        post_hash=blockchain_audit.text_digest(approval.post_content),
        diff_hash=blockchain_audit.text_digest(approval.unified_diff),
        diagnostics_hash=blockchain_audit.canonical_digest(approval.diagnostics_payload),
        reviewer_id=approval.reviewer_id,
        verdict=approval.verdict,
    )


def _make_repo(tmp_path: Path, pre_content: str) -> tuple[Path, git.Repo, str, Path]:
    repo_path = tmp_path / "repo"
    repo_path.mkdir()
    remote_path = tmp_path / "remote.git"
    repo = git.Repo.init(repo_path)
    repo.git.config("user.email", "tracemind@example.invalid")
    repo.git.config("user.name", "TraceMind Test")
    (repo_path / "mod.py").write_text(pre_content, encoding="utf-8")
    repo.index.add(["mod.py"])
    repo.index.commit("initial")
    base_branch = repo.active_branch.name
    git.Repo.init(remote_path, bare=True)
    repo.create_remote("origin", str(remote_path))
    return repo_path, repo, base_branch, remote_path


def test_audit_block_hash_follows_canonical_length_prefixed_payload() -> None:
    approval = ApprovalPayload(
        incident_id="INC-HASH",
        target_path="src/mod.py",
        pre_content="old",
        post_content="new",
        unified_diff="diff",
        reviewer_id="alice",
    )
    block = _block(approval)
    assert block.compute_hash() == block.hash
    assert block.short_hash == block.hash[:12]
    assert block.canonical_string().startswith("1:0|")


def test_seal_approved_patch_writes_file_and_verifies_disk_integrity(tmp_path: Path) -> None:
    pre = "def add(a, b):\n    return a - b\n"
    post = "def add(a, b):\n    return a + b\n"
    repo_path, _, base_branch, _ = _make_repo(tmp_path, pre)
    approval = _approval(repo_path, base_branch, pre, post)
    ledger = BlockchainAuditLedger(tmp_path / "ledger.jsonl")

    block = ledger.seal_approved_patch(repo_path, approval)

    assert (repo_path / "mod.py").read_text(encoding="utf-8") == post
    assert block.prev_hash == GENESIS_HASH
    assert ledger.verify_chain_v2().valid
    assert ledger.last_hash_v2() == block.hash


def test_disk_integrity_failure_rolls_back_patch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pre = "original\n"
    post = "patched\n"
    repo_path = tmp_path / "plain"
    repo_path.mkdir()
    target = repo_path / "mod.py"
    target.write_text(pre, encoding="utf-8")
    approval = _approval(repo_path, "main", pre, post)
    ledger = BlockchainAuditLedger(tmp_path / "ledger.jsonl")
    real_digest = blockchain_audit.text_digest
    calls = 0

    def fake_digest(value: str) -> str:
        nonlocal calls
        calls += 1
        if calls == 5:
            return "bad-disk-hash"
        return real_digest(value)

    monkeypatch.setattr(blockchain_audit, "text_digest", fake_digest)

    with pytest.raises(DiskIntegrityError) as exc:
        ledger.seal_approved_patch(repo_path, approval)

    assert "Post-write file hash" in str(exc.value)
    assert target.read_text(encoding="utf-8") == pre
    assert not ledger.chain_path.exists()


def test_verify_chain_detects_tampered_audit_block(tmp_path: Path) -> None:
    pre = "old\n"
    post = "new\n"
    repo_path = tmp_path / "plain"
    repo_path.mkdir()
    (repo_path / "mod.py").write_text(pre, encoding="utf-8")
    approval = _approval(repo_path, "main", pre, post)
    ledger = BlockchainAuditLedger(tmp_path / "ledger.jsonl")
    ledger.seal_approved_patch(repo_path, approval)

    records = [json.loads(line) for line in ledger.chain_path.read_text(encoding="utf-8").splitlines()]
    records[0]["post_hash"] = "f" * 64
    ledger.chain_path.write_text(json.dumps(records[0]) + "\n", encoding="utf-8")

    integrity = ledger.verify_chain_v2()
    assert not integrity.valid
    assert integrity.block_count == 1
    assert any(item.error_code == "AUDIT_BLOCK_HASH_MISMATCH" for item in integrity.diagnostics)


def test_approved_commitment_seals_branch_commits_pushes_and_opens_pr(tmp_path: Path) -> None:
    pre = "def add(a, b):\n    return a - b\n"
    post = "def add(a, b):\n    return a + b\n"
    repo_path, repo, base_branch, remote_path = _make_repo(tmp_path, pre)
    original_head = repo.git.rev_parse(base_branch)
    approval = _approval(repo_path, base_branch, pre, post)
    ledger = BlockchainAuditLedger(tmp_path / "ledger.jsonl")
    session = FakeSession()
    automation = GitPRAutomation(
        repo_path,
        github_token="token",
        repo_slug="o/r",
        base_branch=base_branch,
        session=session,
    )

    result = execute_approved_commitment(approval, repo_path, ledger, automation)

    assert result.pr_number == 7
    assert result.delivered
    assert (repo_path / "mod.py").read_text(encoding="utf-8") == post
    assert repo.active_branch.name == result.branch_name
    assert result.branch_name.startswith("tracemind/fix-")
    assert repo.git.rev_parse(base_branch) == original_head
    assert f"TraceMind-Audit-Hash: {result.block_hash}" in repo.git.log("-1", "--format=%B")
    assert f"TraceMind-Block-Index: {result.block_index}" in repo.git.log("-1", "--format=%B")
    assert result.branch_name in git.Repo(remote_path).heads
    assert session.post_calls[0]["head"] == result.branch_name

    records = [json.loads(line) for line in ledger.chain_path.read_text(encoding="utf-8").splitlines()]
    assert records[0]["hash"] == result.block_hash
    assert records[0]["pushed"] is True
    assert ledger.verify_chain_v2().valid

    body = session.post_calls[0]["body"]
    assert "ASTCHECK (Tree-sitter)" in body
    assert "DEPCHECK (Imports/Symbols/Signatures)" in body
    assert "Docker Sandbox" in body
    assert "Blockchain verification proof" in body
    assert result.block_hash in body
    assert "```diff" in body
    assert len(body) <= GITHUB_BODY_LIMIT


def test_pr_body_truncates_oversized_diff(tmp_path: Path) -> None:
    approval = _approval(tmp_path, "main", "old", "new", diff="+" + ("x" * 200_000))
    block = _block(approval)

    body = build_pr_body_v2(approval, block, "tracemind/fix-abcdef")

    assert len(body) <= GITHUB_BODY_LIMIT
    assert "unified diff truncated" in body
    assert block.hash in body


def test_commitment_requires_explicit_validated_approval(tmp_path: Path) -> None:
    approval = _approval(tmp_path, "main", "old", "new")
    approval.status = cast(Any, "UNRESOLVED")

    with pytest.raises(CommitmentError) as exc:
        execute_approved_commitment(
            approval,
            tmp_path,
            cast(Any, None),
            cast(Any, None),
        )

    assert "VALIDATED approval" in str(exc.value)
