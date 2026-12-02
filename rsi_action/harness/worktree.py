"""Git worktree manager isolating every experiment branch and enforcing immutable evaluation integrity."""

from __future__ import annotations

import copy
import hashlib
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import yaml

from rsi_action.eval.evaluator import evaluator_code_sha256


ALLOWED_EDIT_FILES = {
    "workspace_template/custom_modules.py",
    "workspace_template/input_repr.py",
    "workspace_template/architecture.py",
    "workspace_template/output_param.py",
    "workspace_template/train.py",
}


def deep_merge_dict(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge_dict(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class WorktreeManager:
    """Manages per-experiment git branches and worktrees with tamper-proof evaluation checks."""

    def __init__(self, repo_root: str | Path, campaign_dir: str | Path):
        self.repo_root = Path(repo_root).resolve()
        self.campaign_dir = Path(campaign_dir).resolve()
        self.worktrees_root = self.campaign_dir / "worktrees"
        self.worktrees_root.mkdir(parents=True, exist_ok=True)
        self.expected_eval_sha = evaluator_code_sha256()
        self._git_lock = threading.Lock()
        self.ensure_base_commit()

    def _git(self, args: list[str], cwd: Path | None = None) -> str:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd or self.repo_root),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
        return proc.stdout.strip()

    def ensure_base_commit(self) -> str:
        with self._git_lock:
            status = self._git(["status", "--porcelain"])
            has_head = (
                subprocess.run(
                    ["git", "rev-parse", "--verify", "HEAD"],
                    cwd=str(self.repo_root),
                    capture_output=True,
                ).returncode
                == 0
            )
            if not has_head or status:
                self._git(["add", "-A"])
                commit_proc = subprocess.run(
                    ["git", "commit", "-m", "Base RSI-Action framework snapshot"],
                    cwd=str(self.repo_root),
                    capture_output=True,
                    text=True,
                )
                if commit_proc.returncode != 0 and "nothing to commit" not in commit_proc.stdout:
                    raise RuntimeError(f"git commit failed: {commit_proc.stderr}")
            return self._git(["rev-parse", "HEAD"])

    def branch_name(self, campaign: str, exp_id: str) -> str:
        return f"exp/{campaign}/{exp_id}"

    def create_experiment_worktree(
        self,
        campaign: str,
        exp_id: str,
        parent_exp_id: str | None,
        config_overrides: dict[str, Any],
    ) -> tuple[Path, dict[str, Any]]:
        """Create an isolated git worktree branched from parent_exp_id and write merged experiment.yaml."""
        wt_path = self.worktrees_root / exp_id
        branch = self.branch_name(campaign, exp_id)
        parent_ref = self.branch_name(campaign, parent_exp_id) if parent_exp_id else "HEAD"

        with self._git_lock:
            # Remove any existing worktree (even at a previous path) holding this branch
            wt_list = self._git(["worktree", "list", "--porcelain"])
            cur_wt: str | None = None
            for line in wt_list.splitlines():
                if line.startswith("worktree "):
                    cur_wt = line[len("worktree ") :].strip()
                elif line.startswith("branch ") and line.endswith(f"refs/heads/{branch}") and cur_wt:
                    subprocess.run(
                        ["git", "worktree", "remove", "--force", cur_wt],
                        cwd=str(self.repo_root),
                        capture_output=True,
                    )
            if wt_path.exists():
                subprocess.run(
                    ["git", "worktree", "remove", "--force", str(wt_path)],
                    cwd=str(self.repo_root),
                    capture_output=True,
                )
                shutil.rmtree(wt_path, ignore_errors=True)
            subprocess.run(
                ["git", "worktree", "prune"],
                cwd=str(self.repo_root),
                capture_output=True,
            )
            subprocess.run(
                ["git", "branch", "-D", branch],
                cwd=str(self.repo_root),
                capture_output=True,
            )
            self._git(["worktree", "add", "-B", branch, str(wt_path), parent_ref])

        cfg_file = wt_path / "workspace_template" / "experiment.yaml"
        parent_cfg = yaml.safe_load(cfg_file.read_text())
        merged_cfg = deep_merge_dict(parent_cfg, config_overrides or {})
        cfg_file.write_text(yaml.safe_dump(merged_cfg, sort_keys=False))
        return wt_path, merged_cfg

    def commit_worktree_changes(
        self,
        wt_path: Path,
        parent_exp_id: str | None,
        campaign: str,
        message: str,
    ) -> tuple[str, str]:
        """Verify immutable evaluator integrity, commit worktree edits, and return (commit_sha, diff_vs_parent)."""
        self.verify_worktree_integrity(wt_path)
        with self._git_lock:
            self._git(["add", "-A"], cwd=wt_path)
            subprocess.run(
                ["git", "commit", "--allow-empty", "-m", message],
                cwd=str(wt_path),
                capture_output=True,
                text=True,
                check=True,
            )
            commit_sha = self._git(["rev-parse", "HEAD"], cwd=wt_path)
            parent_ref = self.branch_name(campaign, parent_exp_id) if parent_exp_id else "main"
            diff_txt = self._git(["diff", parent_ref, "HEAD", "--", "workspace_template/"], cwd=wt_path)
            return commit_sha, diff_txt

    def verify_worktree_integrity(self, wt_path: Path) -> None:
        """Ensure evaluator.py inside the worktree matches the root SHA-256 digest."""
        wt_eval = wt_path / "rsi_action" / "eval" / "evaluator.py"
        if not wt_eval.exists():
            raise RuntimeError("TAMPER DETECTED: evaluator.py missing in worktree")
        actual = hashlib.sha256(wt_eval.read_bytes()).hexdigest()
        if actual != self.expected_eval_sha:
            raise RuntimeError(
                f"TAMPER DETECTED: worktree evaluator.py modified ({actual} != {self.expected_eval_sha})"
            )

    def read_editable_file(self, wt_path: Path, rel_path: str) -> str:
        if rel_path not in ALLOWED_EDIT_FILES:
            raise ValueError(f"File {rel_path} is outside allowed editable modeling files: {ALLOWED_EDIT_FILES}")
        return (wt_path / rel_path).read_text()

    def write_editable_file(self, wt_path: Path, rel_path: str, content: str) -> None:
        if rel_path not in ALLOWED_EDIT_FILES:
            raise ValueError(f"File {rel_path} is outside allowed editable modeling files: {ALLOWED_EDIT_FILES}")
        (wt_path / rel_path).write_text(content)
