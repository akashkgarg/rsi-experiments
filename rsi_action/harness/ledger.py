"""SQLite + append-only JSONL experiment lineage ledger for RSI campaigns."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ExperimentRecord:
    exp_id: str
    campaign: str
    wave: int
    parent_exp_id: str | None
    ablation_axis: str
    title: str
    hypothesis: str
    config: dict[str, Any]
    code_edit_plan: dict[str, Any] | None = None
    git_commit: str = ""
    code_diff: str = ""
    status: str = "pending"  # pending | running | succeeded | failed | tampered
    gpu_id: int | None = None
    repair_attempts: int = 0
    wall_time_s: float = 0.0
    num_parameters: int = 0
    peak_vram_mib: float = 0.0
    val_metrics: dict[str, Any] = field(default_factory=dict)
    test_metrics: dict[str, Any] = field(default_factory=dict)
    decision: str = ""  # PROMOTED | VALIDATED_INSIGHT | DISCARDED | CRASHED
    critic_rationale: str = ""
    error_message: str = ""
    created_at: float = field(default_factory=time.time)


class ExperimentLedger:
    """Thread-safe SQLite and JSONL store tracking experiment DAG, metrics, and scientific insights."""

    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.run_dir / "ledger.db"
        self.jsonl_path = self.run_dir / "events.jsonl"
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    exp_id TEXT PRIMARY KEY,
                    campaign TEXT,
                    wave INTEGER,
                    parent_exp_id TEXT,
                    ablation_axis TEXT,
                    title TEXT,
                    hypothesis TEXT,
                    config_json TEXT,
                    code_edit_json TEXT,
                    git_commit TEXT,
                    code_diff TEXT,
                    status TEXT,
                    gpu_id INTEGER,
                    repair_attempts INTEGER,
                    wall_time_s REAL,
                    num_parameters INTEGER,
                    peak_vram_mib REAL,
                    val_metrics_json TEXT,
                    test_metrics_json TEXT,
                    decision TEXT,
                    critic_rationale TEXT,
                    error_message TEXT,
                    created_at REAL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS wave_summaries (
                    wave INTEGER PRIMARY KEY,
                    axis TEXT,
                    champion_exp_id TEXT,
                    summary_json TEXT,
                    created_at REAL
                )
                """
            )
            conn.commit()

    def upsert(self, rec: ExperimentRecord) -> None:
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO experiments VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        rec.exp_id,
                        rec.campaign,
                        rec.wave,
                        rec.parent_exp_id,
                        rec.ablation_axis,
                        rec.title,
                        rec.hypothesis,
                        json.dumps(rec.config),
                        json.dumps(rec.code_edit_plan) if rec.code_edit_plan else None,
                        rec.git_commit,
                        rec.code_diff,
                        rec.status,
                        rec.gpu_id,
                        rec.repair_attempts,
                        rec.wall_time_s,
                        rec.num_parameters,
                        rec.peak_vram_mib,
                        json.dumps(rec.val_metrics),
                        json.dumps(rec.test_metrics),
                        rec.decision,
                        rec.critic_rationale,
                        rec.error_message,
                        rec.created_at,
                    ),
                )
                conn.commit()
            with self.jsonl_path.open("a") as f:
                f.write(
                    json.dumps(
                        {
                            "ts": time.time(),
                            "exp_id": rec.exp_id,
                            "wave": rec.wave,
                            "axis": rec.ablation_axis,
                            "status": rec.status,
                            "val_metrics": rec.val_metrics,
                            "decision": rec.decision,
                        }
                    )
                    + "\n"
                )

    def record_wave_summary(self, wave: int, axis: str, champion_exp_id: str, summary: dict[str, Any]) -> None:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO wave_summaries VALUES (?, ?, ?, ?, ?)",
                (wave, axis, champion_exp_id, json.dumps(summary), time.time()),
            )
            conn.commit()

    def _row_to_record(self, row: tuple[Any, ...]) -> ExperimentRecord:
        return ExperimentRecord(
            exp_id=row[0],
            campaign=row[1],
            wave=row[2],
            parent_exp_id=row[3],
            ablation_axis=row[4],
            title=row[5],
            hypothesis=row[6],
            config=json.loads(row[7]) if row[7] else {},
            code_edit_plan=json.loads(row[8]) if row[8] else None,
            git_commit=row[9] or "",
            code_diff=row[10] or "",
            status=row[11] or "pending",
            gpu_id=row[12],
            repair_attempts=row[13] or 0,
            wall_time_s=row[14] or 0.0,
            num_parameters=row[15] or 0,
            peak_vram_mib=row[16] or 0.0,
            val_metrics=json.loads(row[17]) if row[17] else {},
            test_metrics=json.loads(row[18]) if row[18] else {},
            decision=row[19] or "",
            critic_rationale=row[20] or "",
            error_message=row[21] or "",
            created_at=row[22] or 0.0,
        )

    def get(self, exp_id: str) -> ExperimentRecord | None:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT * FROM experiments WHERE exp_id = ?", (exp_id,)).fetchone()
            return self._row_to_record(row) if row else None

    def list_all(self) -> list[ExperimentRecord]:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            rows = conn.execute("SELECT * FROM experiments ORDER BY wave ASC, created_at ASC").fetchall()
            return [self._row_to_record(r) for r in rows]

    def list_wave(self, wave: int) -> list[ExperimentRecord]:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM experiments WHERE wave = ? ORDER BY created_at ASC", (wave,)
            ).fetchall()
            return [self._row_to_record(r) for r in rows]

    def get_wave_summaries(self) -> list[dict[str, Any]]:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            rows = conn.execute("SELECT wave, axis, champion_exp_id, summary_json FROM wave_summaries ORDER BY wave ASC").fetchall()
            return [
                {"wave": r[0], "axis": r[1], "champion_exp_id": r[2], "summary": json.loads(r[3])}
                for r in rows
            ]

    def format_history_for_agent(self) -> str:
        """Render concise experiment table + insights for Planner and Critic prompts."""
        records = self.list_all()
        if not records:
            return "No prior experiments executed yet."

        lines = []
        for r in records:
            if r.status == "succeeded" and r.val_metrics:
                m = r.val_metrics
                code_tag = " [CUSTOM_CODE]" if r.code_edit_plan else ""
                lines.append(
                    f"- {r.exp_id} (wave={r.wave}, axis={r.ablation_axis}, parent={r.parent_exp_id}){code_tag}: "
                    f"composite={m.get('composite_score'):.4f}, ADE={m.get('ADE'):.4f}, FDE={m.get('FDE'):.4f}, "
                    f"minADE_6={m.get('minADE_6'):.4f}, MissRate={m.get('MissRate_2m'):.3f}, "
                    f"Jerk={m.get('ComfortJerk'):.2f}, params={r.num_parameters:,}, time={r.wall_time_s:.1f}s "
                    f"| Title: {r.title} | Decision: {r.decision or 'PENDING'} {r.critic_rationale}"
                )
            else:
                lines.append(
                    f"- {r.exp_id} (wave={r.wave}, axis={r.ablation_axis}): status={r.status} "
                    f"err={r.error_message[:120]}"
                )
        return "\n".join(lines)
