"""
audit/logger.py
CSV logger for PPE compliance events.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Iterable


class ViolationLogger:
    """Writes compliance events to a timestamped CSV file in outputs/logs."""

    def __init__(self, output_dir: str = "outputs/logs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.file_path = self.output_dir / f"violations_{ts}.csv"
        self._fh = self.file_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._fh)
        self._writer.writerow(
            [
                "datetime_human",
                "timestamp_iso",
                "camera_id",
                "zone_id",
                "risk_level",
                "worker_id",
                "detected_ppe",
                "missing_ppe",
                "compliance_verdict",
                "remediation_tier",
                "frame_index",
            ]
        )

    @staticmethod
    def _join_items(items: Iterable[str]) -> str:
        if not items:
            return ""
        return ";".join(str(x) for x in items)

    def log(
        self,
        camera_id: str,
        zone_id: str,
        risk_level: str,
        worker_id: str,
        detected_ppe: list[str],
        missing_ppe: list[str],
        compliant: bool,
        remediation_tier: int,
        frame_index: int,
    ) -> None:
        now = datetime.now()
        verdict = "COMPLIANT" if compliant else "VIOLATION"

        self._writer.writerow(
            [
                now.strftime("%Y-%m-%d %H:%M:%S"),
                now.isoformat(timespec="seconds"),
                camera_id,
                zone_id,
                risk_level,
                worker_id,
                self._join_items(detected_ppe),
                self._join_items(missing_ppe),
                verdict,
                remediation_tier,
                frame_index,
            ]
        )
        self._fh.flush()

    def close(self) -> None:
        if getattr(self, "_fh", None) and not self._fh.closed:
            self._fh.close()
