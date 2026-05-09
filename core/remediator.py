"""
core/remediator.py
Tiered automated remediation dispatcher.

Tier 1 — Immediate console/overlay alert (every violation)
Tier 2 — Supervisor notification (violation persists > dwell_threshold)
Tier 3 — Access control flag (repeated or critical-zone violation)
"""

import time
from dataclasses import dataclass, field
from collections import defaultdict


@dataclass
class ViolationRecord:
    worker_id: str
    zone_id: str
    missing_ppe: list
    risk_level: str
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    tier2_sent: bool = False
    tier3_sent: bool = False
    frame_capture: object = None   # numpy frame snapshot


class RemediationDispatcher:
    """
    Maintains per-worker violation state and fires tiered alerts.

    Usage:
        dispatcher = RemediationDispatcher(dwell_threshold=10)
        tier = dispatcher.update(worker_id, zone_id, missing_ppe, risk, frame)
    """

    def __init__(self, dwell_threshold: float = 10.0):
        self.dwell = dwell_threshold
        self._active: dict[str, ViolationRecord] = {}

    # ── Public API ────────────────────────────────────────────────────────────

    def update(
        self,
        worker_id: str,
        zone_id: str,
        missing_ppe: list,
        risk_level: str,
        frame=None,
    ) -> int:
        """
        Call each frame for each non-compliant worker.
        Returns highest remediation tier fired this call (1, 2, or 3).
        Returns 0 if no new tier was triggered.
        """
        now = time.time()

        if worker_id not in self._active:
            rec = ViolationRecord(
                worker_id=worker_id,
                zone_id=zone_id,
                missing_ppe=missing_ppe,
                risk_level=risk_level,
                frame_capture=frame,
            )
            self._active[worker_id] = rec
            self._tier1(rec)
            return 1

        rec = self._active[worker_id]
        rec.last_seen = now
        rec.missing_ppe = missing_ppe

        # Tier 2 — if violation has persisted beyond dwell threshold
        elapsed = now - rec.first_seen
        if elapsed >= self.dwell and not rec.tier2_sent:
            if frame is not None:
                rec.frame_capture = frame
            rec.tier2_sent = True
            self._tier2(rec)
            return 2

        # Tier 3 — critical zone AND already tier2
        if rec.tier2_sent and not rec.tier3_sent and risk_level in ("critical", "high"):
            rec.tier3_sent = True
            self._tier3(rec)
            return 3

        return 0

    def clear(self, worker_id: str):
        """Call when worker becomes compliant — resets their state."""
        self._active.pop(worker_id, None)

    def clear_stale(self, max_gap: float = 5.0):
        """Remove workers not seen for max_gap seconds."""
        now = time.time()
        stale = [wid for wid, r in self._active.items() if now - r.last_seen > max_gap]
        for wid in stale:
            del self._active[wid]

    # ── Tier implementations ──────────────────────────────────────────────────

    def _tier1(self, rec: ViolationRecord):
        missing_str = ", ".join(rec.missing_ppe) if rec.missing_ppe else "unknown"
        print(
            f"[ALERT T1] Worker {rec.worker_id} | Zone: {rec.zone_id} "
            f"({rec.risk_level}) | Missing: {missing_str}"
        )

    def _tier2(self, rec: ViolationRecord):
        missing_str = ", ".join(rec.missing_ppe)
        duration = round(time.time() - rec.first_seen, 1)
        print(
            f"[ALERT T2] *** SUPERVISOR NOTIFICATION *** | "
            f"Worker {rec.worker_id} | Zone: {rec.zone_id} | "
            f"Missing: {missing_str} | Duration: {duration}s"
        )
        # TODO: integrate SMS/email API here
        # e.g., requests.post(NOTIFY_URL, json={...})

    def _tier3(self, rec: ViolationRecord):
        print(
            f"[ALERT T3] !!! ACCESS CONTROL FLAG !!! | "
            f"Worker {rec.worker_id} | Zone: {rec.zone_id} ({rec.risk_level}) | "
            f"Persistent violation — access control API would be triggered here."
        )
        # TODO: call site access control REST API
        # e.g., requests.post(ACCESS_CONTROL_URL, json={"worker": rec.worker_id, "action": "deny"})