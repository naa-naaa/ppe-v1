"""
core/compliance.py
Zone-specific compliance evaluator.
Maps detected PPE classes against zone required PPE → verdict + violation list.
"""

from pathlib import Path
from typing import Optional
import yaml


class ZoneComplianceEngine:
    """
    Evaluates per-worker compliance against zone PPE rules.

    Usage:
        engine = ZoneComplianceEngine()
        result = engine.evaluate(detected_ppe_set, zone_id="construction_floor")
    """

    CONFIG_PATH = Path("outputs/config/zones.yaml")

    def __init__(self, config_path: str = None):
        path = Path(config_path) if config_path else self.CONFIG_PATH
        if not path.exists():
            raise FileNotFoundError(f"zones.yaml not found at {path}")
        with open(path, "r") as f:
            self.config = yaml.safe_load(f)

        self.zones = self.config.get("zones", {})
        self.default_zone = self.config.get("default_zone", "general_area")
        self.dwell_threshold = self.config.get("violation_dwell_threshold_seconds", 10)
        self.camera_zone_map = self.config.get("camera_zone_map", {})

    def get_zone_for_camera(self, camera_id: str) -> str:
        return self.camera_zone_map.get(camera_id, self.default_zone)

    def get_required_ppe(self, zone_id: str) -> list[str]:
        zone = self.zones.get(zone_id, self.zones.get(self.default_zone, {}))
        return zone.get("required_ppe", [])

    def evaluate(
        self,
        detected_ppe: set[str],
        zone_id: str = None,
        camera_id: str = None,
    ) -> dict:
        """
        Compare detected PPE against zone requirements.

        Parameters:
            detected_ppe : set of normalised PPE class names present
                           (e.g., {"helmet", "vest"})
            zone_id      : zone identifier (optional — uses camera_id if not given)
            camera_id    : camera identifier (optional)

        Returns:
            {
              "compliant": bool,
              "zone_id": str,
              "required": list[str],
              "detected": list[str],
              "missing": list[str],      # PPE required but not found
              "risk_level": str,
            }
        """
        if zone_id is None:
            zone_id = self.get_zone_for_camera(camera_id or "default")

        required = self.get_required_ppe(zone_id)
        zone_cfg = self.zones.get(zone_id, {})
        risk = zone_cfg.get("risk_level", "unknown")

        # Also flag explicit NO_* detections as missing
        explicitly_missing = {
            c.replace("NO_", "") for c in detected_ppe if c.startswith("NO_")
        }
        # Clean detected set to only positive PPE names
        positive_ppe = {c for c in detected_ppe if not c.startswith("NO_") and c != "person"}

        missing = []
        for item in required:
            if item not in positive_ppe or item in explicitly_missing:
                missing.append(item)

        return {
            "compliant": len(missing) == 0,
            "zone_id": zone_id,
            "risk_level": risk,
            "required": required,
            "detected": sorted(positive_ppe),
            "missing": missing,
        }