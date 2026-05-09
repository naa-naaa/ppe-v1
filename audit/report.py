"""
audit/report.py
Reads the violation CSV and prints a structured terminal summary report.
Usage: python audit/report.py [path/to/violations_*.csv]
"""

import sys
import glob
from pathlib import Path
from datetime import datetime

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False


def latest_log() -> str:
    """Find the most recent violations CSV."""
    logs = sorted(glob.glob("outputs/logs/violations_*.csv"))
    if not logs:
        return None
    return logs[-1]


def generate_report(csv_path: str = None):
    if csv_path is None:
        csv_path = latest_log()
    if csv_path is None or not Path(csv_path).exists():
        print("[ERROR] No violation log found. Run a detection pipeline first.")
        return

    print("\n" + "=" * 60)
    print("  PPE COMPLIANCE AUDIT REPORT")
    print(f"  Source: {csv_path}")
    print("=" * 60)

    if not HAS_PANDAS:
        # Fallback: basic CSV parsing
        import csv
        rows = []
        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        total = len(rows)
        violations = [r for r in rows if r["compliance_verdict"] == "VIOLATION"]
        print(f"  Total events     : {total}")
        print(f"  Violations       : {len(violations)}")
        print(f"  Compliance rate  : {100*(total-len(violations))/total:.1f}%" if total else "  No data")
        return

    df = pd.read_csv(csv_path)
    total = len(df)
    violations = df[df["compliance_verdict"] == "VIOLATION"]
    compliant = df[df["compliance_verdict"] == "COMPLIANT"]

    print(f"\n  SUMMARY")
    print(f"  {'Total events':<30}: {total}")
    print(f"  {'Total violations':<30}: {len(violations)}")
    print(f"  {'Compliant events':<30}: {len(compliant)}")
    rate = 100 * len(compliant) / total if total else 100
    print(f"  {'Overall compliance rate':<30}: {rate:.1f}%")

    if len(violations) == 0:
        print("\n  ✓ No violations recorded.")
        return

    # Time range
    try:
        first = violations["datetime_human"].iloc[0]
        last  = violations["datetime_human"].iloc[-1]
        print(f"\n  First violation : {first}")
        print(f"  Last violation  : {last}")
    except Exception:
        pass

    # By zone
    print("\n  VIOLATIONS BY ZONE:")
    zone_counts = violations["zone_id"].value_counts()
    for zone, count in zone_counts.items():
        print(f"    {zone:<25}: {count}")

    # Missing PPE breakdown
    print("\n  MOST COMMON MISSING PPE:")
    missing_all = []
    for row in violations["missing_ppe"].dropna():
        for item in row.split(";"):
            if item.strip():
                missing_all.append(item.strip())
    from collections import Counter
    for item, count in Counter(missing_all).most_common(8):
        print(f"    {item:<20}: {count} violations")

    # Remediation tier breakdown
    print("\n  REMEDIATION TIERS TRIGGERED:")
    tier_counts = violations["remediation_tier"].value_counts().sort_index()
    for tier, count in tier_counts.items():
        label = {1: "Tier 1 - Alert", 2: "Tier 2 - Supervisor", 3: "Tier 3 - Access Control"}.get(int(tier), f"Tier {tier}")
        print(f"    {label:<30}: {count}")

    # Unique workers
    n_workers = violations["worker_id"].nunique()
    print(f"\n  Unique workers with violations : {n_workers}")

    print("\n" + "=" * 60)
    print("  END OF REPORT")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else None
    generate_report(path)