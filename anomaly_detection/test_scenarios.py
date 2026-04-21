"""Quick visual sanity-check for data generation.

Run as a script::

    python test_scenarios.py
"""
from __future__ import annotations

import sys

from data_generation import SCENARIO_WEIGHTS, generate_dataset
from logger import get_logger

logger = get_logger(__name__)


def main() -> int:
    df = generate_dataset(n_rows=2000, anomaly_rate=0.1, output_path=None)
    logger.info("Generated %d rows (anomalies=%d)", len(df), int(df["is_anomalous"].sum()))

    counts = df[df["is_anomalous"] == 1]["scenario"].value_counts()
    logger.info("Scenario distribution:\n%s", counts.to_string())

    missing = [s for s in SCENARIO_WEIGHTS if s not in counts.index]
    if missing:
        logger.warning("Missing scenarios in sample: %s", missing)
    else:
        logger.info("All 14 scenarios present in the generated data.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
