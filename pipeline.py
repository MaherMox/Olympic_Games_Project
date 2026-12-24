"""One-command offline end-to-end pipeline for Project 7.

Usage:
    python -m src.pipeline

Runs in order (read-only on data/raw/):
  1. Verifies raw snapshots against data/raw/MANIFEST.csv (before)
  2. Re-extracts Wikipedia interim CSV tables from cached raw HTML if missing
  3. Cleaning, historical mapping, and merging (src.clean_data)
  4. Logs every cleaning step from reports/cleaning_changelog.csv into logs/pipeline.log
  5. 10 automated validation checks -> reports/validation_report.md (src.validate)
  6. 6 pandas-plotting figures -> reports/figures/ + visualization_notes.md (src.visualize)
  7. Final data dictionary, rankings, and Markdown reports (src.generate_reports)
  8. Verifies raw snapshots against data/raw/MANIFEST.csv (after)

Writes a fresh UTC log to logs/pipeline.log (tracked in Git via !logs/pipeline.log).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

from src.clean_data import run_cleaning
from src.collect_wikipedia import collect_wikipedia_medals
from src.generate_reports import generate_all_reports
from src.utils import get_project_root, verify_manifest
from src.validate import run_validation
from src.visualize import run_visualizations


def setup_pipeline_logger(root: Path) -> logging.Logger:
    logs_dir = root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "pipeline.log"

    logger = logging.getLogger("olympic_pipeline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    fmt.converter = time.gmtime

    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def main() -> int:
    root = get_project_root()
    logger = setup_pipeline_logger(root)
    logger.info("Starting offline end-to-end pipeline at %s", root)

    # 1. Verify raw manifest before
    ok, bad, errs = verify_manifest(root)
    logger.info("MANIFEST check (before): %d OK, %d failed", ok, bad)
    if bad > 0:
        for e in errs:
            logger.error("MANIFEST error: %s", e)
        return 1

    # 2. Ensure interim Wikipedia medal CSVs exist (extracted from cached raw HTML, offline-safe)
    logger.info("Ensuring interim Wikipedia medal tables exist from cached raw HTML...")
    collect_wikipedia_medals(root)

    # 3. Clean, map, merge
    logger.info("Running cleaning, historical mapping, and merging...")
    run_cleaning()

    # 4. Log every cleaning step summary into logs/pipeline.log
    changelog_path = root / "reports" / "cleaning_changelog.csv"
    if changelog_path.exists():
        cl_df = pd.read_csv(changelog_path, keep_default_na=False)
        for _, row in cl_df.iterrows():
            logger.info(
                "CLEAN %s | %s.%s | %s -> %s (delta=%s) | %s",
                row["step_id"],
                row["stage"],
                row["action"],
                row["rows_before"],
                row["rows_after"],
                row["rows_delta"],
                row["details"],
            )

    # 5. Validate (10 checks)
    logger.info("Running 10 validation checks...")
    all_passed, checks = run_validation(root, logger=logger)
    n_pass = sum(1 for c in checks if c["status"] == "PASS")
    logger.info("Validation result: %d/%d checks PASSED", n_pass, len(checks))

    # 6. Visualizations (6 pandas figures + notes)
    logger.info("Generating 6 pandas figures and visualization_notes.md...")
    saved_figs = run_visualizations(root, logger=logger)
    logger.info("Saved %d figures to reports/figures/", len(saved_figs))

    # 7. Final CSV outputs & Markdown reports
    logger.info("Generating data dictionary, efficiency ranking, and Markdown reports...")
    generate_all_reports(root, logger=logger)

    # 8. Verify raw manifest after
    ok2, bad2, errs2 = verify_manifest(root)
    logger.info("MANIFEST check (after): %d OK, %d failed", ok2, bad2)
    if bad2 > 0:
        for e in errs2:
            logger.error("MANIFEST error after run: %s", e)
        return 1

    if not all_passed:
        logger.error("Pipeline finished with validation failures.")
        return 1

    logger.info("Pipeline completed successfully (read-only on data/raw/).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
