"""Shared utilities: config loading, HTTP retries, logging, hashing, and MANIFEST management."""

from __future__ import annotations

import csv
import hashlib
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import requests
import yaml
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

MANIFEST_FIELDS = [
    "file",
    "source_url",
    "retrieved_at_utc",
    "sha256",
    "rows",
    "notes",
]


def get_project_root(start: Path | None = None) -> Path:
    """Resolve project root dynamically using relative traversal (no hardcoded drive paths)."""
    anchor = (start or Path(__file__)).resolve()
    for candidate in [anchor, *anchor.parents]:
        if (candidate / "config.yaml").exists():
            return candidate
    return Path(__file__).resolve().parent.parent


def load_config(project_root: Path | None = None) -> dict:
    root = project_root or get_project_root()
    cfg_path = root / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def utc_date_tag() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def utc_timestamp_tag() -> str:
    """Return a filesystem-safe UTC timestamp tag for non-overwriting raw snapshots."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def count_csv_rows(file_path: Path, skip_rows: int = 0) -> int | None:
    """Count data rows in a CSV file without altering its contents."""
    try:
        with open(file_path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
            reader = csv.reader(f)
            for _ in range(skip_rows):
                next(reader, None)
            header = next(reader, None)
            if header is None:
                return 0
            return sum(1 for _ in reader)
    except Exception:
        return None


def setup_logger(name: str, project_root: Path | None = None) -> logging.Logger:
    root = project_root or get_project_root()
    logs_dir = root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%SZ",
        )
        fmt.converter = time.gmtime
        fh = logging.FileHandler(logs_dir / "data_collection.log", encoding="utf-8")
        fh.setFormatter(fmt)
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(ch)
    return logger


def create_retry_session(config: dict | None = None) -> requests.Session:
    """Create a requests.Session configured with exponential-backoff retries and User-Agent."""
    cfg = config or load_config()
    http_cfg = cfg.get("http", {})
    retry_cfg = http_cfg.get("retries", {})

    retry = Retry(
        total=int(retry_cfg.get("total", 4)),
        connect=int(retry_cfg.get("total", 4)),
        read=int(retry_cfg.get("total", 4)),
        backoff_factor=float(retry_cfg.get("backoff_factor", 1.5)),
        status_forcelist=list(retry_cfg.get("status_forcelist", [429, 500, 502, 503, 504])),
        allowed_methods=frozenset(["GET", "HEAD"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)

    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    ua = http_cfg.get(
        "user_agent",
        "OlympicGamesDWProject/1.0 (Academic Course Project; contact: mokoplol22@gmail.com)",
    )
    session.headers.update({"User-Agent": ua})
    return session


def load_manifest(manifest_path: Path) -> dict[str, dict]:
    existing: dict[str, dict] = {}
    if not manifest_path.exists():
        return existing
    with open(manifest_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fp = (row.get("file") or row.get("file_path") or "").strip().replace("\\", "/")
            if fp:
                existing[fp] = {
                    "file": fp,
                    "source_url": row.get("source_url") or row.get("url") or "",
                    "retrieved_at_utc": row.get("retrieved_at_utc") or row.get("fetched_at_utc") or "",
                    "sha256": row.get("sha256") or "",
                    "rows": row.get("rows") if "rows" in row else row.get("row_count", ""),
                    "notes": row.get("notes") or row.get("status_note") or "",
                }
    return existing


def upsert_manifest_entries(
    entries: Iterable[dict],
    manifest_path: Path,
    preserve_existing_timestamp: bool = True,
) -> None:
    """Insert or update rows in data/raw/MANIFEST.csv keyed by relative `file` path.

    When preserve_existing_timestamp=True and the file hash is unchanged, keeps the
    original retrieved_at_utc so cached/offline runs never mutate manifest timestamps.
    """
    entries_list = list(entries)
    if not entries_list:
        return

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_manifest(manifest_path)
    changed = False

    for entry in entries_list:
        fp = str(entry["file"]).replace("\\", "/")
        clean = {k: str(entry.get(k, "")) if entry.get(k, "") is not None else "" for k in MANIFEST_FIELDS}
        clean["file"] = fp

        prev = existing.get(fp)
        if prev and preserve_existing_timestamp and prev.get("sha256") == clean["sha256"]:
            # Unchanged cached file: keep original timestamp & skip churn
            clean["retrieved_at_utc"] = prev["retrieved_at_utc"]
            if prev == clean:
                continue

        existing[fp] = clean
        changed = True

    if not changed and manifest_path.exists():
        return

    rows = sorted(existing.values(), key=lambda r: r["file"])
    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def build_manifest_entry(
    file_path: Path,
    project_root: Path,
    source_url: str,
    rows: int | str = "",
    notes: str = "",
    retrieved_at_utc: str | None = None,
) -> dict:
    rel = file_path.resolve().relative_to(project_root.resolve()).as_posix()
    return {
        "file": rel,
        "source_url": source_url,
        "retrieved_at_utc": retrieved_at_utc or utc_now_iso(),
        "sha256": compute_sha256(file_path),
        "rows": "" if rows is None else str(rows),
        "notes": notes,
    }


def verify_manifest(project_root: Path | None = None) -> tuple[int, int, list[str]]:
    """Verify every file listed in MANIFEST.csv exists and matches its SHA-256 hash."""
    root = project_root or get_project_root()
    cfg = load_config(root)
    manifest_path = root / cfg["paths"]["manifest_path"]
    if not manifest_path.exists():
        return 0, 1, [f"Manifest not found: {manifest_path}"]

    ok = 0
    bad = 0
    errors: list[str] = []
    entries = load_manifest(manifest_path)
    for rel_path, row in sorted(entries.items()):
        fp = root / rel_path
        if not fp.exists():
            bad += 1
            errors.append(f"MISSING: {rel_path}")
            continue
        actual = compute_sha256(fp)
        expected = row.get("sha256", "").strip()
        if actual != expected:
            bad += 1
            errors.append(f"HASH_MISMATCH: {rel_path} (expected {expected[:12]}..., got {actual[:12]}...)")
        else:
            ok += 1
    return ok, bad, errors
