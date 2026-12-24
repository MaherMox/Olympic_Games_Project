"""REST Countries API v5 collector.

Features:
- Offline-safe by default: if raw JSON and CSV already exist locally, skips live API call
  (no API key required, no overwrite, no MANIFEST timestamp churn).
- When force_refresh=True or files are missing: reads REST_COUNTRIES_API_KEY env var
  (or getpass when interactive), uses HTTP retries & pagination, saves BOTH raw JSON and CSV.
"""

from __future__ import annotations

import json
import os
from getpass import getpass
from pathlib import Path

import pandas as pd

from src.utils import (
    build_manifest_entry,
    create_retry_session,
    get_project_root,
    load_config,
    setup_logger,
    upsert_manifest_entries,
    utc_date_tag,
    utc_now_iso,
    utc_timestamp_tag,
)


def _get_api_key(env_name: str, interactive: bool = True) -> str:
    key = os.getenv(env_name, "").strip()
    if key:
        return key
    if interactive:
        return getpass(f"Enter your REST Countries API Key ({env_name}): ").strip()
    raise RuntimeError(
        f"Missing API key. Set environment variable {env_name} before running live refresh."
    )


def collect_rest_countries(
    project_root: Path | None = None,
    api_key: str | None = None,
    interactive: bool = True,
    force_refresh: bool = False,
) -> list[dict]:
    root = project_root or get_project_root()
    cfg = load_config(root)
    logger = setup_logger("collect_rest_countries", root)

    out_dir = root / cfg["paths"]["rest_countries_dir"]
    manifest_path = root / cfg["paths"]["manifest_path"]
    out_dir.mkdir(parents=True, exist_ok=True)

    existing_json = sorted(out_dir.glob("rest_countries_raw_*.json"))
    existing_csv = sorted(out_dir.glob("rest_countries_raw_*.csv"))
    if not force_refresh and existing_json and existing_csv:
        logger.info(
            "Using cached REST Countries snapshot (offline-safe): %s & %s",
            existing_json[-1].name,
            existing_csv[-1].name,
        )
        return []

    rc_cfg = cfg["rest_countries"]
    api_url = rc_cfg["api_url"]
    env_name = rc_cfg.get("api_key_env", "REST_COUNTRIES_API_KEY")
    fields = rc_cfg["response_fields"]
    limit = int(rc_cfg.get("page_limit", 100))
    timeout = int(cfg["http"].get("timeout_seconds", 30))

    token = api_key or _get_api_key(env_name, interactive=interactive)
    session = create_retry_session(cfg)
    headers = {"Authorization": f"Bearer {token}"}

    all_objects: list[dict] = []
    raw_pages: list[dict] = []
    offset = 0
    fetched_at = utc_now_iso()

    while True:
        params = {
            "response_fields": fields,
            "limit": limit,
            "offset": offset,
        }
        logger.info("Fetching REST Countries offset=%d limit=%d", offset, limit)
        resp = session.get(api_url, headers=headers, params=params, timeout=timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"REST Countries API returned HTTP {resp.status_code}: {resp.text[:300]}")

        payload = resp.json()
        raw_pages.append(payload)

        objects = payload.get("data", {}).get("objects", [])
        meta = payload.get("data", {}).get("meta", {})
        all_objects.extend(objects)
        logger.info("Retrieved %d objects (total=%d)", len(objects), len(all_objects))

        if not meta.get("more") or len(objects) == 0:
            break
        offset += len(objects)

    tag = utc_timestamp_tag() if force_refresh else utc_date_tag()
    raw_json_path = out_dir / f"rest_countries_raw_{tag}.json"
    raw_csv_path = out_dir / f"rest_countries_raw_{tag}.csv"
    if raw_json_path.exists() or raw_csv_path.exists():
        tag = utc_timestamp_tag()
        raw_json_path = out_dir / f"rest_countries_raw_{tag}.json"
        raw_csv_path = out_dir / f"rest_countries_raw_{tag}.csv"

    raw_bundle = {
        "fetched_at_utc": fetched_at,
        "endpoint": api_url,
        "response_fields": fields,
        "total_objects": len(all_objects),
        "pages": raw_pages,
    }
    raw_json_path.write_text(json.dumps(raw_bundle, ensure_ascii=False, indent=2), encoding="utf-8")

    rows = []
    for c in all_objects:
        capitals = c.get("capitals") or []
        primary_capital = next(
            (cap.get("name") for cap in capitals if (cap.get("attributes") or {}).get("primary")),
            capitals[0].get("name") if capitals else None,
        )
        rows.append(
            {
                "Country_Name": (c.get("names") or {}).get("common"),
                "Official_Name": (c.get("names") or {}).get("official"),
                "Alpha_2_Code": (c.get("codes") or {}).get("alpha_2"),
                "Alpha_3_Code": (c.get("codes") or {}).get("alpha_3"),
                "IOC_Code": (c.get("codes") or {}).get("cioc"),
                "Region": c.get("region"),
                "Subregion": c.get("subregion"),
                "Capital": primary_capital,
                "Flag": (c.get("flag") or {}).get("emoji"),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(raw_csv_path, index=False, encoding="utf-8-sig")

    source_url = f"{api_url}?response_fields={fields}"
    manifest_entries = [
        build_manifest_entry(
            file_path=raw_json_path,
            project_root=root,
            source_url=source_url,
            rows=len(all_objects),
            notes="rest_countries_raw_json",
            retrieved_at_utc=fetched_at,
        ),
        build_manifest_entry(
            file_path=raw_csv_path,
            project_root=root,
            source_url=source_url,
            rows=len(df),
            notes="rest_countries_raw_csv",
            retrieved_at_utc=fetched_at,
        ),
    ]
    upsert_manifest_entries(manifest_entries, manifest_path, preserve_existing_timestamp=True)
    logger.info("Saved %s and %s (%d countries).", raw_json_path.name, raw_csv_path.name, len(df))
    return manifest_entries


if __name__ == "__main__":
    collect_rest_countries(interactive=False)
