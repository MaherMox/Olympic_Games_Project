"""World Bank data collector.

Features:
- Offline-safe by default: if bulk ZIPs, extracted CSVs, and metadata files already exist,
  skips all live downloads and preserves existing files and MANIFEST.csv timestamps.
- When force_refresh=True or files are missing: downloads SP.POP.TOTL and NY.GDP.MKTP.CD
  bulk CSV ZIPs + countries metadata JSON/CSV using HTTP retries and timeouts.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd

from src.utils import (
    build_manifest_entry,
    count_csv_rows,
    create_retry_session,
    get_project_root,
    load_config,
    setup_logger,
    upsert_manifest_entries,
    utc_date_tag,
    utc_now_iso,
    utc_timestamp_tag,
)


def _download_bulk_zip(
    session,
    url: str,
    dest_zip: Path,
    extracted_dir: Path,
    indicator_code: str,
    timeout: int,
    logger,
    snapshot_tag: str | None = None,
) -> tuple[str, list[Path]]:
    logger.info("Downloading World Bank bulk CSV ZIP: %s", url)
    resp = session.get(url, timeout=timeout)
    resp.raise_for_status()
    dest_zip.write_bytes(resp.content)
    fetched_at = utc_now_iso()
    logger.info("Saved %s (%d bytes)", dest_zip.name, dest_zip.stat().st_size)

    extracted_files: list[Path] = []
    target_dir = extracted_dir / indicator_code
    if snapshot_tag and target_dir.exists() and any(target_dir.glob("*.csv")):
        target_dir = extracted_dir / indicator_code / snapshot_tag
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest_zip, "r") as zf:
        for member in zf.namelist():
            if member.lower().endswith(".csv"):
                zf.extract(member, target_dir)
                out_file = target_dir / Path(member).name
                extracted_files.append(out_file if out_file.exists() else target_dir / member)
                logger.info("Extracted CSV: %s", member)
    return fetched_at, extracted_files


def collect_world_bank(
    project_root: Path | None = None,
    force_refresh: bool = False,
) -> list[dict]:
    root = project_root or get_project_root()
    cfg = load_config(root)
    logger = setup_logger("collect_world_bank", root)

    wb_dir = root / cfg["paths"]["world_bank_dir"]
    extracted_dir = root / cfg["paths"]["world_bank_extracted_dir"]
    manifest_path = root / cfg["paths"]["manifest_path"]
    wb_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir.mkdir(parents=True, exist_ok=True)

    wb_cfg = cfg["world_bank"]
    timeout = int(cfg["http"].get("download_timeout_seconds", 120))
    date_tag = utc_timestamp_tag() if force_refresh else utc_date_tag()

    pop_zips = sorted(wb_dir.glob("SP.POP.TOTL_bulk_*.zip"))
    gdp_zips = sorted(wb_dir.glob("NY.GDP.MKTP.CD_bulk_*.zip"))
    meta_jsons = sorted(wb_dir.glob("world_bank_countries_metadata_raw_*.json"))
    meta_csvs = sorted(wb_dir.glob("world_bank_countries_metadata_raw_*.csv"))

    need_pop = force_refresh or not pop_zips
    need_gdp = force_refresh or not gdp_zips
    need_meta = force_refresh or not meta_jsons or not meta_csvs

    if not (need_pop or need_gdp or need_meta):
        logger.info("Using cached World Bank snapshots (offline-safe): %s, %s, %s", pop_zips[-1].name, gdp_zips[-1].name, meta_csvs[-1].name)
        return []

    session = create_retry_session(cfg)
    manifest_entries: list[dict] = []

    if need_pop:
        pop_url = wb_cfg["population_bulk_url"]
        pop_tag = date_tag
        pop_zip = wb_dir / f"SP.POP.TOTL_bulk_{pop_tag}.zip"
        if pop_zip.exists():
            pop_tag = utc_timestamp_tag()
            pop_zip = wb_dir / f"SP.POP.TOTL_bulk_{pop_tag}.zip"
        pop_fetched, pop_csvs = _download_bulk_zip(
            session, pop_url, pop_zip, extracted_dir, "SP.POP.TOTL", timeout, logger, snapshot_tag=pop_tag
        )
        manifest_entries.append(
            build_manifest_entry(pop_zip, root, pop_url, "", "wb_population_bulk_zip", pop_fetched)
        )
        for csv_file in pop_csvs:
            skip = 4 if csv_file.name.startswith("API_") else 0
            rc = count_csv_rows(csv_file, skip_rows=skip)
            manifest_entries.append(
                build_manifest_entry(csv_file, root, pop_url, rc, "wb_population_extracted_csv", pop_fetched)
            )

    if need_gdp:
        gdp_url = wb_cfg["gdp_bulk_url"]
        gdp_tag = date_tag
        gdp_zip = wb_dir / f"NY.GDP.MKTP.CD_bulk_{gdp_tag}.zip"
        if gdp_zip.exists():
            gdp_tag = utc_timestamp_tag()
            gdp_zip = wb_dir / f"NY.GDP.MKTP.CD_bulk_{gdp_tag}.zip"
        gdp_fetched, gdp_csvs = _download_bulk_zip(
            session, gdp_url, gdp_zip, extracted_dir, "NY.GDP.MKTP.CD", timeout, logger, snapshot_tag=gdp_tag
        )
        manifest_entries.append(
            build_manifest_entry(gdp_zip, root, gdp_url, "", "wb_gdp_bulk_zip", gdp_fetched)
        )
        for csv_file in gdp_csvs:
            skip = 4 if csv_file.name.startswith("API_") else 0
            rc = count_csv_rows(csv_file, skip_rows=skip)
            manifest_entries.append(
                build_manifest_entry(csv_file, root, gdp_url, rc, "wb_gdp_extracted_csv", gdp_fetched)
            )

    if need_meta:
        countries_url = wb_cfg["countries_api_url"]
        logger.info("Fetching World Bank countries metadata: %s", countries_url)
        resp = session.get(countries_url, params={"format": "json", "per_page": 500}, timeout=timeout)
        resp.raise_for_status()
        countries_fetched = utc_now_iso()
        countries_payload = resp.json()
        countries_data = countries_payload[1]

        meta_tag = date_tag
        countries_json_path = wb_dir / f"world_bank_countries_metadata_raw_{meta_tag}.json"
        countries_csv_path = wb_dir / f"world_bank_countries_metadata_raw_{meta_tag}.csv"
        if countries_json_path.exists() or countries_csv_path.exists():
            meta_tag = utc_timestamp_tag()
            countries_json_path = wb_dir / f"world_bank_countries_metadata_raw_{meta_tag}.json"
            countries_csv_path = wb_dir / f"world_bank_countries_metadata_raw_{meta_tag}.csv"

        countries_json_path.write_text(
            json.dumps(countries_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        countries_df = pd.json_normalize(countries_data).rename(
            columns={
                "id": "Country_Code",
                "iso2Code": "ISO2_Code",
                "name": "Country_Name",
                "region.value": "Region",
                "region.id": "Region_Code",
                "adminregion.value": "Administrative_Region",
                "incomeLevel.value": "Income_Level",
                "lendingType.value": "Lending_Type",
                "capitalCity": "Capital_City",
                "longitude": "Longitude",
                "latitude": "Latitude",
            }
        )
        countries_df.to_csv(countries_csv_path, index=False, encoding="utf-8-sig")

        full_countries_url = f"{countries_url}?format=json&per_page=500"
        manifest_entries.append(
            build_manifest_entry(
                countries_json_path, root, full_countries_url, len(countries_data), "wb_countries_raw_json", countries_fetched
            )
        )
        manifest_entries.append(
            build_manifest_entry(
                countries_csv_path, root, full_countries_url, len(countries_df), "wb_countries_raw_csv", countries_fetched
            )
        )

    upsert_manifest_entries(manifest_entries, manifest_path, preserve_existing_timestamp=True)
    logger.info("World Bank collection finished: %d files recorded.", len(manifest_entries))
    return manifest_entries


if __name__ == "__main__":
    collect_world_bank()
