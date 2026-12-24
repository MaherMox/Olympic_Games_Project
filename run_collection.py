"""One-command runner for raw data collection and manifest hash verification.

Default behavior is OFFLINE-SAFE:
- Uses saved raw snapshots if present (never overwrites raw files or changes MANIFEST timestamps).
- Verifies all SHA-256 hashes in data/raw/MANIFEST.csv.
- Pass --refresh only when you intentionally want to re-download live data.
"""

from __future__ import annotations

import argparse

from src.collect_rest_countries import collect_rest_countries
from src.collect_wikipedia import collect_wikipedia_medals
from src.collect_world_bank import collect_world_bank
from src.utils import get_project_root, setup_logger, verify_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect raw data for Project 7 (Olympic Games).")
    parser.add_argument("--source", choices=["all", "wikipedia", "rest_countries", "world_bank"], default="all")
    parser.add_argument(
        "--refresh",
        "--force-refresh",
        dest="force_refresh",
        action="store_true",
        help="Explicitly re-download live data instead of using cached snapshots.",
    )
    parser.add_argument("--verify-only", action="store_true", help="Only verify MANIFEST.csv hashes (offline).")
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        metavar="N",
        help="Live-fetch a single page of N records from REST Countries API and save outside data/raw/.",
    )
    args = parser.parse_args()

    root = get_project_root()
    logger = setup_logger("run_collection", root)

    if args.sample > 0:
        import json
        import os
        from getpass import getpass

        import pandas as pd

        from src.utils import create_retry_session, load_config, utc_now_iso, utc_timestamp_tag

        cfg = load_config(root)
        rc_cfg = cfg["rest_countries"]
        env_name = rc_cfg.get("api_key_env", "REST_COUNTRIES_API_KEY")
        token = os.getenv(env_name, "").strip() or getpass(f"Enter your REST Countries API Key ({env_name}): ").strip()
        if not token:
            logger.error("Missing API key (%s). Live --sample download aborted.", env_name)
            raise SystemExit(1)

        api_url = rc_cfg["api_url"]
        fields = rc_cfg["response_fields"]
        timeout = int(cfg["http"].get("timeout_seconds", 30))
        session = create_retry_session(cfg)
        resp = session.get(
            api_url,
            headers={"Authorization": f"Bearer {token}"},
            params={"response_fields": fields, "limit": args.sample, "offset": 0},
            timeout=timeout,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"REST Countries API returned HTTP {resp.status_code}: {resp.text[:300]}")

        payload = resp.json()
        objects = payload.get("data", {}).get("objects", [])[: args.sample]
        tag = utc_timestamp_tag()
        out_dir = root / "data" / "interim" / "samples"
        out_dir.mkdir(parents=True, exist_ok=True)
        json_out = out_dir / f"rest_countries_sample_{len(objects)}_{tag}.json"
        csv_out = out_dir / f"rest_countries_sample_{len(objects)}_{tag}.csv"
        json_out.write_text(
            json.dumps(
                {"fetched_at_utc": utc_now_iso(), "endpoint": api_url, "limit": args.sample, "objects": objects},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        rows = [
            {
                "Country_Name": (c.get("names") or {}).get("common"),
                "Official_Name": (c.get("names") or {}).get("official"),
                "Alpha_2_Code": (c.get("codes") or {}).get("alpha_2"),
                "Alpha_3_Code": (c.get("codes") or {}).get("alpha_3"),
                "IOC_Code": (c.get("codes") or {}).get("cioc"),
                "Region": c.get("region"),
                "Subregion": c.get("subregion"),
                "Capital": ((c.get("capitals") or [{}])[0].get("name") if c.get("capitals") else None),
                "Flag": (c.get("flag") or {}).get("emoji"),
            }
            for c in objects
        ]
        pd.DataFrame(rows).to_csv(csv_out, index=False, encoding="utf-8-sig")
        logger.info(
            "Live-fetched %d sample record(s) (outside data/raw/) -> %s & %s",
            len(rows),
            json_out.relative_to(root).as_posix(),
            csv_out.relative_to(root).as_posix(),
        )
        return

    if not args.verify_only:
        if args.source in ("all", "wikipedia"):
            collect_wikipedia_medals(root, force_refresh=args.force_refresh)
        if args.source in ("all", "rest_countries"):
            collect_rest_countries(root, interactive=False, force_refresh=args.force_refresh)
        if args.source in ("all", "world_bank"):
            collect_world_bank(root, force_refresh=args.force_refresh)

    ok, bad, errors = verify_manifest(root)
    logger.info("MANIFEST verification: %d OK, %d FAILED", ok, bad)
    for err in errors:
        logger.error("  %s", err)
    if bad > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
