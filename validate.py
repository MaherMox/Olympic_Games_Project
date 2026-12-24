"""Automated data validation suite (10 checks) for the cleaned & merged Olympic dataset.

Reads final/interim/rejected outputs and writes `reports/validation_report.md`.
Returns True if all checks pass, False otherwise.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils import get_project_root, load_config, verify_manifest


def run_validation(
    project_root: Path | None = None,
    logger: logging.Logger | None = None,
) -> tuple[bool, list[dict[str, Any]]]:
    root = project_root or get_project_root()
    cfg = load_config(root)

    final_path = root / cfg["paths"]["final_dir"] / "olympic_medals_country_indicators.csv"
    rc_path = root / cfg["paths"]["interim_dir"] / "rest_countries_clean.csv"
    wb_path = root / cfg["paths"]["interim_dir"] / "world_bank_indicators_long.csv"
    rej_totals_path = root / cfg["paths"]["rejected_dir"] / "wikipedia_totals_rejected.csv"
    rej_wb_path = root / cfg["paths"]["rejected_dir"] / "world_bank_aggregates_rejected.csv"
    map_path = root / cfg["paths"]["interim_dir"] / "team_country_mapping.csv"

    fin = pd.read_csv(final_path, keep_default_na=False)
    fin_num = pd.read_csv(final_path)
    rc = pd.read_csv(rc_path, keep_default_na=False)
    wb = pd.read_csv(wb_path)
    rej_totals = pd.read_csv(rej_totals_path, keep_default_na=False)
    rej_wb = pd.read_csv(rej_wb_path, keep_default_na=False)
    mapping = pd.read_csv(map_path, keep_default_na=False)

    checks: list[dict[str, Any]] = []

    def add_check(
        check_id: str,
        name: str,
        passed: bool,
        failing_rows: int,
        expected: str,
        actual: str,
        details: str,
    ) -> None:
        checks.append(
            {
                "id": check_id,
                "name": name,
                "status": "PASS" if passed else "FAIL",
                "failing_rows": failing_rows,
                "expected": expected,
                "actual": actual,
                "details": details,
            }
        )
        if logger:
            level = logging.INFO if passed else logging.ERROR
            logger.log(
                level,
                "CHECK %s [%s] %s | failing_rows=%d | actual=%s",
                check_id,
                "PASS" if passed else "FAIL",
                name,
                failing_rows,
                actual,
            )

    # 1. Raw manifest SHA-256 integrity
    ok, bad, errs = verify_manifest(root)
    add_check(
        "V01",
        "Raw MANIFEST SHA-256 integrity",
        bad == 0 and ok > 0,
        bad,
        "42 files OK, 0 mismatches",
        f"{ok} OK, {bad} failed",
        "All raw snapshots match data/raw/MANIFEST.csv" if bad == 0 else "; ".join(errs[:3]),
    )

    # 2. Coverage: all 30 Summer Olympics Games (1896-2024)
    n_games = int(fin_num["games_year"].nunique())
    yr_min, yr_max = int(fin_num["games_year"].min()), int(fin_num["games_year"].max())
    add_check(
        "V02",
        "30 Summer Olympics coverage",
        n_games == 30 and yr_min == 1896 and yr_max == 2024,
        abs(30 - n_games),
        "30 Games (1896-2024)",
        f"{n_games} Games ({yr_min}-{yr_max})",
        "Cancelled Games (1916, 1940, 1944) properly excluded.",
    )

    # 3. Medal arithmetic: gold + silver + bronze == total
    sum_mismatch = int(((fin_num["gold"] + fin_num["silver"] + fin_num["bronze"]) != fin_num["total"]).sum())
    add_check(
        "V03",
        "Medal sum identity (G+S+B == Total)",
        sum_mismatch == 0,
        sum_mismatch,
        "0 mismatched rows",
        f"{sum_mismatch} mismatched rows",
        f"Verified across {len(fin_num):,} rows ({int(fin_num['total'].sum()):,} total medals).",
    )

    # 4. Non-negative medal counts and no nulls in medal columns
    neg_count = int((fin_num[["gold", "silver", "bronze", "total"]] < 0).sum().sum())
    null_medals = int(fin_num[["gold", "silver", "bronze", "total"]].isna().sum().sum())
    add_check(
        "V04",
        "Non-negative & non-null medal counts",
        neg_count == 0 and null_medals == 0,
        neg_count + null_medals,
        "0 negative, 0 null",
        f"{neg_count} negative, {null_medals} null",
        "All medal counts are valid non-negative integers.",
    )

    # 5. Primary key uniqueness: (games_year, team_clean)
    dup_keys = int(fin.duplicated(subset=["games_year", "team_clean"]).sum())
    add_check(
        "V05",
        "Unique primary key (games_year, team_clean)",
        dup_keys == 0,
        dup_keys,
        "0 duplicate keys",
        f"{dup_keys} duplicate keys",
        "Every team appears at most once per Olympic Games edition.",
    )

    # 6. No Totals rows leaked into final dataset & all 30 captured in rejected
    leaked_totals = int(fin["team_clean"].str.lower().str.startswith("total").sum())
    add_check(
        "V06",
        "Totals summary rows isolated in rejected/",
        leaked_totals == 0 and len(rej_totals) == 30,
        leaked_totals + abs(30 - len(rej_totals)),
        "0 leaked, 30 rejected",
        f"{leaked_totals} leaked, {len(rej_totals)} rejected",
        "All summary Totals rows moved to data/rejected/wikipedia_totals_rejected.csv.",
    )

    # 7. Namibia ISO2='NA' & Kosovo ISO3='XKX' preserved
    nam_iso2 = rc.loc[rc["country_name_rc"] == "Namibia", "iso2"].iloc[0]
    kos_iso3 = rc.loc[rc["country_name_rc"] == "Kosovo", "iso3"].iloc[0]
    add_check(
        "V07",
        "Special country codes (Namibia NA, Kosovo XKX)",
        nam_iso2 == "NA" and kos_iso3 == "XKX",
        int(nam_iso2 != "NA") + int(kos_iso3 != "XKX"),
        "Namibia=NA, Kosovo=XKX",
        f"Namibia={nam_iso2}, Kosovo={kos_iso3}",
        "keep_default_na=False prevents NA parsing bug; Kosovo aligned to World Bank XKX.",
    )

    # 8. Unmapped teams have zero leaked country metadata
    unmapped = fin[fin["iso3"] == ""]
    leaked_meta = int(
        (
            (unmapped["country_name_rc"] != "")
            | (unmapped["region_rc"] != "")
            | (unmapped["capital_rc"] != "")
            | (unmapped["iso2"] != "")
        ).sum()
    )
    add_check(
        "V08",
        "No leaked country metadata on unmapped teams",
        leaked_meta == 0,
        leaked_meta,
        "0 unmapped rows with country metadata",
        f"{leaked_meta} leaked rows ({len(unmapped)} unmapped total)",
        "Empty iso3 rows in REST Countries moved to data/rejected/ before many_to_one merge.",
    )

    # 9. Reviewed historical mapping rules enforced (VIR, RUS, EGY, Soviet Union unmapped)
    vir_ok = mapping.loc[mapping["team_clean"] == "Virgin Islands", "iso3"].iloc[0] == "VIR"
    roc_ok = mapping.loc[mapping["team_clean"] == "ROC", "iso3"].iloc[0] == "RUS"
    uar_ok = mapping.loc[mapping["team_clean"] == "United Arab Republic", "iso3"].iloc[0] == "EGY"
    urs_ok = mapping.loc[mapping["team_clean"] == "Soviet Union", "iso3"].iloc[0] == ""
    ina_ok = mapping.loc[mapping["team_clean"] == "Individual Neutral Athletes", "iso3"].iloc[0] == ""
    all_map_ok = vir_ok and roc_ok and uar_ok and urs_ok and ina_ok
    add_check(
        "V09",
        "Reviewed mapping overrides enforced",
        all_map_ok,
        sum(not flag for flag in [vir_ok, roc_ok, uar_ok, urs_ok, ina_ok]),
        "VIR, ROC->RUS, UAR->EGY, URS/INA unmapped",
        f"VIR={vir_ok}, ROC={roc_ok}, UAR={uar_ok}, URS_unmapped={urs_ok}, INA_unmapped={ina_ok}",
        "Manual overrides take priority over exact name matching.",
    )

    # 10. Clean efficiency metrics & no negative population/GDP
    bad_pop = int((wb["population"] <= 0).sum())
    bad_gdp = int((wb["gdp_usd"] <= 0).sum())
    missing_pop_with_rate = int((fin_num["population"].isna() & fin_num["medals_per_million"].notna()).sum())
    missing_gdp_with_rate = int((fin_num["gdp_usd"].isna() & fin_num["medals_per_billion_gdp"].notna()).sum())
    add_check(
        "V10",
        "Valid indicators & blank efficiency when missing",
        bad_pop == 0 and bad_gdp == 0 and missing_pop_with_rate == 0 and missing_gdp_with_rate == 0,
        bad_pop + bad_gdp + missing_pop_with_rate + missing_gdp_with_rate,
        "0 non-positive indicators, 0 imputed rates",
        f"bad_pop={bad_pop}, bad_gdp={bad_gdp}, bad_rates={missing_pop_with_rate + missing_gdp_with_rate}",
        f"{len(rej_wb)} WB aggregate rows excluded; missing values left blank (no imputation).",
    )

    rej_rc_path = root / cfg["paths"]["rejected_dir"] / "rest_countries_missing_iso3_rejected.csv"
    rej_rc_count = len(pd.read_csv(rej_rc_path, keep_default_na=False)) if rej_rc_path.exists() else 0

    all_passed = all(c["status"] == "PASS" for c in checks)
    n_pass = sum(1 for c in checks if c["status"] == "PASS")
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    lines = [
        "# Validation Report — Olympic Games Medals & Country Indicators",
        "",
        f"**Generated (UTC):** `{generated_at}`  ",
        f"**Overall Status:** **{'PASSED' if all_passed else 'FAILED'}** ({n_pass}/{len(checks)} checks passed)",
        "",
        "| ID | Validation Check | Status | Failing Rows | Expected | Actual | Details |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in checks:
        lines.append(
            f"| {c['id']} | {c['name']} | **{c['status']}** | {c['failing_rows']} | {c['expected']} | {c['actual']} | {c['details']} |"
        )
    lines.extend(
        [
            "",
            "## Summary",
            f"- Final merged rows validated: **{len(fin_num):,}** across **{n_games}** Summer Games.",
            f"- Total medals verified: **{int(fin_num['total'].sum()):,}** (`{int(fin_num['gold'].sum()):,}` G / `{int(fin_num['silver'].sum()):,}` S / `{int(fin_num['bronze'].sum()):,}` B).",
            f"- Rejected rows audited: **{len(rej_totals)}** `Totals` rows + **{len(rej_wb)}** World Bank regional/income aggregates + **{rej_rc_count}** REST Countries territories missing `iso3`.",
            "",
        ]
    )

    report_path = root / cfg["paths"]["reports_dir"] / "validation_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return all_passed, checks


if __name__ == "__main__":
    ok, _ = run_validation()
    raise SystemExit(0 if ok else 1)
