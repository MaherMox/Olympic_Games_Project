"""Data cleaning, standardization, mapping, and merging pipeline.

Reads ONLY from `data/raw` (read-only) and `data/interim/wikipedia/tables/`.
Never modifies or overwrites any file inside `data/raw`.

Outputs:
  - data/rejected/wikipedia_totals_rejected.csv
  - data/rejected/world_bank_aggregates_rejected.csv
  - data/interim/rest_countries_clean.csv
  - data/interim/world_bank_indicators_long.csv
  - data/interim/team_country_mapping.csv
  - data/interim/wikipedia_medals_clean.csv
  - data/final/olympic_medals_country_indicators.csv
  - logs/cleaning_changelog.csv
"""

from __future__ import annotations

from datetime import datetime, timezone
from difflib import get_close_matches, SequenceMatcher
from pathlib import Path
import glob
import json
import re
from typing import Any

import pandas as pd

from src.utils import load_config


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ChangeLogger:
    """Tracks every cleaning and transformation step for cleaning_changelog.csv."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self._step = 0

    def log(
        self,
        stage: str,
        dataset: str,
        action: str,
        rows_before: int | str,
        rows_after: int | str,
        details: str,
        before_example: str = "",
        after_example: str = "",
        column: str = "",
        rows_affected: int | str = "",
    ) -> None:
        self._step += 1
        delta: int | str = ""
        if isinstance(rows_before, int) and isinstance(rows_after, int):
            delta = rows_after - rows_before
        if rows_affected == "" and isinstance(delta, int):
            rows_affected = abs(delta)
        self.records.append(
            {
                "step_id": f"STEP_{self._step:02d}",
                "timestamp_utc": utc_now(),
                "stage": stage,
                "dataset": dataset,
                "action": action,
                "column": column,
                "rows_before": rows_before,
                "rows_after": rows_after,
                "rows_delta": delta,
                "rows_affected": rows_affected,
                "before_example": before_example,
                "after_example": after_example,
                "details": details,
            }
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.records).to_csv(path, index=False, encoding="utf-8")


# ---------------------------------------------------------------------------
# Manual reviewed mapping overrides for Olympic team names that do not match
# REST Countries by exact common/official name.
# Verified using fuzzy candidate review + domain rules:
#   - Great Britain -> GBR
#   - Ceylon -> LKA
#   - Cape Verde -> CPV
#   - Macedonia -> MKD
#   - Chinese Taipei / Formosa -> TWN (no World Bank data; documented)
#   - Soviet Union MUST NOT be mapped to Russia (no single current country)
#   - Other dissolved empires/unions and neutral/refugee teams stay unmapped
# ---------------------------------------------------------------------------
MANUAL_TEAM_OVERRIDES: dict[str, tuple[str, str, str]] = {
    # team_clean: (iso3, match_type, notes)
    "Great Britain": ("GBR", "manual_verified", "IOC name for United Kingdom"),
    "Ceylon": ("LKA", "manual_verified", "Historical name for Sri Lanka (1948)"),
    "Cape Verde": ("CPV", "manual_verified", "English name for Cabo Verde"),
    "Macedonia": ("MKD", "manual_verified", "Former name for North Macedonia"),
    "Virgin Islands": (
        "VIR",
        "manual_verified",
        "US Virgin Islands (1988 Games); override prevents wrong match to British Virgin Islands (VGB)",
    ),
    "Chinese Taipei": (
        "TWN",
        "manual_verified",
        "IOC designation for Taiwan; no World Bank indicator rows available",
    ),
    "Formosa": (
        "TWN",
        "manual_verified",
        "Historical name used for Taiwan in 1960; no World Bank indicator rows available",
    ),
    # Historic states / unions with no single current country successor
    "Soviet Union": (
        "",
        "unmapped_no_current_country",
        "Dissolved historic state (1952-1988); intentionally NOT mapped to Russia",
    ),
    "Unified Team": (
        "",
        "unmapped_no_current_country",
        "Combined team of former Soviet republics (1992)",
    ),
    "Russian Empire": (
        "",
        "unmapped_no_current_country",
        "Historic empire (1908-1912); no single modern equivalent",
    ),
    "Czechoslovakia": (
        "",
        "unmapped_no_current_country",
        "Dissolved into Czechia and Slovakia (1920-1992)",
    ),
    "Bohemia": (
        "",
        "unmapped_no_current_country",
        "Historic kingdom within Austria-Hungary (1900-1908)",
    ),
    "East Germany": (
        "",
        "unmapped_no_current_country",
        "Former German Democratic Republic (1968-1988)",
    ),
    "West Germany": (
        "",
        "unmapped_no_current_country",
        "Former Federal Republic of Germany prior to reunification (1968-1988)",
    ),
    "United Team of Germany": (
        "",
        "unmapped_no_current_country",
        "Joint East/West German team (1956-1964)",
    ),
    "Yugoslavia": (
        "",
        "unmapped_no_current_country",
        "Dissolved into multiple successor states (1924-1988)",
    ),
    "FR Yugoslavia": (
        "",
        "unmapped_no_current_country",
        "Federal Republic of Yugoslavia (1996-2000)",
    ),
    "Serbia and Montenegro": (
        "",
        "unmapped_no_current_country",
        "State union dissolved in 2006 (2004 Games)",
    ),
    "United Arab Republic": (
        "EGY",
        "manual_verified",
        "Political union of Egypt and Syria (1960 Games); mapped to EGY per team decision (union included Syria)",
    ),
    "Australasia": (
        "",
        "unmapped_no_current_country",
        "Combined team of Australia and New Zealand (1908-1912)",
    ),
    "British West Indies": (
        "",
        "unmapped_no_current_country",
        "Combined Caribbean territories (1960 Games)",
    ),
    "Netherlands Antilles": (
        "",
        "unmapped_no_current_country",
        "Dissolved territory of the Kingdom of the Netherlands (1988 Games)",
    ),
    # Non-country / neutral / refugee delegations
    "ROC": (
        "RUS",
        "manual_verified",
        "Russian Olympic Committee (2020 Games); Russian athletes under sanctions, mapped to RUS",
    ),
    "Mixed team": (
        "",
        "unmapped_non_country_team",
        "Early Olympics multinational mixed teams (1896-1904)",
    ),
    "Independent Olympic Participants": (
        "",
        "unmapped_non_country_team",
        "Neutral/independent athletes delegation (1992 Games)",
    ),
    "Independent Olympic Athletes": (
        "",
        "unmapped_non_country_team",
        "Neutral/independent athletes delegation (2016 Games)",
    ),
    "Individual Neutral Athletes": (
        "",
        "unmapped_non_country_team",
        "Neutral athletes delegation (2024 Games)",
    ),
    "Refugee Olympic Team": (
        "",
        "unmapped_non_country_team",
        "IOC Refugee Olympic Team (2024 Games)",
    ),
}


def find_latest_file(pattern: str) -> Path:
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No files matched pattern: {pattern}")
    return Path(matches[-1])


def clean_team_string(raw: str) -> tuple[str, bool, bool, str]:
    """Strip host (*), footnote symbols, and bracket annotations [A], [B], etc."""
    s = str(raw).strip()
    is_host = "*" in s
    footnotes = re.findall(r"\[[^\]]*\]", s)
    has_footnote = bool(footnotes) or ("‡" in s) or ("†" in s)
    cleaned = re.sub(r"\[[^\]]*\]", "", s)
    cleaned = cleaned.replace("*", "").replace("‡", "").replace("†", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, is_host, has_footnote, ";".join(footnotes)


def parse_medal_int(val: Any) -> int:
    """Convert medal count string to int safely (handles empty or footnote digits)."""
    s = str(val).strip()
    s = re.sub(r"\[[^\]]*\]", "", s).strip()
    if s == "":
        return 0
    return int(float(s))


def clean_rest_countries(root: Path, cfg: dict[str, Any], log: ChangeLogger) -> pd.DataFrame:
    """Step 3: Clean REST Countries with keep_default_na=False and fix Kosovo code."""
    rc_path = find_latest_file(str(root / cfg["paths"]["rest_countries_dir"] / "rest_countries_raw_*.csv"))
    rc = pd.read_csv(rc_path, keep_default_na=False, dtype=str)
    rows_before = len(rc)
    nam_rows = rc[rc["Country_Name"].str.lower() == "namibia"]
    nam_iso2 = nam_rows["Alpha_2_Code"].iloc[0] if not nam_rows.empty else "MISSING"
    log.log(
        "rest_countries",
        rc_path.name,
        "load_keep_default_na_false",
        rows_before,
        rows_before,
        "Loaded REST Countries with keep_default_na=False to preserve Namibia ISO2='NA'",
        before_example="Namibia Alpha_2_Code='NA' (parsed as NaN by default)",
        after_example=f"Namibia Alpha_2_Code='{nam_iso2}' (preserved as string)",
        column="Alpha_2_Code",
        rows_affected=int(len(nam_rows)),
    )

    # Verify Namibia ISO2 == 'NA'
    if nam_iso2 != "NA":
        raise ValueError(f"Expected Namibia Alpha_2_Code='NA', got '{nam_iso2}'")
    log.log(
        "rest_countries",
        "rest_countries_clean",
        "verify_namibia_na_code",
        rows_before,
        rows_before,
        f"Verified Namibia Alpha_2_Code preserved as '{nam_iso2}' (Alpha_3_Code='NAM')",
        before_example=f"Namibia Alpha_2_Code='{nam_iso2}' (check)",
        after_example=f"Namibia Alpha_2_Code='{nam_iso2}', Alpha_3_Code='NAM' (verified)",
        column="Alpha_2_Code",
        rows_affected=int(len(nam_rows)),
    )

    # Fix Kosovo ISO3 from UNK -> XKX
    kosovo_mask = (rc["Country_Name"].str.lower() == "kosovo") & (rc["Alpha_3_Code"] == "UNK")
    n_kosovo = int(kosovo_mask.sum())
    kosovo_before = (
        str(rc.loc[kosovo_mask, "Alpha_3_Code"].iloc[0]) if n_kosovo > 0 else "XKX"
    )
    if n_kosovo > 0:
        rc.loc[kosovo_mask, "Alpha_3_Code"] = "XKX"
    kosovo_after_rows = rc[rc["Country_Name"].str.lower() == "kosovo"]
    kosovo_after = (
        str(kosovo_after_rows["Alpha_3_Code"].iloc[0]) if not kosovo_after_rows.empty else "MISSING"
    )
    log.log(
        "rest_countries",
        "rest_countries_clean",
        "fix_kosovo_iso3_unk_to_xkx",
        rows_before,
        len(rc),
        f"Updated {n_kosovo} row(s): Kosovo Alpha_3_Code UNK -> XKX to align with World Bank",
        before_example=f"Kosovo Alpha_3_Code='{kosovo_before}'",
        after_example=f"Kosovo Alpha_3_Code='{kosovo_after}'",
        column="Alpha_3_Code",
        rows_affected=n_kosovo,
    )

    # Standardize column names
    rc_clean = rc.rename(
        columns={
            "Country_Name": "country_name_rc",
            "Official_Name": "official_name_rc",
            "Alpha_2_Code": "iso2",
            "Alpha_3_Code": "iso3",
            "IOC_Code": "ioc_code",
            "Region": "region_rc",
            "Subregion": "subregion_rc",
            "Capital": "capital_rc",
            "Flag": "flag",
        }
    ).copy()
    for col in rc_clean.columns:
        rc_clean[col] = rc_clean[col].astype(str).str.strip()

    # Isolate territories without ISO3 into data/rejected/
    missing_iso3_mask = rc_clean["iso3"] == ""
    rc_rejected = rc_clean[missing_iso3_mask].copy()
    rc_rejected["reject_reason"] = "missing_iso3_territory"
    rej_rc_path = root / cfg["paths"]["rejected_dir"] / "rest_countries_missing_iso3_rejected.csv"
    rej_rc_path.parent.mkdir(parents=True, exist_ok=True)
    rc_rejected.to_csv(rej_rc_path, index=False, encoding="utf-8")

    rc_valid = rc_clean[~missing_iso3_mask].copy()
    rej_names = ", ".join(rc_rejected["country_name_rc"].tolist()) if not rc_rejected.empty else "none"
    log.log(
        "rest_countries",
        "rest_countries_clean",
        "reject_missing_iso3_territories",
        len(rc_clean),
        len(rc_valid),
        f"Moved {len(rc_rejected)} territory row(s) with empty iso3 to data/rejected/rest_countries_missing_iso3_rejected.csv: {rej_names}",
        before_example=f"rejected: {rc_rejected['country_name_rc'].iloc[0]} (iso3='')" if not rc_rejected.empty else "none",
        after_example=f"kept: {rc_valid['country_name_rc'].iloc[0]} (iso3='{rc_valid['iso3'].iloc[0]}')" if not rc_valid.empty else "none",
        column="iso3",
        rows_affected=len(rc_rejected),
    )

    out_path = root / cfg["paths"]["interim_dir"] / "rest_countries_clean.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rc_valid.to_csv(out_path, index=False, encoding="utf-8")
    return rc_valid


def clean_world_bank(
    root: Path, cfg: dict[str, Any], log: ChangeLogger
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Step 2: Read WB bulk CSVs (skiprows=4), drop empty col & aggregates, melt to long."""
    ext_dir = root / cfg["paths"]["world_bank_extracted_dir"]
    wb_dir = root / cfg["paths"]["world_bank_dir"]

    def _latest_wb_csv(indicator_dir: Path, pattern: str) -> Path:
        matches = list(indicator_dir.rglob(pattern))
        if not matches:
            raise FileNotFoundError(f"No files matching {pattern} under {indicator_dir}")
        # Sort so timestamped refresh subfolders beat top-level baseline files, then by mtime
        return sorted(
            matches,
            key=lambda p: ("" if p.parent == indicator_dir else p.parent.name, p.stat().st_mtime, p.name),
        )[-1]

    pop_path = _latest_wb_csv(ext_dir / "SP.POP.TOTL", "API_SP.POP.TOTL*.csv")
    gdp_path = _latest_wb_csv(ext_dir / "NY.GDP.MKTP.CD", "API_NY.GDP.MKTP.CD*.csv")
    meta_path = find_latest_file(str(wb_dir / "world_bank_countries_metadata_raw_*.csv"))

    meta = pd.read_csv(meta_path, keep_default_na=False, dtype=str)
    meta["Region"] = meta["Region"].str.strip()
    meta["Income_Level"] = meta["Income_Level"].str.strip()
    agg_codes = set(meta.loc[meta["Region"] == "Aggregates", "Country_Code"].str.strip())

    def load_and_melt(path: Path, value_col: str, label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        df = pd.read_csv(path, skiprows=4, keep_default_na=False)
        rows_raw = len(df)

        # Drop trailing empty Unnamed columns
        unnamed_cols = [c for c in df.columns if str(c).startswith("Unnamed:")]
        raw_col_count = len(df.columns)
        df = df.drop(columns=unnamed_cols)
        log.log(
            "world_bank",
            label,
            "skiprows4_and_drop_unnamed_cols",
            rows_raw,
            len(df),
            f"Loaded {path.name} with skiprows=4; dropped trailing empty columns: {unnamed_cols}",
            before_example=f"{raw_col_count} cols (incl. {','.join(unnamed_cols)})" if unnamed_cols else f"{raw_col_count} cols",
            after_example=f"{len(df.columns)} cols (unnamed dropped)",
            column=",".join(unnamed_cols) if unnamed_cols else "none",
            rows_affected=rows_raw if unnamed_cols else 0,
        )

        # Identify regional/income aggregates
        code_series = df["Country Code"].astype(str).str.strip()
        is_agg = code_series.isin(agg_codes)
        rejected = df[is_agg][["Country Code", "Country Name", "Indicator Code"]].copy()
        rejected["source_indicator"] = label
        rejected["reject_reason"] = "regional_or_income_aggregate"
        countries_only = df[~is_agg].copy()
        first_agg = f"{rejected['Country Code'].iloc[0]} ({rejected['Country Name'].iloc[0]})" if not rejected.empty else "none"
        first_econ = f"{countries_only['Country Code'].iloc[0]} ({countries_only['Country Name'].iloc[0]})" if not countries_only.empty else "none"
        log.log(
            "world_bank",
            label,
            "remove_regional_aggregates",
            len(df),
            len(countries_only),
            f"Removed {len(rejected)} aggregate rows; kept {len(countries_only)} country/economy rows",
            before_example=f"rejected aggregate: {first_agg}",
            after_example=f"kept economy: {first_econ}",
            column="Country Code",
            rows_affected=len(rejected),
        )

        # Melt year columns (digits only)
        year_cols = [c for c in countries_only.columns if re.fullmatch(r"\d{4}", str(c).strip())]
        melted = countries_only.melt(
            id_vars=["Country Code", "Country Name"],
            value_vars=year_cols,
            var_name="year",
            value_name=value_col,
        )
        melted["iso3"] = melted["Country Code"].astype(str).str.strip()
        melted["country_name_wb"] = melted["Country Name"].astype(str).str.strip()
        parsed_wb_dt = pd.to_datetime(melted["year"].astype(str).str.strip(), format="%Y", errors="coerce", utc=True)
        invalid_wb_years = int(parsed_wb_dt.isna().sum())
        melted["year"] = melted["year"].astype(int)
        # Keep missing values as NaN (do NOT impute!)
        melted[value_col] = pd.to_numeric(melted[value_col].replace("", pd.NA), errors="coerce")
        melted = melted[["iso3", "country_name_wb", "year", value_col]]

        n_missing = int(melted[value_col].isna().sum())
        sample_row = melted.dropna(subset=[value_col]).iloc[0]
        log.log(
            "world_bank",
            label,
            "melt_wide_to_long",
            len(countries_only),
            len(melted),
            f"Melted {len(year_cols)} year columns ({year_cols[0]}-{year_cols[-1]}); "
            f"invalid_years_utc={invalid_wb_years}; {n_missing} missing values left empty (no imputation)",
            before_example=f"wide: {len(countries_only)} rows x {len(year_cols)} year cols",
            after_example=f"long: {sample_row['iso3']},{int(sample_row['year'])}={sample_row[value_col]:.0f}",
            column=f"year,{value_col}",
            rows_affected=len(melted),
        )
        return melted, rejected

    pop_long, pop_rej = load_and_melt(pop_path, "population", "WB_SP.POP.TOTL")
    gdp_long, gdp_rej = load_and_melt(gdp_path, "gdp_usd", "WB_NY.GDP.MKTP.CD")

    # Combine rejected aggregates
    wb_rejected = pd.concat([pop_rej, gdp_rej], ignore_index=True)
    rej_path = root / cfg["paths"]["rejected_dir"] / "world_bank_aggregates_rejected.csv"
    rej_path.parent.mkdir(parents=True, exist_ok=True)
    wb_rejected.to_csv(rej_path, index=False, encoding="utf-8")

    # Outer merge Population & GDP on (iso3, year) with strict 1:1 key validation
    wb_long = pd.merge(
        pop_long,
        gdp_long[["iso3", "year", "gdp_usd"]],
        on=["iso3", "year"],
        how="outer",
        validate="one_to_one",
    )
    # Fill country_name_wb from gdp_long if any row only existed there
    wb_name_map = dict(
        zip(
            pd.concat([pop_long, gdp_long])["iso3"],
            pd.concat([pop_long, gdp_long])["country_name_wb"],
        )
    )
    wb_long["country_name_wb"] = wb_long["iso3"].map(wb_name_map)
    wb_long = wb_long.sort_values(["iso3", "year"]).reset_index(drop=True)

    # Explicit documentation check: missing GDP left blank
    missing_gdp_total = int(wb_long["gdp_usd"].isna().sum())
    missing_gdp_2024 = int(wb_long.loc[wb_long["year"] == 2024, "gdp_usd"].isna().sum())
    missing_pop_total = int(wb_long["population"].isna().sum())
    wb_sample = wb_long[(wb_long["iso3"] == "EGY") & (wb_long["year"] == 2024)]
    if wb_sample.empty:
        wb_sample = wb_long.dropna(subset=["population", "gdp_usd"]).head(1)
    wsr = wb_sample.iloc[0]
    log.log(
        "world_bank",
        "world_bank_indicators_long",
        "merge_pop_and_gdp_preserve_missing",
        len(pop_long),
        len(wb_long),
        f"Merged population and GDP (1960-2025). Missing GDP total={missing_gdp_total} "
        f"(2024 missing={missing_gdp_2024}); missing pop={missing_pop_total}. All left blank.",
        before_example=f"pop_rows={len(pop_long)}, gdp_rows={len(gdp_long)}",
        after_example=f"{wsr['iso3']},{int(wsr['year'])}: pop={wsr['population']:.0f}, gdp={wsr['gdp_usd']:.0f}",
        column="population,gdp_usd",
        rows_affected=len(wb_long),
    )

    out_path = root / cfg["paths"]["interim_dir"] / "world_bank_indicators_long.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb_long.to_csv(out_path, index=False, encoding="utf-8")
    return wb_long, wb_rejected


def combine_and_clean_medals(
    root: Path, cfg: dict[str, Any], log: ChangeLogger
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Step 1: Unify NOC/Nation, strip * ‡ [A], reject Totals, combine 30 Games."""
    tables_dir = root / cfg["paths"]["wikipedia_tables_dir"]
    latest = {f.name[:4]: f for f in sorted(tables_dir.glob("*.csv"))}
    wiki_files = sorted(latest.values())
    expected_games = len(cfg["wikipedia"]["summer_olympics_years"])
    if len(wiki_files) != expected_games:
        raise ValueError(f"Expected {expected_games} Wikipedia medal tables, found {len(wiki_files)}")

    medal_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    raw_total_count = 0
    noc_files = 0
    nation_files = 0
    host_count = 0
    footnote_count = 0

    for fpath in wiki_files:
        df = pd.read_csv(fpath, keep_default_na=False, dtype=str)
        raw_total_count += len(df)
        if "NOC" in df.columns:
            team_col = "NOC"
            noc_files += 1
        elif "Nation" in df.columns:
            team_col = "Nation"
            nation_files += 1
        else:
            raise ValueError(f"Neither NOC nor Nation found in {fpath.name}: {df.columns.tolist()}")

        for _, row in df.iterrows():
            yr = int(row["Games_Year"])
            rank_raw = str(row["Rank"]).strip()
            team_raw = str(row[team_col]).strip()

            is_total = (
                team_raw.lower().startswith("total")
                or rank_raw.lower().startswith("total")
            )
            if is_total:
                rejected_rows.append(
                    {
                        "source_file": fpath.name,
                        "games_year": yr,
                        "source_team_col": team_col,
                        "rank_raw": rank_raw,
                        "team_raw": team_raw,
                        "gold_raw": str(row["Gold"]).strip(),
                        "silver_raw": str(row["Silver"]).strip(),
                        "bronze_raw": str(row["Bronze"]).strip(),
                        "total_raw": str(row["Total"]).strip(),
                        "reject_reason": "summary_totals_row",
                    }
                )
                continue

            team_clean, is_host, has_footnote, footnote_tags = clean_team_string(team_raw)
            if is_host:
                host_count += 1
            if has_footnote:
                footnote_count += 1

            medal_rows.append(
                {
                    "games_year": yr,
                    "rank_raw": rank_raw,
                    "source_team_col": team_col,
                    "team_raw": team_raw,
                    "team_clean": team_clean,
                    "is_host": is_host,
                    "has_footnote": has_footnote,
                    "footnote_tags": footnote_tags,
                    "gold": parse_medal_int(row["Gold"]),
                    "silver": parse_medal_int(row["Silver"]),
                    "bronze": parse_medal_int(row["Bronze"]),
                    "total": parse_medal_int(row["Total"]),
                }
            )

    medals_df = pd.DataFrame(medal_rows).sort_values(["games_year", "gold", "silver", "bronze"], ascending=[True, False, False, False]).reset_index(drop=True)
    rejected_df = pd.DataFrame(rejected_rows).sort_values("games_year").reset_index(drop=True)

    changed_teams = medals_df.loc[medals_df["team_raw"] != medals_df["team_clean"], ["team_raw", "team_clean"]]
    ex_raw = str(changed_teams["team_raw"].iloc[0]) if not changed_teams.empty else str(medals_df["team_raw"].iloc[0])
    ex_clean = str(changed_teams["team_clean"].iloc[0]) if not changed_teams.empty else str(medals_df["team_clean"].iloc[0])
    log.log(
        "wikipedia_medals",
        "30_summer_olympics_tables",
        "unify_noc_nation_and_strip_markers",
        raw_total_count,
        raw_total_count,
        f"Unified {noc_files} NOC tables and {nation_files} Nation tables into team_raw/team_clean; "
        f"flagged {host_count} host rows (*) and {footnote_count} footnote rows (‡/[A]/[B]/etc.)",
        before_example=ex_raw,
        after_example=ex_clean,
        column="NOC/Nation -> team_clean",
        rows_affected=int(len(changed_teams)),
    )
    rej_ex = (
        f"{int(rejected_df['games_year'].iloc[0])} {rejected_df['team_raw'].iloc[0]} (total={rejected_df['total_raw'].iloc[0]})"
        if not rejected_df.empty
        else "none"
    )
    kept_ex = f"{int(medals_df['games_year'].iloc[0])} {medals_df['team_clean'].iloc[0]} (total={int(medals_df['total'].iloc[0])})"
    log.log(
        "wikipedia_medals",
        "30_summer_olympics_tables",
        "reject_totals_rows",
        raw_total_count,
        len(medals_df),
        f"Moved {len(rejected_df)} summary Totals rows to data/rejected/wikipedia_totals_rejected.csv",
        before_example=f"rejected: {rej_ex}",
        after_example=f"kept: {kept_ex}",
        column="team_raw/rank_raw",
        rows_affected=len(rejected_df),
    )

    # Explicit year/date parsing check with format="%Y" in UTC
    parsed_games_dt = pd.to_datetime(medals_df["games_year"].astype(str), format="%Y", errors="coerce", utc=True)
    invalid_games_dates = int(parsed_games_dt.isna().sum())
    sample_dt = parsed_games_dt.dropna().iloc[0].strftime("%Y-%m-%dT%H:%M:%SZ")
    log.log(
        "wikipedia_medals",
        "wikipedia_medals_clean",
        "parse_games_year_format_Y_utc",
        len(medals_df),
        len(medals_df),
        f"Parsed games_year with explicit format='%Y' to UTC; invalid_dates={invalid_games_dates}",
        before_example=str(int(medals_df["games_year"].iloc[0])),
        after_example=sample_dt,
        column="games_year",
        rows_affected=len(medals_df) - invalid_games_dates,
    )

    # Explicit duplicate check on primary key (games_year, team_clean)
    before_dedup = len(medals_df)
    dup_mask = medals_df.duplicated(subset=["games_year", "team_clean"], keep="first")
    dup_count = int(dup_mask.sum())
    if dup_count > 0:
        dup_ex = f"{int(medals_df.loc[dup_mask, 'games_year'].iloc[0])} {medals_df.loc[dup_mask, 'team_clean'].iloc[0]}"
        medals_df = medals_df.drop_duplicates(subset=["games_year", "team_clean"], keep="first").reset_index(drop=True)
        after_ex = f"dropped {dup_count} exact duplicate key row(s)"
    else:
        dup_ex = "0 duplicate (games_year, team_clean) keys"
        after_ex = "all rows retained"
    log.log(
        "wikipedia_medals",
        "wikipedia_medals_clean",
        "deduplicate_medals_table",
        before_dedup,
        len(medals_df),
        f"Checked primary key (games_year, team_clean) for duplicates; duplicates_removed={dup_count}",
        before_example=dup_ex,
        after_example=after_ex,
        column="games_year,team_clean",
        rows_affected=dup_count,
    )

    # Verify medal arithmetic gold + silver + bronze == total
    bad_sum = medals_df[(medals_df["gold"] + medals_df["silver"] + medals_df["bronze"]) != medals_df["total"]]
    if not bad_sum.empty:
        raise ValueError(f"Found {len(bad_sum)} rows where gold+silver+bronze != total")
    r0 = medals_df.iloc[0]
    log.log(
        "wikipedia_medals",
        "wikipedia_medals_clean",
        "verify_medal_sums",
        len(medals_df),
        len(medals_df),
        "Verified gold + silver + bronze == total for 100% of team rows across all 30 Games",
        before_example=f"{int(r0['games_year'])} {r0['team_clean']}: {int(r0['gold'])}+{int(r0['silver'])}+{int(r0['bronze'])}",
        after_example=f"total={int(r0['total'])} (verified)",
        column="gold,silver,bronze,total",
        rows_affected=len(medals_df),
    )

    rej_path = root / cfg["paths"]["rejected_dir"] / "wikipedia_totals_rejected.csv"
    rej_path.parent.mkdir(parents=True, exist_ok=True)
    rejected_df.to_csv(rej_path, index=False, encoding="utf-8")
    return medals_df, rejected_df


def build_team_mapping(
    medals_df: pd.DataFrame,
    rc_clean: pd.DataFrame,
    root: Path,
    cfg: dict[str, Any],
    log: ChangeLogger,
) -> pd.DataFrame:
    """Step 4: Build exact + fuzzy-assisted + manually verified team-to-ISO3 mapping."""
    rc_by_name: dict[str, str] = {}
    rc_name_by_iso3: dict[str, str] = {}
    for _, r in rc_clean.iterrows():
        iso3 = r["iso3"]
        rc_name_by_iso3[iso3] = r["country_name_rc"]
        if r["country_name_rc"]:
            rc_by_name[r["country_name_rc"].lower()] = iso3
        if r["official_name_rc"]:
            rc_by_name[r["official_name_rc"].lower()] = iso3

    all_rc_names = sorted({r["country_name_rc"] for _, r in rc_clean.iterrows() if r["country_name_rc"]})

    # Collect stats per unique team_clean
    team_stats = (
        medals_df.groupby("team_clean", as_index=False)
        .agg(
            first_year=("games_year", "min"),
            last_year=("games_year", "max"),
            games_count=("games_year", "nunique"),
            total_medals=("total", "sum"),
        )
        .sort_values("team_clean")
    )

    fuzzy_cutoff = float(cfg.get("matching", {}).get("fuzzy_cutoff", 0.35))
    mapping_rows: list[dict[str, Any]] = []
    for _, row in team_stats.iterrows():
        team = row["team_clean"]
        key = team.lower()

        # Manual overrides take priority over exact name matching
        if team in MANUAL_TEAM_OVERRIDES:
            close = get_close_matches(team, all_rc_names, n=1, cutoff=fuzzy_cutoff)
            top_cand = close[0] if close else ""
            score = round(SequenceMatcher(None, key, top_cand.lower()).ratio(), 3) if top_cand else 0.0
            iso3, match_type, notes = MANUAL_TEAM_OVERRIDES[team]
            mapping_rows.append(
                {
                    "team_clean": team,
                    "first_year": int(row["first_year"]),
                    "last_year": int(row["last_year"]),
                    "games_count": int(row["games_count"]),
                    "total_medals": int(row["total_medals"]),
                    "fuzzy_top_candidate": top_cand,
                    "fuzzy_score": score,
                    "iso3": iso3,
                    "matched_country_name": rc_name_by_iso3.get(iso3, "") if iso3 else "",
                    "match_type": match_type,
                    "notes": notes,
                }
            )
            continue

        if key in rc_by_name:
            iso3 = rc_by_name[key]
            mapping_rows.append(
                {
                    "team_clean": team,
                    "first_year": int(row["first_year"]),
                    "last_year": int(row["last_year"]),
                    "games_count": int(row["games_count"]),
                    "total_medals": int(row["total_medals"]),
                    "fuzzy_top_candidate": rc_name_by_iso3.get(iso3, ""),
                    "fuzzy_score": 1.0,
                    "iso3": iso3,
                    "matched_country_name": rc_name_by_iso3.get(iso3, ""),
                    "match_type": "exact_name",
                    "notes": "Exact match to REST Countries common/official name",
                }
            )
            continue

        # Fuzzy match suggestion is recorded strictly for manual review (never auto-applied)
        close = get_close_matches(team, all_rc_names, n=1, cutoff=fuzzy_cutoff)
        top_cand = close[0] if close else ""
        score = round(SequenceMatcher(None, key, top_cand.lower()).ratio(), 3) if top_cand else 0.0

        mapping_rows.append(
            {
                "team_clean": team,
                "first_year": int(row["first_year"]),
                "last_year": int(row["last_year"]),
                "games_count": int(row["games_count"]),
                "total_medals": int(row["total_medals"]),
                "fuzzy_top_candidate": top_cand,
                "fuzzy_score": score,
                "iso3": "",
                "matched_country_name": "",
                "match_type": "unmapped_needs_review",
                "notes": "No exact match and no manual override defined; review fuzzy suggestion manually",
            }
        )

    mapping_df = pd.DataFrame(mapping_rows)
    out_path = root / cfg["paths"]["interim_dir"] / "team_country_mapping.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mapping_df.to_csv(out_path, index=False, encoding="utf-8")

    counts = mapping_df["match_type"].value_counts().to_dict()
    man_rows = mapping_df[mapping_df["match_type"] == "manual_verified"]
    mr = man_rows.iloc[0] if not man_rows.empty else mapping_df.iloc[0]
    n_mapped_teams = int((mapping_df["iso3"].astype(str).str.strip() != "").sum())
    log.log(
        "team_mapping",
        "team_country_mapping.csv",
        "exact_fuzzy_and_manual_mapping",
        len(mapping_df),
        len(mapping_df),
        f"Mapped {len(mapping_df)} unique teams: {json.dumps(counts)}",
        before_example=str(mr["team_clean"]),
        after_example=f"{mr['iso3']} ({mr['match_type']})",
        column="iso3,match_type",
        rows_affected=n_mapped_teams,
    )
    return mapping_df


def merge_all(
    medals_df: pd.DataFrame,
    mapping_df: pd.DataFrame,
    rc_clean: pd.DataFrame,
    wb_long: pd.DataFrame,
    root: Path,
    cfg: dict[str, Any],
    log: ChangeLogger,
) -> pd.DataFrame:
    """Step 6: Merge medals + mapping + REST Countries + World Bank on (iso3, year)."""
    # Attach ISO3 and match_type to medals
    medals_mapped = pd.merge(
        medals_df,
        mapping_df[["team_clean", "iso3", "match_type"]],
        on="team_clean",
        how="left",
        validate="many_to_one",
    )
    medals_mapped["iso3"] = medals_mapped["iso3"].fillna("")

    n_mapped_rows = int((medals_mapped["iso3"] != "").sum())
    n_unmapped_rows = int((medals_mapped["iso3"] == "").sum())
    mr_ex = medals_mapped[medals_mapped["iso3"] != ""].iloc[0]
    log.log(
        "merge",
        "wikipedia_medals_clean",
        "attach_iso3_mapping",
        len(medals_df),
        len(medals_mapped),
        f"Attached ISO3 codes: {n_mapped_rows} rows mapped, {n_unmapped_rows} rows unmapped (historic/neutral)",
        before_example=f"{int(mr_ex['games_year'])} {mr_ex['team_clean']} (no iso3)",
        after_example=f"{int(mr_ex['games_year'])} {mr_ex['team_clean']} -> {mr_ex['iso3']}",
        column="iso3,match_type",
        rows_affected=n_mapped_rows,
    )

    medals_clean_path = root / cfg["paths"]["interim_dir"] / "wikipedia_medals_clean.csv"
    medals_mapped.to_csv(medals_clean_path, index=False, encoding="utf-8")

    # Join REST Countries metadata on iso3 (rejected empty-iso3 territories already isolated)
    rc_join = rc_clean[
        ["iso3", "iso2", "country_name_rc", "region_rc", "subregion_rc", "capital_rc"]
    ].copy()
    rc_join = rc_join[rc_join["iso3"].str.strip() != ""].drop_duplicates(subset=["iso3"])
    merged_rc = pd.merge(medals_mapped, rc_join, on="iso3", how="left", validate="many_to_one")
    rc_ex = merged_rc[merged_rc["country_name_rc"].notna()].iloc[0]
    n_rc_matched = int(merged_rc["country_name_rc"].notna().sum())
    log.log(
        "merge",
        "medals_plus_rest_countries",
        "left_join_on_iso3",
        len(medals_mapped),
        len(merged_rc),
        f"Left joined REST Countries metadata on iso3; matched={n_rc_matched}, "
        f"unmatched={int(merged_rc['country_name_rc'].isna().sum())}",
        before_example=f"iso3={rc_ex['iso3']} (no metadata)",
        after_example=f"iso3={rc_ex['iso3']} -> {rc_ex['country_name_rc']} ({rc_ex['region_rc']})",
        column="iso2,country_name_rc,region_rc,subregion_rc,capital_rc",
        rows_affected=n_rc_matched,
    )

    # Join World Bank indicators on (iso3, games_year == year)
    wb_join = wb_long.rename(columns={"year": "games_year"})[
        ["iso3", "games_year", "country_name_wb", "population", "gdp_usd"]
    ]
    final_df = pd.merge(merged_rc, wb_join, on=["iso3", "games_year"], how="left", validate="many_to_one")

    # Add convenient indicator availability status flag
    def indicator_status(r: pd.Series) -> str:
        if r["iso3"] == "":
            return "unmapped_team"
        if r["games_year"] < 1960:
            return "pre_1960_no_wb_coverage"
        has_pop = pd.notna(r["population"])
        has_gdp = pd.notna(r["gdp_usd"])
        if has_pop and has_gdp:
            return "complete"
        if has_pop and not has_gdp:
            return "missing_gdp_only"
        if not has_pop and has_gdp:
            return "missing_pop_only"
        return "missing_both_wb"

    final_df["wb_match_status"] = final_df.apply(indicator_status, axis=1)
    # Efficiency metrics (left empty/NaN when population or GDP is missing or <= 0)
    pop_valid = final_df["population"].where(final_df["population"] > 0)
    gdp_valid = final_df["gdp_usd"].where(final_df["gdp_usd"] > 0)
    final_df["medals_per_million"] = final_df["total"] / (pop_valid / 1_000_000)
    final_df["medals_per_billion_gdp"] = final_df["total"] / (gdp_valid / 1_000_000_000)
    # Reorder columns nicely
    col_order = [
        "games_year",
        "rank_raw",
        "source_team_col",
        "team_raw",
        "team_clean",
        "is_host",
        "has_footnote",
        "footnote_tags",
        "gold",
        "silver",
        "bronze",
        "total",
        "iso3",
        "iso2",
        "match_type",
        "country_name_rc",
        "region_rc",
        "subregion_rc",
        "capital_rc",
        "country_name_wb",
        "population",
        "gdp_usd",
        "medals_per_million",
        "medals_per_billion_gdp",
        "wb_match_status",
    ]
    final_df = final_df[col_order].sort_values(
        ["games_year", "gold", "silver", "bronze"], ascending=[True, False, False, False]
    ).reset_index(drop=True)

    wb_counts = final_df["wb_match_status"].value_counts().to_dict()
    wb_ex_df = final_df[(final_df["iso3"] == "EGY") & (final_df["games_year"] == 2024)]
    if wb_ex_df.empty:
        wb_ex_df = final_df[final_df["wb_match_status"] == "complete"].head(1)
    wr = wb_ex_df.iloc[0]
    n_wb_matched = int((final_df["population"].notna() | final_df["gdp_usd"].notna()).sum())
    log.log(
        "merge",
        "olympic_medals_country_indicators",
        "left_join_world_bank_on_iso3_year",
        len(merged_rc),
        len(final_df),
        f"Left joined World Bank on (iso3, games_year). Status breakdown: {json.dumps(wb_counts)}. "
        f"Missing GDP left blank (no imputation).",
        before_example=f"{wr['iso3']} {int(wr['games_year'])} (medals={int(wr['total'])})",
        after_example=f"pop={wr['population']:.0f}, gdp={wr['gdp_usd']:.0f}, status={wr['wb_match_status']}",
        column="population,gdp_usd,wb_match_status",
        rows_affected=n_wb_matched,
    )

    out_path = root / cfg["paths"]["final_dir"] / "olympic_medals_country_indicators.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(out_path, index=False, encoding="utf-8")
    return final_df


def run_cleaning() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root)
    log = ChangeLogger()

    print("=== Starting Cleaning & Merging Pipeline (read-only on data/raw) ===")
    medals_df, rejected_totals = combine_and_clean_medals(root, cfg, log)
    wb_long, wb_rejected = clean_world_bank(root, cfg, log)
    rc_clean = clean_rest_countries(root, cfg, log)
    mapping_df = build_team_mapping(medals_df, rc_clean, root, cfg, log)
    final_df = merge_all(medals_df, mapping_df, rc_clean, wb_long, root, cfg, log)

    changelog_path = root / cfg["paths"]["reports_dir"] / "cleaning_changelog.csv"
    log.save(changelog_path)

    print("\n=== Cleaning Summary ===")
    print(f"Medals clean rows:            {len(medals_df)}")
    print(f"Rejected Totals rows:         {len(rejected_totals)}")
    print(f"Rejected WB aggregate rows:   {len(wb_rejected)}")
    print(f"REST Countries clean rows:    {len(rc_clean)}")
    print(f"WB long indicator rows:       {len(wb_long)}")
    print(f"Unique teams mapped:          {len(mapping_df)}")
    print("Team mapping breakdown:      ", mapping_df["match_type"].value_counts().to_dict())
    print(f"Final merged rows:            {len(final_df)}")
    print("Final WB match status:       ", final_df["wb_match_status"].value_counts().to_dict())
    print(f"Changelog saved to:           {changelog_path}")


if __name__ == "__main__":
    run_cleaning()
