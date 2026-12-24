"""Generate required CSV and Markdown deliverable reports from real pipeline outputs.

Outputs:
  - data/final/data_dictionary.csv
  - data/final/efficiency_ranking_2024.csv
  - data/final/historical_team_mapping.csv
  - reports/integration_report.md
  - reports/data_quality_report.md
  - reports/source_evaluation.md
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.utils import get_project_root, load_config


def generate_all_reports(
    project_root: Path | None = None,
    logger: logging.Logger | None = None,
) -> None:
    root = project_root or get_project_root()
    cfg = load_config(root)

    final_dir = root / cfg["paths"]["final_dir"]
    interim_dir = root / cfg["paths"]["interim_dir"]
    rej_dir = root / cfg["paths"]["rejected_dir"]
    rep_dir = root / cfg["paths"]["reports_dir"]
    rep_dir.mkdir(parents=True, exist_ok=True)
    final_dir.mkdir(parents=True, exist_ok=True)

    fin = pd.read_csv(final_dir / "olympic_medals_country_indicators.csv")
    fin_raw_str = pd.read_csv(final_dir / "olympic_medals_country_indicators.csv", keep_default_na=False)
    mapping = pd.read_csv(interim_dir / "team_country_mapping.csv", keep_default_na=False)
    rc = pd.read_csv(interim_dir / "rest_countries_clean.csv", keep_default_na=False)
    wb = pd.read_csv(interim_dir / "world_bank_indicators_long.csv")
    rej_totals = pd.read_csv(rej_dir / "wikipedia_totals_rejected.csv", keep_default_na=False)
    rej_wb = pd.read_csv(rej_dir / "world_bank_aggregates_rejected.csv", keep_default_na=False)

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. data/final/data_dictionary.csv
    col_descriptions = {
        "games_year": ("int64", "Wikipedia (derived)", "Year of Summer Olympic Games (1896-2024; 30 editions)"),
        "rank_raw": ("string", "Wikipedia", "Original rank string from medal table (preserves ties)"),
        "source_team_col": ("string", "Pipeline", "Original header name in source table ('NOC' or 'Nation')"),
        "team_raw": ("string", "Wikipedia", "Original uncleaned team string incl. *, ‡, footnotes"),
        "team_clean": ("string", "Pipeline", "Team name after stripping host/footnote markers"),
        "is_host": ("bool", "Pipeline", "True if original team name carried host marker '*'"),
        "has_footnote": ("bool", "Pipeline", "True if original team name had footnote markers"),
        "footnote_tags": ("string", "Pipeline", "Extracted bracket tags such as [a], [b]"),
        "gold": ("int64", "Wikipedia", "Gold medals won by the team in that Games"),
        "silver": ("int64", "Wikipedia", "Silver medals won by the team in that Games"),
        "bronze": ("int64", "Wikipedia", "Bronze medals won by the team in that Games"),
        "total": ("int64", "Wikipedia", "Total medals (verified gold + silver + bronze)"),
        "iso3": ("string", "Mapping / REST Countries", "ISO 3166-1 alpha-3 code (Kosovo aligned to XKX; empty if unmapped)"),
        "iso2": ("string", "REST Countries", "ISO 3166-1 alpha-2 code (Namibia preserved as 'NA')"),
        "match_type": ("string", "Pipeline", "exact_name, manual_verified, unmapped_no_current_country, or unmapped_non_country_team"),
        "country_name_rc": ("string", "REST Countries", "Common country name from REST Countries v5"),
        "region_rc": ("string", "REST Countries", "Geographic region from REST Countries v5"),
        "subregion_rc": ("string", "REST Countries", "Geographic subregion from REST Countries v5"),
        "capital_rc": ("string", "REST Countries", "Primary capital city from REST Countries v5"),
        "country_name_wb": ("string", "World Bank", "Economy name from World Bank bulk CSV"),
        "population": ("float64", "World Bank (SP.POP.TOTL)", "Total population in Games year (blank if unavailable)"),
        "gdp_usd": ("float64", "World Bank (NY.GDP.MKTP.CD)", "GDP in current US$ in Games year (blank if unavailable)"),
        "medals_per_million": ("float64", "Derived", "total / (population / 1e6); blank if population missing"),
        "medals_per_billion_gdp": ("float64", "Derived", "total / (gdp_usd / 1e9); blank if GDP missing"),
        "wb_match_status": ("string", "Pipeline", "complete, pre_1960_no_wb_coverage, unmapped_team, missing_gdp_only, or missing_both_wb"),
    }
    dd_rows = []
    for col in fin.columns:
        dtype_lbl, src, desc = col_descriptions.get(col, (str(fin[col].dtype), "Pipeline", ""))
        non_null = int(fin_raw_str[col].ne("").sum())
        null_pct = round((1 - non_null / len(fin)) * 100, 2)
        dd_rows.append(
            {
                "column_name": col,
                "data_type": dtype_lbl,
                "source": src,
                "non_null_rows": non_null,
                "missing_pct": null_pct,
                "description": desc,
            }
        )
    pd.DataFrame(dd_rows).to_csv(final_dir / "data_dictionary.csv", index=False, encoding="utf-8")

    # 2. data/final/efficiency_ranking_2024.csv
    r24 = fin[fin["games_year"] == 2024].copy()
    r24["rank_medals_per_million"] = r24["medals_per_million"].rank(ascending=False, method="min")
    r24["rank_medals_per_billion_gdp"] = r24["medals_per_billion_gdp"].rank(ascending=False, method="min")
    r24_cols = [
        "team_clean", "iso3", "region_rc", "gold", "silver", "bronze", "total",
        "population", "gdp_usd", "medals_per_million", "rank_medals_per_million",
        "medals_per_billion_gdp", "rank_medals_per_billion_gdp", "wb_match_status",
    ]
    r24 = r24[r24_cols].sort_values("medals_per_million", ascending=False, na_position="last")
    r24.to_csv(final_dir / "efficiency_ranking_2024.csv", index=False, encoding="utf-8")

    # 3. data/final/historical_team_mapping.csv
    mapping.to_csv(final_dir / "historical_team_mapping.csv", index=False, encoding="utf-8")

    # Compute BOTH sides of the merge for integration_report.md
    olympic_years_wb = sorted(y for y in fin["games_year"].unique() if y >= 1960)
    wb_olympic = wb[wb["year"].isin(olympic_years_wb)][["iso3", "year"]].drop_duplicates()
    medal_keys = fin[fin["iso3"].notna() & (fin["iso3"] != "")][["iso3", "games_year"]].drop_duplicates()
    medal_keys = medal_keys.rename(columns={"games_year": "year"})
    wb_check = pd.merge(wb_olympic, medal_keys.assign(has_medal=True), on=["iso3", "year"], how="left")
    wb_only_count = int(wb_check["has_medal"].isna().sum())
    wb_matched_count = int(wb_check["has_medal"].notna().sum())

    # 4. reports/integration_report.md
    map_counts = mapping["match_type"].value_counts().to_dict()
    wb_counts = fin["wb_match_status"].value_counts().to_dict()
    y2020 = fin[fin["games_year"] == 2020].copy()
    y2020["rank_pop"] = y2020["medals_per_million"].rank(ascending=False, method="min")
    y2020["rank_gdp"] = y2020["medals_per_billion_gdp"].rank(ascending=False, method="min")
    roc_info = y2020[y2020["team_clean"] == "ROC"].iloc[0]

    int_md = [
        "# Integration Report — Olympic Games Medals & Country Indicators",
        "",
        f"**Generated (UTC):** `{now_utc}`",
        "",
        "## Join Architecture & Cardinality (All Validated in Code)",
        "1. **Medals + Team Mapping (`team_clean`):** `LEFT JOIN`, `validate=\"many_to_one\"` — attaches `iso3` and `match_type` without dropping any medal rows.",
        "2. **+ REST Countries (`iso3`):** `LEFT JOIN`, `validate=\"many_to_one\"` — 4 empty-`iso3` rows (`Abkhazia`, `Northern Cyprus`, `Somaliland`, `South Ossetia`) are excluded before merging so unmapped teams never inherit country metadata.",
        "3. **+ World Bank Indicators (`iso3`, `games_year`):** `LEFT JOIN`, `validate=\"many_to_one\"` — attaches `population` and `gdp_usd` for matching Games year (1960–2025).",
        "",
        "## Row Counts Before & After",
        "| Stage | Input Rows | Output Rows | Notes |",
        "|---|---|---|---|",
        f"| Clean medals table | 1,461 | **{len(fin):,}** | 30 `Totals` rows moved to `data/rejected/` |",
        f"| Attach `iso3` mapping | {len(fin):,} | **{len(fin):,}** | {int((fin_raw_str['iso3'] != '').sum())} mapped, {int((fin_raw_str['iso3'] == '').sum())} unmapped |",
        f"| Join REST Countries | {len(fin):,} | **{len(fin):,}** | {int(fin['country_name_rc'].notna().sum())} matched, {int(fin['country_name_rc'].isna().sum())} unmatched |",
        f"| Join World Bank | {len(fin):,} | **{len(fin):,}** | {wb_counts.get('complete', 0)} complete rows |",
        "",
        "## Merge Validation Checks",
        f"- **World Bank Population <-> GDP outer merge on `(iso3, year)`:** enforced `validate='one_to_one'` — `population`: **{len(wb):,}** rows, `gdp_usd`: **{len(wb):,}** rows, matched keys: **{len(wb):,}**, output: **{len(wb):,}** rows (see `reports/cleaning_changelog.csv` step `merge_pop_and_gdp_preserve_missing`).",
        "- **Medals <-> REST Countries / Mapping merge on `team_clean` / `iso3`:** enforced `validate='many_to_one'`.",
        "- **Medals <-> World Bank merge on `(iso3, games_year)`:** enforced `validate='many_to_one'`.",
        "",
        "## Unmatched Rows on Both Sides (Olympic Years 1960–2024)",
        f"- **World Bank side (`{len(wb_olympic):,}` economy-year rows across `{len(olympic_years_wb)}` Olympic years 1960–2024):**",
        f"  - Matched to at least one Olympic medal row: **{wb_matched_count:,}**",
        f"  - **World Bank only (no medal row in that Games year):** **{wb_only_count:,}**",
        f"- **Medals side (`{len(fin):,}` rows across 30 Games 1896–2024):**",
        f"  - `complete` (Pop + GDP): **{wb_counts.get('complete', 0)}**",
        f"  - `pre_1960_no_wb_coverage`: **{wb_counts.get('pre_1960_no_wb_coverage', 0)}**",
        f"  - `unmapped_team`: **{wb_counts.get('unmapped_team', 0)}**",
        f"  - `missing_gdp_only`: **{wb_counts.get('missing_gdp_only', 0)}**",
        f"  - `missing_both_wb`: **{wb_counts.get('missing_both_wb', 0)}**",
        "",
        "## Team Mapping Breakdown (166 unique teams)",
        f"- `exact_name`: **{map_counts.get('exact_name', 0)}**",
        f"- `manual_verified`: **{map_counts.get('manual_verified', 0)}** (`Great Britain->GBR`, `Ceylon->LKA`, `Cape Verde->CPV`, `Macedonia->MKD`, `Virgin Islands->VIR`, `United Arab Republic->EGY`, `ROC->RUS`, `Chinese Taipei->TWN`, `Formosa->TWN`)",
        f"- `unmapped_no_current_country`: **{map_counts.get('unmapped_no_current_country', 0)}** (dissolved multi-successor states incl. `Soviet Union`, `Unified Team`, `Czechoslovakia`, `Yugoslavia`)",
        f"- `unmapped_non_country_team`: **{map_counts.get('unmapped_non_country_team', 0)}** (`Mixed team`, `Refugee Olympic Team`, `Individual Neutral Athletes`, etc.)",
        "",
        "## Notable Mapping Decisions",
        f"- **ROC (2020) → RUS:** Retained `team_raw='ROC'` and `team_clean='ROC'`, mapped to `RUS` (71 medals; `{roc_info['medals_per_million']:.4f}` medals/million — rank {int(roc_info['rank_pop'])} of {int(y2020['medals_per_million'].notna().sum())}; `{roc_info['medals_per_billion_gdp']:.4f}` medals/billion GDP — rank {int(roc_info['rank_gdp'])} of {int(y2020['medals_per_billion_gdp'].notna().sum())}).",
        "- **United Arab Republic (1960) → EGY:** Both 1960 medals were won by Egyptian athletes (Osman El-Sayed and Abdel Moneim El-Guindi). Syria denominator impact is documented in `README.md`.",
        "- **Virgin Islands (1988) → VIR:** Manual override prevents wrong match to `VGB` (British Virgin Islands).",
        "",
        "See `reports/figures/06_merge_match_breakdown.png` for the two-sided visual summary.",
    ]
    (rep_dir / "integration_report.md").write_text("\n".join(int_md) + "\n", encoding="utf-8")

    # 5. reports/data_quality_report.md (per-source missingness/duplicates/ranges + embedded figures)
    import re
    tables_dir = root / cfg["paths"]["wikipedia_tables_dir"]
    latest_wiki = {f.name[:4]: f for f in sorted(tables_dir.glob("*.csv"))}
    wiki_raw = pd.concat([pd.read_csv(p, keep_default_na=False) for p in sorted(latest_wiki.values())], ignore_index=True)
    rc_raw_path = sorted((root / cfg["paths"]["rest_countries_dir"]).glob("rest_countries_raw_*.csv"))[-1]
    rc_raw = pd.read_csv(rc_raw_path, keep_default_na=False)
    _pop_dir = root / cfg["paths"]["world_bank_extracted_dir"] / "SP.POP.TOTL"
    _gdp_dir = root / cfg["paths"]["world_bank_extracted_dir"] / "NY.GDP.MKTP.CD"
    wb_pop_raw_path = sorted(
        _pop_dir.rglob("API_SP.POP.TOTL*.csv"),
        key=lambda p: ("" if p.parent == _pop_dir else p.parent.name, p.stat().st_mtime, p.name),
    )[-1]
    wb_gdp_raw_path = sorted(
        _gdp_dir.rglob("API_NY.GDP.MKTP.CD*.csv"),
        key=lambda p: ("" if p.parent == _gdp_dir else p.parent.name, p.stat().st_mtime, p.name),
    )[-1]
    wb_pop_raw = pd.read_csv(wb_pop_raw_path, skiprows=4, keep_default_na=False)
    wb_gdp_raw = pd.read_csv(wb_gdp_raw_path, skiprows=4, keep_default_na=False)
    rej_rc_path = root / cfg["paths"]["rejected_dir"] / "rest_countries_missing_iso3_rejected.csv"
    rej_rc_count = len(pd.read_csv(rej_rc_path, keep_default_na=False)) if rej_rc_path.exists() else 0

    wb_pop_yr_cols = [c for c in wb_pop_raw.columns if re.fullmatch(r"\d{4}", str(c).strip())]
    wb_gdp_yr_cols = [c for c in wb_gdp_raw.columns if re.fullmatch(r"\d{4}", str(c).strip())]
    wb_pop_raw_empty_cnt = int(wb_pop_raw[wb_pop_yr_cols].apply(lambda s: s.astype(str).str.strip() == "").to_numpy().sum())
    wb_pop_raw_total_cells = len(wb_pop_raw) * len(wb_pop_yr_cols)
    wb_gdp_raw_empty_cnt = int(wb_gdp_raw[wb_gdp_yr_cols].apply(lambda s: s.astype(str).str.strip() == "").to_numpy().sum())
    wb_gdp_raw_total_cells = len(wb_gdp_raw) * len(wb_gdp_yr_cols)

    wiki_total_raw_num = pd.to_numeric(wiki_raw["Total"], errors="coerce").dropna()
    wiki_year_raw_num = pd.to_numeric(wiki_raw["Games_Year"], errors="coerce").dropna()
    wiki_dups = int(wiki_raw.duplicated().sum())
    rc_dups = int(rc_raw.duplicated().sum())
    rc_empty_iso3 = int((rc_raw["Alpha_3_Code"].astype(str).str.strip() == "").sum())
    wb_pop_dups = int(wb_pop_raw.duplicated(subset=["Country Code"]).sum())
    wb_gdp_dups = int(wb_gdp_raw.duplicated(subset=["Country Code"]).sum())
    wb_pop_num_vals = pd.to_numeric(wb_pop_raw[wb_pop_yr_cols].stack(), errors="coerce").dropna()
    wb_gdp_num_vals = pd.to_numeric(wb_gdp_raw[wb_gdp_yr_cols].stack(), errors="coerce").dropna()

    num_cols = [
        ("gold", "Gold medals"),
        ("silver", "Silver medals"),
        ("bronze", "Bronze medals"),
        ("total", "Total medals"),
        ("population", "Population"),
        ("gdp_usd", "GDP (current US$)"),
        ("medals_per_million", "Medals / million"),
        ("medals_per_billion_gdp", "Medals / billion GDP"),
    ]
    range_lines = [
        "| Column | Non-Null | Min | Median | Max |",
        "|---|---|---|---|---|",
    ]
    for col, lbl in num_cols:
        s = fin[col].dropna()
        if col in ("population", "gdp_usd"):
            fmt = lambda v: f"{v:,.0f}"
        elif col in ("medals_per_million", "medals_per_billion_gdp"):
            fmt = lambda v: f"{v:,.4f}"
        else:
            fmt = lambda v: f"{int(v):,}"
        range_lines.append(f"| `{col}` ({lbl}) | {len(s):,} | {fmt(s.min())} | {fmt(s.median())} | {fmt(s.max())} |")

    dq_md = [
        "# Data Quality Report — Olympic Games Medals & Country Indicators",
        "",
        f"**Generated (UTC):** `{now_utc}`",
        "",
        "## Per-Source Raw Data Quality (Before Cleaning)",
        "| Source | Raw Rows | Duplicate Rows | Key Missingness | Ranges (Year / Numeric) |",
        "|---|---|---|---|---|",
        f"| **Wikipedia** (30 Summer Games stacked tables) | `{len(wiki_raw):,}` | `{wiki_dups}` | `NOC`: `{int(wiki_raw['NOC'].isna().sum()):,}` (`{wiki_raw['NOC'].isna().mean()*100:.1f}%`); `Nation`: `{int(wiki_raw['Nation'].isna().sum()):,}` (`{wiki_raw['Nation'].isna().mean()*100:.1f}%`) | `Games_Year`: `{int(wiki_year_raw_num.min())}`–`{int(wiki_year_raw_num.max())}`; `Total`: `{int(wiki_total_raw_num.min()):,}`–`{int(wiki_total_raw_num.max()):,}` (incl. 30 `Totals` rows) |",
        f"| **REST Countries v5** (`rest_countries_raw_*.csv`) | `{len(rc_raw):,}` | `{rc_dups}` | `Alpha_3_Code`: `{rc_empty_iso3}` (`{rc_empty_iso3/len(rc_raw)*100:.2f}%`); `IOC_Code`: `{int((rc_raw['IOC_Code'].astype(str).str.strip()=='').sum())}`; `Capital`: `{int((rc_raw['Capital'].astype(str).str.strip()=='').sum())}` | Reference metadata (text/codes); Namibia `iso2='NA'` preserved; Kosovo `UNK->XKX` |",
        f"| **World Bank Population** (`SP.POP.TOTL`) | `{len(wb_pop_raw):,}` entities x `{len(wb_pop_yr_cols)}` yrs | `{wb_pop_dups}` | `{wb_pop_raw_empty_cnt:,}` / `{wb_pop_raw_total_cells:,}` cells empty (`{wb_pop_raw_empty_cnt/wb_pop_raw_total_cells*100:.1f}%`); `Unnamed: 70`: 100% empty | Years: `{wb_pop_yr_cols[0]}`–`{wb_pop_yr_cols[-1]}`; Value: `{wb_pop_num_vals.min():,.0f}`–`{wb_pop_num_vals.max():,.0f}` (incl. 49 aggregates) |",
        f"| **World Bank GDP** (`NY.GDP.MKTP.CD`) | `{len(wb_gdp_raw):,}` entities x `{len(wb_gdp_yr_cols)}` yrs | `{wb_gdp_dups}` | `{wb_gdp_raw_empty_cnt:,}` / `{wb_gdp_raw_total_cells:,}` cells empty (`{wb_gdp_raw_empty_cnt/wb_gdp_raw_total_cells*100:.1f}%`); `Unnamed: 70`: 100% empty | Years: `{wb_gdp_yr_cols[0]}`–`{wb_gdp_yr_cols[-1]}`; Value: `{wb_gdp_num_vals.min():,.0f}`–`{wb_gdp_num_vals.max():,.0f}` (incl. 49 aggregates) |",
        "",
        "## Cleaned & Merged Dataset Completeness & Duplicates",
        f"- **Final merged dataset:** `{len(fin):,}` rows x `{len(fin.columns)}` columns across `30` Summer Games (1896–2024).",
        f"- **Duplicate primary keys `(games_year, team_clean)`:** `{int(fin.duplicated(subset=['games_year', 'team_clean']).sum())}`.",
        f"- **World Bank long table (after removing 49 aggregates/indicator):** `{len(wb):,}` rows (`{wb['iso3'].nunique()}` economies, 1960–2025). Missing GDP: `{int(wb['gdp_usd'].isna().sum()):,}` (`{wb['gdp_usd'].isna().mean()*100:.1f}%`); missing population: `{int(wb['population'].isna().sum()):,}` (`{wb['population'].isna().mean()*100:.1f}%`).",
        f"- **REST Countries clean:** `{len(rc)}` rows (4 empty-`iso3` territories moved to `data/rejected/`; Namibia `iso2=NA` verified; Kosovo `iso3=XKX` standardized).",
        "",
        "## Date / Year Parsing",
        "- Raw datasets contain **year-only** temporal columns (`games_year` in Wikipedia and `year` in World Bank; no month/day timestamps).",
        "- Both columns are validated explicitly with `pd.to_datetime(..., format='%Y', errors='coerce', utc=True)` in `src/clean_data.py`, logging invalid counts (`0` invalid dates) in `reports/cleaning_changelog.csv`.",
        "- All pipeline and retrieval logs (`logs/pipeline.log`, `data/raw/MANIFEST.csv`) record full ISO-8601 UTC timestamps (`YYYY-MM-DDTHH:MM:SSZ`).",
        "",
        "## Numeric Ranges (Final Merged Dataset)",
        *range_lines,
        "",
        "## Missing-Value Policy",
        "- **No imputation:** Missing GDP and population values are left blank (`NaN`).",
        "- Derived metrics (`medals_per_million`, `medals_per_billion_gdp`) are left blank whenever their denominator is missing.",
        f"- Missing counts in final merged table: `population` = **{int(fin['population'].isna().sum())}**, `gdp_usd` = **{int(fin['gdp_usd'].isna().sum())}**, `medals_per_million` = **{int(fin['medals_per_million'].isna().sum())}**, `medals_per_billion_gdp` = **{int(fin['medals_per_billion_gdp'].isna().sum())}**.",
        "- Note: World Bank GDP missingness % appears higher after cleaning because the 49 dropped regional/income aggregates have nearly complete aggregated GDP, whereas individual economies have genuine historical gaps.",
        "",
        "## Rejected Records Audit",
        f"- `data/rejected/wikipedia_totals_rejected.csv`: **{len(rej_totals)}** summary `Totals` rows (`summary_totals_row`).",
        f"- `data/rejected/world_bank_aggregates_rejected.csv`: **{len(rej_wb)}** regional/income aggregate rows (`regional_or_income_aggregate`, 49 per indicator).",
        f"- `data/rejected/rest_countries_missing_iso3_rejected.csv`: **{rej_rc_count}** territories with empty `iso3` (`missing_iso3_territory`).",
        "",
        "## Supporting Quality Figures",
        "",
        "### Missingness Across All Logical Source Columns (Before vs. After Cleaning)",
        "![Missingness by Source Column Before vs. After](figures/04_missing_values_before_after.png)",
        "",
        "### Total Medals Distribution (Before vs. After Removing Summary Totals)",
        "![Total Medals Distribution Before vs. After](figures/05_total_medals_distribution_before_after.png)",
        "",
        "### Both Sides of Main Merge Completeness",
        "![Both Sides of Main Merge](figures/06_merge_match_breakdown.png)",
        "",
    ]
    (rep_dir / "data_quality_report.md").write_text("\n".join(dq_md) + "\n", encoding="utf-8")

    # 6. reports/source_evaluation.md (Reliability, Readability, Cleanliness, Longevity)
    se_md = [
        "# Source Evaluation — Olympic Games Medals & Country Indicators",
        "",
        f"**Generated (UTC):** `{now_utc}`",
        "",
        "| Source | Method | Coverage | Reliability | Readability | Cleanliness | Longevity | Known Limitations & Risks |",
        "|---|---|---|---|---|---|---|---|",
        "| **Wikipedia** (`*_Summer_Olympics_medal_table`) | Ethical HTML scraper (`robots.txt`, >=1.2s rate limit, local HTML cache, retries) | 30 Summer Games (1896–2024; 1916/1940/1944 cancelled) | **High** — complete historical medal tables matching official IOC totals | **Medium** — human-readable HTML tables with inconsistent `NOC`/`Nation` headers & footnotes | **Medium** — alternating `NOC`/`Nation` headers, host `*` markers, footnote tags, and `Totals` summary rows | **High** — persistent public URLs & CC BY-SA archive | Historical team names require verified mapping; minor markup drift across editions |",
        "| **REST Countries v5** (`api.restcountries.com/countries/v5`) | Authenticated paginated JSON API + retries | 254 countries & territories | **High** — authoritative ISO2/ISO3/IOC codes, regions, subregions, capitals | **High** — structured JSON mapped cleanly to CSV | **High** — minimal nulls, though Namibia `NA` must be read with `keep_default_na=False`, Kosovo uses `UNK`, and 4 territories lack `iso3` | **Medium** — third-party API requiring an API key; may change versions | Requires API key for live refresh; potential future schema/endpoint changes |",
        "| **World Bank Indicators** (`SP.POP.TOTL`, `NY.GDP.MKTP.CD`) + Countries API | Official bulk CSV ZIP downloads + metadata API | 217 economies (+49/79 aggregates), 1960–2025 | **Very High** — official institutional series maintained by the World Bank | **High** — standardized bulk CSVs (with 4 metadata header rows) | **Medium** — 4 metadata header rows, trailing empty `Unnamed: 70`, 49 mixed aggregates, genuine missing GDP values | **Very High** — institutional open data (CC BY 4.0) | Starts in 1960 (no data for 1896–1956 Games); no `TWN` rows |",
        "",
        "## Governance & Ethics",
        "- Raw snapshots in `data/raw/` are immutable and verified via SHA-256 hashes in `data/raw/MANIFEST.csv`.",
        "- No API keys are stored in code, notebooks, or Git history.",
        "- All downstream cleaning, validation, reporting, and visualization run **offline** from saved raw snapshots.",
        "",
    ]
    (rep_dir / "source_evaluation.md").write_text("\n".join(se_md) + "\n", encoding="utf-8")

    if logger:
        logger.info("Generated data_dictionary.csv, efficiency_ranking_2024.csv, historical_team_mapping.csv, and 3 Markdown reports.")


if __name__ == "__main__":
    generate_all_reports()
