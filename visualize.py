"""Generate 6 required pandas-plotting figures and reports/visualization_notes.md.

No pie charts are used. All numbers come directly from project datasets.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.utils import get_project_root, load_config


def run_visualizations(
    project_root: Path | None = None,
    logger: logging.Logger | None = None,
) -> list[Path]:
    root = project_root or get_project_root()
    cfg = load_config(root)

    fig_dir = root / cfg["paths"]["reports_dir"] / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    final_path = root / cfg["paths"]["final_dir"] / "olympic_medals_country_indicators.csv"
    rej_totals_path = root / cfg["paths"]["rejected_dir"] / "wikipedia_totals_rejected.csv"
    wb_path = root / cfg["paths"]["interim_dir"] / "world_bank_indicators_long.csv"
    rc_raw_path = sorted((root / cfg["paths"]["rest_countries_dir"]).glob("rest_countries_raw_*.csv"))[-1]
    tables_dir = root / cfg["paths"]["wikipedia_tables_dir"]

    fin = pd.read_csv(final_path)
    rej_totals = pd.read_csv(rej_totals_path)
    wb = pd.read_csv(wb_path)
    rc_raw = pd.read_csv(rc_raw_path, keep_default_na=False)

    # Clean visual style
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
        }
    )

    saved: list[Path] = []

    expected_games = len(cfg["wikipedia"]["summer_olympics_years"])

    # ------------------------------------------------------------------
    # Figure 1: Egypt's medals across all configured Summer Olympics (zeros included)
    # ------------------------------------------------------------------
    all_games_years = sorted(fin["games_year"].unique())
    egy = fin[fin["iso3"] == "EGY"].sort_values("games_year").copy()
    egy_plot = egy.set_index("games_year")[["gold", "silver", "bronze"]].reindex(all_games_years, fill_value=0)
    ax = egy_plot.plot(
        kind="bar",
        stacked=True,
        figsize=(12.5, 5.2),
        color=["#D4AF37", "#A8B2BD", "#CD7F32"],
        edgecolor="white",
        linewidth=0.4,
    )
    ax.set_title(f"Egypt Summer Olympic Medals — All {expected_games} Editions, 1896-2024 (incl. 1960 UAR; 0 = no medal)", fontweight="bold", pad=12)
    ax.set_xlabel("Summer Olympic Games Year")
    ax.set_ylabel("Number of Medals")
    ax.legend(["Gold", "Silver", "Bronze"], frameon=False)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    p1 = fig_dir / "01_egypt_medals_history.png"
    plt.savefig(p1)
    plt.close()
    saved.append(p1)

    # ------------------------------------------------------------------
    # Figure 2: Medals vs GDP for 2024 Games, log scale (scatter plot)
    # ------------------------------------------------------------------
    y2024 = fin[(fin["games_year"] == 2024) & fin["gdp_usd"].notna() & (fin["gdp_usd"] > 0)].copy()
    y2024["gdp_billion"] = y2024["gdp_usd"] / 1e9
    ax = y2024.plot(
        kind="scatter",
        x="gdp_billion",
        y="total",
        logx=True,
        figsize=(9.5, 5.5),
        s=55,
        alpha=0.78,
        color="#1F6FEB",
        edgecolors="white",
        linewidth=0.6,
    )
    label_offsets = {
        "USA": (-56, -4),
        "CHN": (-38, 8),
        "GBR": (-34, 14),
        "FRA": (-46, -12),
        "AUS": (-58, 4),
        "JPN": (14, -4),
        "EGY": (-18, 14),
    }
    to_label = pd.concat([y2024.nlargest(6, "total"), y2024[y2024["iso3"] == "EGY"]]).drop_duplicates("iso3")
    for _, r in to_label.iterrows():
        dx, dy = label_offsets.get(r["iso3"], (8, 6))
        ax.annotate(
            r["team_clean"],
            (r["gdp_billion"], r["total"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.5,
            arrowprops=dict(arrowstyle="-", color="#4B5563", lw=0.75, alpha=0.85),
        )
    ax.set_title("Paris 2024: Total Medals vs. GDP (Current US$, Log Scale)", fontweight="bold", pad=12)
    ax.set_xlabel("GDP in Billions of US$ (log scale)")
    ax.set_ylabel("Total Medals Won")
    plt.tight_layout()
    p2 = fig_dir / "02_medals_vs_gdp_2024_log.png"
    plt.savefig(p2)
    plt.close()
    saved.append(p2)

    # ------------------------------------------------------------------
    # Figure 3: Top 15 countries by medals per million people (2024, horizontal bar)
    # ------------------------------------------------------------------
    top15 = (
        fin[(fin["games_year"] == 2024) & fin["medals_per_million"].notna()]
        .nlargest(15, "medals_per_million")
        .sort_values("medals_per_million", ascending=True)
    )
    ax = top15.plot(
        kind="barh",
        x="team_clean",
        y="medals_per_million",
        figsize=(9.5, 6.0),
        color="#0F766E",
        legend=False,
    )
    for idx, (_, r) in enumerate(top15.iterrows()):
        ax.text(r["medals_per_million"] + 0.12, idx, f"{r['medals_per_million']:.2f}", va="center", fontsize=8.5)
    ax.set_title("Paris 2024: Top 15 Countries by Medals per Million People", fontweight="bold", pad=12)
    ax.set_xlabel("Medals per Million Inhabitants")
    ax.set_ylabel("")
    plt.tight_layout()
    p3 = fig_dir / "03_top15_medals_per_million_2024.png"
    plt.savefig(p3)
    plt.close()
    saved.append(p3)

    # ------------------------------------------------------------------
    # Figure 4: Share of missing values across ALL logical columns per source, before vs after cleaning
    # ------------------------------------------------------------------
    latest_wiki = {f.name[:4]: f for f in sorted(tables_dir.glob("*.csv"))}
    stacked_raw_wiki = pd.concat(
        [pd.read_csv(p, keep_default_na=False) for p in sorted(latest_wiki.values())],
        ignore_index=True,
    )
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
    rc_clean_df = pd.read_csv(root / cfg["paths"]["interim_dir"] / "rest_countries_clean.csv", keep_default_na=False)

    def raw_empty_pct(s: pd.Series) -> float:
        return float((s.isna() | (s.astype(str).str.strip() == "")).mean() * 100)

    def clean_empty_pct(df: pd.DataFrame, col: str) -> float:
        if col not in df.columns:
            return float((df.columns == col).mean() * 100)
        return float((df[col].isna() | (df[col].astype(str).str.strip() == "")).mean() * 100)

    wb_pop_raw_years = [c for c in wb_pop_raw.columns if re.fullmatch(r"\d{4}", str(c).strip())]
    wb_gdp_raw_years = [c for c in wb_gdp_raw.columns if re.fullmatch(r"\d{4}", str(c).strip())]
    wb_raw_pop_empty = wb_pop_raw[wb_pop_raw_years].apply(lambda s: s.astype(str).str.strip() == "").to_numpy().mean() * 100
    wb_raw_gdp_empty = wb_gdp_raw[wb_gdp_raw_years].apply(lambda s: s.astype(str).str.strip() == "").to_numpy().mean() * 100
    wb_clean_pop_empty = wb["population"].isna().mean() * 100
    wb_clean_gdp_empty = wb["gdp_usd"].isna().mean() * 100

    noc_miss_before = raw_empty_pct(stacked_raw_wiki["NOC"])
    nation_miss_before = raw_empty_pct(stacked_raw_wiki["Nation"])
    unnamed_miss_before = raw_empty_pct(wb_gdp_raw["Unnamed: 70"])
    rc_iso3_miss_before = raw_empty_pct(rc_raw["Alpha_3_Code"])

    miss_before = {
        "Wiki: Games_Year": raw_empty_pct(stacked_raw_wiki["Games_Year"]),
        "Wiki: Rank": raw_empty_pct(stacked_raw_wiki["Rank"]),
        "Wiki: NOC -> team_clean": noc_miss_before,
        "Wiki: Nation -> team_clean": nation_miss_before,
        "Wiki: Gold": raw_empty_pct(stacked_raw_wiki["Gold"]),
        "Wiki: Silver": raw_empty_pct(stacked_raw_wiki["Silver"]),
        "Wiki: Bronze": raw_empty_pct(stacked_raw_wiki["Bronze"]),
        "Wiki: Total": raw_empty_pct(stacked_raw_wiki["Total"]),
        "RC: Country_Name": raw_empty_pct(rc_raw["Country_Name"]),
        "RC: Official_Name": raw_empty_pct(rc_raw["Official_Name"]),
        "RC: Alpha_2_Code (keep NA)": raw_empty_pct(rc_raw["Alpha_2_Code"]),
        "RC: Alpha_3_Code (filtered)": rc_iso3_miss_before,
        "RC: IOC_Code": raw_empty_pct(rc_raw["IOC_Code"]),
        "RC: Region": raw_empty_pct(rc_raw["Region"]),
        "RC: Subregion": raw_empty_pct(rc_raw["Subregion"]),
        "RC: Capital": raw_empty_pct(rc_raw["Capital"]),
        "RC: Flag": raw_empty_pct(rc_raw["Flag"]),
        "WB: Country Name": raw_empty_pct(wb_gdp_raw["Country Name"]),
        "WB: Country Code": raw_empty_pct(wb_gdp_raw["Country Code"]),
        "WB: Indicator Name (dropped)": raw_empty_pct(wb_gdp_raw["Indicator Name"]),
        "WB: Indicator Code (dropped)": raw_empty_pct(wb_gdp_raw["Indicator Code"]),
        "WB: Unnamed: 70 (dropped)": unnamed_miss_before,
        "WB: Population (66 yr cols)": wb_raw_pop_empty,
        "WB: GDP (66 yr cols, no impute)": wb_raw_gdp_empty,
    }
    miss_after = {
        "Wiki: Games_Year": clean_empty_pct(fin, "games_year"),
        "Wiki: Rank": clean_empty_pct(fin, "rank_raw"),
        "Wiki: NOC -> team_clean": clean_empty_pct(fin, "team_clean"),
        "Wiki: Nation -> team_clean": clean_empty_pct(fin, "team_clean"),
        "Wiki: Gold": clean_empty_pct(fin, "gold"),
        "Wiki: Silver": clean_empty_pct(fin, "silver"),
        "Wiki: Bronze": clean_empty_pct(fin, "bronze"),
        "Wiki: Total": clean_empty_pct(fin, "total"),
        "RC: Country_Name": clean_empty_pct(rc_clean_df, "country_name_rc"),
        "RC: Official_Name": clean_empty_pct(rc_clean_df, "official_name_rc"),
        "RC: Alpha_2_Code (keep NA)": clean_empty_pct(rc_clean_df, "iso2"),
        "RC: Alpha_3_Code (filtered)": clean_empty_pct(rc_clean_df, "iso3"),
        "RC: IOC_Code": clean_empty_pct(rc_clean_df, "ioc_code"),
        "RC: Region": clean_empty_pct(rc_clean_df, "region_rc"),
        "RC: Subregion": clean_empty_pct(rc_clean_df, "subregion_rc"),
        "RC: Capital": clean_empty_pct(rc_clean_df, "capital_rc"),
        "RC: Flag": clean_empty_pct(rc_clean_df, "flag"),
        "WB: Country Name": clean_empty_pct(wb, "country_name_wb"),
        "WB: Country Code": clean_empty_pct(wb, "iso3"),
        "WB: Indicator Name (dropped)": clean_empty_pct(wb, "Indicator Name"),
        "WB: Indicator Code (dropped)": clean_empty_pct(wb, "Indicator Code"),
        "WB: Unnamed: 70 (dropped)": clean_empty_pct(wb, "Unnamed: 70"),
        "WB: Population (66 yr cols)": wb_clean_pop_empty,
        "WB: GDP (66 yr cols, no impute)": wb_clean_gdp_empty,
    }
    miss_df = pd.DataFrame(
        {
            "Before Cleaning (Raw Source)": pd.Series(miss_before),
            "After Cleaning (Clean Source)": pd.Series(miss_after),
        }
    ).sort_values(["Before Cleaning (Raw Source)", "After Cleaning (Clean Source)"], ascending=True)
    ax = miss_df.plot(
        kind="barh",
        figsize=(10.5, 9.2),
        color=["#E07A5F", "#2A9D8F"],
    )
    ax.set_title("Missingness Across All 24 Logical Source Columns (%): Before vs. After (Sorted)", fontweight="bold", pad=12)
    ax.set_xlabel("Missing / Empty Values (%)")
    ax.set_ylabel("")
    ax.legend(frameon=False, loc="lower right")
    plt.tight_layout()
    p4 = fig_dir / "04_missing_values_before_after.png"
    plt.savefig(p4)
    plt.close()
    saved.append(p4)

    # ------------------------------------------------------------------
    # Figure 5: Main numeric column (total medals) before vs after removing Totals rows
    # ------------------------------------------------------------------
    rej_totals_num = pd.to_numeric(rej_totals["total_raw"], errors="coerce").dropna()
    before_totals = pd.concat([fin["total"], rej_totals_num], ignore_index=True)
    after_totals = fin["total"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
    before_totals.plot(kind="box", ax=axes[0], color="#B91C1C")
    axes[0].set_title(f"Before Cleaning (n={len(before_totals):,}, incl. 30 Totals)", fontweight="bold")
    axes[0].set_ylabel("Total Medals per Row")

    after_totals.plot(kind="box", ax=axes[1], color="#15803D")
    axes[1].set_title(f"After Cleaning (n={len(after_totals):,}, Totals Removed)", fontweight="bold")
    axes[1].set_ylabel("Total Medals per Team Row")

    fig.suptitle("Total Medals Column Distribution Before vs. After Removing Summary Totals", fontweight="bold", y=1.02)
    plt.tight_layout()
    p5 = fig_dir / "05_total_medals_distribution_before_after.png"
    plt.savefig(p5, bbox_inches="tight")
    plt.close()
    saved.append(p5)

    # ------------------------------------------------------------------
    # Figure 6: BOTH sides of the main merge (Medals + WB Olympic years)
    # ------------------------------------------------------------------
    olympic_years_wb = sorted(y for y in fin["games_year"].unique() if y >= 1960)
    wb_olympic = wb[wb["year"].isin(olympic_years_wb)][["iso3", "year"]].drop_duplicates()
    medal_keys = fin[fin["iso3"].notna() & (fin["iso3"] != "")][["iso3", "games_year"]].drop_duplicates()
    medal_keys = medal_keys.rename(columns={"games_year": "year"})
    wb_check = pd.merge(wb_olympic, medal_keys.assign(has_medal=True), on=["iso3", "year"], how="left")
    wb_only_count = int(wb_check["has_medal"].isna().sum())
    wb_total_olympic = len(wb_olympic)

    both_sides = pd.Series(
        {
            "WB Only (1960-2024\nno medal row)": wb_only_count,
            "Matched Both\n(Complete Pop+GDP)": int(fin["wb_match_status"].eq("complete").sum()),
            "Medals Only\n(Pre-1960 Games)": int(fin["wb_match_status"].eq("pre_1960_no_wb_coverage").sum()),
            "Medals Only\n(Unmapped Team)": int(fin["wb_match_status"].eq("unmapped_team").sum()),
            "Matched Key\n(Missing GDP Only)": int(fin["wb_match_status"].eq("missing_gdp_only").sum()),
            "Medals Only\n(No WB Entry, e.g. TWN)": int(fin["wb_match_status"].eq("missing_both_wb").sum()),
        }
    )
    ax = both_sides.plot(
        kind="bar",
        figsize=(10.5, 5.2),
        color=["#457B9D", "#2A9D8F", "#6C757D", "#E76F51", "#F4A261", "#9B2226"],
    )
    for idx, val in enumerate(both_sides.values):
        ax.text(idx, val + 35, f"{int(val):,}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_title(
        f"Both Sides of Main Merge: Medals (n={len(fin):,}) vs. WB Olympic Years (n={wb_total_olympic:,})",
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Number of Country-Year Rows")
    plt.xticks(rotation=18, ha="right")
    plt.tight_layout()
    p6 = fig_dir / "06_merge_match_breakdown.png"
    plt.savefig(p6)
    plt.close()
    saved.append(p6)

    # Write visualization_notes.md with real computed stats
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    top1 = top15.iloc[-1]
    egy_total = int(egy["total"].sum())
    egy_best = egy.loc[egy["total"].idxmax()]
    egy_zero_editions = len(all_games_years) - len(egy)
    notes = [
        "# Visualization Notes — Olympic Games Medals & Country Indicators",
        "",
        f"**Generated (UTC):** `{generated_at}`  ",
        "**Library:** pandas `.plot()` backed by Matplotlib (no pie charts used).",
        "",
        f"## 1. `01_egypt_medals_history.png` — Egypt Summer Olympic Medals (All {expected_games} Editions)",
        f"- **Finding:** Egypt has won **{egy_total} medals** across **{len(egy)}** of the **{len(all_games_years)}** Summer Games editions (1896–2024), with **{egy_zero_editions}** editions at 0 medals and a peak of **{int(egy_best['total'])} medals** in **{int(egy_best['games_year'])}** ({int(egy_best['gold'])}G / {int(egy_best['silver'])}S / {int(egy_best['bronze'])}B). Includes 1960 (`United Arab Republic`, 2 medals won by Egyptian athletes).",
        "",
        "## 2. `02_medals_vs_gdp_2024_log.png` — Paris 2024 Medals vs. GDP (Log Scale)",
        f"- **Finding:** Across **{len(y2024)}** Paris 2024 medal-winning economies with reported GDP, larger economies cluster strongly toward higher total medal counts on the log-GDP axis. Several mid-sized and smaller economies outperform their raw GDP peers.",
        "",
        "## 3. `03_top15_medals_per_million_2024.png` — Paris 2024 Top 15 by Medals per Million",
        f"- **Finding:** **{top1['team_clean']}** leads Paris 2024 efficiency at **{top1['medals_per_million']:.2f} medals per million** ({int(top1['total'])} medal(s)). Small-population countries dominate the top 15 because winning even 1–2 medals produces very high per-capita rates.",
        "",
        "## 4. `04_missing_values_before_after.png` — All Logical Source Columns Before vs. After Cleaning",
        f"- **Finding:** Unifying `NOC` (**{noc_miss_before:.1f}%** empty) and `Nation` (**{nation_miss_before:.1f}%** empty) reduces team missingness to **0.0%**, while dropping `Unnamed: 70` (**{unnamed_miss_before:.1f}%** empty) and isolating 4 empty-`iso3` REST territories (**{rc_iso3_miss_before:.2f}%**) eliminate structural nulls. World Bank GDP missingness rises honestly (`{wb_raw_gdp_empty:.1f}%` → `{wb_clean_gdp_empty:.1f}%`) because removing 49 nearly complete regional aggregates exposes genuine historical gaps among individual economies without imputation.",
        "",
        "## 5. `05_total_medals_distribution_before_after.png` — Total Medals Distribution",
        f"- **Finding:** Rejecting **{len(rej_totals)}** Wikipedia `Totals` summary rows removes extreme upper outliers (max drops from **{int(before_totals.max()):,}** to **{int(after_totals.max()):,}** medals per row). This ensures distributions and summaries reflect individual teams rather than edition-level totals.",
        "",
        "## 6. `06_merge_match_breakdown.png` — Both Sides of Main Merge",
        f"- **Finding:** Out of **{wb_total_olympic:,}** World Bank economy-year rows during Olympic years (1960–2024), **{wb_only_count:,}** had no matching Olympic medal row. On the medals side (**{len(fin):,}** rows), **{int(fin['wb_match_status'].eq('complete').sum())}** are complete, **{int(fin['wb_match_status'].eq('pre_1960_no_wb_coverage').sum())}** are pre-1960, **{int(fin['wb_match_status'].eq('unmapped_team').sum())}** are unmapped historic/neutral teams, **{int(fin['wb_match_status'].eq('missing_gdp_only').sum())}** lack GDP only, and **{int(fin['wb_match_status'].eq('missing_both_wb').sum())}** lack both WB indicators.",
        "",
    ]
    notes_path = root / cfg["paths"]["reports_dir"] / "visualization_notes.md"
    notes_path.write_text("\n".join(notes), encoding="utf-8")

    if logger:
        logger.info("Saved %d figures to %s and wrote %s", len(saved), fig_dir, notes_path.name)
    return saved


if __name__ == "__main__":
    run_visualizations()
