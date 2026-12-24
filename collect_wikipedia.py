"""Ethical Wikipedia scraper for all 30 Summer Olympics medal tables (1896–2024).

Features:
- Offline-safe by default: if cached HTML pages exist, reads strictly from cache (no live requests,
  no robots.txt network call, and no changes to MANIFEST.csv timestamps).
- When fetching live (missing cache or force_refresh=True): checks robots.txt, sends descriptive
  User-Agent with real contact email, waits >= 1.2s between live requests, uses HTTP retries.
- True raw HTML pages stay in data/raw/wikipedia/html/ and are hashed in data/raw/MANIFEST.csv.
- Extracted CSV tables (with added Games_Year column) are saved to data/interim/wikipedia/tables/.
"""

from __future__ import annotations

import time
import urllib.robotparser
from io import StringIO
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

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


def _find_cached_file(directory: Path, pattern: str) -> Path | None:
    matches = sorted(directory.glob(pattern))
    return matches[-1] if matches else None


def _check_robots_txt(session, robots_url: str, logger) -> urllib.robotparser.RobotFileParser:
    rp = urllib.robotparser.RobotFileParser()
    rp.set_url(robots_url)
    try:
        resp = session.get(robots_url, timeout=20)
        resp.raise_for_status()
        rp.parse(resp.text.splitlines())
        logger.info("Loaded robots.txt from %s (%d bytes)", robots_url, len(resp.text))
    except Exception as exc:
        logger.warning("Could not fetch robots.txt (%s); proceeding cautiously with rate limiting.", exc)
        rp.parse([])
    return rp


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            " ".join(str(x).strip() for x in col if str(x).strip() and "Unnamed" not in str(x)).strip()
            for col in df.columns
        ]
    else:
        df.columns = [str(c).strip() for c in df.columns]
    return df


def parse_noc_layout(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Parse Wikipedia Summer Olympics medal tables using the 'NOC' column layout.

    Preserves raw team names (including *, ‡, and footnote markers like [A]) and
    summary Totals rows unchanged; downstream `clean_data.py` (STEP_01) unifies
    'NOC' and 'Nation' into `team_raw` / `team_clean`.
    """
    out = _flatten_columns(df)
    if "Games_Year" not in out.columns:
        out.insert(0, "Games_Year", year)
    return out


def parse_nation_layout(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Parse Wikipedia Summer Olympics medal tables using the 'Nation' column layout.

    Preserves raw team names (including *, ‡, and footnote markers like [A]) and
    summary Totals rows unchanged; downstream `clean_data.py` (STEP_01) unifies
    'NOC' and 'Nation' into `team_raw` / `team_clean`.
    """
    out = _flatten_columns(df)
    if "Games_Year" not in out.columns:
        out.insert(0, "Games_Year", year)
    return out


def extract_medal_table_from_html(html_text: str, year: int) -> pd.DataFrame:
    """Extract the main Summer Olympics medal table for a given Games year.

    Preserves raw team names (including *, ‡, footnotes like [A]) and totals row.
    Dispatches to `parse_noc_layout()` or `parse_nation_layout()` depending on the
    Wikipedia table layout.
    """
    soup = BeautifulSoup(html_text, "lxml")

    candidates = []
    for table in soup.find_all("table", class_="wikitable"):
        try:
            dfs = pd.read_html(StringIO(str(table)))
        except ValueError:
            continue
        for df in dfs:
            df = _flatten_columns(df)
            cols_lower = [c.lower() for c in df.columns]
            has_medals = (
                any("gold" in c for c in cols_lower)
                and any("silver" in c for c in cols_lower)
                and any("bronze" in c for c in cols_lower)
            )
            has_team = any(k in c for c in cols_lower for k in ("noc", "nation", "country", "team"))
            if has_medals and has_team and len(df) >= 5:
                has_rank = any("rank" in c for c in cols_lower)
                has_total = any("total" in c for c in cols_lower)
                score = (10 if has_rank else 0) + (10 if has_total else 0) + min(len(df), 200)
                if year >= 1908 and len(df) < 10:
                    score -= 50
                candidates.append((score, df))

    if not candidates:
        raise ValueError(f"No medal table found in cached HTML for {year} Summer Olympics")

    candidates.sort(key=lambda x: x[0], reverse=True)
    best_df = candidates[0][1].copy()
    cols_lower = [c.lower() for c in best_df.columns]
    if any("noc" in c for c in cols_lower):
        return parse_noc_layout(best_df, year)
    if any("nation" in c for c in cols_lower):
        return parse_nation_layout(best_df, year)
    best_df.insert(0, "Games_Year", year)
    return best_df


def collect_wikipedia_medals(
    project_root: Path | None = None,
    force_refresh: bool = False,
) -> list[dict]:
    root = project_root or get_project_root()
    cfg = load_config(root)
    logger = setup_logger("collect_wikipedia", root)

    html_dir = root / cfg["paths"]["wikipedia_html_dir"]
    tables_dir = root / cfg["paths"]["wikipedia_tables_dir"]
    manifest_path = root / cfg["paths"]["manifest_path"]
    html_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    base_url = cfg["wikipedia"]["base_url"].rstrip("/")
    robots_url = cfg["wikipedia"]["robots_url"]
    rate_limit = float(cfg["wikipedia"].get("rate_limit_seconds", 1.2))
    years = list(cfg["wikipedia"]["summer_olympics_years"])
    timeout = int(cfg["http"].get("timeout_seconds", 30))
    ua = cfg["http"]["user_agent"]
    date_tag = utc_timestamp_tag() if force_refresh else utc_date_tag()

    # Lazily initialize HTTP session & robots.txt ONLY if we actually need a live download
    session = None
    rp = None
    live_requests = 0
    new_manifest_entries: list[dict] = []
    cached_count = 0

    for year in years:
        url = f"{base_url}/{year}_Summer_Olympics_medal_table"
        cached_html = None if force_refresh else _find_cached_file(html_dir, f"{year}_summer_olympics_medal_table_*.html")

        if cached_html is not None:
            html_path = cached_html
            html_text = None  # load lazily only if interim CSV needs extraction
            cached_count += 1
        else:
            if session is None:
                session = create_retry_session(cfg)
                rp = _check_robots_txt(session, robots_url, logger)

            if not rp.can_fetch(ua, url):
                logger.error("[%d] Disallowed by robots.txt: %s", year, url)
                continue

            if live_requests > 0:
                time.sleep(rate_limit)

            logger.info("[%d] Fetching %s", year, url)
            resp = session.get(url, timeout=timeout)
            live_requests += 1
            if resp.status_code != 200:
                logger.error("[%d] HTTP %s for %s", year, resp.status_code, url)
                continue

            resp.encoding = "utf-8"
            html_text = resp.text
            html_path = html_dir / f"{year}_summer_olympics_medal_table_{date_tag}.html"
            if html_path.exists():
                html_path = html_dir / f"{year}_summer_olympics_medal_table_{utc_timestamp_tag()}.html"
            html_path.write_text(html_text, encoding="utf-8")
            fetched_at = utc_now_iso()
            new_manifest_entries.append(
                build_manifest_entry(
                    file_path=html_path,
                    project_root=root,
                    source_url=url,
                    rows="",
                    notes="wikipedia_html_raw",
                    retrieved_at_utc=fetched_at,
                )
            )

        # Ensure interim CSV exists in data/interim/wikipedia/tables/
        existing_csv = None if force_refresh else _find_cached_file(tables_dir, f"{year}_summer_olympics_medal_table_raw_*.csv")
        if existing_csv is None:
            if html_text is None:
                html_text = html_path.read_text(encoding="utf-8")
            df_raw = extract_medal_table_from_html(html_text, year)
            csv_path = tables_dir / f"{year}_summer_olympics_medal_table_raw_{date_tag}.csv"
            if csv_path.exists():
                csv_path = tables_dir / f"{year}_summer_olympics_medal_table_raw_{utc_timestamp_tag()}.csv"
            df_raw.to_csv(csv_path, index=False, encoding="utf-8-sig")
            logger.info("[%d] Extracted interim CSV: %d rows -> %s", year, len(df_raw), csv_path.name)

    if new_manifest_entries:
        upsert_manifest_entries(
            new_manifest_entries,
            manifest_path,
            preserve_existing_timestamp=True,
        )

    logger.info(
        "Wikipedia ready: %d cached HTML, %d live downloads (%d total Games).",
        cached_count,
        live_requests,
        len(years),
    )
    return new_manifest_entries


if __name__ == "__main__":
    collect_wikipedia_medals()
