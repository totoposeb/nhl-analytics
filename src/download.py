"""Download historical NHL game data from the league's public API.

The API (api-web.nhle.com) is unofficial and undocumented. Responses are saved
as-is, unmodified, under data/raw/:

    seasons.json                     seasons with their start and end dates
    schedules/{season}/{date}.json   league-wide weekly schedule
    boxscores/{season}/{id}.json     boxscore of every regular-season game

The download can be resumed: files already on disk are not requested again, so
if it gets interrupted, just run the script again. It is meant for seasons that
have already finished: saved files are never refreshed.

Usage:
    poetry run python src/download.py
    poetry run python src/download.py --seasons 20232024 20242025
"""

from __future__ import annotations

import argparse
import http.client
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

BASE_URL = "https://api-web.nhle.com/v1"
USER_AGENT = "nhl-analytics-research/0.1"
DEFAULT_RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# 2015-16 is only used as history for the features at the start of 2016-17.
# 2019-20 and 2020-21 (COVID) are downloaded so that the 2021-22 features have
# continuity, but they are excluded from train/validation/test in preprocessing.
DEFAULT_SEASONS = [
    20152016,
    20162017,
    20172018,
    20182019,
    20192020,
    20202021,
    20212022,
    20222023,
    20232024,
    20242025,
    20252026,
]

REGULAR_SEASON = 2  # gameType: 1 preseason, 2 regular season, 3 playoffs
FINISHED_STATES = {"OFF", "FINAL"}
RETRY_STATUS = {429, 500, 502, 503, 504}


def fetch_json(url: str, retries: int = 5) -> Any:
    """Request a URL and return its JSON. On failure, retry with exponential backoff."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last_error: Exception | None = None
    for attempt in range(retries):
        if attempt:
            time.sleep(2**attempt)
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code not in RETRY_STATUS:
                raise
            last_error = error
        except (OSError, http.client.HTTPException, json.JSONDecodeError) as error:
            last_error = error
    raise RuntimeError(f"Could not download {url}") from last_error


def save_json(path: Path, data: Any) -> None:
    """Write to a temporary file and rename it, so no half-written JSON is left behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def load_or_fetch(path: Path, url: str) -> Any:
    """Read the JSON from disk if it already exists; otherwise download and save it."""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    data = fetch_json(url)
    save_json(path, data)
    return data


def load_seasons(raw_dir: Path) -> dict[int, dict[str, Any]]:
    """Seasons indexed by id (e.g. 20232024), with their start and end dates."""
    data = load_or_fetch(raw_dir / "seasons.json", f"{BASE_URL}/standings-season")
    return {season["id"]: season for season in data["seasons"]}


def download_schedule(season: dict[str, Any], raw_dir: Path) -> list[int]:
    """Walk the schedule week by week between the start and end of the regular
    season. Return the ids of the regular-season games that were actually played."""
    season_id = season["id"]
    end = season["standingsEnd"]
    week = season["standingsStart"]
    game_ids: set[int] = set()

    while week and week <= end:
        path = raw_dir / "schedules" / str(season_id) / f"{week}.json"
        data = load_or_fetch(path, f"{BASE_URL}/schedule/{week}")
        for day in data["gameWeek"]:
            for game in day["games"]:
                if (
                    game["season"] == season_id
                    and game["gameType"] == REGULAR_SEASON
                    and game["gameState"] in FINISHED_STATES
                ):
                    game_ids.add(game["id"])

        next_week = data.get("nextStartDate")
        if not next_week or next_week <= week:
            break
        week = next_week

    return sorted(game_ids)


def download_boxscores(
    game_ids: list[int], season_id: int, raw_dir: Path, workers: int
) -> list[int]:
    """Download the missing boxscores. Return the ids that failed."""
    folder = raw_dir / "boxscores" / str(season_id)
    pending = [gid for gid in game_ids if not (folder / f"{gid}.json").exists()]
    print(f"  boxscores: {len(pending)} to download")

    failed: list[int] = []
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = {
            pool.submit(
                load_or_fetch,
                folder / f"{gid}.json",
                f"{BASE_URL}/gamecenter/{gid}/boxscore",
            ): gid
            for gid in pending
        }
        for done, future in enumerate(as_completed(futures), start=1):
            try:
                future.result()
            except Exception as error:  # keep going with the rest; report at the end
                failed.append(futures[future])
                print(f"  error on game {futures[future]}: {error}")
            if done % 100 == 0 or done == len(pending):
                print(f"  {done}/{len(pending)}")
    finally:
        # On Ctrl+C or any error, drop queued downloads instead of finishing them all.
        pool.shutdown(wait=True, cancel_futures=True)
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(description="Download NHL game data.")
    parser.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        default=DEFAULT_SEASONS,
        help="seasons in 20232024 format (default: 2015-16 to 2025-26)",
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="concurrent boxscore downloads"
    )
    parser.add_argument(
        "--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="output folder"
    )
    args = parser.parse_args()

    seasons = load_seasons(args.raw_dir)
    unknown = [s for s in args.seasons if s not in seasons]
    if unknown:
        raise SystemExit(f"Unknown seasons: {unknown}")

    failed: list[int] = []
    for season_id in args.seasons:
        print(f"Season {season_id}")
        game_ids = download_schedule(seasons[season_id], args.raw_dir)
        print(f"  schedule: {len(game_ids)} regular-season games")
        failed += download_boxscores(game_ids, season_id, args.raw_dir, args.workers)

    if failed:
        print(f"\n{len(failed)} boxscores failed. Run the script again to retry them.")
        raise SystemExit(1)
    print("\nDownload complete.")


if __name__ == "__main__":
    main()
