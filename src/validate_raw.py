"""Validate the raw NHL data downloaded by download.py.

For every season folder in data/raw/ it checks that:
- the boxscore files match the finished regular-season games in the schedule;
- every boxscore is valid JSON with the expected id, season, game type, state
  and a date within the regular season;
- both teams have a score and shots on goal, the game is not tied, and the
  outcome is REG, OT or SO;
- the boxscore agrees with the schedule (date, teams and score);
- both teams have a full lineup and exactly one starting goalie;
- the standings rebuilt from the games match the official standings at the end
  of the regular season (needs the API; skip it with --offline).

It only reads data/raw/ and never writes to it. The exit code is 1 if any
problem is found.

Usage:
    poetry run python src/validate_raw.py
    poetry run python src/validate_raw.py --offline
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from download import BASE_URL, DEFAULT_RAW_DIR, FINISHED_STATES, REGULAR_SEASON, fetch_json

OUTCOMES = ("REG", "OT", "SO")
MIN_FORWARDS = 9
MIN_DEFENSEMEN = 4
MAX_PROBLEMS_SHOWN = 50

# Games the official standings count as a regulation loss even though they were
# decided in overtime. NHL rule: a team that pulls its goalie in overtime and
# concedes an empty-net goal forfeits the overtime-loss point.
REGULATION_LOSS_OVERRIDES = {
    2023021166: "VGK @ MIN, 2024-03-30: empty-net goal in overtime",
}


@dataclass(frozen=True)
class Game:
    game_id: int
    date: str
    home: str
    away: str
    home_score: int
    away_score: int
    outcome: str


@dataclass
class TeamRecord:
    wins: int = 0
    losses: int = 0
    ot_losses: int = 0
    goals_for: int = 0
    goals_against: int = 0


def read_schedule(raw_dir: Path, season_id: int) -> dict[int, tuple[str, str, int, str, int]]:
    """Finished regular-season games in the saved schedule, keyed by game id, as
    (date, home team, home score, away team, away score)."""
    games = {}
    for path in sorted((raw_dir / "schedules" / str(season_id)).glob("*.json")):
        for day in json.loads(path.read_text(encoding="utf-8"))["gameWeek"]:
            for game in day["games"]:
                if (
                    game["season"] == season_id
                    and game["gameType"] == REGULAR_SEASON
                    and game["gameState"] in FINISHED_STATES
                ):
                    home, away = game["homeTeam"], game["awayTeam"]
                    games[game["id"]] = (
                        day["date"],
                        home["abbrev"],
                        home["score"],
                        away["abbrev"],
                        away["score"],
                    )
    return games


def check_boxscore(
    path: Path,
    season: dict[str, Any],
    schedule: dict[int, tuple[str, str, int, str, int]],
    problems: list[str],
) -> Game | None:
    """Validate one boxscore file. Add any problem found to `problems` and return
    the game, or None if the file cannot be used."""
    game_id = int(path.stem)
    try:
        box = json.loads(path.read_text(encoding="utf-8"))
        home, away = box["homeTeam"], box["awayTeam"]
        header = (box["id"], box["season"], box["gameType"], box["gameState"])
        date = box["gameDate"]
        outcome = box.get("gameOutcome", {}).get("lastPeriodType")
        lineups = box["playerByGameStats"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        problems.append(f"{game_id}: unreadable boxscore ({error!r})")
        return None

    if header[:3] != (game_id, season["id"], REGULAR_SEASON) or header[3] not in FINISHED_STATES:
        problems.append(f"{game_id}: unexpected id/season/type/state {header}")
    if not season["standingsStart"] <= date <= season["standingsEnd"]:
        problems.append(f"{game_id}: date {date} is outside the regular season")
    if outcome not in OUTCOMES:
        problems.append(f"{game_id}: unexpected outcome {outcome!r}")

    for side in ("homeTeam", "awayTeam"):
        lineup = lineups.get(side, {})
        forwards = len(lineup.get("forwards", []))
        defensemen = len(lineup.get("defense", []))
        starters = sum(1 for goalie in lineup.get("goalies", []) if goalie.get("starter"))
        if forwards < MIN_FORWARDS or defensemen < MIN_DEFENSEMEN or starters != 1:
            problems.append(
                f"{game_id}: incomplete {side} lineup "
                f"(forwards={forwards}, defensemen={defensemen}, starting goalies={starters})"
            )

    if not all(isinstance(team.get(key), int) for team in (home, away) for key in ("score", "sog")):
        problems.append(f"{game_id}: missing score or shots on goal")
        return None
    if home["score"] == away["score"]:
        problems.append(f"{game_id}: final score is tied")
        return None

    actual = (date, home["abbrev"], home["score"], away["abbrev"], away["score"])
    expected = schedule.get(game_id)
    if expected is not None and actual != expected:
        problems.append(f"{game_id}: boxscore {actual} differs from schedule {expected}")

    return Game(game_id, date, home["abbrev"], away["abbrev"], home["score"], away["score"], outcome)


def rebuild_standings(games: list[Game]) -> dict[str, TeamRecord]:
    """Wins, losses, overtime losses and goals of every team, from its games."""
    records: dict[str, TeamRecord] = defaultdict(TeamRecord)
    for game in games:
        home_won = game.home_score > game.away_score
        winner, loser = (game.home, game.away) if home_won else (game.away, game.home)
        records[winner].wins += 1
        if game.outcome == "REG" or game.game_id in REGULATION_LOSS_OVERRIDES:
            records[loser].losses += 1
        else:
            records[loser].ot_losses += 1
        for team, scored, conceded in (
            (game.home, game.home_score, game.away_score),
            (game.away, game.away_score, game.home_score),
        ):
            records[team].goals_for += scored
            records[team].goals_against += conceded
    return dict(records)


def official_standings(date: str) -> dict[str, TeamRecord]:
    """Official standings on a given date, from the API."""
    data = fetch_json(f"{BASE_URL}/standings/{date}")
    return {
        team["teamAbbrev"]["default"]: TeamRecord(
            team["wins"], team["losses"], team["otLosses"], team["goalFor"], team["goalAgainst"]
        )
        for team in data["standings"]
    }


def compare_standings(
    rebuilt: dict[str, TeamRecord], official: dict[str, TeamRecord]
) -> list[str]:
    """One line per team whose rebuilt record differs from the official one."""
    return [
        f"{team}: rebuilt {rebuilt.get(team)} vs official {official.get(team)}"
        for team in sorted(set(rebuilt) | set(official))
        if rebuilt.get(team) != official.get(team)
    ]


def summarize(season_id: int, games: list[Game]) -> str:
    """One-line summary of a season."""
    if not games:
        return f"{season_id}: no valid games"
    games_per_team = Counter(team for game in games for team in (game.home, game.away))
    outcomes = Counter(game.outcome for game in games)
    home_win = sum(game.home_score > game.away_score for game in games) / len(games)
    dates = [game.date for game in games]
    low, high = min(games_per_team.values()), max(games_per_team.values())
    return (
        f"{season_id}: {len(games):4d} games | {len(games_per_team)} teams | "
        f"{low}-{high} games/team | {min(dates)} to {max(dates)} | "
        f"REG {outcomes['REG']}, OT {outcomes['OT']}, SO {outcomes['SO']} | "
        f"home win {home_win:.1%}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the raw NHL data.")
    parser.add_argument(
        "--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="folder with the downloaded data"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="skip the official standings check (no API calls)",
    )
    args = parser.parse_args()

    seasons_path = args.raw_dir / "seasons.json"
    if not seasons_path.exists():
        raise SystemExit(f"{seasons_path} not found. Run src/download.py first.")
    seasons = {
        season["id"]: season
        for season in json.loads(seasons_path.read_text(encoding="utf-8"))["seasons"]
    }
    season_ids = sorted(int(p.name) for p in (args.raw_dir / "schedules").iterdir() if p.is_dir())

    problems: list[str] = []
    tmp_files = sorted(args.raw_dir.rglob("*.tmp"))
    if tmp_files:
        problems.append(f"{len(tmp_files)} unfinished .tmp files, e.g. {tmp_files[0]}")

    checked = 0
    for season_id in season_ids:
        season = seasons.get(season_id)
        if season is None:
            problems.append(f"{season_id}: season not found in seasons.json")
            continue

        schedule = read_schedule(args.raw_dir, season_id)
        paths = sorted((args.raw_dir / "boxscores" / str(season_id)).glob("*.json"))
        file_ids = {int(path.stem) for path in paths}
        missing = sorted(set(schedule) - file_ids)
        extra = sorted(file_ids - set(schedule))
        if missing:
            problems.append(f"{season_id}: {len(missing)} boxscores missing, e.g. {missing[:5]}")
        if extra:
            problems.append(f"{season_id}: {len(extra)} boxscores not in the schedule, e.g. {extra[:5]}")

        games = [
            game
            for path in paths
            if (game := check_boxscore(path, season, schedule, problems)) is not None
        ]
        checked += len(paths)
        print(summarize(season_id, games))

        if not args.offline:
            official = official_standings(season["standingsEnd"])
            for diff in compare_standings(rebuild_standings(games), official):
                problems.append(f"{season_id} standings: {diff}")

    print(f"\nChecked {checked} boxscores in {len(season_ids)} seasons.")
    if args.offline:
        print("Official standings check skipped (--offline).")
    if not problems:
        print("No problems found.")
        return

    print(f"{len(problems)} problems found:")
    for problem in problems[:MAX_PROBLEMS_SHOWN]:
        print(f"  {problem}")
    if len(problems) > MAX_PROBLEMS_SHOWN:
        print(f"  ... and {len(problems) - MAX_PROBLEMS_SHOWN} more")
    raise SystemExit(1)


if __name__ == "__main__":
    main()
