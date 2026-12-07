"""Build the game table, the pre-game features and the train/validation/test splits.

Reads the raw data downloaded by download.py and writes to data/processed/:

    games.csv                         one row per regular-season game and its result
    features.csv                      every game with its pre-game features and split
    train.csv, validation.csv, test.csv

No feature may use information from the game itself or from later games. Games
are processed day by day: first the features of all the games of a day are
computed from each team's state, and only then are the states updated with that
day's results. So every feature only uses games played on earlier dates.

Usage:
    poetry run python src/features.py
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from download import DEFAULT_RAW_DIR

DEFAULT_PROCESSED_DIR = DEFAULT_RAW_DIR.parent / "processed"

TRAIN_SEASONS = [20162017, 20172018, 20182019, 20212022, 20222023]
VALIDATION_SEASONS = [20232024, 20242025]
TEST_SEASONS = [20252026]
SPLITS = ("train", "validation", "test")
# Any other season (2015-16 and the COVID seasons 2019-20 and 2020-21) is only
# used as history for the features: its games are in no split.
SPLIT_BY_SEASON = (
    {season: "train" for season in TRAIN_SEASONS}
    | {season: "validation" for season in VALIDATION_SEASONS}
    | {season: "test" for season in TEST_SEASONS}
)

# Utah took over Arizona's roster and hockey operations in 2024, so for the
# history-based features they are the same team.
TEAM_ALIASES = {"ARI": "UTA"}

# Team ratings and their starting values (also the league mean they regress to).
# Elo is updated after every game; the others are exponentially weighted
# averages of the team's recent games.
PRIORS = {
    "elo": 1500.0,
    "win_rate": 0.5,
    "goals_for": 3.0,  # goals per game, roughly the league average
    "goals_against": 3.0,
    "shot_share": 0.5,  # shots for / (shots for + shots against)
}

# ELO_K, EWM_HALF_LIFE and SEASON_CARRYOVER were chosen on the train seasons only:
# Elo log loss for the first and last, single-feature AUC for the half-life.
# Results barely change for K between 8 and 12 or half-lives above 40.
ELO_K = 10.0
# Rating points. Between equal teams the home team then wins 54.3% of the time,
# close to the home win rate of the train seasons (54.4%). Every game gets it: the
# API's neutralSite flag is not used, because it also marks outdoor games in the
# home team's own city, and truly neutral games (about 2 a season) are too few to matter.
ELO_HOME_ADVANTAGE = 30.0
EWM_HALF_LIFE = 40.0  # games; a game this many games ago weighs half as much as the last one
# At the start of a season, every rating moves part of the way back to the league
# mean, because rosters change in the offseason (1 = no change, 0 = full reset).
SEASON_CARRYOVER = 0.7
MAX_REST_DAYS = 5  # longer breaks (offseason, All-Star break) count as this many days

TEAM_FEATURES = [*PRIORS, "rest_days", "back_to_back"]
FEATURE_COLUMNS = [
    *(f"home_{name}" for name in TEAM_FEATURES),
    *(f"away_{name}" for name in TEAM_FEATURES),
    *(f"diff_{name}" for name in TEAM_FEATURES),
]
TARGET = "home_win"
ID_COLUMNS = ["game_id", "season", "date", "home_team", "away_team"]
# The split files only keep what a model may use: ids, features, the Elo
# baseline and the target. Scores, goals and shots stay out.
SPLIT_COLUMNS = [*ID_COLUMNS, *FEATURE_COLUMNS, "elo_home_win_prob", TARGET]


@dataclass
class TeamState:
    """What is known about a team before its next game."""

    values: dict[str, float] = field(default_factory=lambda: dict(PRIORS))
    season: int | None = None
    last_date: pd.Timestamp | None = None

    def regress_to_mean(self, carryover: float) -> None:
        for name, prior in PRIORS.items():
            self.values[name] = prior + carryover * (self.values[name] - prior)

    def record_game(
        self,
        won: int,
        goals_for: int,
        goals_against: int,
        shots_for: int,
        shots_against: int,
        alpha: float,
        date: pd.Timestamp,
    ) -> None:
        """Update the weighted averages with a finished game."""
        shots = shots_for + shots_against
        observed = {
            "win_rate": won,
            "goals_for": goals_for,
            "goals_against": goals_against,
            "shot_share": shots_for / shots if shots else 0.5,
        }
        for name, value in observed.items():
            self.values[name] += alpha * (value - self.values[name])
        self.last_date = date


def team_key(team: str) -> str:
    """Key of a team's history; a relocated team shares it with its old name."""
    return TEAM_ALIASES.get(team, team)


def parse_boxscore(box: dict[str, Any]) -> dict[str, Any]:
    """One row of the game table from a raw boxscore."""
    home, away = box["homeTeam"], box["awayTeam"]
    outcome = box["gameOutcome"]["lastPeriodType"]
    home_win = home["score"] > away["score"]
    # The final score of a shootout gives the winner one extra goal. Remove it so
    # that goals only count goals scored during play.
    shootout = outcome == "SO"
    return {
        "game_id": box["id"],
        "season": box["season"],
        "date": box["gameDate"],
        "home_team": home["abbrev"],
        "away_team": away["abbrev"],
        "home_score": home["score"],
        "away_score": away["score"],
        "home_goals": home["score"] - int(shootout and home_win),
        "away_goals": away["score"] - int(shootout and not home_win),
        "home_shots": home["sog"],
        "away_shots": away["sog"],
        "outcome": outcome,
        TARGET: int(home_win),
    }


def load_games(raw_dir: Path) -> pd.DataFrame:
    """Game table with every downloaded regular-season game, in date order."""
    rows = [
        parse_boxscore(json.loads(path.read_text(encoding="utf-8")))
        for path in sorted((raw_dir / "boxscores").glob("*/*.json"))
    ]
    games = pd.DataFrame(rows)
    games["date"] = pd.to_datetime(games["date"])
    return games.sort_values(["date", "game_id"], ignore_index=True)


def elo_home_win_prob(
    home_elo: float, away_elo: float, home_advantage: float = ELO_HOME_ADVANTAGE
) -> float:
    """Probability that the home team wins according to Elo."""
    return 1.0 / (1.0 + 10.0 ** ((away_elo - home_elo - home_advantage) / 400.0))


def build_features(
    games: pd.DataFrame,
    elo_k: float = ELO_K,
    home_advantage: float = ELO_HOME_ADVANTAGE,
    half_life: float = EWM_HALF_LIFE,
    carryover: float = SEASON_CARRYOVER,
) -> pd.DataFrame:
    """Add the pre-game features of every game to the game table.

    `games` must have the columns of `load_games`. The result has those columns
    plus FEATURE_COLUMNS and elo_home_win_prob (the Elo baseline). Its rows are
    sorted by date and game_id with a new index, so join it with other tables on
    game_id, never on the index.
    """
    games = games.sort_values(["date", "game_id"], ignore_index=True)
    alpha = 1.0 - 0.5 ** (1.0 / half_life)
    states: dict[str, TeamState] = {}

    def state_for(team: str, season: int) -> TeamState:
        """The team's state; on its first game of a season, regressed to the mean."""
        state = states.setdefault(team_key(team), TeamState())
        if state.season != season:
            if state.season is not None:
                state.regress_to_mean(carryover)
            state.season = season
        return state

    def pregame(state: TeamState, date: pd.Timestamp) -> dict[str, float]:
        if state.last_date is None:
            rest = MAX_REST_DAYS
        else:
            rest = min((date - state.last_date).days, MAX_REST_DAYS)
        return {**state.values, "rest_days": rest, "back_to_back": int(rest == 1)}

    rows: dict[int, dict[str, float]] = {}
    for date, day in games.groupby("date", sort=True):
        # 1. Features of the day's games, from what was known before the day. This
        #    also creates new teams and regresses teams that start a new season.
        for game in day.itertuples():
            home = pregame(state_for(game.home_team, game.season), date)
            away = pregame(state_for(game.away_team, game.season), date)
            rows[game.Index] = (
                {f"home_{name}": value for name, value in home.items()}
                | {f"away_{name}": value for name, value in away.items()}
                | {f"diff_{name}": home[name] - away[name] for name in home}
                | {"elo_home_win_prob": elo_home_win_prob(home["elo"], away["elo"], home_advantage)}
            )

        # 2. Only now, update the teams with the day's results.
        for game in day.itertuples():
            home = states[team_key(game.home_team)]
            away = states[team_key(game.away_team)]
            expected = elo_home_win_prob(home.values["elo"], away.values["elo"], home_advantage)
            change = elo_k * (game.home_win - expected)
            home.values["elo"] += change
            away.values["elo"] -= change
            home.record_game(
                game.home_win, game.home_goals, game.away_goals,
                game.home_shots, game.away_shots, alpha, date,
            )
            away.record_game(
                1 - game.home_win, game.away_goals, game.home_goals,
                game.away_shots, game.home_shots, alpha, date,
            )

    if len(rows) != len(games):
        raise RuntimeError(f"Built features for {len(rows)} of {len(games)} games.")
    features = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    return pd.concat([games, features], axis=1)


def season_split(seasons: pd.Series) -> pd.Series:
    """Split of each season: train, validation, test or history."""
    return seasons.map(SPLIT_BY_SEASON).fillna("history")


def make_splits(features: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Train, validation and test sets, with only SPLIT_COLUMNS."""
    split = season_split(features["season"])
    return {
        name: features.loc[split == name, SPLIT_COLUMNS].reset_index(drop=True)
        for name in SPLITS
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build features and dataset splits.")
    parser.add_argument(
        "--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="folder with the raw data"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=DEFAULT_PROCESSED_DIR, help="output folder"
    )
    args = parser.parse_args()

    games = load_games(args.raw_dir)
    print(f"Loaded {len(games)} games from {games['season'].nunique()} seasons.")

    features = build_features(games)
    missing = int(features[[*FEATURE_COLUMNS, "elo_home_win_prob"]].isna().sum().sum())
    if missing:
        raise SystemExit(f"{missing} missing feature values; this should not happen.")
    features["split"] = season_split(features["season"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    games.to_csv(args.out_dir / "games.csv", index=False)
    features.to_csv(args.out_dir / "features.csv", index=False)
    for name, part in make_splits(features).items():
        part.to_csv(args.out_dir / f"{name}.csv", index=False)
        seasons = ", ".join(str(s) for s in sorted(part["season"].unique()))
        print(
            f"{name:>10}: {len(part):5d} games | seasons {seasons} | "
            f"home win {part[TARGET].mean():.1%}"
        )
    print(f"\nWrote games.csv, features.csv and the splits to {args.out_dir}")


if __name__ == "__main__":
    main()
