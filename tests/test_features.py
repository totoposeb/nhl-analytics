"""Tests for src/features.py, on small synthetic games."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from features import (
    ELO_HOME_ADVANTAGE,
    ELO_K,
    EWM_HALF_LIFE,
    FEATURE_COLUMNS,
    MAX_REST_DAYS,
    PRIORS,
    SEASON_CARRYOVER,
    SPLIT_COLUMNS,
    build_features,
    make_splits,
    parse_boxscore,
)

TEAMS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
RESULT_COLUMNS = [
    "home_score", "away_score", "home_goals", "away_goals",
    "home_shots", "away_shots", "outcome",
]
CHECKED_COLUMNS = [*FEATURE_COLUMNS, "elo_home_win_prob"]
ALPHA = 1 - 0.5 ** (1 / EWM_HALF_LIFE)
P_EQUAL = 1 / (1 + 10 ** (-ELO_HOME_ADVANTAGE / 400))  # Elo, home vs. an equal team


def ewm(prior: float, observed: float) -> float:
    """One step of an exponentially weighted average."""
    return prior + ALPHA * (observed - prior)


def game_row(
    game_id: int,
    date: str,
    home: str,
    away: str,
    home_goals: int,
    away_goals: int,
    season: int = 20212022,
    home_shots: int = 30,
    away_shots: int = 20,
) -> dict[str, object]:
    """A game decided in regulation, with the columns of the game table."""
    return {
        "game_id": game_id,
        "season": season,
        "date": pd.Timestamp(date),
        "home_team": home,
        "away_team": away,
        "home_score": home_goals,
        "away_score": away_goals,
        "home_goals": home_goals,
        "away_goals": away_goals,
        "home_shots": home_shots,
        "away_shots": away_shots,
        "outcome": "REG",
        "home_win": int(home_goals > away_goals),
    }


def random_result(rng: np.random.Generator) -> dict[str, object]:
    """A plausible random result, with the same columns as the game table."""
    home_goals, away_goals = (int(g) for g in rng.integers(0, 7, size=2))
    outcome = "REG"
    home_score, away_score = home_goals, away_goals
    if home_goals == away_goals:
        outcome = str(rng.choice(["OT", "SO"]))
        home_wins = bool(rng.integers(0, 2))
        if outcome == "OT":  # the overtime goal is a real goal
            home_goals += home_wins
            away_goals += not home_wins
        home_score = home_goals + home_wins
        away_score = away_goals + (not home_wins)
    return {
        "home_score": home_score,
        "away_score": away_score,
        "home_goals": home_goals,
        "away_goals": away_goals,
        "home_shots": int(rng.integers(15, 45)),
        "away_shots": int(rng.integers(15, 45)),
        "outcome": outcome,
        "home_win": int(home_score > away_score),
    }


def make_games(seasons: tuple[int, ...] = (20212022, 20222023), seed: int = 0) -> pd.DataFrame:
    """Short random seasons of 40 days; each team plays at most once a day."""
    rng = np.random.default_rng(seed)
    rows = []
    for season in seasons:
        start = f"{str(season)[:4]}-10-01"
        for date in pd.date_range(start, periods=40, freq="D"):
            order = rng.permutation(TEAMS)
            for home, away in zip(order[0::2], order[1::2]):
                if rng.random() < 0.3:  # some teams rest
                    continue
                rows.append({
                    "game_id": len(rows) + 1,
                    "season": season,
                    "date": date,
                    "home_team": str(home),
                    "away_team": str(away),
                    **random_result(rng),
                })
    return pd.DataFrame(rows)


# --- No information from the game itself or from later games ---


@pytest.mark.parametrize("cutoff", ["2021-10-01", "2021-10-15", "2022-10-01", "2022-10-20"])
def test_features_only_use_earlier_dates(cutoff: str) -> None:
    """Changing every result from the cutoff date on must not change any feature
    of the games played up to that date, including the cutoff date itself."""
    games = make_games()
    altered = games.copy()
    rng = np.random.default_rng(1)
    for index in altered.index[altered["date"] >= cutoff]:
        for column, value in random_result(rng).items():
            altered.loc[index, column] = value

    original = build_features(games)
    changed = build_features(altered)

    until_cutoff = original["date"] <= cutoff
    pd.testing.assert_frame_equal(
        original.loc[until_cutoff, CHECKED_COLUMNS],
        changed.loc[until_cutoff, CHECKED_COLUMNS],
    )
    # Sanity check: later games do see the changes, so the test can fail.
    if (~until_cutoff).any():
        assert not original.loc[~until_cutoff, CHECKED_COLUMNS].equals(
            changed.loc[~until_cutoff, CHECKED_COLUMNS]
        )


# --- Values computed by hand ---


def test_one_game_updates_elo_and_averages() -> None:
    games = pd.DataFrame([
        game_row(1, "2021-10-01", "AAA", "BBB", 4, 1, home_shots=30, away_shots=20),
        game_row(2, "2021-10-03", "AAA", "BBB", 2, 3),
    ])
    first, second = (row for _, row in build_features(games).iterrows())

    assert first["elo_home_win_prob"] == pytest.approx(P_EQUAL)
    change = ELO_K * (1 - P_EQUAL)
    assert second["home_elo"] == pytest.approx(PRIORS["elo"] + change)
    assert second["away_elo"] == pytest.approx(PRIORS["elo"] - change)
    assert second["diff_elo"] == pytest.approx(2 * change)
    assert second["elo_home_win_prob"] == pytest.approx(
        1 / (1 + 10 ** (-(2 * change + ELO_HOME_ADVANTAGE) / 400))
    )

    assert second["home_win_rate"] == pytest.approx(ewm(PRIORS["win_rate"], 1))
    assert second["away_win_rate"] == pytest.approx(ewm(PRIORS["win_rate"], 0))
    assert second["home_goals_for"] == pytest.approx(ewm(PRIORS["goals_for"], 4))
    assert second["home_goals_against"] == pytest.approx(ewm(PRIORS["goals_against"], 1))
    assert second["away_goals_for"] == pytest.approx(ewm(PRIORS["goals_for"], 1))
    assert second["away_goals_against"] == pytest.approx(ewm(PRIORS["goals_against"], 4))
    assert second["home_shot_share"] == pytest.approx(ewm(PRIORS["shot_share"], 30 / 50))
    assert second["away_shot_share"] == pytest.approx(ewm(PRIORS["shot_share"], 20 / 50))


def test_rest_days_and_back_to_back() -> None:
    games = pd.DataFrame([
        game_row(1, "2021-10-01", "AAA", "BBB", 3, 1),  # first games
        game_row(2, "2021-10-02", "AAA", "CCC", 3, 1),  # AAA plays two days in a row
        game_row(3, "2021-10-04", "BBB", "AAA", 3, 1),  # BBB: 3 days, AAA: 2 days
        game_row(4, "2021-10-30", "AAA", "BBB", 3, 1),  # long break
    ])
    f = build_features(games).set_index("game_id")

    assert (f.loc[1, "home_rest_days"], f.loc[1, "home_back_to_back"]) == (MAX_REST_DAYS, 0)
    assert (f.loc[2, "home_rest_days"], f.loc[2, "home_back_to_back"]) == (1, 1)
    assert (f.loc[2, "away_rest_days"], f.loc[2, "away_back_to_back"]) == (MAX_REST_DAYS, 0)
    assert f.loc[2, "diff_rest_days"] == 1 - MAX_REST_DAYS
    assert (f.loc[3, "home_rest_days"], f.loc[3, "away_rest_days"]) == (3, 2)
    assert f.loc[3, "away_back_to_back"] == 0  # 2 days of rest is not a back-to-back
    assert f.loc[4, "home_rest_days"] == MAX_REST_DAYS


def test_new_season_regresses_every_rating() -> None:
    games = pd.DataFrame([
        game_row(1, "2021-10-01", "AAA", "BBB", 4, 1, home_shots=30, away_shots=20),
        game_row(2, "2022-10-01", "AAA", "BBB", 2, 3, season=20222023),
    ])
    second = build_features(games).iloc[1]

    end_of_season = {
        "elo": PRIORS["elo"] + ELO_K * (1 - P_EQUAL),
        "win_rate": ewm(PRIORS["win_rate"], 1),
        "goals_for": ewm(PRIORS["goals_for"], 4),
        "goals_against": ewm(PRIORS["goals_against"], 1),
        "shot_share": ewm(PRIORS["shot_share"], 30 / 50),
    }
    for name, value in end_of_season.items():
        prior = PRIORS[name]
        assert second[f"home_{name}"] == pytest.approx(prior + SEASON_CARRYOVER * (value - prior))


def test_first_games_use_the_priors() -> None:
    features = build_features(make_games())
    first_day = features[features["date"] == features["date"].min()]
    for name, prior in PRIORS.items():
        assert (first_day[f"home_{name}"] == prior).all()
        assert (first_day[f"away_{name}"] == prior).all()


def test_expansion_team_starts_at_the_priors() -> None:
    games = make_games(seasons=(20212022,))
    debut = pd.DataFrame([game_row(10_000, "2022-10-01", "NEW", "AAA", 2, 1, season=20222023)])
    row = build_features(pd.concat([games, debut], ignore_index=True)).set_index("game_id").loc[10_000]

    for name, prior in PRIORS.items():
        assert row[f"home_{name}"] == prior
    assert row["home_rest_days"] == MAX_REST_DAYS
    assert row["away_elo"] != PRIORS["elo"]  # AAA keeps its history


def test_relocated_team_keeps_its_history() -> None:
    """A team that plays as ARI and then as UTA gets exactly the same features as
    if it had kept one name."""
    games = make_games()
    relocated = games.copy()
    second_season = relocated["season"] == 20222023
    for side in ("home_team", "away_team"):
        relocated.loc[~second_season & (relocated[side] == "AAA"), side] = "ARI"
        relocated.loc[second_season & (relocated[side] == "AAA"), side] = "UTA"

    pd.testing.assert_frame_equal(
        build_features(games)[CHECKED_COLUMNS], build_features(relocated)[CHECKED_COLUMNS]
    )


def test_result_does_not_depend_on_row_order_or_index() -> None:
    games = make_games()
    shuffled = games.sample(frac=1, random_state=0)
    shuffled.index = [0] * len(shuffled)  # arbitrary, even repeated, index labels

    expected = build_features(games).set_index("game_id")[CHECKED_COLUMNS].sort_index()
    actual = build_features(shuffled).set_index("game_id")[CHECKED_COLUMNS].sort_index()
    pd.testing.assert_frame_equal(actual, expected)


# --- Parsing and splits ---


@pytest.mark.parametrize(
    ("outcome", "home_score", "away_score", "home_goals", "away_goals"),
    [
        ("REG", 4, 2, 4, 2),
        ("OT", 2, 3, 2, 3),  # the overtime goal is a real goal
        ("SO", 3, 2, 2, 2),  # home team wins the shootout
        ("SO", 1, 2, 1, 1),  # away team wins the shootout
    ],
)
def test_parse_boxscore_goals(
    outcome: str, home_score: int, away_score: int, home_goals: int, away_goals: int
) -> None:
    box = {
        "id": 2023020001,
        "season": 20232024,
        "gameDate": "2023-10-10",
        "homeTeam": {"abbrev": "AAA", "score": home_score, "sog": 30},
        "awayTeam": {"abbrev": "BBB", "score": away_score, "sog": 25},
        "gameOutcome": {"lastPeriodType": outcome},
    }
    row = parse_boxscore(box)
    assert (row["home_score"], row["away_score"]) == (home_score, away_score)
    assert (row["home_goals"], row["away_goals"]) == (home_goals, away_goals)
    assert row["home_win"] == int(home_score > away_score)


def test_splits_have_their_seasons_and_no_results() -> None:
    games = make_games(seasons=(20152016, 20212022, 20232024, 20252026))
    splits = make_splits(build_features(games))

    assert set(splits) == {"train", "validation", "test"}
    assert set(splits["train"]["season"]) == {20212022}
    assert set(splits["validation"]["season"]) == {20232024}
    assert set(splits["test"]["season"]) == {20252026}  # 2015-16 is history only
    for part in splits.values():
        assert list(part.columns) == SPLIT_COLUMNS
        assert not set(RESULT_COLUMNS) & set(part.columns)
