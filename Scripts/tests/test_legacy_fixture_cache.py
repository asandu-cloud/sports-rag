"""The legacy season scripts' per-match cache (D138): no network, no shared files."""
import json
from datetime import datetime, timedelta, timezone

import pytest

from Scripts import legacy_fixture_cache as cache
from Scripts.football_http import ApiFootballResponseError

NOW = datetime(2026, 12, 2, 9, tzinfo=timezone.utc)
OLD = (NOW - timedelta(days=10)).isoformat()
YESTERDAY = (NOW - timedelta(hours=20)).isoformat()


class Fetch:
    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def __call__(self, fid):
        self.calls.append(fid)
        answer = self.answers[fid]
        if isinstance(answer, Exception):
            raise answer
        return answer


def rows(fid, *teams):
    return [{"fixture_id": fid, "fixture": f"F{fid}", "team": team} for team in teams]


def collect(tmp_path, ids, kickoffs, fetch, now=NOW, **kw):
    return cache.collect_season("Test team stats", ids, kickoffs=kickoffs, fetch=fetch, output_dir=tmp_path,
                                pattern="*team_fixture_stats_2026.json", kind="team", season=2026, now=now,
                                sleep=lambda _: None, **kw)


def seed_file(tmp_path, data):
    (tmp_path / "team_fixture_stats_2026.json").write_text(json.dumps(data))


def test_first_run_reuses_the_saved_season_and_downloads_only_the_new_match(tmp_path):
    seed_file(tmp_path, rows(1, "A", "B") + rows(2, "C", "D"))
    fetch = Fetch({3: rows(3, "E", "F")})
    out = collect(tmp_path, [1, 2, 3], {1: OLD, 2: OLD, 3: YESTERDAY}, fetch)
    assert out == rows(1, "A", "B") + rows(2, "C", "D") + rows(3, "E", "F")
    assert fetch.calls == [3]
    assert collect(tmp_path, [1, 2, 3], {1: OLD, 2: OLD, 3: YESTERDAY}, Fetch({})) == out


def test_a_match_fetched_before_it_settled_is_fetched_once_more_after_48_hours(tmp_path):
    seed_file(tmp_path, [])
    collect(tmp_path, [3], {3: YESTERDAY}, Fetch({3: rows(3, "E", "F")}))
    later = NOW + timedelta(days=2)
    corrected = rows(3, "E", "F*")
    fetch = Fetch({3: corrected})
    assert collect(tmp_path, [3], {3: YESTERDAY}, fetch, now=later) == corrected
    assert fetch.calls == [3]
    again = Fetch({})
    assert collect(tmp_path, [3], {3: YESTERDAY}, again, now=later + timedelta(days=1)) == corrected
    assert again.calls == []


def test_a_failed_match_is_skipped_reported_and_tried_again_next_run(tmp_path, capsys):
    seed_file(tmp_path, rows(1, "A", "B"))
    fetch = Fetch({2: ApiFootballResponseError("API-Football /fixtures/statistics failed after 3 attempts")})
    out = collect(tmp_path, [1, 2], {1: OLD, 2: YESTERDAY}, fetch)
    assert out == rows(1, "A", "B")
    status = json.loads((tmp_path / ".fixture_cache_team_2026.status.json").read_text())
    assert status["failed"] == [2] and status["downloaded"] == 0 and status["reused"] == 1
    assert "1 failed" in capsys.readouterr().out
    retry = Fetch({2: rows(2, "C", "D")})
    assert collect(tmp_path, [1, 2], {1: OLD, 2: YESTERDAY}, retry) == rows(1, "A", "B") + rows(2, "C", "D")
    assert retry.calls == [2]


def test_a_failed_refetch_keeps_the_rows_already_held(tmp_path):
    seed_file(tmp_path, [])
    collect(tmp_path, [3], {3: YESTERDAY}, Fetch({3: rows(3, "E", "F")}))
    fetch = Fetch({3: ApiFootballResponseError("ConnectionError")})
    assert collect(tmp_path, [3], {3: YESTERDAY}, fetch, now=NOW + timedelta(days=2)) == rows(3, "E", "F")


def test_the_daily_request_limit_stops_all_further_downloads_in_the_run(tmp_path):
    seed_file(tmp_path, rows(1, "A", "B"))
    limit = ApiFootballResponseError("API-Football /fixtures/statistics: {'requests': 'You have reached the request "
                                     "limit for the day'}")
    fetch = Fetch({2: limit, 3: rows(3, "E", "F")})
    assert collect(tmp_path, [1, 2, 3], {1: OLD, 2: YESTERDAY, 3: YESTERDAY}, fetch) == rows(1, "A", "B")
    assert fetch.calls == [2]
    status = json.loads((tmp_path / ".fixture_cache_team_2026.status.json").read_text())
    assert status["stopped"] and status["failed"] == [2, 3]


def test_a_match_without_provider_statistics_is_asked_again_for_14_days_only(tmp_path):
    seed_file(tmp_path, [])
    fetch = Fetch({4: []})
    collect(tmp_path, [4], {4: YESTERDAY}, fetch)
    collect(tmp_path, [4], {4: YESTERDAY}, fetch, now=NOW + timedelta(days=3))
    collect(tmp_path, [4], {4: YESTERDAY}, fetch, now=NOW + timedelta(days=15))
    assert fetch.calls == [4, 4]


def test_player_rows_are_seeded_by_match_name_and_a_repeated_name_is_downloaded(tmp_path):
    saved = [{"fixture": "A vs B", "team": "A", "player_id": 1}, {"fixture": "C vs D", "team": "C", "player_id": 2}]
    (tmp_path / "player_fixture_stats_2026.json").write_text(json.dumps(saved))
    names = {1: "A vs B", 2: "C vs D", 3: "C vs D"}
    fetch = Fetch({2: [saved[1]], 3: [{"fixture": "C vs D", "team": "C", "player_id": 9}]})
    out = cache.collect_season("Test player stats", [1, 2, 3], kickoffs={1: OLD, 2: OLD, 3: OLD}, fetch=fetch,
                               output_dir=tmp_path, pattern="*player_fixture_stats_2026.json", kind="player",
                               season=2026, names=names, now=NOW, sleep=lambda _: None)
    assert fetch.calls == [2, 3]
    assert [r["player_id"] for r in out] == [1, 2, 9]


def test_cache_and_status_live_beside_the_outputs_and_are_replaced_whole(tmp_path):
    seed_file(tmp_path, rows(1, "A", "B"))
    collect(tmp_path, [1], {1: OLD}, Fetch({}))
    stored = json.loads((tmp_path / ".fixture_cache_team_2026.json").read_text())
    assert stored["1"]["rows"] == rows(1, "A", "B")
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("kickoff", [None, "not a date"])
def test_an_unknown_kickoff_still_downloads_a_new_match_once(tmp_path, kickoff):
    seed_file(tmp_path, [])
    fetch = Fetch({5: rows(5, "G", "H")})
    collect(tmp_path, [5], {5: kickoff}, fetch)
    collect(tmp_path, [5], {5: kickoff}, fetch, now=NOW + timedelta(days=5))
    assert fetch.calls == [5]


def test_seeded_player_rows_get_back_the_whole_numbers_the_saved_table_turned_into_floats(tmp_path):
    saved = [{"fixture": "A vs B", "team": "A", "player_id": 1, "minutes": 90, "accurate_passes": 14.0,
              "pass_accuracy_%": 100.0, "rating": "7"}]
    (tmp_path / "player_fixture_stats_2026.json").write_text(json.dumps(saved))
    out = cache.collect_season("Test player stats", [1], kickoffs={1: OLD}, fetch=Fetch({}), output_dir=tmp_path,
                               pattern="*player_fixture_stats_2026.json", kind="player", season=2026,
                               names={1: "A vs B"}, now=NOW, sleep=lambda _: None)
    assert out[0]["accurate_passes"] == 14 and type(out[0]["accurate_passes"]) is int
    assert type(out[0]["pass_accuracy_%"]) is float and out[0]["rating"] == "7"


def test_seeded_team_rows_rebuild_their_figures_from_the_provider_evidence(tmp_path):
    evidence = {"schema": "api-football-team-statistics.v1", "fixture_id": 1, "team_id": 42,
                "observed_at": OLD, "values": {"goals_prevented": "-0.00", "Ball Possession": "55%"}}
    seed_file(tmp_path, [{"fixture_id": 1, "team": "A", "goals_prevented": 0.0, "Ball Possession": 0.55,
                          "_provider_statistics": evidence}])
    out = collect(tmp_path, [1], {1: OLD}, Fetch({}))
    assert str(out[0]["goals_prevented"]) == "-0.0" and out[0]["Ball Possession"] == 0.55
    assert out[0]["_provider_statistics"] == evidence
