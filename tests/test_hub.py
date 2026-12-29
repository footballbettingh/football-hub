"""The web layer: link modes, the control strip, the job runner, the pages.

The failures worth catching here are the quiet ones — a static export whose
links point at server routes and 404 on GitHub Pages, a job that dies without
saying so, a page that renders an empty table instead of admitting the data is
missing.
"""

import json
import re
from datetime import datetime
import time

import pandas as pd
import pytest

from hub import (artifacts, card, components as c, export, leagues, ledger,
                 pages)


# -- league names ----------------------------------------------------------

def test_codes_become_names():
    assert leagues.label("SA") == "Serie A"
    assert leagues.label("PD") == "La Liga"
    assert leagues.label("ELC").startswith("Championship")


def test_names_shared_by_two_countries_carry_the_country():
    """Three leagues are called "Super League" and two "Championship". Without
    the country the dropdown has duplicate entries that pick different data."""
    assert leagues.label("PL") == "Premier League (England)"
    assert leagues.label("RUS-PREMIERL") == "Premier League (Russia)"
    assert leagues.label("ELC") == "Championship (England)"
    assert leagues.label("SCH") == "Championship (Scotland)"


def test_a_set_without_a_collision_keeps_the_short_name():
    """Disambiguating against every league on earth turns "Premier League" into
    three wrapped lines in a table column, to resolve an ambiguity that is not
    on the page."""
    labels = leagues.labels_for(["PL", "SA", "PD"])
    assert labels["PL"] == "Premier League"


def test_a_set_with_a_collision_gets_both_countries():
    labels = leagues.labels_for(["PL", "RUS-PREMIERL", "SA"])
    assert labels["PL"] == "Premier League (England)"
    assert labels["RUS-PREMIERL"] == "Premier League (Russia)"
    assert labels["SA"] == "Serie A"


def test_labels_for_passes_unknown_codes_through():
    assert leagues.labels_for(["PL", "ZZZ"])["ZZZ"] == "ZZZ"


def test_an_unknown_code_is_left_alone():
    """A new competition appearing in the data must show as its code, not as
    a blank cell or a crash."""
    assert leagues.label("XYZ-NEWLEAGUE") == "XYZ-NEWLEAGUE"


def test_every_sport_key_maps_back_to_exactly_one_competition():
    assert len(leagues.BY_SPORT) == len(leagues.SPORT_KEYS)


def test_every_mapped_league_has_a_name():
    assert not set(leagues.SPORT_KEYS) - set(leagues.NAMES)


def test_no_league_is_mapped_onto_a_cup():
    """The first draft pointed the National League at `soccer_england_efl_cup`
    — a live key for a different competition, which would have priced cup ties
    against National League strengths and never raised a thing."""
    cups = ("cup", "pokal", "libertadores", "sudamericana", "qualification",
            "nations_league", "leagues_cup")
    for code, sport in leagues.SPORT_KEYS.items():
        assert not any(word in sport for word in cups), f"{code} -> {sport}"


# -- links: the one thing both delivery modes share ------------------------

# -- leagues whose results have stopped arriving ---------------------------

def _results(rows):
    """rows: (competition, last result date)."""
    return pd.DataFrame([{"competition": comp, "date": pd.Timestamp(day)}
                         for comp, day in rows])


def _listed(rows):
    """rows: (competition, kick-off in UTC) — fixtures the price feed listed."""
    return pd.DataFrame([{"competition": comp, "date": kickoff[:10],
                          "commence_time": kickoff} for comp, kickoff in rows],
                        columns=["competition", "date", "commence_time"])


# Russia's results stopped after 2 August; the price feed went on listing it.
RUSSIA_PLAYED = [("RUS-PREMIERL", "2026-08-08T16:30:00Z"),
                 ("RUS-PREMIERL", "2026-08-15T16:30:00Z")]


def test_a_league_still_publishing_results_is_not_quiet():
    frame = _results([("PL", "2026-09-06"), ("SA", "2026-08-31")])
    listed = _listed([("PL", "2026-08-23T14:00:00Z"), ("SA", "2026-08-24T18:45:00Z")])
    assert leagues.quiet(frame, today="2026-09-10", listed=listed) == set()


def test_a_league_that_has_stopped_publishing_is():
    """The case this exists for. The Odds API still listed Russia's Premier
    League as in season and still sold prices for it, five weeks after the
    results feed went silent."""
    frame = _results([("PL", "2026-09-06"), ("RUS-PREMIERL", "2026-08-02")])
    listed = _listed(RUSSIA_PLAYED + [("PL", "2026-08-23T14:00:00Z")])
    assert leagues.quiet(frame, today="2026-09-10", listed=listed) == {"RUS-PREMIERL"}


def test_quiet_is_measured_against_the_clock_it_is_given():
    frame = _results([("RUS-PREMIERL", "2026-08-02")])
    listed = _listed(RUSSIA_PLAYED)
    assert leagues.quiet(frame, today="2026-08-20", listed=listed) == set()
    assert leagues.quiet(frame, today="2026-08-24", listed=listed) == {"RUS-PREMIERL"}


def test_an_empty_history_leaves_every_league_alone():
    """Never mistake having no data for having a broken feed — on a fresh
    install that would silently price nothing at all."""
    empty = pd.DataFrame(columns=["competition", "date"])
    assert leagues.quiet(empty, listed=_listed(RUSSIA_PLAYED)) == set()
    assert leagues.quiet(None) == set()


def test_a_league_nobody_has_seen_play_is_owed_nothing():
    """No listed match, no evidence. Silence from the results file is only a
    broken feed once the price feed shows there was something to report."""
    frame = _results([("RUS-PREMIERL", "2026-08-02")])
    assert leagues.quiet(frame, today="2026-09-10") == set()
    assert leagues.quiet(frame, today="2026-09-10", listed=_listed([])) == set()


def test_a_league_between_seasons_is_not_quiet():
    """The mistake the old rule made every August. Measured as three weeks
    since the newest result, every league read as dead in mid-August with its
    last result in May, and the opening round of every season went unpriced.
    Last season's final round is in the price files too — but it was played
    and it has its result, so it is owed nothing."""
    frame = _results([("PL", "2026-05-24")])
    listed = _listed([("PL", "2026-05-24T15:00:00Z"), ("PL", "2026-08-15T14:00:00Z")])
    assert leagues.quiet(frame, today="2026-08-14", listed=listed) == set()
    assert leagues.quiet(frame, today="2026-08-20", listed=listed) == set()
    # Two weeks after the opening round with still nothing, the feed has broken.
    assert leagues.quiet(frame, today="2026-08-30", listed=listed) == {"PL"}


def test_a_league_back_from_a_winter_break_is_not_quiet():
    """Three weeks off over Christmas is a break, not a dead feed. The old rule
    called it one the day after the first round back."""
    frame = _results([("BL1", "2025-12-21")])
    listed = _listed([("BL1", "2025-12-21T16:30:00Z"), ("BL1", "2026-01-10T14:30:00Z")])
    assert leagues.quiet(frame, today="2026-01-12", listed=listed) == set()


def test_a_late_kick_off_in_utc_is_not_read_as_a_missing_result():
    """An evening match in Buenos Aires starts after midnight UTC, so the price
    feed dates it a day later than the results file does. It has its result,
    and the break that follows must not make it look owed one."""
    frame = _results([("ARG-LIGAPROF", "2026-09-05")])
    listed = _listed([("ARG-LIGAPROF", "2026-09-06T00:30:00Z")])
    assert leagues.quiet(frame, today="2026-10-01", listed=listed) == set()


def test_a_quiet_league_comes_back_the_day_results_resume():
    frame = _results([("RUS-PREMIERL", "2026-08-02")])
    listed = _listed(RUSSIA_PLAYED)
    assert leagues.quiet(frame, today="2026-09-10", listed=listed) == {"RUS-PREMIERL"}
    resumed = pd.concat([frame, _results([("RUS-PREMIERL", "2026-09-09")])])
    assert leagues.quiet(resumed, today="2026-09-10", listed=listed) == set()


def _upcoming(rows):
    """rows: (competition, match)."""
    return pd.DataFrame([{"competition": comp, "match": match}
                         for comp, match in rows])


def test_a_league_you_have_taken_on_yourself_stays_on_the_card(capsys, monkeypatch):
    """The opt-in. The feed is still dead — `quiet` still says so — but the
    card keeps pricing it, because you have undertaken to look the results up.
    """
    monkeypatch.setattr(leagues, "GRADED_BY_HAND", {"RUS-PREMIERL"})
    history = _results([("PL", "2026-09-06"), ("RUS-PREMIERL", "2026-08-02")])
    fixtures = _upcoming([("PL", "a v b"), ("RUS-PREMIERL", "c v d")])
    listed = _listed(RUSSIA_PLAYED)

    assert leagues.quiet(history, today="2026-09-10", listed=listed) == {"RUS-PREMIERL"}
    assert leagues.skipped(history, today="2026-09-10", listed=listed) == set()

    kept = card.drop_quiet_leagues(fixtures, history, today="2026-09-10",
                                   listed=listed)

    assert list(kept["match"]) == ["a v b", "c v d"]
    # And it says so, because taking the bet is now a commitment to grade it.
    assert "check and enter yourself" in capsys.readouterr().out


def test_a_quiet_league_never_reaches_the_card(capsys):
    """The guard that matters. Downstream can only describe the bet once it
    exists; this is the only place that stops it being taken."""
    history = _results([("PL", "2026-09-06"), ("RUS-PREMIERL", "2026-08-02")])
    fixtures = _upcoming([("PL", "a v b"), ("RUS-PREMIERL", "c v d"),
                          ("RUS-PREMIERL", "e v f")])

    kept = card.drop_quiet_leagues(fixtures, history, today="2026-09-10",
                                   listed=_listed(RUSSIA_PLAYED))

    assert list(kept["match"]) == ["a v b"]
    assert "Premier League (Russia)" in capsys.readouterr().out


def test_a_card_with_nothing_left_says_why():
    """Rather than the message about every fixture having kicked off, which
    would send someone to fetch prices they already have."""
    history = _results([("RUS-PREMIERL", "2026-08-02")])
    with pytest.raises(SystemExit, match="quiet"):
        card.drop_quiet_leagues(_upcoming([("RUS-PREMIERL", "c v d")]), history,
                                today="2026-09-10", listed=_listed(RUSSIA_PLAYED))


def test_a_healthy_card_is_passed_through_untouched():
    history = _results([("PL", "2026-09-06")])
    fixtures = _upcoming([("PL", "a v b")])
    listed = _listed([("PL", "2026-08-30T14:00:00Z")])
    assert card.drop_quiet_leagues(fixtures, history, today="2026-09-10",
                                   listed=listed) is fixtures


def test_server_links_are_routes_and_static_links_are_files():
    server, static = c.Links("server"), c.Links("static")
    assert server.href("index") == "/"
    assert server.href("fixtures") == "/fixtures"
    assert server.asset("style.css").startswith("/assets/style.css?v=")

    assert static.href("index") == "index.html"
    assert static.href("fixtures") == "fixtures.html"
    # No query string: a static export may be opened over file://.
    assert static.asset("style.css") == "assets/style.css"


def test_served_assets_are_versioned_by_their_own_timestamp(tmp_path, monkeypatch):
    """Otherwise an edited stylesheet stays cached for an hour and the page
    looks unchanged — which reads as a broken edit, not a cached one."""
    stylesheet = tmp_path / "style.css"
    stylesheet.write_text("body{}")
    monkeypatch.setattr(c, "STATIC_DIR", tmp_path)

    first = c.Links("server").asset("style.css")
    import os
    os.utime(stylesheet, (0, 1_700_000_000))
    assert c.Links("server").asset("style.css") != first
    assert c.Links("server").asset("style.css").endswith("?v=1700000000")


def test_only_the_server_is_interactive():
    assert c.Links("server").interactive is True
    assert c.Links("static").interactive is False


def test_unknown_link_mode_is_refused():
    with pytest.raises(ValueError):
        c.Links("github")


# -- layout ----------------------------------------------------------------

def _embedded(html):
    """The page's data block, parsed the way the scripts parse it."""
    match = re.search(r'<script type="application/json" id="page-data">(.*?)</script>',
                      html, re.S)
    return json.loads(match.group(1))


def test_layout_escapes_titles_and_embeds_data():
    html = c.layout(c.Links("static"), "Card <script>", "index", "<p>body</p>",
                    page_data={"rows": [1, 2]})
    assert "&lt;script&gt;" in html
    assert _embedded(html) == {"rows": [1, 2]}
    assert "assets/style.css" in html


def test_embedded_data_cannot_close_the_script_block():
    """A match named `</script>` would otherwise end the block early and spill
    the rest of the payload into the document as markup. With no `<` left in
    the block at all, nothing in a string can end it, or open a comment in it —
    and it still reads back as exactly what was written."""
    awkward = {"match": "</script><h1>x</h1> <!-- & -->", "rows": ["<SCRIPT>"]}
    html = c.layout(c.Links("static"), "t", "index", "", page_data=awkward)
    block = html.split('id="page-data">', 1)[1].split("</script>", 1)[0]
    assert "<" not in block and ">" not in block
    assert _embedded(html) == awkward


def test_the_page_data_is_data_the_browser_never_runs():
    html = c.layout(c.Links("static"), "t", "index", "", page_data={"a": 1})
    assert '<script type="application/json" id="page-data">' in html
    assert "window.__PAGE__ =" not in html


def test_every_script_a_page_runs_is_the_sites_own():
    """No third party: the Ko-fi widget was a script from their CDN on every
    page, able to read and change anything the page could. It is a link now,
    and the page's policy would refuse such a script if one came back."""
    for mode in ("static", "server"):
        html = c.layout(c.Links(mode), "t", "index", "<p>x</p>", page_data={"a": 1})
        sources = re.findall(r'<script[^>]*\ssrc="([^"]+)"', html)
        assert sources and all(not s.startswith(("http:", "https:", "//")) for s in sources)
        inline = re.findall(r"<script(?![^>]*\ssrc=)(?![^>]*application/json)[^>]*>", html)
        assert inline == []
        assert c.KOFI_URL in html and "ko-fi.com/cdn" not in html


def _reliability_table(rows):
    """rows: (scope, band_low, band_high, predicted, actual, n)."""
    return pd.DataFrame([{
        "scope": scope, "band": f"{low:.0%}-{high:.0%}", "band_low": low,
        "band_high": high, "n": n, "predicted": said, "actual": did,
        "gap": did - said, "ci_low": did - 0.01, "ci_high": did + 0.01}
        for scope, low, high, said, did, n in rows])


def test_the_landing_page_counts_the_bands_it_says_are_on_the_line():
    """It said "All N bands land inside that strip" whatever the bands did."""
    table = _reliability_table([
        ("all", 0.30, 0.40, 0.35, 0.352, 9000),
        ("all", 0.40, 0.45, 0.425, 0.460, 9000),        # three and a half out
    ])
    html = pages.render("index", c.Links("server"), dict(EMPTY, reliability=table))
    assert "1 of 2 bands land inside that strip" in html
    table.loc[1, "actual"] = 0.43
    html = pages.render("index", c.Links("server"), dict(EMPTY, reliability=table))
    assert "All 2 bands land inside that strip" in html


def test_the_reliability_page_says_why_each_market_stops_from_its_record():
    table = _reliability_table([
        ("all", 0.30, 0.40, 0.35, 0.351, 9000),
        ("all", 0.60, 0.70, 0.65, 0.651, 9000),
        ("btts", 0.60, 0.70, 0.615, 0.618, 1751),
        ("btts", 0.70, 0.75, 0.727, 0.627, 1020),
        ("corners", 0.60, 0.70, 0.65, 0.652, 5000),
    ])
    html = pages.render("reliability", c.Links("server"), dict(EMPTY, reliability=table))
    assert "overstated itself in the band above" in html
    assert "the first applies to Both teams to score." in html
    assert "Corners and BTTS" not in html
    assert "30% up to 100%" in html                    # it was "50%" whatever the table


def test_the_page_carries_a_policy_that_allows_only_its_own_scripts():
    html = c.layout(c.Links("static"), "t", "index", "")
    policy = re.search(r'http-equiv="Content-Security-Policy" content="([^"]+)"', html).group(1)
    directives = dict(part.strip().split(" ", 1) for part in policy.split(";"))
    assert directives["script-src"] == "'self' file:"
    assert "'unsafe-inline'" not in directives["script-src"]
    assert directives["connect-src"] == "'none'"
    # Early in <head>, before anything it governs is named.
    assert html.index("Content-Security-Policy") < html.index("<link rel=\"stylesheet\"")


def test_current_page_is_marked_for_screen_readers():
    html = c.layout(c.Links("server"), "Card", "fixtures", "")
    assert '<a href="/fixtures" aria-current="page">Fixtures</a>' in html


# -- the control strip -----------------------------------------------------

def _fake_status(stale=False, missing=False):
    return [{"key": "picks", "label": "The card", "job": "refresh-picks", "note": "",
             "exists": not missing, "built": "01 Jan 10:00", "age": "2 h ago",
             "stale_after": ["Upcoming fixture prices"] if stale else []}]


def test_an_artifact_older_than_what_it_was_built_from_is_stale(tmp_path):
    """The real mistake this catches: fetch new odds, forget to re-price, then
    read yesterday's card as if it were today's."""
    source = tmp_path / "odds.csv"
    derived = tmp_path / "picks.json"
    derived.write_text("{}")
    time.sleep(0.01)
    source.write_text("x")          # written AFTER the thing derived from it

    items = (artifacts.Artifact("odds", "Prices", source, "fetch-odds"),
             artifacts.Artifact("picks", "The card", derived, "refresh-picks",
                                ("odds",)))
    rows = {row["key"]: row for row in artifacts.status(items)}
    assert rows["picks"]["stale_after"] == ["Prices"]
    assert rows["odds"]["stale_after"] == []


def test_a_glob_artifact_takes_the_freshest_file(tmp_path, monkeypatch):
    """The odds are one file per league. Naming a single one would turn the
    chip red the day that league went out of season."""
    monkeypatch.setattr(artifacts, "DATA_DIR", tmp_path)
    (tmp_path / "odds_a.csv").write_text("x")
    (tmp_path / "odds_b.csv").write_text("x")

    row = artifacts.status((artifacts.Artifact("odds", "Prices", "odds_*.csv",
                                               "fetch-odds"),))[0]
    assert row["exists"] is True
    assert row["age"] == "just now"


def test_a_glob_that_matches_nothing_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts, "DATA_DIR", tmp_path)
    row = artifacts.status((artifacts.Artifact("odds", "Prices", "odds_*.csv",
                                               "fetch-odds"),))[0]
    assert row["exists"] is False


def test_a_missing_artifact_is_reported_as_missing_not_stale(tmp_path):
    items = (artifacts.Artifact("picks", "The card", tmp_path / "nope.json",
                                "refresh-picks"),)
    row = artifacts.status(items)[0]
    assert row["exists"] is False
    assert row["age"] == "never"


# -- the job runner --------------------------------------------------------

def _wait(runner, timeout=5.0):
    deadline = time.time() + timeout
    while runner.busy() and time.time() < deadline:
        time.sleep(0.01)
    assert not runner.busy(), "job did not finish"


# -- the card payload ------------------------------------------------------

def test_the_price_fetch_follows_the_discovered_plan(tmp_path, monkeypatch):
    """Otherwise pressing "Fetch new prices" after adding twenty leagues would
    silently refresh only the six that already had a file."""
    from hub import pipeline
    plan = tmp_path / "leagues.json"
    plan.write_text(json.dumps([{"code": "SA", "sport": "soccer_italy_serie_a",
                                 "name": "Serie A", "tracked": False}]))
    monkeypatch.setattr(pipeline, "LEAGUE_PLAN", plan)
    assert pipeline.league_plan() == ["soccer_italy_serie_a"]


def test_without_a_plan_the_fetch_falls_back_to_what_exists(tmp_path, monkeypatch):
    from hub import pipeline
    monkeypatch.setattr(pipeline, "LEAGUE_PLAN", tmp_path / "absent.json")
    monkeypatch.setattr(pipeline, "sports_tracked", lambda: ["soccer_epl"])
    assert pipeline.league_plan() == ["soccer_epl"]


def test_a_corrupt_plan_does_not_stop_a_fetch(tmp_path, monkeypatch):
    from hub import pipeline
    plan = tmp_path / "leagues.json"
    plan.write_text("{ not json")
    monkeypatch.setattr(pipeline, "LEAGUE_PLAN", plan)
    monkeypatch.setattr(pipeline, "sports_tracked", lambda: ["soccer_epl"])
    assert pipeline.league_plan() == ["soccer_epl"]


def _no_prices(monkeypatch):
    """Stand in for the paid call, and remember which leagues it was asked for."""
    from valuebets.sources import odds_api
    asked = []
    monkeypatch.setattr(odds_api, "fetch_odds",
                        lambda sport, *a, **k: asked.append(sport) or pd.DataFrame())
    return asked


def test_every_price_fetch_redraws_the_plan_first(tmp_path, monkeypatch):
    """A plan drawn once goes stale: it used to be drawn only on a machine
    that had none, so a league coming into season was never added, and one
    whose results had stopped went on being bought. Drawing it is free."""
    from hub import pipeline
    plan = tmp_path / "leagues.json"
    plan.write_text(json.dumps([{"sport": "soccer_russia_premier_league"}]))
    monkeypatch.setattr(pipeline, "LEAGUE_PLAN", plan)
    monkeypatch.setattr(pipeline, "discover_leagues", lambda progress=print: plan.write_text(
        json.dumps([{"sport": "soccer_usa_mls"}])))
    asked = _no_prices(monkeypatch)

    pipeline.fetch_odds(progress=lambda *_: None)
    assert asked == ["soccer_usa_mls"]


def test_a_plan_that_cannot_be_redrawn_still_stands(tmp_path, monkeypatch):
    import requests
    from hub import pipeline
    plan = tmp_path / "leagues.json"
    plan.write_text(json.dumps([{"sport": "soccer_epl"}]))
    monkeypatch.setattr(pipeline, "LEAGUE_PLAN", plan)

    def down(progress=print):
        raise requests.ConnectionError(
            "Max retries exceeded with url: /v4/sports?apiKey=SECRET")
    monkeypatch.setattr(pipeline, "discover_leagues", down)
    asked, said = _no_prices(monkeypatch), []

    pipeline.fetch_odds(progress=said.append)
    assert asked == ["soccer_epl"]
    # The failure is named without the URL, which carries the key.
    assert any("ConnectionError" in line for line in said)
    assert not any("SECRET" in line for line in said)


def test_named_sports_are_fetched_without_redrawing_the_plan(monkeypatch):
    from hub import pipeline
    monkeypatch.setattr(pipeline, "discover_leagues",
                        lambda progress=print: pytest.fail("the plan was redrawn"))
    asked = _no_prices(monkeypatch)
    pipeline.fetch_odds(progress=lambda *_: None, sports=["soccer_epl"])
    assert asked == ["soccer_epl"]


def test_payload_carries_readable_league_names():
    frame = pd.DataFrame([_selection(competition="PD"), _selection(competition="SA")])
    payload = card.to_payload(frame)
    assert payload["competitions"] == {"PD": "La Liga", "SA": "Serie A"}
    assert payload["selections"][0]["competition_name"] == "La Liga"


def _selection(**overrides):
    row = {
        "date": pd.Timestamp("2026-08-14"), "competition": "PL", "match": "a v b",
        "home_team": "a", "away_team": "b", "key": "1x2_home", "group": "1x2",
        "selection": "Home win", "prob": 0.5, "fair_odds": 2.0, "odds": 2.1,
        "edge": 0.05, "hit_rate": 0.5, "hit_rate_n": 10, "new_team": False,
        "validated": True, "implied_resid": 0.0,
    }
    row.update(overrides)
    return row


def test_payload_replaces_nan_with_null_and_rounds():
    """JSON has no NaN. Embedding one produces a page that dies on load with a
    syntax error and no clue as to why."""
    frame = pd.DataFrame([{
        "date": pd.Timestamp("2026-08-14"), "competition": "PL", "match": "a v b",
        "home_team": "a", "away_team": "b", "key": "1x2_home", "group": "1x2",
        "selection": "Home win", "prob": 0.123456789, "fair_odds": 8.1000001,
        "odds": float("nan"), "edge": float("nan"), "hit_rate": 0.5,
        "hit_rate_n": 10, "new_team": False, "validated": True,
        "implied_resid": 0.0,
    }])
    payload = card.to_payload(frame)
    row = payload["selections"][0]
    assert row["odds"] is None and row["edge"] is None
    assert row["prob"] == 0.1235
    assert row["date"] == "2026-08-14"
    json.dumps(payload)              # must not raise


# -- pages -----------------------------------------------------------------

EMPTY = {"picks": None, "reliability": None, "evidence": None, "data": None,
         "ledger": None, "status": [], "ready": {}}


def test_every_page_in_the_nav_is_routable_and_buildable():
    """A page listed in the nav but missing from the server's routes appears in
    the menu and 404s when clicked."""
    from hub import server
    listed = {page for page, _, _ in c.PAGES}
    assert listed == set(pages.BUILDERS)
    assert listed == set(server.ROUTES.values())


@pytest.mark.parametrize("page", sorted(pages.BUILDERS))
def test_every_page_renders_without_any_data(page):
    """Missing artifacts must produce an explanation — not an empty table that
    reads like a result."""
    html = pages.render(page, c.Links("server"), dict(EMPTY))
    assert html.startswith("<!doctype html>")
    # The wordmark is drawn in two pieces, so the brand is checked the way the
    # page actually spells it rather than as one string.
    assert "FOOTBALL" in html and "BETTING HUB" in html


@pytest.mark.parametrize("page", sorted(pages.BUILDERS))
def test_an_empty_page_sends_nobody_off_to_do_it_by_hand(page):
    """The site is built on a schedule and has no buttons, so a page that tells
    a reader to press one, or to go and fetch or refresh something, is pointing
    at work that is neither theirs nor possible from here."""
    html = pages.render(page, c.Links("server"), dict(EMPTY)).lower()
    for phrase in ("press", "refresh the card", "recalibrate",
                   "rebuild the evidence", "fetch new", "build the evidence"):
        assert not re.search(rf"\b{phrase}\b", html), f"{page} says {phrase!r}"


def test_the_method_names_no_data_provider():
    html = pages.render("method", c.Links("server"), dict(EMPTY))
    assert "football-data" not in html and "Odds API" not in html


def test_the_card_page_shows_the_selections_it_was_given():
    payload = {
        "built": "2026-08-12T10:00:00", "n_fixtures": 1, "n_selections": 2,
        "first_date": "2026-08-14", "last_date": "2026-08-14",
        "competitions": {"PL": "Premier League"},
        "groups": {"ou": "Total goals"},
        "ceilings": {"ou": 0.99}, "calibrated_on": 56856,
        "selections": [
            {"date": "2026-08-14", "competition": "PL", "match": "a v b",
             "home_team": "a", "away_team": "b", "key": "ou0.5_over", "group": "ou",
             "selection": "Over 0.5 goals", "prob": 0.93, "fair_odds": 1.08,
             "odds": None, "edge": None, "hit_rate": 0.93, "hit_rate_n": 900,
             "new_team": False, "validated": True, "implied_resid": 0.0},
            {"date": "2026-08-14", "competition": "PL", "match": "a v b",
             "home_team": "a", "away_team": "b", "key": "ou4.5_under", "group": "ou",
             "selection": "Under 4.5 goals", "prob": 0.30, "fair_odds": 3.3,
             "odds": None, "edge": None, "hit_rate": None, "hit_rate_n": 0,
             "new_team": False, "validated": True, "implied_resid": 0.0},
        ],
    }
    html = pages.render("card", c.Links("server"), dict(EMPTY, picks=payload))
    assert "Over 0.5 goals" in html
    # Below the floor, so it never reaches the browser at all.
    assert "Under 4.5 goals" not in html
    # The column of checkboxes has a name for a screen reader to read out.
    assert "<th></th>" not in html
    assert '<th><span class="visually-hidden">On the slip</span></th>' in html
    # hub.js draws a page of rows at a time and shows this when there are more.
    assert '<button type="button" class="more" id="card-more" hidden>' in html


@pytest.mark.parametrize("page", sorted(pages.BUILDERS))
def test_every_page_marks_itself_in_the_nav(page):
    """The current tab has to be the page you are on.

    Card got this wrong the moment it moved off the root: it went on declaring
    itself "index", so clicking Card lit up Home. Nothing else noticed, because
    a wrong `current` renders perfectly valid HTML.
    """
    links = c.Links("server")
    html = pages.render(page, links, dict(EMPTY))
    marked = re.findall(r'<a href="([^"]+)"[^>]*aria-current="page"', html)
    assert marked == [links.href(page)], f"{page} highlighted {marked}"


def test_the_root_is_the_landing_page_and_the_card_moved():
    """A public site's front door introduces the thing; the card is one click
    in. Pinning both directions so a future rename cannot silently swap them."""
    landing = pages.render("index", c.Links("static"), dict(EMPTY))
    assert "CALIBRATED FOOTBALL PROBABILITIES" in landing
    assert 'href="card.html"' in landing
    # One <h1> per page: the hero brings its own, so the standard head is off.
    assert landing.count("<h1") == 1


def test_the_landing_page_states_the_record_from_the_ledger():
    """Not from prose. A landing page quoting a figure nothing generated is
    how a site ends up advertising a record it no longer has."""
    frame = pd.DataFrame([
        {"day": "2026-08-14", "band": "main", "match": "a v b",
         "selection": "Over 2.5 goals", "prob": 0.62, "fair_odds": 1.61,
         "odds": 1.75, "outcome": "won", "pnl": 0.75, "competition": "PL",
         "key": "ou2.5_over", "issued": "2026-08-13T10:00:00"},
        {"day": "2026-08-15", "band": "main", "match": "c v d",
         "selection": "Over 2.5 goals", "prob": 0.60, "fair_odds": 1.67,
         "odds": None, "outcome": "lost", "pnl": None, "competition": "PL",
         "key": "ou2.5_over", "issued": "2026-08-14T10:00:00"},
    ])
    html = pages.render("index", c.Links("static"), dict(EMPTY, ledger=frame))
    assert "Daily pick record" in html
    assert "1\u20131" in html or "1–1" in html
    # Stated at its true size rather than as the headline figure: a
    # handful of settled bets is not the claim this site rests on, and
    # the page is built to say so, with the number itself.
    assert "The daily record is a small sample.</strong> 2 picks graded so far" in html


def test_the_landing_page_survives_having_nothing_to_show():
    """It is the first page a stranger loads, so it must not be the one that
    explodes on a machine that has fetched nothing yet."""
    html = pages.render("index", c.Links("static"), dict(EMPTY))
    assert html.startswith("<!doctype html>")
    assert "No pick on the board" in html


def test_the_history_page_renders_a_mixed_ledger():
    """Settled, void and pending rows together — the mixture is where a NaN
    slips through and takes the page down."""
    from hub import ledger
    frame = pd.DataFrame([
        {"day": "2026-08-14", "competition": "PL", "competition_name": "Premier League",
         "match": "a v b", "selection": "Over 2.5 goals", "prob": 0.62,
         "fair_odds": 1.61, "odds": 1.75, "home_goals": 2, "away_goals": 1,
         "outcome": "won", "pnl": 0.75, "played_on": "2026-08-14"},
        {"day": "2026-08-15", "competition": "SA", "competition_name": "Serie A",
         "match": "c v d", "selection": "Home win", "prob": 0.58,
         "fair_odds": 1.72, "odds": None, "home_goals": 0, "away_goals": 1,
         "outcome": "lost", "pnl": None, "played_on": "2026-08-15"},
        {"day": "2026-08-16", "competition": "PD", "competition_name": "La Liga",
         "match": "e v f", "selection": "Draw no bet", "prob": 0.61,
         "fair_odds": 1.64, "odds": 1.70, "outcome": "pending"},
        {"day": "2026-08-17", "competition": "SD", "competition_name": "Segunda",
         "match": "g v h", "selection": "Over 7.5 corners", "prob": 0.73,
         "fair_odds": 1.37, "odds": None, "outcome": ledger.NO_RESULT, "pnl": None},
    ]).reindex(columns=ledger.COLUMNS)

    html = pages.render("history", c.Links("server"), dict(EMPTY, ledger=frame))
    assert "a v b" in html and "Pending" in html
    assert "2–1" in html                      # the score of the settled match
    assert "nan" not in html.lower()


def test_a_hand_entered_score_is_graded_like_any_other():
    from hub import ledger
    frame = pd.DataFrame([
        {"day": "2026-08-14", "competition": "RUS-PREMIERL",
         "competition_name": "Premier League (Russia)",
         "match": "Gazovik Orenburg v Lokomotiv Moscow",
         "selection": "Away team over 1.5 goals", "prob": 0.45,
         "fair_odds": 2.22, "odds": None, "home_goals": 1, "away_goals": 1,
         "outcome": "lost", "pnl": None, "played_on": "2026-08-14",
         "result_source": "hand"},
    ]).reindex(columns=ledger.COLUMNS)

    html = pages.render("history", c.Links("server"), dict(EMPTY, ledger=frame))

    assert "Gazovik Orenburg v Lokomotiv Moscow" in html and "1–1" in html
    assert "entered by hand" not in html


# -- pages -----------------------------------------------------------------

def _singles(count):
    from hub import ledger
    return pd.DataFrame([
        {"day": str(pd.Timestamp("2026-01-01") + pd.Timedelta(days=n))[:10],
         "competition": "PL", "competition_name": "Premier League",
         "match": f"home{n} v away{n}", "selection": "Over 2.5 goals",
         "prob": 0.6, "fair_odds": 1.67, "odds": None, "outcome": "pending",
         "pnl": None} for n in range(count)]).reindex(columns=ledger.COLUMNS)


def _page_data(html):
    """What a page hands its scripts, with each packed block's rows as dicts:
    the way charts.js reads it."""
    data = json.loads(re.search(r'id="page-data">(.*?)</script>', html, re.S)[1])
    for block in data.values():
        if isinstance(block, dict) and "columns" in block:
            block["rows"] = [
                {name: block["tables"][name][value] if name in block["tables"]
                 else bool(value) if name in block["flags"] else value
                 for name, value in zip(block["columns"], row)} for row in block["rows"]]
    return data


def test_a_table_that_fits_on_one_page_keeps_its_pager_hidden():
    """There, because the next choice in the picker may need it."""
    html = c.paged_table(["a"], [["1"], ["2"]], total=2, per_page=2)
    assert 'data-collapse hidden>' in html


def test_a_long_table_opens_on_its_first_page():
    html = c.paged_table(["a"], [["0"], ["1"]], total=5, per_page=2)

    assert '<div class="paged" data-per-page="2">' in html
    assert html.count("<tr><td") == 2
    assert '<button type="button" data-page="0" aria-current="page">1</button>' in html
    assert '<button type="button" data-page="2">3</button>' in html
    assert 'data-page="3"' not in html
    assert 'data-step="-1" aria-label="Previous page" disabled' in html
    assert "data-collapse>" in html         # numbered, so it may fold, and shown


def test_history_puts_only_the_newest_fifty_singles_in_the_file():
    """All of them were, twice over, and the page grew by the day."""
    count = pages.PICKS_PER_PAGE + 1
    html = pages.render("history", c.Links("server"), dict(EMPTY, ledger=_singles(count)))

    assert 'aria-label="Pages of single picks"' in html
    table = html[html.index('id="pick-book"'):html.index("</table>",
                                                         html.index('id="pick-book"'))]
    assert table.count("<tr><td") == pages.PICKS_PER_PAGE
    # Newest first, so it is the oldest pick that waits for page two — in the
    # page data, where the pager finds it.
    assert "2026-01-01" not in table
    picks = _page_data(html)["picks"]["rows"]
    assert len(picks) == count
    assert picks[-1] == {"day": "2026-01-01", "band": "main", "league": "Premier League",
                         "match": "home0 v away0", "selection": "Over 2.5 goals",
                         "prob": 60.0, "fair": 1.67, "score": None, "outcome": "pending"}
    # And a reader without scripts is told that what is there is not all.
    assert "These are the latest 50 of 51 picks." in html


def test_the_scripts_ask_the_page_data_for_nothing_it_does_not_hold(tmp_path):
    """hub.js and charts.js read the rows by name. A name on one side only is
    a cell that says "undefined"."""
    from pathlib import Path
    static = Path(pages.__file__).parent / "static"
    hub_js = (static / "hub.js").read_text(encoding="utf-8")
    charts_js = (static / "charts.js").read_text(encoding="utf-8")

    def names(script, start, variable):
        body = script[script.index(start):]
        return set(re.findall(rf"\b{variable}\.(\w+)", body[:body.index("\n  }\n")]))

    html = pages.render("history", c.Links("server"), dict(
        EMPTY, ledger=_singles(3).assign(outcome=["won", "lost", "won"]),
        accas=_book(tmp_path, ("2026-09-10", 4))))
    data = _page_data(html)
    assert names(hub_js, "function pickCells(row)", "row") == set(data["picks"]["columns"])
    assert names(hub_js, "function slipCells(row)", "row") == (
        set(data["slips"]["columns"]) - {"size"})
    assert names(hub_js, "function slipCells(row)", "leg") == set(data["legs"]["columns"])
    assert names(charts_js, "function drawRecord()", "p") <= set(data["record"]["columns"])
    assert set(data["labels"]) == {"band", "outcome"}


def test_figures_are_rounded_once_for_both_the_page_and_the_scripts():
    """62.25 is a tie that Python and a browser settle differently."""
    assert pages._rounded(62.25, 1) == 62.2
    assert pages._rounded(float("nan"), 1) is None and pages._rounded(None, 1) is None
    assert pages._figure(62.2, 1, "%") == "62.2%" and pages._figure(None, 1, "%") == "–"
    # `round` to no digits leaves an int in Python and a float in JSON.
    assert pages._figure(pages._rounded(83.1, 0), 0, "%") == "83%"


def test_history_filters_the_singles_by_price_band():
    frame = _singles(4)
    frame["band"] = ["safe", "main", "value", "main"]
    html = pages.render("history", c.Links("server"), dict(EMPTY, ledger=frame))

    assert 'id="pick-book-band"' in html
    assert ('<option value="all" selected>All bands</option>'
            '<option value="main">Best</option><option value="safe">Safe</option>'
            '<option value="value">Longer</option>') in html
    # One table with all of them, and each pick's band in the page data for the
    # picker to filter on.
    assert html.count('id="pick-book"') == 1
    assert [row["band"] for row in _page_data(html)["picks"]["rows"]] == [
        "main", "value", "main", "safe"]


def test_history_has_no_band_picker_while_only_one_band_is_recorded():
    html = pages.render("history", c.Links("server"), dict(EMPTY, ledger=_singles(3)))

    assert 'id="pick-book-band"' not in html
    assert html.count('id="pick-book"') == 1


def test_a_stacked_table_marks_each_cell_for_the_phone_layout():
    html = c.table(["Match", "Fair", "Offered"], [["a v b", "1.61", "–"]],
                   roles=["title", "end2 label", "meta label"], blank="–")

    assert '<table class="stack">' in html
    assert '<td class="s-title">a v b</td>' in html
    # A figure carries its column's name, which the row no longer sits under.
    assert '<td class="s-end2 s-label" data-label="Fair">1.61</td>' in html
    # And a blank one is left out, rather than printed as a labelled dash.
    assert '<td class="s-meta s-label s-hide" data-label="Offered">–</td>' in html


def test_a_table_of_figures_leads_with_its_last_figure_on_a_phone():
    assert c.figure_roles(["Half", "Bets", "Gain"]) == ["title", "meta label", "end label"]
    # Unless the last is an interval: the figure it bounds leads, with it under.
    assert c.figure_roles(["Band", "Bets", "ROI", "95% CI"]) == [
        "title", "meta label", "end label", "end2 label"]


def test_only_a_findings_table_too_wide_for_a_phone_stacks_there():
    def card(columns):
        return c.insight_card({
            "id": "x", "state": "neutral", "title": "t", "headline": "h",
            "stat": "s", "detail": "d",
            "evidence": {"type": "table", "columns": columns,
                         "rows": [[str(n) for n in range(len(columns))]]}})

    assert '<table class="stack">' in card(["Market", "Bets", "Win rate", "ROI", "95% CI"])
    assert '<table class="">' in card(["League", "Bets", "Win rate", "ROI"])


def test_a_table_without_roles_is_left_as_it_was():
    html = c.table(["a", "b"], [["1", "2"]], numeric_from=1)
    assert html.endswith('<table class=""><thead><tr><th>a</th><th class="num">b</th>'
                         '</tr></thead><tbody><tr><td>1</td><td class="num">2</td>'
                         '</tr></tbody></table></div>')


def test_a_slip_lists_its_legs_one_to_a_line(tmp_path):
    html = pages._acca_history_section(_book(tmp_path, ("2026-09-10", 4)))

    assert '<table class="slips stack">' in html
    legs = re.findall(r'<li><span class="d">[^<]*</span><span class="m">([^<]*)</span>'
                      r'<span class="s">([^<]*)</span><span class="p">[^<]*</span></li>',
                      html)
    assert legs == [("Real Madrid v Real Sociedad", "Over 7.5 corners"),
                    ("Celta Vigo v CA Osasuna", "Home or draw (1X)")]
    # The bullet-joined sentence they replaced.
    assert " • " not in html


def test_every_page_has_a_menu_button_that_starts_closed():
    html = pages.render("card", c.Links("server"), dict(EMPTY))
    assert ('<button class="menu-toggle" id="menu-toggle" type="button" '
            'aria-expanded="false"') in html
    assert 'aria-controls="site-menu"' in html
    # The toggle is followed directly by the menu: the stylesheet opens it with
    # a sibling selector off `aria-expanded`.
    assert re.search(r'</button>\s*<div class="menu" id="site-menu">', html)
    assert 'id="theme"' in html.split('id="site-menu"')[1]


def test_the_accumulator_book_puts_thirty_slips_in_the_file(tmp_path):
    days = [str(pd.Timestamp("2026-01-01") + pd.Timedelta(days=n))[:10]
            for n in range(pages.SLIPS_PER_PAGE + 1)]
    frame = _book(tmp_path, *[(day, 4) for day in days])
    html = pages._acca_history_section(frame)

    assert 'aria-label="Pages of slips"' in html
    assert '<button type="button" data-page="1">2</button>' in html
    assert html.count("<tr><td") == pages.SLIPS_PER_PAGE
    assert "These are the latest 30 of 31 4-leg slips." in html


def test_a_leg_on_several_slips_is_sent_once(tmp_path):
    frame = _book(tmp_path, ("2026-09-10", 4), ("2026-09-10", 3))
    payload = pages._slips_payload(pages._slip_rows(frame))

    assert len(payload["slips"]["rows"]) == 2
    assert len(payload["legs"]["rows"]) == 2           # `_slip` has two, both times
    places = payload["slips"]["columns"].index("legs")
    assert [row[places] for row in payload["slips"]["rows"]] == [[0, 1], [0, 1]]


def test_the_fair_odds_slider_stops_where_the_card_does():
    """Nothing under the confidence floor is on the page, so nothing priced
    above one over it is either; the slider went on to 3.00."""
    selections = [{"date": "2026-09-12", "competition": "E0", "match": "a v b",
                   "new_team": False, "key": "1x2_home", "group": "1x2",
                   "selection": "Home win", "prob": pages.CONF_FLOOR,
                   "fair_odds": 1 / pages.CONF_FLOOR, "validated": True}]
    html = pages.render("card", c.Links("server"), dict(EMPTY, picks={
        "n_fixtures": 1, "n_selections": 1, "groups": {}, "competitions": {},
        "selections": selections}))
    odds = re.search(r'id="f-odds" type="range" min="100" max="(\d+)"', html)
    assert int(odds[1]) == 180 and int(odds[1]) / 100 <= 1 / pages.CONF_FLOOR
    assert 'id="f-min" type="range" min="55"' in html


def test_the_fixtures_page_promises_only_what_opening_a_match_shows():
    selections = [{"date": "2026-09-12", "competition": "E0", "match": "a v b",
                   "new_team": False, "key": "1x2_home", "prob": 0.5}]
    html = pages.render("fixtures", c.Links("server"),
                        dict(EMPTY, picks={"selections": selections}))
    assert "every selection" not in html
    assert "its selections at 55% confidence or better" in html


def test_the_verdict_counts_the_picks_that_won_or_lost():
    """It said 209 had landed over 344 settled, eight of which were void or had
    no result and could never have landed."""
    from hub import ledger
    frame = _singles(120).assign(
        outcome=["won"] * 66 + ["lost"] * 44 + ["void"] * 6 + [ledger.NO_RESULT] * 4)
    head = ledger.summary(frame)
    assert head["settled"] == 120
    assert "66 landed against 66.0 claimed, over 110 picks won or lost." in (
        pages._history_verdict(head))
    # The threshold for reading anything into it counts the same way.
    thin = ledger.summary(_singles(120).assign(outcome=["won"] * 99 + ["void"] * 21))
    assert "Far too early" in pages._history_verdict(thin)


def test_fixtures_show_one_match_day_at_a_time():
    selections = [
        {"date": day, "competition": "E0", "competition_name": "Premier League",
         "match": match, "new_team": False, "key": "home", "prob": 0.5}
        for day, match in (("2026-09-12", "a v b"), ("2026-09-13", "c v d"),
                           ("2026-09-13", "e v f"))]
    html = pages.render("fixtures", c.Links("server"),
                        dict(EMPTY, picks={"selections": selections}))

    assert '<tr data-match="a v b" data-page="0">' in html
    assert '<tr data-match="c v d" data-page="1" hidden>' in html
    assert 'aria-label="Match days">' in html          # every day, never folded
    assert 'Sat 12 Sep <span class="n">1</span>' in html
    assert 'Sun 13 Sep <span class="n">2</span>' in html
    assert "tablewrap tall" not in html                    # no inner scroll


def test_a_bet_with_no_result_says_so_rather_than_reading_as_pending():
    """The distinction the state exists for. A row with no score and no grade
    must not come out of the page looking like a bet that might still land."""
    from hub import ledger
    frame = pd.DataFrame([
        {"day": "2026-08-17", "competition": "SD", "competition_name": "Segunda",
         "match": "g v h", "selection": "Over 7.5 corners", "prob": 0.73,
         "fair_odds": 1.37, "odds": None, "outcome": ledger.NO_RESULT, "pnl": None},
    ]).reindex(columns=ledger.COLUMNS)

    html = pages.render("history", c.Links("server"), dict(EMPTY, ledger=frame))
    assert "No result" in html
    assert "1 pick settled with no result" in html
    # Up to the page data, which carries the name of every outcome.
    assert "Pending" not in html[:html.index('id="page-data"')]
    assert "nan" not in html.lower()


def test_fixture_rows_carry_the_match_as_an_attribute():
    """The expand-a-row behaviour matches on this attribute; matching on the
    rendered cell would break on the first accent or tag."""
    payload = {
        "built": "2026-08-12T10:00:00", "n_fixtures": 1, "n_selections": 1,
        "competitions": {"PD": "La Liga"}, "groups": {}, "ceilings": {},
        "calibrated_on": 0,
        "selections": [
            {"date": "2026-08-14", "competition": "PD", "match": "Alavés v Getafe",
             "home_team": "Alavés", "away_team": "Getafe", "key": "1x2_home",
             "group": "1x2", "selection": "Home win", "prob": 0.62, "fair_odds": 1.6,
             "odds": None, "edge": None, "hit_rate": None, "hit_rate_n": 0,
             "new_team": True, "validated": True, "implied_resid": 0.0},
        ],
    }
    html = pages.render("fixtures", c.Links("server"), dict(EMPTY, picks=payload))
    assert 'data-match="Alav&#xe9;s v Getafe"' in html or \
           'data-match="Alavés v Getafe"' in html
    assert "new team" in html


def test_a_fixture_opens_from_the_keyboard():
    """The row answered to a click and nothing else. Its name is a button now,
    so it takes the focus and Enter or Space opens it, and it says whether it
    is open."""
    selections = [{"date": "2026-09-12", "competition": "E0", "match": "a v b",
                   "new_team": False, "key": "1x2_home", "prob": 0.5}]
    html = pages.render("fixtures", c.Links("server"),
                        dict(EMPTY, picks={"selections": selections}))
    assert ('<button type="button" class="fx-open" aria-expanded="false">a v b'
            '</button>') in html


def test_a_band_out_by_more_than_two_points_says_which_way_in_words():
    """The colour said it alone, to anyone who could tell the colours apart."""
    assert "overstated" not in pages._band_gap(-0.015)
    assert "understated" not in pages._band_gap(0.015)
    assert 'class="tag critical">overstated' in pages._band_gap(-0.025)
    assert 'class="tag warning">understated' in pages._band_gap(0.025)
    table = _reliability_table([("all", 0.30, 0.40, 0.35, 0.32, 9000)])
    html = pages.render("reliability", c.Links("server"), dict(EMPTY, reliability=table))
    assert "-3.00pp</span><span class=\"tag critical\">overstated" in html


# -- static export ---------------------------------------------------------

def test_export_writes_a_self_contained_site(tmp_path, monkeypatch):
    monkeypatch.setattr(pages, "build_context", lambda: dict(EMPTY))
    out = export.export(tmp_path / "site")

    for page in pages.BUILDERS:
        assert (out / f"{page}.html").exists()
    for asset in export.ASSETS:
        assert (out / "assets" / asset).exists()

    html = (out / "index.html").read_text(encoding="utf-8")
    assert 'href="fixtures.html"' in html
    assert 'href="/fixtures"' not in html          # would 404 on Pages
    assert "<button class=\"run" not in html
    # Every file a page asks for is one the export wrote.
    for name in re.findall(r'(?:src|href)="assets/([^"]+)"', html):
        assert (out / "assets" / name).exists(), name


@pytest.mark.parametrize("site, root", [
    ("https://footballbettingh.github.io/football-hub", "/football-hub/"),
    ("https://example.com", "/")])
def test_the_404_page_links_from_the_sites_own_root(tmp_path, monkeypatch, site, root):
    """Pages serves it for any address it has nothing at, however deep, where a
    link relative to the reader's address leads to another 404."""
    monkeypatch.setattr(pages, "build_context", lambda: dict(EMPTY))
    monkeypatch.setattr(c, "SITE_URL", site)
    out = export.export(tmp_path / "site")

    html = (out / "404.html").read_text(encoding="utf-8")
    links = re.findall(r'(?:href|src)="([^"#]+)"', html)
    own = [link for link in links if not link.startswith(("https://", "data:"))]
    assert own and all(link.startswith(root) for link in own)
    for link in own:
        assert (out / link[len(root):]).exists(), link
    # It has no address of its own to be found under.
    assert '<meta name="robots" content="noindex">' in html
    assert 'rel="canonical"' not in html and 'aria-current="page"' not in html
    assert "404" not in (out / "sitemap.xml").read_text(encoding="utf-8")


def test_the_card_links_to_the_sections_it_has():
    """On a phone its own table starts five screens down."""
    selections = [{"date": "2026-09-12", "competition": "E0", "match": "a v b",
                   "new_team": False, "key": "1x2_home", "group": "1x2",
                   "selection": "Home win", "prob": 0.6, "fair_odds": 1.67,
                   "validated": True}]
    card_data = {"n_fixtures": 1, "n_selections": 1, "groups": {}, "competitions": {},
                 "selections": selections}

    def jumps(picks):
        html = pages.render("card", c.Links("server"), dict(EMPTY, picks=picks))
        targets = re.findall(r'<a href="#([\w-]+)">', html.split('class="jump"')[1]
                             .split("</nav>")[0])
        assert all(html.count(f' id="{target}"') == 1 for target in targets)
        return targets

    assert jumps(card_data) == ["best-pick", "full-card"]
    assert jumps({**card_data, "acca_default": "4", "accumulators": {"4": _slip()}}) == [
        "best-pick", "accumulator", "full-card"]


def test_a_wait_for_results_names_the_league_and_not_its_code():
    frame = _singles(1).assign(day="2026-01-05")
    data = {"last": "2026-01-01", "last_by_competition": {"PL": "2026-01-02"}}
    note = pages._results_behind_note(frame, data)
    assert "1 pick is waiting on results" in note
    assert "(Premier League to 02 Jan)" in note


def test_the_saved_theme_is_applied_before_anything_is_drawn():
    """It was applied from the end of <body>, so a light choice on a dark
    system drew a dark page first and flashed. theme.js is the one script in
    <head>, ahead of the stylesheets."""
    html = c.layout(c.Links("static"), "t", "index", "")
    head = html[:html.index("</head>")]
    assert re.findall(r'<script[^>]*src="([^"]+)"', head) == ["assets/theme.js"]
    assert head.index("theme.js") < head.index('rel="stylesheet"')


def test_the_build_time_is_utc_and_says_so():
    from datetime import datetime, timezone
    stamp = c.built_at(datetime(2026, 9, 25, 21, 35, 10, tzinfo=timezone.utc))
    assert stamp == ('<time datetime="2026-09-25T21:35:10Z" data-when>'
                     '25 Sep 2026, 21:35 UTC</time>')
    assert "data-when" in c.layout(c.Links("server"), "t", "index", "")


def _sort_keys(html):
    return set(re.findall(r'<button type="button" class="sort" data-sort="([^"]+)"', html))


def test_every_sortable_card_column_is_one_hub_js_can_sort():
    """The header names the key; hub.js looks it up. A key on one side only
    is a header that sorts by nothing."""
    from pathlib import Path
    script = (Path(pages.__file__).parent / "static" / "hub.js").read_text(encoding="utf-8")
    table = script[script.index("var SORT = {"):]
    known = set(re.findall(r"^\s+(\w+): function \(r\)", table[:table.index("};")], re.M))
    html = pages.render("card", c.Links("server"), dict(EMPTY, picks={
        "built": "2026-08-12T10:00:00", "n_fixtures": 1, "n_selections": 1,
        "competitions": {"PL": "Premier League"}, "groups": {"ou": "Total goals"},
        "ceilings": {}, "calibrated_on": 1, "selections": [
            {"date": "2026-08-14", "competition": "PL", "match": "a v b",
             "home_team": "a", "away_team": "b", "key": "ou0.5_over", "group": "ou",
             "selection": "Over 0.5 goals", "prob": 0.93, "fair_odds": 1.08,
             "odds": None, "edge": None, "hit_rate": 0.93, "hit_rate_n": 900,
             "new_team": False, "validated": True, "implied_resid": 0.0}]}))
    assert _sort_keys(html) == known
    assert '<th class="num" aria-sort="descending">' in html   # the card's own order


def test_the_fixtures_sort_on_every_column_they_show():
    selections = [{"date": "2026-09-12", "competition": "E0", "match": "a v b",
                   "new_team": False, "key": "1x2_home", "prob": 0.5}]
    html = pages.render("fixtures", c.Links("server"),
                        dict(EMPTY, picks={"selections": selections}))
    assert _sort_keys(html) == ({"kickoff", "league", "match"}
                                | {key for key, _, _ in pages.HEADLINE})


# -- the card shows what was recorded --------------------------------------

def _slate_pick(**overrides):
    row = {
        "band": "main", "band_low": 1.6, "band_high": 2.2,
        "day": "2026-08-26", "date": "2026-08-26", "candidates": 11,
        "competition": "PD", "competition_name": "La Liga",
        "home": "real madrid", "away": "sociedad",
        "match": "Real Madrid v Real Sociedad", "key": "ou2.5_over",
        "group": "ou", "selection": "Over 2.5 goals", "prob": 0.614,
        "fair_odds": 1.63, "odds": 1.53, "edge": -0.06, "hit_rate": 0.658,
        "hit_rate_n": 36216, "new_team": False, "score": 0.614,
    }
    row.update(overrides)
    return row


def _recorded(path, **overrides):
    row = {
        "day": "2026-08-26", "band": "main", "competition": "PD",
        "competition_name": "La Liga", "home": "real madrid",
        "away": "sociedad", "match": "Real Madrid v Real Sociedad",
        "key": "ou3.5_under", "group": "ou", "selection": "Under 3.5 goals",
        "prob": 0.613, "fair_odds": 1.631, "odds": None, "hit_rate": 0.658,
        "hit_rate_n": 36563,
    }
    row.update(overrides)
    ledger.record(row, path, today="2026-08-24")


def test_a_day_already_in_the_ledger_is_shown_as_recorded(tmp_path):
    """The bug this fixes: the card re-prices every fixture on every build, so
    two days after a pick was written down it happily prefers a different
    selection for the same day. Only one of them is graded, and it is the one
    in the ledger — so the front page named one bet and History named another.
    """
    path = tmp_path / "best_picks.csv"
    _recorded(path)
    payload = {"slate": [_slate_pick()], "best_pick": _slate_pick()}

    changed = card._apply_ledger(payload, path=path)

    assert payload["best_pick"]["selection"] == "Under 3.5 goals"
    assert payload["slate"][0]["selection"] == "Under 3.5 goals"
    assert [c["day"] for c in changed] == ["2026-08-26"]
    # The count of what qualified is about today's card, not about the bet.
    assert payload["best_pick"]["candidates"] == 11


def test_a_day_not_yet_recorded_keeps_the_price_just_computed(tmp_path):
    path = tmp_path / "best_picks.csv"
    payload = {"slate": [_slate_pick()], "best_pick": _slate_pick()}

    assert card._apply_ledger(payload, path=path) == []
    assert payload["best_pick"]["selection"] == "Over 2.5 goals"


def test_a_recorded_band_survives_falling_off_the_card(tmp_path):
    """A band that has nothing in its price range today must not quietly drop
    the pick already written down for that day — it is still going to be
    graded."""
    path = tmp_path / "best_picks.csv"
    _recorded(path, band="value", key="tt0.5_away_under",
              selection="Away team under 0.5 goals", prob=0.429, fair_odds=2.33)
    payload = {"slate": [_slate_pick()], "best_pick": _slate_pick()}

    card._apply_ledger(payload, path=path)

    bands = [pick["band"] for pick in payload["slate"]]
    assert bands == ["main", "value"]
    assert "candidates" not in payload["slate"][1]


def test_a_recorded_pick_takes_its_kickoff_from_the_card_but_not_its_price(tmp_path):
    """The ledger never held a kick-off, so a recorded pick is given today's.
    Not today's price time, though: the price it was written down at is its
    own, and `recorded_at` already says when that was."""
    path = tmp_path / "best_picks.csv"
    _recorded(path)
    table = pd.DataFrame([{"date": "2026-08-26", "home": "real madrid",
                           "away": "sociedad", "new_team": False,
                           "kickoff": "2026-08-26T19:00:00Z",
                           "priced_at": "2026-08-25T09:00:00Z"}])
    payload = {"slate": [_slate_pick()], "best_pick": _slate_pick()}

    card._apply_ledger(payload, table, path=path)

    assert payload["best_pick"]["kickoff"] == "2026-08-26T19:00:00Z"
    assert "priced_at" not in payload["best_pick"]
    html = pages._best_pick_section({"best_pick": payload["best_pick"],
                                     "best_band": [1.6, 2.2]})
    assert 'datetime="2026-08-26T19:00:00Z" data-when' in html
    assert "Priced on the line" not in html


def _price_files(*rows):
    """Every fixture listed, as `leagues.listed_fixtures` reads them."""
    return pd.DataFrame([{"date": pd.Timestamp(day), "home": home, "away": away,
                          "commence_time": kickoff}
                         for day, home, away, kickoff in rows])


def _late_run(tmp_path, at, tomorrow=True):
    """A run started at `at` on 26 August, whose recorded pick is an early
    match the card can no longer price, and what it would show and send."""
    path = tmp_path / "best_picks.csv"
    _recorded(path)
    payload = {"slate": [_slate_pick(home="getafe", away="betis",
                                     match="Getafe v Betis",
                                     kickoff="2026-08-26T20:00:00Z")]}
    if tomorrow:
        payload["slate"].append(_slate_pick(
            day="2026-08-27", date="2026-08-27", home="sevilla", away="girona",
            match="Sevilla v Girona", kickoff="2026-08-27T19:00:00Z"))
    listed = _price_files(
        ("2026-08-26", "real madrid", "sociedad", "2026-08-26T13:00:00Z"),
        ("2026-08-26", "getafe", "betis", "2026-08-26T20:00:00Z"))
    card._apply_ledger(payload, path=path, listed=listed)
    moved_from = card._lead_with_upcoming(
        payload, now=datetime.fromisoformat(f"2026-08-26T{at}+00:00"))
    return payload, moved_from


def test_a_match_that_has_kicked_off_is_never_the_best_pick(tmp_path):
    """The scheduled run starts hours late, and at 19:00 it was sending a 13:00
    match to Telegram as the best pick of the day."""
    payload, moved_from = _late_run(tmp_path, "19:00:00")

    assert moved_from["match"] == "Real Madrid v Real Sociedad"
    assert payload["best_pick"]["match"] == "Sevilla v Girona"
    assert payload["best_band"] == [1.6, 2.2]
    # The record is not rewritten: the day's pick is still the one shown for
    # the day, and the later match did not take its place.
    assert [(p["day"], p["match"]) for p in payload["slate"]] == [
        ("2026-08-26", "Real Madrid v Real Sociedad"), ("2026-08-27", "Sevilla v Girona")]


def test_before_kick_off_the_recorded_pick_still_leads(tmp_path):
    payload, moved_from = _late_run(tmp_path, "12:59:00")
    assert moved_from is None
    assert payload["best_pick"]["match"] == "Real Madrid v Real Sociedad"


def test_with_nothing_left_to_bet_on_there_is_no_best_pick(tmp_path):
    payload, moved_from = _late_run(tmp_path, "13:00:00", tomorrow=False)
    assert moved_from is not None
    assert payload["best_pick"] is None


def test_a_pick_with_no_known_kick_off_leads_until_its_day_is_over():
    """The rule the card itself prices by: a date alone is known to the day."""
    for day, leads in (("2026-08-26", True), ("2026-08-25", False)):
        payload = {"slate": [_slate_pick(day=day)], "best_pick": _slate_pick(day=day)}
        card._lead_with_upcoming(
            payload, now=datetime.fromisoformat("2026-08-26T23:00:00+00:00"))
        assert (payload["best_pick"] is not None) == leads


def test_a_kickoff_goes_into_the_page_in_utc_for_the_browser_to_localise():
    """The page is built in one time zone and read in another; the UTC text is
    what a reader without scripts sees, and hub.js rewrites it."""
    assert pages._kickoff("2026-09-27T14:00:00Z", "Sun 27 Sep") == (
        '<time datetime="2026-09-27T14:00:00Z" data-when>Sun 27 Sep, 14:00 UTC</time>')
    assert pages._kickoff(None, "Sun 27 Sep") == "Sun 27 Sep"


def test_the_card_says_how_old_its_prices_are():
    """Prices are bought league by league as each comes up, so a card holds
    several ages; it says the oldest, and the newest beside it."""
    def row(match, priced_at):
        return {"date": "2026-09-27", "competition": "PL", "match": match,
                "key": "1x2_home", "group": "1x2", "selection": "Home win",
                "prob": 0.6, "fair_odds": 1.67, "odds": None, "edge": None,
                "hit_rate": None, "hit_rate_n": 0, "new_team": False,
                "validated": True, "kickoff": "2026-09-27T14:00:00Z",
                "priced_at": priced_at}
    picks = {"selections": [row("a v b", "2026-09-25T09:00:00Z"),
                            row("c v d", "2026-09-26T09:00:00Z")],
             "n_fixtures": 2, "n_selections": 2, "built": "2026-09-26T10:00:00",
             "first_date": "2026-09-27", "competitions": {"PL": "Premier League"},
             "groups": {"1x2": "1X2"}}
    html = pages.render("card", c.Links("server"), dict(EMPTY, picks=picks))
    prices = html.split('<div class="k">Prices</div>', 1)[1].split('<div class="kpi">', 1)[0]
    assert 'datetime="2026-09-25T09:00:00Z" data-ago' in prices     # the oldest
    assert 'newest <time datetime="2026-09-26T09:00:00Z" data-ago' in prices


def test_the_recorded_pick_renders_with_no_qualifying_count(tmp_path):
    """`candidates` is absent for a band that is off the card, and the section
    used to interpolate it unconditionally."""
    path = tmp_path / "best_picks.csv"
    _recorded(path)
    payload = {"slate": [_slate_pick(band="safe", band_low=1.3, band_high=1.6)],
               "best_pick": None}
    card._apply_ledger(payload, path=path)

    html = pages._best_pick_section({"best_pick": payload["best_pick"],
                                     "best_band": [1.6, 2.2]})
    assert "Under 3.5 goals" in html
    assert "that qualified" not in html


def test_a_pick_written_down_on_an_earlier_day_says_so():
    """Three days of horizon means most of the card was recorded a build or two
    ago, price included. Unlabelled, those numbers read as this morning's."""
    html = pages._best_pick_section({
        "best_band": [1.6, 2.2],
        "best_pick": {**_slate_pick(), "recorded_at": "2026-08-24T11:03:39"}})
    # In UTC for a reader without scripts, and as a <time> hub.js puts in the
    # reader's clock. A stamp from before they carried an offset is read as UTC.
    assert ('Written down on <time datetime="2026-08-24T11:03:39Z" data-when>'
            'Mon 24 Aug, 11:03 UTC</time>') in html


def test_a_pick_recorded_today_is_not_labelled_as_old():
    from hub import clock
    stamp = clock.stamp()
    html = pages._best_pick_section({
        "best_band": [1.6, 2.2],
        "best_pick": {**_slate_pick(), "recorded_at": stamp}})
    assert "Written down on" not in html


# -- and the same for the accumulator --------------------------------------

def _slip(**overrides):
    row = {
        "legs": 4, "target_odds": 3.0, "min_leg_odds": 1.3161,
        "probability": 0.319, "fair_odds": 3.14, "offered_odds": None,
        "weakest_leg": 0.743, "first_day": "2026-08-26", "last_day": "2026-08-28",
        "selections": [
            {"date": "2026-08-26", "competition": "PD", "competition_name": "La Liga",
             "home": "real madrid", "away": "sociedad",
             "match": "Real Madrid v Real Sociedad", "key": "corners7.5_over",
             "selection": "Over 7.5 corners", "prob": 0.759, "fair_odds": 1.32,
             "odds": None},
            {"date": "2026-08-27", "competition": "PD", "competition_name": "La Liga",
             "home": "celta", "away": "osasuna", "match": "Celta Vigo v CA Osasuna",
             "key": "dc_1x", "selection": "Home or draw (1X)", "prob": 0.756,
             "fair_odds": 1.32, "odds": None},
        ],
    }
    row.update(overrides)
    return row


def _payload_with(slip, default="4"):
    return {"accumulators": {"2": _slip(legs=2), default: slip},
            "acca_default": default}


def test_the_accumulator_shown_is_the_one_that_was_recorded(tmp_path):
    """Same failure as the slate, on a shorter fuse: the slip is keyed on the
    day it was issued, so a second build after new odds land is refused by the
    ledger and used by the page."""
    path = tmp_path / "best_accas.csv"
    ledger.record_acca(_slip(), path)

    repriced = _slip(selections=[
        {**_slip()["selections"][0], "key": "ou1.5_over",
         "selection": "Over 1.5 goals"}, _slip()["selections"][1]])
    payload = _payload_with(repriced)

    swapped = card._apply_acca_ledger(payload, path=path)

    shown = payload["accumulators"][payload["acca_default"]]
    assert [leg["selection"] for leg in shown["selections"]] == [
        "Over 7.5 corners", "Home or draw (1X)"]
    [swapped] = swapped
    assert swapped["legs"] == "4"
    assert "Over 1.5 goals" in swapped["repriced"]
    assert "Over 7.5 corners" in swapped["recorded"]


def test_every_recorded_size_is_shown_as_recorded(tmp_path):
    """Every size is written down now, so every size has a record to show —
    not just the default."""
    path = tmp_path / "best_accas.csv"
    ledger.record_acca(_slip(), path)
    ledger.record_acca(_slip(legs=2, probability=0.57), path)
    payload = _payload_with(_slip())

    card._apply_acca_ledger(payload, path=path)

    assert payload["accumulators"]["2"]["probability"] == pytest.approx(0.57)
    assert payload["accumulators"]["2"]["recorded_at"]
    assert payload["accumulators"]["4"]["recorded_at"]


def test_a_size_nothing_has_recorded_yet_stays_live(tmp_path):
    path = tmp_path / "best_accas.csv"
    ledger.record_acca(_slip(), path)
    payload = _payload_with(_slip())

    card._apply_acca_ledger(payload, path=path)

    assert payload["accumulators"]["2"]["legs"] == 2
    assert "recorded_at" not in payload["accumulators"]["2"]


def test_a_day_with_no_slip_recorded_keeps_the_one_just_computed(tmp_path):
    path = tmp_path / "best_accas.csv"
    payload = _payload_with(_slip())

    assert card._apply_acca_ledger(payload, path=path) == []
    assert "recorded_at" not in payload["accumulators"]["4"]


def test_re_pricing_the_same_legs_is_not_a_disagreement(tmp_path):
    """Prices and probabilities drift between builds and that is not a
    different accumulator. A swapped leg is."""
    path = tmp_path / "best_accas.csv"
    ledger.record_acca(_slip(), path)
    drifted = _slip(probability=0.324)
    drifted["selections"][0]["prob"] = 0.761
    payload = _payload_with(drifted)

    assert card._apply_acca_ledger(payload, path=path) == []
    # Nothing to report, but the recorded numbers are still the ones shown:
    # the record was made at 0.319, and that is what it will be graded on.
    shown = payload["accumulators"]["4"]
    assert shown["probability"] == pytest.approx(0.319)
    assert shown["selections"][0]["prob"] == pytest.approx(0.759)


def test_a_size_the_card_cannot_build_today_still_shows_its_record(tmp_path):
    """Recorded this morning, gone from this afternoon's prices: it is still
    the bet that gets graded, so it is still the one to show. The default does
    not move to it — the card opens on the configured size, as before."""
    path = tmp_path / "best_accas.csv"
    ledger.record_acca(_slip(legs=3), path)
    payload = _payload_with(_slip(), default="4")

    card._apply_acca_ledger(payload, path=path)

    assert payload["accumulators"]["3"]["legs"] == 3
    assert payload["acca_default"] == "4"


def test_the_card_says_every_slip_size_is_in_the_record():
    html = pages._accumulator_section({
        "acca_target": 3.0, "acca_default": "4",
        "accumulators": {"4": {**_slip(), "recorded_at": "2026-08-26T09:12:04"}}})
    assert "Every size is written into the record" in html
    assert ("Today's 4-leg slip went down on <time datetime=\"2026-08-26T09:12:04Z\" "
            "data-when>Wed 26 Aug, 09:12 UTC</time>") in html


# -- the accumulator book on History, one size at a time -------------------

def _book(tmp_path, *sizes):
    path = tmp_path / "best_accas.csv"
    for day, legs in sizes:
        ledger.record_acca(_slip(legs=legs), path, today=day)
    return ledger.load_accas(path)


def test_history_shows_one_slip_size_at_a_time(tmp_path):
    frame = _book(tmp_path, ("2026-09-10", 4), ("2026-09-11", 4),
                  ("2026-09-11", 2))
    html = pages._acca_history_section(frame)

    assert 'id="acca-book-size"' in html
    assert '<option value="2">2 legs</option>' in html
    assert '<option value="4" selected>4 legs</option>' in html
    # Every size's numbers are on the page, with the default's showing; the
    # slips under them are the default's too.
    assert '<div class="acca-head" data-legs="2" hidden>' in html
    assert '<div class="acca-head" data-legs="4">' in html
    assert html.count("<tr><td") == 2
    assert "since 11 Sep" in html and "since 10 Sep" in html


def test_history_has_no_size_picker_while_only_one_size_is_recorded(tmp_path):
    html = pages._acca_history_section(_book(tmp_path, ("2026-09-10", 4)))

    assert 'id="acca-book-size"' not in html
    assert '<div class="acca-head" data-legs="4">' in html


def test_a_recorded_slip_survives_the_card_being_unable_to_build_one(tmp_path):
    """Nothing clearing the target today does not unrecord this morning's slip
    — it is still going to be graded, so it is still what the page shows."""
    path = tmp_path / "best_accas.csv"
    ledger.record_acca(_slip(), path)
    payload = {"accumulators": {}, "acca_default": "4"}

    card._apply_acca_ledger(payload, path=path)

    assert payload["accumulators"]["4"]["legs"] == 4
    assert pages._accumulator_section({**payload, "acca_target": 3.0})
