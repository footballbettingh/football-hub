"""Pricing the upcoming fixtures into picks.json.

Thin wrapper around `confidence.picks`: the modelling all lives there, this
decides what the page needs and rounds it to something sane to embed. The whole
card is shipped to the browser so that filtering by league, market, confidence
and price is instant and works identically on a static export, where there is
no server to ask.
"""

import json

import numpy as np
import pandas as pd

from confidence import config as cf_config, data as cf_data, picks as picks_mod
from confidence.calibrate import Calibrators
from confidence.markets import GROUPS
from valuebets import files

from . import clock, leagues, ledger
from .artifacts import PICKS_JSON

# Columns the page uses. Anything else stays in picks.csv for analysis.
COLUMNS = ["date", "competition", "match", "home_team", "away_team", "key", "group",
           "selection", "prob", "fair_odds", "odds", "edge", "hit_rate", "hit_rate_n",
           "new_team", "validated", "implied_resid", "kickoff", "priced_at"]


def drop_quiet_leagues(fixtures, history, progress=print, today=None, listed=None):
    """Fixtures minus the leagues whose results have stopped arriving.

    A league can be in season, priceable, and quoted happily by the price feed
    while its results feed is dead, and every bet taken on it in that state is
    unsettleable — not lost, not void, just permanently pending, because a feed
    that says nothing is not evidence that nothing happened.

    So this is where it has to be stopped. Everything downstream only describes
    the bet after it exists: the ledger cannot grade it, the History page can
    only report that it is waiting. This is the one place that keeps it from
    being taken.

    `today` is injectable for the reason it is everywhere else in this project:
    the rule is measured against the clock, so a test that cannot pin it has to
    hardcode dates and quietly becomes a bomb on the day the real clock walks
    past them. One did.

    `listed` is the evidence: every fixture the price feed has listed, the
    played ones included (`leagues.listed_fixtures`). `fixtures` cannot serve,
    because it holds only matches still to come, and a league is judged on
    the ones that have already been played.
    """
    silent = leagues.skipped(history, today, listed)
    for code in sorted(leagues.GRADED_BY_HAND & leagues.quiet(history, today, listed)):
        progress(f"Pricing {leagues.label(code)} even though its results have "
                 f"stopped arriving — its bets settle only from scores you "
                 f"check and enter yourself")
    skipped = sorted(set(fixtures.loc[fixtures["competition"].isin(silent),
                                      "competition"]))
    if not skipped:
        return fixtures
    for code in skipped:
        progress(f"! Not pricing {leagues.label(code)} — its results stopped "
                 f"arriving, so a bet on it could never be graded")
    kept = fixtures[~fixtures["competition"].isin(silent)]
    if kept.empty:
        raise SystemExit("Every league with an upcoming fixture has gone quiet "
                         "on results. Fetch results before pricing anything.")
    return kept


def build(progress=print, weight=None, devig_method=None):
    history = cf_data.load_history()
    fixtures = cf_data.load_fixtures()
    if fixtures.empty:
        # Distinct from "nothing could be priced": every fixture on file has
        # already been played, which is what an off-season looks like.
        raise SystemExit("Every fixture on file has already kicked off. "
                         "Fetch new prices to get the next round.")
    listed = leagues.listed_fixtures()
    fixtures = drop_quiet_leagues(fixtures, history, progress, listed=listed)
    progress(f"{len(fixtures)} upcoming fixtures, "
             f"{fixtures['competition'].nunique()} competitions")

    calibrators = None
    if cf_config.CALIBRATION_JSON.exists():
        calibrators = Calibrators.load(cf_config.CALIBRATION_JSON)
    else:
        progress("! No calibrators yet — probabilities will be uncalibrated. "
                 "Run Recalibrate.")

    table = picks_mod.price_fixtures(history, fixtures, calibrators,
                                     weight=weight, devig_method=devig_method)
    if table.empty:
        raise SystemExit("No fixtures could be priced.")

    reliability = (pd.read_csv(cf_config.RELIABILITY_CSV)
                   if cf_config.RELIABILITY_CSV.exists() else None)
    # The tie-break is off — see PICK_TIEBREAK — and without factors the slate
    # ranks on the discounted score alone.
    factors = None
    if cf_config.PICK_TIEBREAK:
        factors = (pd.read_csv(cf_config.PICK_FACTORS_CSV)
                   if cf_config.PICK_FACTORS_CSV.exists() else None)
        if factors is None:
            progress("! No pick factors yet — the slate will rank on the score "
                     "alone. Run `python fb.py calibrate`.")
    table = picks_mod.attach_hit_rates(table, reliability, factors)
    files.write_csv(table, cf_config.PICKS_CSV, index=False, float_format="%.5f")

    payload = to_payload(table, fixtures, reliability, calibrators)

    # Write the day's pick down before the match, and grade any earlier ones
    # the results have caught up with. Both are no-ops when there is nothing
    # new, so building the card again changes nothing.
    written = ledger.record_slate(payload.get("slate"))
    for row in written:
        progress(f"Recorded {row['band']} pick for {row['day']}: "
                 f"{row['match']} — {row['selection']} @ "
                 f"{row['fair_odds']:.2f}")
    if not written:
        progress("No new picks to record — every day and band on the slate is "
                 "already in the ledger")

    accas = payload.get("accumulators") or {}
    for size in sorted(accas, key=int):
        slip = ledger.record_acca(accas[size])
        if slip:
            progress(f"Recorded today's {slip['legs']}-leg accumulator: "
                     f"{slip['probability']:.1%} at {slip['fair_odds']:.2f}")

    # And then show what the ledger says, not what was just priced. Everything
    # above is a fresh opinion about days that mostly already have one.
    for changed in _apply_ledger(payload, table, listed=listed):
        progress(f"Showing the recorded {changed['band']} pick for "
                 f"{changed['day']} ({changed['recorded']}) instead of today's "
                 f"re-priced {changed['repriced']}")
    started = _lead_with_upcoming(payload)
    if started:
        progress(f"{started['match']} has kicked off, so the best pick shown is "
                 + (f"{payload['best_pick']['match']} on {payload['best_pick']['day']}"
                    if payload["best_pick"] else "none"))
    for swapped in _apply_acca_ledger(payload):
        progress(f"Showing the {swapped['legs']}-leg accumulator recorded at "
                 f"{swapped['at']} rather than today's re-priced one")
        progress(f"  recorded:  {swapped['recorded']}")
        progress(f"  re-priced: {swapped['repriced']}")

    files.write_text(PICKS_JSON, json.dumps(payload))
    progress(f"Priced {len(table):,} selections -> {PICKS_JSON}")

    graded = ledger.settle(history) + ledger.settle_accas(history)
    if graded:
        progress(f"Settled {graded} earlier bet(s) against new results")
    return payload


def _new_team_flags(table):
    """Which fixtures on the card involve a team the model does not know.

    Deliberately not a ledger column: it is a fact about today's fit, not about
    the bet, and a club that was new in August is not new in March. So it is
    looked up again here rather than frozen with the rest of the row.
    """
    if table is None or getattr(table, "empty", True) or "new_team" not in table:
        return {}
    rows = table.drop_duplicates(subset=["date", "home", "away"])
    return {(str(row.date)[:10], row.home, row.away): bool(row.new_team)
            for row in rows.itertuples()}


def _kickoffs(table, listed=None):
    """When each fixture kicks off, by day and both team keys.

    For the picks the ledger already holds, which were written down before it
    carried a kick-off. Only the time: the price a recorded pick was made at is
    its own, and today's re-priced one must not be shown beside it.

    `listed` is every fixture the price feed has listed, started ones included.
    The card holds only matches still to come, so it is the one place left that
    knows when a recorded match which has already begun did so.
    """
    out = {}
    for frame, column in ((listed, "commence_time"), (table, "kickoff")):
        if frame is None or getattr(frame, "empty", True) or column not in frame:
            continue
        rows = frame.dropna(subset=[column]).drop_duplicates(
            subset=["date", "home", "away"], keep="last")
        out.update({(str(day)[:10], home, away): when for day, home, away, when in
                    zip(rows["date"], rows["home"], rows["away"], rows[column])})
    return out


def _started(pick, now):
    """Whether a pick's match has begun, as `load_fixtures` would judge it: by
    its kick-off, or where none is known, not before its day is over."""
    kickoff = clock.parse(pick.get("kickoff"))
    if kickoff is None:
        return pd.Timestamp(now.date()) > pd.Timestamp(pick["day"])
    return kickoff <= now


def _lead_with_upcoming(payload, now=None):
    """Make the best pick the first one that can still be bet on.

    A recorded pick stays on the slate for as long as its day has a match left
    to price, because it is the pick that will be graded. But the slate is not
    what goes to Telegram and tops the front page: a run that started at 19:00
    was announcing that day's 13:00 match as the best pick of the day. So the
    flagship moves on to the next match day's once its own has kicked off.

    Returns the pick it moved on from, or None if the first had not started.
    """
    now = now or clock.now()
    flagships = [pick for pick in payload.get("slate") or [] if pick["band"] == "main"]
    if not flagships or not _started(flagships[0], now):
        return None
    payload["best_pick"] = next(
        (pick for pick in flagships if not _started(pick, now)), None)
    payload["best_band"] = _best_band(payload["best_pick"])
    return flagships[0]


def _apply_ledger(payload, table=None, path=None, listed=None):
    """Replace every pick on the slate that has already been written down.

    The card looks three match days ahead and is rebuilt every morning, so all
    but the newest day on it was recorded one or two builds ago. Re-pricing
    those days is not wrong — new results and moved lines genuinely change the
    answer — but showing the new answer is, because the ledger keeps the old
    one and the ledger is what gets graded. Left alone, the front page named
    one bet and the History page named another for the same day, which is
    exactly the thing this site claims not to do.

    Returns the list of days where the two disagreed, for the job log.
    """
    slate = payload.get("slate") or []
    if not slate:
        return []

    days = list(dict.fromkeys(pick["day"] for pick in slate))
    recorded = ledger.recorded_slate(days, path or ledger.LEDGER_CSV)
    if not recorded:
        return []

    fresh = {(pick["day"], pick["band"]): pick for pick in slate}
    new_teams = _new_team_flags(table)
    kickoffs = _kickoffs(table, listed)
    # Config order first, then anything the ledger holds under a band this
    # installation no longer defines — a renamed band must not drop a recorded
    # pick off the page while it is still waiting to be graded.
    bands = list(cf_config.BAND_ORDER)
    bands += sorted({band for _, band in list(fresh) + list(recorded)} - set(bands))

    merged, changed = [], []
    for day in days:
        for band in bands:
            key = (day, band)
            pick = recorded.get(key)
            if pick is None:
                if key in fresh:
                    merged.append(fresh[key])
                continue
            if key in fresh:
                # How many qualified in this band is a fact about the day, not
                # about the pick, so today's count is the honest one to quote.
                # Absent where the band has nothing on the card any more: the
                # record still stands, the count does not.
                pick["candidates"] = fresh[key].get("candidates")
                repriced = (fresh[key].get("key"), fresh[key].get("match"))
                if repriced != (pick["key"], pick["match"]):
                    changed.append({
                        "day": day, "band": band,
                        "recorded": f"{pick['match']} — {pick['selection']}",
                        "repriced": f"{fresh[key]['match']} — "
                                    f"{fresh[key]['selection']}"})
            flag = new_teams.get((day, pick.get("home"), pick.get("away")))
            if flag is not None:
                pick["new_team"] = flag
            kickoff = kickoffs.get((day, pick.get("home"), pick.get("away")))
            if kickoff and not pick.get("kickoff"):
                pick["kickoff"] = kickoff
            merged.append(pick)

    payload["slate"] = _plain(merged)
    payload["best_pick"] = next(
        (pick for pick in payload["slate"] if pick["band"] == "main"), None)
    payload["best_band"] = _best_band(payload["best_pick"])
    return changed


def _best_band(best):
    """The range the flagship was chosen in: its own, where there is a pick.

    A pick recorded before the edges moved keeps the range it was chosen
    inside, and the sentence beside it has to name that range, not today's.
    """
    if best and best.get("band_low") is not None:
        return [best["band_low"], best["band_high"]]
    return list(cf_config.PICK_BANDS["main"])


def _acca_legs(acca):
    """What makes two slips the same bet: which legs are on it.

    Prices and probabilities move a little between builds and that is not a
    different accumulator. A leg swapped for another one is.
    """
    return sorted((leg.get("match"), leg.get("key"))
                  for leg in acca.get("selections") or [])


def _acca_line(acca):
    """One slip on one line, for the job log."""
    return " + ".join(f"{leg.get('match')}: {leg.get('selection')}"
                      for leg in acca.get("selections") or [])


def _apply_acca_ledger(payload, path=None):
    """Show the slips that were written down, where they already have been.

    Every size is recorded, each under its own leg count, so each is replaced
    by its own record. A size the card can no longer build today still shows:
    it is going to be graded, so it is still what the page should name.

    Returns what the two disagreed about, size by size, for the job log.
    """
    accas = payload.get("accumulators") or {}
    recorded = ledger.recorded_accas(path=path or ledger.ACCA_CSV)
    if not recorded:
        return []

    changed = []
    for key in sorted(recorded, key=int):
        slip, fresh = recorded[key], accas.get(key)
        accas[key] = _plain(slip)
        if fresh and _acca_legs(fresh) != _acca_legs(slip):
            changed.append({"legs": key, "at": slip.get("recorded_at"),
                            "recorded": _acca_line(slip),
                            "repriced": _acca_line(fresh)})
    payload["accumulators"] = accas
    return changed


def _plain(value, digits=5):
    """Recursively make a nested structure JSON-safe."""
    if isinstance(value, dict):
        return {k: _plain(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v, digits) for v in value]
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    return _clean(value, digits)


def _clean(value, digits=4):
    """JSON has no NaN. Round while we are here — nothing on the page needs
    more than four decimals, and it halves the embedded payload."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    if isinstance(value, (np.floating, float)):
        return round(float(value), digits)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def to_payload(table, fixtures=None, reliability=None, calibrators=None):
    codes = sorted(table["competition"].unique().tolist())
    names = leagues.labels_for(codes)
    # On the frame, not just on the rows below: the two headline picks are
    # chosen from the frame, and would otherwise report a league code.
    table = table.assign(competition_name=table["competition"].map(names))

    rows = []
    # Reindexed rather than selected: a column the table does not carry — a
    # kick-off, from a price file written before prices had one — comes
    # through empty instead of taking the whole card down.
    for row in table.reindex(columns=COLUMNS).itertuples(index=False):
        record = {column: _clean(value) for column, value in zip(COLUMNS, row)}
        record["date"] = str(record["date"])[:10]
        # "Premier League" rather than "PL". The code stays as the filter value
        # and the join key; only the label changes.
        record["competition_name"] = names.get(record["competition"],
                                               record["competition"])
        rows.append(record)

    # Chosen here rather than in the browser, so the static export shows the
    # same bets the server does.
    slate = picks_mod.daily_slate(table)
    # The flagship: nearest day, middle band. Kept as its own field because it
    # is the one number the whole thing is judged on.
    best = next((pick for pick in slate if pick["band"] == "main"), None)
    accas = {str(legs): picks_mod.best_accumulator(table, legs=legs)
             for legs in range(2, cf_config.ACCA_MAX_LEGS + 1)}

    meta = (calibrators.meta if calibrators else {}) or {}
    return {
        "built": clock.stamp(),
        "best_pick": _plain(best),
        "slate": _plain(slate),
        "bands": {name: list(edges) for name, edges in cf_config.PICK_BANDS.items()},
        "accumulators": _plain({k: v for k, v in accas.items() if v}),
        "acca_default": str(cf_config.ACCA_LEGS),
        "acca_target": cf_config.ACCA_TARGET_ODDS,
        "best_band": _best_band(best),
        "n_fixtures": int(table["match"].nunique()),
        "n_selections": len(rows),
        "first_date": min((r["date"] for r in rows), default=None),
        "last_date": max((r["date"] for r in rows), default=None),
        "competitions": names,
        "groups": {key: GROUPS.get(key, key)
                   for key in sorted(table["group"].unique().tolist())},
        "ceilings": picks_mod.group_ceilings(reliability),
        "calibrated_on": int(meta.get("matches", 0)),
        "market_weight": meta.get("weight"),
        "selections": rows,
    }
