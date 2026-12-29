"""Pricing the fixtures that have not been played yet.

Same code path as the backtest, deliberately. The model is fitted on every
finished match in the competition, the closing-line anchor comes from the same
de-vig, the fusion weight is the same number, and the calibrators are the ones
the evaluation validated. If the shortlist were assembled by a second,
"live-only" path, nothing measured on history would say anything about it.

Two things are attached to every pick that a raw probability does not give you:

* `hit_rate` — what selections in this confidence band ACTUALLY did over the
  historical sample. That is the number to read when the model says 88%.
* `edge` — where a price exists. High probability and good value are different
  questions, and short-priced favourites are usually the market's best-priced
  bets, not its worst.
"""

import numpy as np
import pandas as pd

from . import config, evaluate
from .corners import CornerAnchor
from .implied import devig, market_lambdas
from .teams import build_resolver
from .markets import group_of, label
from .poisson import BlendedGoalsModel, PoissonModel
from .predict import CORNER_MAX, fuse, match_probabilities

FIXTURE_1X2_CONS = ("home_odds_cons", "draw_odds_cons", "away_odds_cons")
FIXTURE_1X2_BEST = ("home_odds", "draw_odds", "away_odds")
FIXTURE_OU_CONS = ("over25_odds_cons", "under25_odds_cons")
FIXTURE_OU_BEST = ("over25_odds", "under25_odds")

# Selections whose price the fixture feed actually carries, so an edge can be
# computed. Everything else is priced by us alone and shows fair odds only.
#
# The totals entries are live only when the feed was fetched with the `totals`
# market — `getattr` returns NaN for a column that is not there. Prices for
# 1X2 alone left the Edge column empty on almost every row of the card, because
# the selections that reach high confidence are handicaps and totals, never a
# match result.
PRICED = {
    "1x2_home": "home_odds", "1x2_draw": "draw_odds", "1x2_away": "away_odds",
    "ou2.5_over": "over25_odds", "ou2.5_under": "under25_odds",
    "ou1.5_over": "over15_odds", "ou1.5_under": "under15_odds",
    "ou3.5_over": "over35_odds", "ou3.5_under": "under35_odds",
}


def _fixture_prices(row, columns):
    """The prices if all of them are present and sane, else None.

    The same rule the walk-forward applies: a partial market cannot be
    de-vigged, because normalising over two of three outcomes produces a
    confident number rather than a missing one.
    """
    out = []
    for column in columns:
        value = getattr(row, column, None)
        if value is None or value != value or float(value) <= 1.0:
            return None
        out.append(float(value))
    return out


def _fixture_market(row, method):
    """De-vigged 1X2 and Over 2.5 for one upcoming fixture.

    The totals price is the second half of the anchor, and the feed carries it
    on about nine fixtures in ten — in the same call that already paid for
    1X2, so it costs nothing extra. With 1X2 alone the implied fit has two
    prices for two lambdas, so it is exact and rho stays at whatever the goals
    model guessed; adding the total frees rho to absorb the low-scoring,
    draw-heavy structure that independent Poissons get wrong. A fixture without
    one gets a stand-in, half of it the goals model's (`market_lambdas`), as
    every such match in the history does.

    Leaving it out meant the card ran a different procedure from the
    walk-forward that validated it. Priced both ways over 9,000 historical
    matches that costs 0.0045 Brier on BTTS, 0.0023 on the goal totals and
    0.0014 on team totals — and nothing measurable on 1X2, double chance,
    handicap or draw-no-bet, which is exactly the signature of a missing rho:
    those four are pinned by the three 1X2 prices alone. The three that suffer
    are the ones most of the slate is picked from.

    That consistency holds for the leagues the main results source covers,
    which carry a closing totals price. The extra countries — Argentina,
    Brazil, the MLS, Japan and the rest — have 1X2 only in their history, so
    their walk-forward never saw a total and the card now prices them with one
    the backtest could not. Wherever it could be tested the price made every
    derived market better or left it alone, so this is the right direction to
    differ in; it is still a difference, and it is written here so that nobody
    mistakes it for none.
    """
    prices = (_fixture_prices(row, FIXTURE_1X2_CONS)
              or _fixture_prices(row, FIXTURE_1X2_BEST))
    if prices is None:
        return None, None
    totals = (_fixture_prices(row, FIXTURE_OU_CONS)
              or _fixture_prices(row, FIXTURE_OU_BEST))
    q_over = float(devig(totals, method)[0]) if totals else None
    return devig(prices, method), q_over


# What decides between two candidates the ranking cannot tell apart: the
# sooner match, then the match, then the market, alphabetically. Two matches at
# the same prices are equal on everything the ranking reads, and without this
# the order among them was whatever an unstable sort left — which changed with
# the input's order and with the pandas version (2.3 and 3.0 chose a different
# second leg for the same 2-leg slip).
# A pick has to be a function of the numbers, not of how they happened to be
# shuffled.
TIE_BREAK = ["date", "match", "key"]


def _by(frame, columns, descending):
    """`frame` sorted on `columns` (all one way), ties broken by TIE_BREAK."""
    extra = [c for c in TIE_BREAK if c in frame.columns and c not in columns]
    return frame.sort_values(list(columns) + extra,
                             ascending=[not descending] * len(columns) + [True] * len(extra),
                             kind="stable")


def price_fixtures(history, fixtures, calibrators=None, weight=None,
                   devig_method=None, half_life_days=None, ridge=None,
                   signal_weight=0.5, min_train=None):
    """One row per (fixture, selection), with raw and calibrated probability."""
    weight = config.MARKET_WEIGHT if weight is None else weight
    devig_method = devig_method or config.DEVIG
    half_life_days = config.HALF_LIFE_DAYS if half_life_days is None else half_life_days
    ridge = config.RIDGE if ridge is None else ridge
    min_train = config.MIN_TRAIN_MATCHES if min_train is None else min_train
    # Fitted with the calibrators, on the same history, and stored beside them.
    anchor = CornerAnchor.from_dict((calibrators.meta or {}).get("corner_anchor")
                                    if calibrators is not None else None)

    rows = []
    for competition, block in fixtures.groupby("competition"):
        train = history[history["competition"] == competition]
        if len(train) < min_train:
            continue
        as_of = block["date"].min()

        model = BlendedGoalsModel(weight=signal_weight, half_life_days=half_life_days,
                                  ridge=ridge, max_goals=12).fit(train, as_of=as_of)
        corners = None
        corner_train = train.dropna(subset=["home_corners", "away_corners"])
        if len(corner_train) >= min_train:
            corners = PoissonModel(("home_corners", "away_corners"),
                                   dixon_coles=False, half_life_days=half_life_days,
                                   ridge=ridge, max_goals=CORNER_MAX,
                                   shrink=config.CORNER_SHRINK)
            corners.fit(corner_train, as_of=as_of)

        # The two providers spell half the clubs differently — the price feed
        # says "Mansfield Town" where the results file says "Mansfield". Left
        # unresolved the team is unknown to the model (priced at league average
        # and flagged new) AND the pick can never be matched to its result, so
        # it sits pending forever with nothing to say why.
        #
        # Built over the whole league's fixtures at once, so that two names
        # landing on one club can be caught — the one mistake the resolver
        # cannot see a name at a time. See `teams.build_resolver`.
        resolver = build_resolver(set(train["home"]) | set(train["away"]),
                                  names=set(block["home"]) | set(block["away"]))

        for fixture in block.itertuples():
            rows.extend(_price_one(fixture, model, corners, weight, devig_method,
                                   competition, resolver, anchor))

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame

    if calibrators is not None:
        frame["prob"] = _calibrate_column(frame, calibrators)
    else:
        frame["prob"] = frame["prob_raw"]

    frame["fair_odds"] = 1.0 / frame["prob"].clip(lower=1e-6)
    frame["edge"] = np.where(frame["odds"].notna(),
                             frame["prob"] * frame["odds"] - 1.0, np.nan)
    return _by(frame, ["prob"], descending=True).reset_index(drop=True)


def _calibrate_column(frame, calibrators):
    """Apply the calibrators to a long frame of picks, a selection at a time."""
    out = frame["prob_raw"].to_numpy(dtype=float).copy()
    for key, rows in frame.groupby("key").indices.items():
        out[rows] = calibrators.calibrate(key, out[rows])
    return out


def _price_one(fixture, model, corners, weight, devig_method, competition,
               resolver=None, anchor=None):
    # Fall back to the feed's own key when nothing resolves: a wrong team is far
    # worse than an unknown one, and `new_team` already says the model is not
    # contributing.
    home = (resolver(fixture.home) if resolver else None) or fixture.home
    away = (resolver(fixture.away) if resolver else None) or fixture.away
    lam_model, mu_model = model.expected_counts(home, away)
    q, q_over = _fixture_market(fixture, devig_method)

    if q is None:
        lam, mu, rho = lam_model, mu_model, model.rho
        lam_market = mu_market = resid = np.nan
    else:
        lam_market, mu_market, rho_market, resid = market_lambdas(
            q, q_over, lam_model, mu_model, model.rho)
        lam, mu, rho = fuse(lam_model, mu_model, model.rho,
                            lam_market, mu_market, rho_market, weight)

    corner_lam = corner_mu = np.nan
    if corners is not None:
        corner_lam, corner_mu = corners.expected_counts(home, away)
        if anchor is not None and lam_market == lam_market:
            # How open the market expects this match to be — see `corners`.
            factor = anchor.factor(competition, lam_market, mu_market,
                                   lam_model, mu_model)
            corner_lam, corner_mu = corner_lam * factor, corner_mu * factor

    probs = match_probabilities(lam, mu, rho, 12, corner_lam, corner_mu)
    new_team = not (model.knows(home) and model.knows(away))

    out = []
    for key, value in probs.items():
        price = getattr(fixture, PRICED[key], np.nan) if key in PRICED else np.nan
        out.append({
            "date": fixture.date,
            "competition": competition,
            # Display names for reading, normalised keys for joining back onto
            # results later — the two providers spell half the clubs differently.
            "home": home,
            "away": away,
            "home_team": getattr(fixture, "home_team", fixture.home),
            "away_team": getattr(fixture, "away_team", fixture.away),
            "match": f"{getattr(fixture, 'home_team', fixture.home)} v "
                     f"{getattr(fixture, 'away_team', fixture.away)}",
            "key": key,
            "group": group_of(key),
            "selection": label(key),
            "prob_raw": float(value),
            "odds": float(price) if price == price else np.nan,
            "lam": lam,
            "mu": mu,
            "new_team": bool(new_team),
            "implied_resid": float(resid) if resid == resid else np.nan,
            # When it starts and when its price was bought, both in UTC. The
            # page turns them into the reader's own clock: a card read in the
            # evening before a match needs the kick-off, and a price three
            # days old is a forecast three days old.
            "kickoff": _utc_text(getattr(fixture, "commence_time", None)),
            "priced_at": _utc_text(getattr(fixture, "fetched_at", None)),
        })
    return out


def _utc_text(value):
    """An ISO timestamp in UTC ending in Z, or None."""
    if value is None or value != value:
        return None
    stamp = pd.to_datetime(value, utc=True, errors="coerce")
    return None if pd.isna(stamp) else stamp.strftime("%Y-%m-%dT%H:%M:%SZ")


MIN_BAND_SAMPLE = 200      # below this a band has not been tested, only visited
MAX_OVERSTATEMENT = 0.02   # how far a band may overstate itself and still count


def group_ceilings(reliability, min_n=MIN_BAND_SAMPLE, max_gap=MAX_OVERSTATEMENT):
    """The highest confidence each market has actually justified.

    Walk a group's bands upward and stop at the first one that either has too
    few historical bets to have been tested, or overstated itself by more than
    `max_gap`. Everything above that point is a number the project cannot
    stand behind.

    The rule is deliberately one-sided. A band that lands MORE often than it
    claimed is a forecast being modest, which costs the user nothing; a band
    that lands less often is the failure this whole project exists to avoid.
    Corners fail at 85% and BTTS at 75% — both are model-only or near enough,
    and the tails are where an unanchored Poisson goes wrong.
    """
    return {group: ceiling for group, (ceiling, _)
            in _ceiling_walks(reliability, min_n, max_gap).items()}


# Why a market's ceiling is where it is — said on the Reliability page, which
# used to name two markets by hand and went on naming them whatever the record
# came to say.
TESTED_TO_THE_TOP = "tested to the top"
OVERSTATED = "overstated itself in the band above"
TOO_FEW = "too few bets above it to check"


def ceiling_reasons(reliability, min_n=MIN_BAND_SAMPLE, max_gap=MAX_OVERSTATEMENT):
    """For each market, why its ceiling stops where it does."""
    return {group: reason for group, (_, reason)
            in _ceiling_walks(reliability, min_n, max_gap).items()}


def _ceiling_walks(reliability, min_n, max_gap):
    """{group: (ceiling, why it stops there)} — see `group_ceilings`."""
    out = {}
    if reliability is None or reliability.empty or "scope" not in reliability:
        return out
    floor = evaluate.CEILING_FLOOR
    for group, block in reliability[reliability["scope"] != "all"].groupby("scope"):
        # A ceiling is a statement about high confidence. Starting the walk in
        # the 30-40% band would let a thin bucket down there truncate a market
        # that is perfectly well behaved everywhere it matters.
        block = block[block["band_low"] >= floor].sort_values("band_low")
        ceiling, expected_low, reason = 0.0, None, TESTED_TO_THE_TOP
        for row in block.itertuples():
            gap_ok = row.actual >= row.predicted - max_gap
            contiguous = expected_low is None or row.band_low <= expected_low + 1e-9
            if row.n < min_n or not contiguous:
                reason = TOO_FEW
                break
            if not gap_ok:
                reason = OVERSTATED
                break
            ceiling, expected_low = row.band_high, row.band_high
        else:
            if ceiling < 0.999:           # the table simply ends below the top
                reason = TOO_FEW
        out[group] = (ceiling, reason)
    return out


def key_factors(picks, factors):
    """Each pick's own selection's record at its own price, or NaN.

    NaN rather than 1.0 where no cell matched, so `_rank` can tell "this
    selection has kept its word at this price" from "nobody has checked yet"
    and decide for itself what to do with the difference.
    """
    if picks.empty:
        return np.array([], dtype=float)
    if factors is None or getattr(factors, "empty", True):
        return np.full(len(picks), np.nan)
    cells = evaluate.price_bin(picks["prob"].to_numpy(dtype=float),
                               config.PICK_FACTOR_STEP)
    table = {(row.key, int(row.bin)): float(row.factor)
             for row in factors.itertuples()}
    return np.array([table.get((key, int(cell)), np.nan)
                     for key, cell in zip(picks["key"].to_numpy(), cells)])


def attach_hit_rates(picks, reliability, factors=None):
    """What each pick's confidence band actually did, in its own market.

    Its own market where the evidence supports it: a band with fewer than
    `MIN_BAND_SAMPLE` bets in that group falls back to the all-markets row
    rather than quoting a hit rate off nine historical bets.

    `factors` is the finer-grained table from `evaluate.key_price_factors` —
    what this exact selection has done at this exact price. It is what breaks
    the near-tie between the dozens of picks that share a price; the band
    record is what gets quoted to the reader, and stays the coarser number
    because it is the one with a sample worth quoting.
    """
    picks = picks.copy()
    if picks.empty or reliability is None or reliability.empty:
        picks["hit_rate"] = np.nan
        picks["hit_rate_predicted"] = np.nan
        picks["hit_rate_n"] = 0
        picks["validated"] = True
        picks["key_factor"] = key_factors(picks, factors)
        return picks

    overall = reliability[reliability["scope"] == "all"].sort_values("band_low")
    probs = picks["prob"].to_numpy()

    def lookup(table):
        lows = table["band_low"].to_numpy()
        slot = np.clip(np.searchsorted(lows, probs, side="right") - 1, 0, len(table) - 1)
        return (table["actual"].to_numpy()[slot], table["predicted"].to_numpy()[slot],
                table["n"].to_numpy()[slot])

    hit_rate, predicted, sample = lookup(overall)
    for group, block in reliability[reliability["scope"] != "all"].groupby("scope"):
        block = block.sort_values("band_low")
        rate, said, n = lookup(block)
        use = (picks["group"].to_numpy() == group) & (n >= MIN_BAND_SAMPLE)
        hit_rate = np.where(use, rate, hit_rate)
        predicted = np.where(use, said, predicted)
        sample = np.where(use, n, sample)

    ceilings = group_ceilings(reliability)
    picks["hit_rate"] = hit_rate
    # What the band claimed, kept alongside what it did: the ratio of the two is
    # what `confidence_score` discounts by.
    picks["hit_rate_predicted"] = predicted
    picks["hit_rate_n"] = sample
    picks["validated"] = [
        prob <= ceilings.get(group, 1.0) + 1e-9
        for prob, group in zip(probs, picks["group"].to_numpy())
    ]
    picks["key_factor"] = key_factors(picks, factors)
    return picks


def shortlist(picks, min_confidence=None, per_match=1, groups=None, limit=None,
              min_odds=None, validated_only=True):
    """The card: the strongest selections, at most `per_match` from a fixture.

    Capping per match is not a scoring rule, it is a correlation rule. Over 1.5
    and Home -1.5 in the same game are close to the same bet, and a list of
    twelve picks that is really four independent opinions will look far more
    reliable than it is.

    `min_odds` filters on FAIR odds, not offered ones, and exists because the
    honest answer to "what is most likely to happen?" is a wall of 99% picks
    paying 1.01. Asking for the most confident selection that still pays 1.25
    is a different and usually more useful question.
    """
    if picks.empty:
        return picks
    min_confidence = config.MIN_CONFIDENCE if min_confidence is None else min_confidence

    out = picks[picks["prob"] >= min_confidence]
    if validated_only and "validated" in out.columns:
        # A 93% corners pick is not a 93% pick — see group_ceilings.
        out = out[out["validated"]]
    if "implied_resid" in out.columns:
        # A line the score matrix could not reproduce is not a line we can
        # derive BTTS or a handicap from, whatever number came out.
        resid = out["implied_resid"].fillna(0.0)
        out = out[resid <= config.MAX_IMPLIED_RESID]
    if groups:
        out = out[out["group"].isin(groups)]
    if min_odds:
        out = out[out["fair_odds"] >= float(min_odds)]
    if per_match:
        out = (_by(out, ["prob"], descending=True)
               .groupby("match", sort=False)
               .head(per_match))
    out = _by(out, ["prob"], descending=True)
    return out.head(limit) if limit else out


# -- singling one out ------------------------------------------------------

MIN_BAND_FOR_SCORE = 200     # below this the band record is too thin to trust


def confidence_score(row):
    """The claim, discounted by how much its band has historically overstated.

    Ranking on the raw probability lets a model talk itself into its own worst
    errors. Ranking on the band's hit rate instead does not work either: a hit
    rate is shared by every selection in the band, so thousands of rows collapse
    to one score and the ordering inside the band becomes arbitrary.

    So the band supplies a *factor*, actual / predicted, capped at 1. A band
    that delivered what it promised leaves the claim alone; one that came up two
    points short scales every claim in it down by the same proportion, which
    preserves the ordering within the band and still demotes the whole band
    against better-behaved ones. Bands with too few historical bets to have been
    tested are left at 1 rather than adjusted by noise.
    """
    prob = float(row["prob"])
    actual, predicted = row.get("hit_rate"), row.get("hit_rate_predicted")
    n = row.get("hit_rate_n") or 0
    if (actual is None or actual != actual or predicted is None
            or predicted != predicted or not predicted or n < MIN_BAND_FOR_SCORE):
        return prob
    return prob * min(1.0, float(actual) / float(predicted))


def _with_score(picks):
    out = picks.copy()
    out["score"] = [confidence_score(row) for _, row in out.iterrows()]
    return out


def _rank(picks):
    """Score first, then what the selection itself has done at that price.

    Whole blocks of the card share a score to within a fraction of a point.
    Ranking on probability inside a price band always returns the band's
    shortest price — `safe` spanned 1.30 to 1.60, and all 27 safe picks in the
    ledger sat between 1.3000 and 1.3142 — so dozens of selections arrive at
    essentially the same number, and the accumulator's legs sit exactly on
    the qualifying threshold by construction. Treating the fourth decimal of a
    calibrated probability as an ordering is false precision.

    So scores within `PICK_PRICE_TOLERANCE` of each other are called a tie, and
    the tie goes to the selection whose own key has come closest to its claim
    at this price. That used to go to `hit_rate_n`: the number of rows the
    market has in the reliability table, which is a fact about the dataset
    rather than about the bet, and which simply handed the pick to whichever
    market had the most history.

    Tiering rather than filtering is the point. `score` still separates
    candidates that are genuinely far apart, so a band that came up fifteen
    points short still loses to an honest one a few points longer — the
    tie-break only ever decides between bets the score cannot tell apart.

    A key with no measured record at this price is read as 1.0 rather than
    sent to the back: absent evidence is not evidence of a bad selection, and
    the alternative penalises the rarer markets for being rare.

    The live card passes no factors — `config.PICK_TIEBREAK` is off, because
    replayed out of sample the tie-break did not earn its place — and then
    every key reads as 1.0, the tiers never decide anything, and this orders
    on `score` alone.
    """
    out = _with_score(picks)
    step = 1.0 + config.PICK_PRICE_TOLERANCE
    # Anchored on the best score in front of us rather than on a fixed grid.
    # Fixed buckets put a boundary at an arbitrary price, and two candidates a
    # tenth of a point apart either side of one would never compete; anchoring
    # makes the leader tier 0 and lets everything within the tolerance of it in.
    #
    # `ceil`, not `floor`: the ratio to the best score is at most 1, so its log
    # is at most 0, and flooring would put every score below the maximum in a
    # tier of its own — leaving the tie-break to fire only on exact ties, which
    # is to say almost never.
    scores = out["score"].clip(lower=1e-9)
    out["score_tier"] = np.ceil(
        np.log(scores / scores.max()) / np.log(step))
    out["_factor"] = (out["key_factor"].astype(float).fillna(1.0)
                      if "key_factor" in out.columns else 1.0)
    columns = ["score_tier", "_factor", "score"]
    columns += [c for c in ("hit_rate_n", "prob") if c in out.columns]
    return _by(out, columns, descending=True)


def best_of_day(picks, odds_min=None, odds_max=None, day=None,
                validated_only=True):
    """The single most reliable selection in a bettable price range.

    Ranked on `confidence_score`, not on the raw probability, and restricted to
    one day so that "of the day" means something. Without the price range the
    answer is always the same shape of bet — a 99% handicap paying 1.01 — which
    is true, useless, and not what anyone means by a best pick.
    """
    if picks.empty:
        return None
    odds_min = config.BEST_ODDS_MIN if odds_min is None else odds_min
    odds_max = config.BEST_ODDS_MAX if odds_max is None else odds_max

    out = picks
    if validated_only and "validated" in out.columns:
        out = out[out["validated"]]
    if "implied_resid" in out.columns:
        out = out[out["implied_resid"].fillna(0.0) <= config.MAX_IMPLIED_RESID]
    out = out[out["fair_odds"].between(odds_min, odds_max)]
    if out.empty:
        return None

    day = pd.to_datetime(day) if day is not None else pd.to_datetime(out["date"]).min()
    same_day = out[pd.to_datetime(out["date"]).dt.normalize() == day.normalize()]
    if same_day.empty:
        return None

    scored = _rank(same_day)
    best = scored.iloc[0]
    return {
        "day": day.strftime("%Y-%m-%d"),
        "candidates": int(len(scored)),
        **{key: (None if pd.isna(best[key]) else best[key])
           for key in ("date", "competition", "competition_name", "home", "away",
                       "match", "selection", "key", "group", "prob", "fair_odds",
                       "odds", "edge", "hit_rate", "hit_rate_n", "new_team",
                       "kickoff", "priced_at")
           if key in best.index},
        "score": float(best["score"]),
    }


def match_days(picks, days=None, validated_only=True):
    """The next few days that actually have fixtures on the card.

    Match days rather than calendar days on purpose: during an international
    break the horizon should stretch to the next real fixtures instead of
    showing two empty panels for tomorrow and the day after.
    """
    if picks.empty:
        return []
    days = config.PICK_DAYS if days is None else int(days)
    out = picks
    if validated_only and "validated" in out.columns:
        out = out[out["validated"]]
    available = sorted(pd.to_datetime(out["date"]).dt.normalize().unique())
    return [pd.Timestamp(d).strftime("%Y-%m-%d") for d in available[:days]]


def daily_slate(picks, days=None, bands=None, validated_only=True):
    """The best pick in each price band, for each of the next few match days.

    One pick a day takes ten months to reach a sample anyone should read. Three
    bands across three days is nine measurements a day, at three different
    confidence levels — which is also what makes it possible to check whether
    the forecast is as well calibrated at 40% as it is at 70%.

    Bands are exclusive of each other by price, so the same selection can never
    appear twice; and a band with nothing in it is simply absent rather than
    filled with the nearest thing outside its range.

    They are exclusive by match as well. Two selections on one fixture are one
    bet on its scoreline, not two measurements — on 26 August all three bands
    were Real Madrid v Real Sociedad: away under 0.5 goals, under 3.5 goals and
    over 7.5 corners, which land and miss together. The flagship chooses first
    and the others take what it leaves, so on a thin day a band goes without
    rather than doubling up on a match already bet.

    Without `bands`, each day is chosen in the bands in force on it
    (`config.pick_bands`): a day the ledger already holds keeps the edges it
    was written down under, so a band it left empty is filled by the same rule.
    """
    slate = []
    for day in match_days(picks, days, validated_only):
        in_force = bands or config.pick_bands(day)
        order = [b for b in config.BAND_ORDER if b in in_force] + \
                [b for b in in_force if b not in config.BAND_ORDER]
        # sorted is stable: `main` first, the rest keep their display order.
        priority = sorted(order, key=lambda band: band != "main")
        taken, chosen = set(), {}
        for band in priority:
            low, high = in_force[band]
            pool = picks[~picks["match"].isin(taken)] if taken else picks
            best = best_of_day(pool, odds_min=low, odds_max=high, day=day,
                               validated_only=validated_only)
            if best:
                chosen[band] = {"band": band, "band_low": low,
                                "band_high": high, **best}
                taken.add(best["match"])
        slate.extend(chosen[band] for band in order if band in chosen)
    return slate


def best_accumulator(picks, legs=None, target_odds=None, validated_only=True,
                     days=None):
    """The accumulator most likely to land, among those paying `target_odds`.

    Each leg has to clear the `legs`-th root of the target on its own, so the
    combined price clears the target by construction and no single long shot
    carries the slip. Within that constraint the legs are the highest-scoring
    available, one per fixture.

    One leg per fixture is not a preference. Two selections on the same match
    are correlated, and multiplying them overstates the accumulator — usually
    by a lot, since the pair that looks attractive together (Over 1.5 and Home
    -1.5, say) is close to the same bet twice.

    Legs are confined to the same short horizon as the slate. Left unbounded
    the search happily paired a match on the 14th with one on the 26th, which
    is a slip nobody would place: it cannot be settled for a fortnight, and the
    price on the far leg will have moved several times before it starts.
    """
    if picks.empty:
        return None
    legs = config.ACCA_LEGS if legs is None else int(legs)
    target_odds = config.ACCA_TARGET_ODDS if target_odds is None else float(target_odds)
    if legs < 2:
        raise ValueError("an accumulator needs at least two legs")

    per_leg = target_odds ** (1.0 / legs)
    horizon = match_days(picks, days, validated_only)
    out = picks[pd.to_datetime(picks["date"]).dt.strftime("%Y-%m-%d").isin(horizon)]
    if validated_only and "validated" in out.columns:
        out = out[out["validated"]]
    if "implied_resid" in out.columns:
        out = out[out["implied_resid"].fillna(0.0) <= config.MAX_IMPLIED_RESID]
    out = out[out["fair_odds"] >= per_leg]
    if out.empty:
        return None

    chosen = _rank(out).drop_duplicates("match").head(legs)
    if len(chosen) < legs:
        return None

    probability = float(chosen["prob"].prod())
    priced = bool(chosen["odds"].notna().all())
    days = sorted(pd.to_datetime(chosen["date"]).dt.strftime("%Y-%m-%d"))
    return {
        "legs": int(len(chosen)),
        "target_odds": target_odds,
        "min_leg_odds": per_leg,
        "probability": probability,
        "fair_odds": 1.0 / max(probability, 1e-12),
        "offered_odds": float(chosen["odds"].prod()) if priced else None,
        "weakest_leg": float(chosen["prob"].min()),
        "first_day": days[0],
        "last_day": days[-1],
        "selections": [
            {key: (None if pd.isna(row[key]) else row[key])
             # home/away keys travel with the leg so it can be settled later
             for key in ("date", "competition", "competition_name", "home",
                         "away", "match", "key", "selection", "prob",
                         "fair_odds", "odds", "hit_rate", "hit_rate_n", "kickoff")
             if key in chosen.columns}
            for _, row in chosen.iterrows()
        ],
    }
