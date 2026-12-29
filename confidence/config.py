"""Paths and defaults.

Since the merge there is ONE data folder, shared with the value-betting half:
`valuebets` fetches into it, `confidence` reads the results and writes its
predictions and calibrators alongside them. Before the merge this half read
from a sibling checkout, which is why `CF_SOURCE_DATA` still exists — point it
elsewhere and the raw inputs can live apart from the derived files again.

    set CF_SOURCE_DATA=D:\\somewhere\\data
    set CF_DATA_DIR=D:\\scratch\\out
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Where history.csv and the fetched fixture odds live.
SOURCE_DATA = Path(os.environ.get("CF_SOURCE_DATA", PROJECT_ROOT / "data"))

DATA_DIR = Path(os.environ.get("CF_DATA_DIR", PROJECT_ROOT / "data"))
REPORT_DIR = Path(os.environ.get("CF_REPORT_DIR", PROJECT_ROOT / "reports"))

HISTORY_CSV = SOURCE_DATA / "history.csv"

# Results the feed never published, entered by hand. Kept in its own file
# rather than merged into history.csv, which every fetch overwrites — and kept
# separate for a second reason: a row in here is not evidence of anything the
# way a feed row is, and the code that asks "are this league's results still
# arriving?" has to be able to tell the two apart.
MANUAL_RESULTS_CSV = SOURCE_DATA / "manual_results.csv"
FIXTURE_GLOB = "odds_*.csv"

PREDICTIONS_CSV = DATA_DIR / "predictions.csv"
CALIBRATION_JSON = DATA_DIR / "calibration.json"
RELIABILITY_CSV = DATA_DIR / "reliability.csv"
PICK_FACTORS_CSV = DATA_DIR / "pick_factors.csv"
PICKS_CSV = DATA_DIR / "picks.csv"

# -- modelling defaults ----------------------------------------------------

# How often the walk-forward run refits a competition. Every match day would be
# the purest choice and costs ~7x the time for a difference measured in the
# fourth decimal, because a single round barely moves a strength estimate.
REFIT_DAYS = 7

# A competition needs this many finished matches before it is predicted at all.
# Below it the strengths are mostly prior, and the market carries the whole
# forecast — which is fine for betting but pollutes any comparison of the two.
MIN_TRAIN_MATCHES = 200

HALF_LIFE_DAYS = 180

# The ridge pulls every strength toward the league average, and a team new to
# the league starts there — which the model's own numbers say is wrong. Over
# the walk-forward, a side up from a lower division scored 0.10 goals fewer
# than the model gave it in its first five matches and let in 0.16 more (4 to 6
# standard errors), still -0.06/+0.09 after twenty; one down from a higher
# division on file went the other way, +0.08/-0.05 by mid-season.
#
# Measured, and left alone, because next to none of it reaches a probability.
# The price already knows who came up, and carries the goals forecast: with
# 0.9 of it, as it had when this was measured, the fused lambdas missed a
# promoted side's conceding by 0.07 in its first five matches and by nothing
# measurable after. Scaling those, per origin, by
# factors fitted on the very matches scored — a ceiling no honest version
# reaches — moved the Brier of their goals selections from 0.17588 to 0.17551,
# on 4.5% of matches: -0.000017 over the card, half the gain the early prices
# were turned down for. Corners, which have no line, show no newcomer effect
# on the total the card prices (factors 0.996 to 1.009); a promoted side wins
# fewer and concedes more, and the two cancel.
RIDGE = 0.05

# How much of a fitted corner strength to keep, as a fraction. Every other
# market on the card is fused with a closing line and the line does the
# shrinking; corners are quoted by nobody here, so the raw team strengths go
# out unchecked and come out roughly twice as spread as reality — actual total
# corners regressed on predicted has slope 0.558 over 31,773 matches.
#
# Rebuilt at 0.55, the slope comes back to 0.859, the corner-market Brier
# falls from 0.2229 to 0.2209, and the spread between the best- and
# worst-behaved corner selection inside the main pick band falls from 15.8
# points to 5.9. The Brier sweep is flat between 0.41 and 0.55 — 0.00008 of
# Brier across that whole range — so it was settled on the metric that maps to
# the picks instead: mean absolute band gap, which prefers 0.55 to 0.468 in all
# three pick bands. A negative binomial on top of this was tried and bought
# almost nothing: the error was in the lambdas, not in the shape. Corners are
# still overdispersed against a Poisson (variance / mean of 1.18, against 1.02
# for goals) and the slope is not yet 1.0, so this is a large improvement
# rather than a repair.
#
# The shrink moves the strengths only; the league's level is refitted around
# them (`PoissonModel._refit_level`). Without that the walk-forward predicted
# 9.695 corners a match against 9.799 played.
CORNER_SHRINK = 0.55

# Weight on the market-implied lambdas when fusing them with the model's.
# 1.0 = believe the price completely, wherever there is one to believe.
# Measured, not guessed: see `python fb.py sweep`.
#
# It was 0.9, on a sweep that pooled every league — and so mixed two questions.
# Where 1X2 and totals are both quoted, the price alone wins: over 29,142
# matches out of sample, Brier 0.18383 against 0.18388 with a tenth of the
# model in it (5.7 standard errors). The tenth earned its place only in the
# leagues whose history has no totals price, and there it was far too little;
# they have their own weight now, below.
#
# The card is priced a day or two before kick-off, on prices that know less
# than the closing line, and a less informed price might deserve less weight.
# It does not: on the early (Friday-afternoon) prices football-data keeps
# beside the closing ones, same matches, 1.0 still beats 0.9 (3.4 standard
# errors) and 0.8 is worse than either. Calibrating on those early prices
# instead of the closing ones bought nothing either: the two lean the same way
# and differ only in how much they know, which no calibration can add. What the
# early price costs — 0.0006 of Brier — is bought back by buying it later.
MARKET_WEIGHT = 1.0

# Where nobody quotes a total, how much of the stand-in is read off the 1X2 —
# 1.0 = all of it, 0.0 = the goals model alone. See `implied.market_lambdas`.
#
# With 1X2 only, the implied total comes from the draw price, and it comes out
# badly: over 2.5 was off by 3 points in the average such league, by 7 in
# Argentina and Norway. The goals model knows a league's scoring from its
# results, so the two share it. The 1X2 itself is reproduced either way.
#
# It matters mostly for the history, where 17 of the leagues have no totals
# price; live, the feed quotes one on about nine fixtures in ten. Chosen on
# the matches before July 2025 and checked on those after: 0.5 is the best of
# 0.2 to 0.7 on both sides of that date, and takes 0.0005 of Brier off those
# leagues on each.
UNQUOTED_TOTAL_WEIGHT = 0.5

# De-vig method for turning prices into probabilities: "power" or "proportional".
#
# De-vigged from the average of the books, not from Pinnacle's price alone,
# sharp as it is: over 34,050 matches Pinnacle's closing line scored RPS
# 0.20186 against the average's 0.20187, and football-data stopped publishing
# it in 2025, so there would be nothing to calibrate the current season on.
DEVIG = "power"

# Only bets at or above this calibrated probability reach the shortlist.
MIN_CONFIDENCE = 0.75

# Best pick of the day: the price range worth singling one out in. Below 1.60
# the card is a wall of near-certainties that pay nothing. The sibling project
# measured 1.70-2.00 as the only odds band whose value-betting ROI came out
# positive. On the 66,000 matches here it is not — -2.5% on 5,440 bets — but
# it is still the band that loses least (1.60-2.50 -4.6%, 1.50-3.00 -5.0%,
# every price -6.8%): weak evidence, pointing the same way.
#
# The top used to be 2.20, and no pick ever went near it: the picker takes the
# shortest price in a band (see below), and over 1,118 replayed match days the
# flagship's ninetieth percentile was 1.64. 1.85 is where it actually lives,
# with room for a thin day — the same replay left it empty on one day in 1,118.
BEST_ODDS_MIN = 1.60
BEST_ODDS_MAX = 1.85

# The slate: one pick per price band per match day. Three bands rather than one
# because they test the forecast at three different confidence levels — around
# 77%, around 62% and around 50% — and because a single pick a day needs ten
# months to reach a sample worth reading. Three bands over three days is nine
# measurements a day instead of one.
#
# `main` is the flagship, and is the same band as BEST_ODDS_MIN/MAX above.
#
# The edges were narrowed from 1.30-1.60 / 1.60-2.20 / 2.20-3.00 to where the
# picks actually sit, which changed three of the 2,134 `safe` and `main` picks
# over 1,118 replayed match days. `value` moved down as well, from a 45% shot
# to a coin flip: a product decision, not a correction — at 2.00-2.40 it
# claimed 49.7% over 976 replayed picks and landed 50.1%.
PICK_BANDS = {
    "safe": (1.30, 1.45),
    "main": (BEST_ODDS_MIN, BEST_ODDS_MAX),
    "value": (2.00, 2.40),
}
BAND_ORDER = ("safe", "main", "value")

# The bands earlier match days were chosen in, each with the last match day it
# applied to, oldest first. A pick in the ledger was chosen inside a range and
# is shown with that range for good; a day not yet in the ledger when the edges
# moved is chosen with the new ones. The date is the last day the ledger held
# when they did — every band had been written down to it.
PICK_BANDS_BEFORE = (
    ("2026-10-03", {"safe": (1.30, 1.60), "main": (1.60, 2.20), "value": (2.20, 3.00)}),
)


def pick_bands(day=None):
    """The price bands in force on match day `day`; today's if it has none."""
    if day is not None:
        day = str(day)[:10]
        for last, bands in PICK_BANDS_BEFORE:
            if day <= last:
                return bands
    return PICK_BANDS

# How many match days ahead the card looks. Match days, not calendar days: an
# international break should push the horizon out rather than show two empty
# panels.
PICK_DAYS = 3

# Accumulator: how many legs, and the combined price it has to reach. Without a
# payout target the "safest accumulator" is four 99% legs returning 1.05.
ACCA_LEGS = 4
ACCA_TARGET_ODDS = 3.0
ACCA_MAX_LEGS = 6

# Choosing between selections that are all on the same price.
#
# A price band is 15 to 40 odds-points wide and the picks occupy one and a
# half of them: ranking on probability inside a band always returns the
# shortest price in it, so the band names a target price rather than a range.
# What actually decides the pick is the tie-break between the dozens of
# selections sitting on that price, and that used to be `hit_rate_n` — how
# many rows the market has in the reliability table. That is a fact about the
# dataset, not about the bet.
#
# So the price stays and the tie-break changes. Everything within
# PICK_PRICE_TOLERANCE of the shortest price available in the band competes,
# and the winner is the selection whose own key has come closest to its claim
# AT THAT PRICE — measured on a log grid of PICK_FACTOR_STEP, needing
# PICK_FACTOR_MIN_N graded bets before a cell is allowed to speak.
#
# It is switched off. The test that put it at +1.27 points pooled drew its
# factors from the same history it then chose picks on, so each pick was ranked
# partly on its own result. Replayed strictly out of sample — `fb.py
# backtest-slate --compare-tiebreak`, factors built from earlier months only —
# it changed 1,203 of 3,127 picks and landed 1.02 points fewer than ranking on
# the score alone: -2.0 in the safe band, 0.0 in main, -1.2 in value. That is
# about a standard error, so it is not shown to do harm; it is shown not to
# earn its complexity. With it off, `_rank` orders on the discounted score and
# nothing else. The factors are still written by `fb.py calibrate`, so turning
# it back on takes this switch and nothing more — and the replay to justify it.
PICK_TIEBREAK = False
PICK_PRICE_TOLERANCE = 0.05
PICK_FACTOR_STEP = 1.025
PICK_FACTOR_MIN_N = 300

# A price a Dixon-Coles Poisson cannot represent. Over 56,856 historical
# matches only 15 exceeded 2pp — Udinese v Roma in April 2024 is the worst, a
# line implying a 57% draw, which is the abandoned-and-replayed fixture rather
# than a real opinion about football. The fit reports how far off it landed;
# anything above this is dropped from the card instead of being quietly
# rounded into a confident number.
MAX_IMPLIED_RESID = 0.02


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)


def require_source() -> None:
    if not HISTORY_CSV.exists():
        raise SystemExit(
            f"Historical data not found at {HISTORY_CSV}.\n"
            "Point CF_SOURCE_DATA at the folder holding history.csv, or run\n"
            "`python fb.py fetch results` first."
        )
