"""The seven pages, built from artifacts on disk.

No page computes anything heavier than a sum: everything expensive was done by
a job and written to `data/`. That keeps a page load instant, and means the
static export and the served version are the same code with a different
`Links`.

Where an artifact is missing the page says so, and what fills it in, rather
than rendering an empty table that looks like a result.
"""

from datetime import datetime

import pandas as pd

from confidence import config as cf_config, picks as picks_mod
from confidence.markets import GROUPS

from . import artifacts, clock, components as c, ledger

CONF_FLOOR = 0.55       # below this a selection is not worth shipping to the page

# The card's fair-odds slider, in hundredths. Fair odds are one over the
# confidence, so nothing on the page is priced above 1/CONF_FLOOR, and a slider
# that went on to 3.00 was an empty table for two thirds of its length.
ODDS_STEP = 5
ODDS_CAP = int(100 / CONF_FLOOR) // ODDS_STEP * ODDS_STEP

# What a cell says when there is no number for it. Printed into thousands of
# cells by the builders below and by hub.js, which uses the same mark, so it is
# generated punctuation rather than prose. Named so the two cannot drift apart.
#
# An en-dash, and the reason is the Edge column. Edges are signed, so a real
# value there reads "-2.8%", and on the full card an empty cell sits one row
# above a negative one. A hyphen placeholder next to a minus sign is the same
# glyph meaning two different things in the same column. The en-dash is also
# the width of a digit in Space Grotesk, where the hyphen is two thirds of one
# and rides too low to line up with the figures around it.
NONE = "–"


def build_context():
    """Load every artifact once. Cheap enough to do per request."""
    picks = artifacts.load_picks()
    return {
        "picks": picks,
        "ledger": ledger.load(),
        "accas": ledger.load_accas(),
        "reliability": artifacts.load_reliability(),
        "evidence": artifacts.load_evidence(),
        "data": artifacts.data_summary(),
    }


def _picks(count):
    return f"{count:,} pick" + ("" if count == 1 else "s")


def _pct(value, digits=1):
    return NONE if value is None else f"{value * 100:.{digits}f}%"


def _num(value, digits=2):
    return NONE if value is None else f"{value:.{digits}f}"


# Times go into the page in UTC and come out in the reader's own clock: the
# page is built on a server in one time zone and read in another, so only the
# browser knows which. hub.js rewrites every <time> below; without it the UTC
# text stands, which is still right.
def _kickoff(iso, fallback):
    """A kick-off as a <time> the browser shows locally, or the fallback text."""
    stamp = pd.to_datetime(iso, utc=True, errors="coerce") if iso else pd.NaT
    if pd.isna(stamp):
        return c.e(fallback)
    return (f'<time datetime="{c.e(iso)}" data-when>'
            f'{stamp:%a} {stamp.day} {stamp:%b}, {stamp:%H:%M} UTC</time>')


def _moment(when):
    """A moment the site wrote down, as a <time> the browser shows locally.

    The attribute is spelled from the parsed time rather than copied from the
    file: a stamp written before they carried an offset would otherwise reach
    the browser bare, and a bare ISO time is read there as local."""
    return (f'<time datetime="{when:%Y-%m-%dT%H:%M:%SZ}" data-when>'
            f'{when:%a} {when.day} {when:%b}, {when:%H:%M} UTC</time>')


def _built_badge(stamp):
    """The card's build time for its badge: plain text, so in UTC, and saying
    so. It was the stamp cut at the minute, which carried no zone at all."""
    when = clock.parse(stamp)
    return f"built {when:%d %b %H:%M} UTC" if when else "built at an unknown time"


def _priced(iso):
    """How long ago a price was bought, as a <time> the browser counts from now."""
    stamp = pd.to_datetime(iso, utc=True, errors="coerce") if iso else pd.NaT
    if pd.isna(stamp):
        return NONE
    return (f'<time datetime="{c.e(iso)}" data-ago>'
            f'at {stamp.day} {stamp:%b} {stamp:%H:%M} UTC</time>')


def _best_pick_section(picks):
    """The one bet, in a price range where a single pick is worth making."""
    best = picks.get("best_pick")
    low, high = picks.get("best_band", [cf_config.BEST_ODDS_MIN, cf_config.BEST_ODDS_MAX])
    if not best:
        return f"""<section class="card" id="best-pick">
  <h2>Best pick of the day</h2>
  <div class="empty">No selection between {low:g} and {high:g} on the next
  match day.<div class="hint">Every qualifying bet was either outside the price
  range or above the confidence its market has been checked to.</div></div>
</section>"""

    day = datetime.strptime(best["day"], "%Y-%m-%d")
    band = (NONE if best.get("hit_rate") is None else
            f'{_pct(best["hit_rate"])} <span class="note">over '
            f'{int(best.get("hit_rate_n") or 0):,} historical bets</span>')
    edge = ("" if best.get("edge") is None else
            f'<div class="n"><div class="k">Edge</div><div class="v">'
            f'{best["edge"] * 100:+.1f}%</div></div>')
    offered = ("" if best.get("odds") is None else
               f'<div class="n"><div class="k">Offered</div>'
               f'<div class="v">{_num(best["odds"])}</div></div>')
    # Absent once the pick comes from the ledger and its band has nothing left
    # on today's card. The record stands; the count is a fact about the card.
    qualified = ("" if best.get("candidates") is None else
                 f', out of {best["candidates"]} that qualified')

    return f"""<section class="card best" id="best-pick">
  <h2>Best pick of the day</h2>
  <p class="note">The most reliable selection priced between {low:g} and {high:g}
  on {day:%A %d %B}{qualified}. Ranked on the claim <em>discounted by how much
  its confidence band has historically overstated itself</em> — a band that
  came up two points short scales every claim in it down to match.</p>
  <div class="pick">
    <div class="side">
      <div class="fixture">{c.e(best["match"])}</div>
      <div class="when">{c.e(best.get("competition_name") or best["competition"])}
        &middot; {_kickoff(best.get("kickoff"), f"{day:%a %d %b}")}
        {'<span class="tag warn">new team</span>' if best.get("new_team") else ''}</div>
      <div class="selection">Back <strong>{c.e(best["selection"])}</strong></div>
    </div>
    <div class="picknums">
      <div class="n"><div class="k">Confidence</div>
        <div class="v">{_pct(best["prob"])}</div></div>
      <div class="n"><div class="k">Fair odds</div>
        <div class="v">{_num(best["fair_odds"])}</div></div>
      {offered}{edge}
    </div>
  </div>
  <p class="note">This band has landed {band}.{_priced_note(best)}</p>
  {_recorded_note(best)}
</section>"""


def _priced_note(pick):
    """When the pick's price was bought, where the pick is today's own.

    Absent on a pick from the ledger: it carries the time it was written down
    instead (see `_recorded_note`), and today's re-priced time is not its."""
    if not pick.get("priced_at") or pick.get("recorded_at"):
        return ""
    return f" Priced on the line bought {_priced(pick['priced_at'])}."


def _price_ages(picks):
    """(value, meta) for the card's Prices figure: how old the oldest price on
    it is, and how new the newest — prices are bought league by league, as
    each one comes up, so a card holds several ages at once."""
    stamps = sorted({row.get("priced_at") for row in picks.get("selections", [])
                     if row.get("priced_at")})
    if not stamps:
        return NONE, "no purchase time on file"
    return f"up to {_priced(stamps[0])}", f"newest {_priced(stamps[-1])}"


def _recorded_note(pick):
    """When this pick went into the ledger, on the days that is not today.

    The card looks three match days ahead, so most of what it shows was written
    down a build or two ago and has not been touched since — the price
    included. Saying so is the difference between a number that looks stale and
    one that is recorded: without it, a reader who checks the current line has
    no way to tell why the page names a bet today's prices would not choose.
    """
    when = clock.parse(pick.get("recorded_at"))
    if when is None or when.date() == clock.now().date():
        return ""
    return (f'<p class="note">Written down on {_moment(when)} and not revised '
            f'since, so the numbers above are the ones the record was made at.</p>')


BAND_LABEL = {"safe": "Safe", "main": "Best", "value": "Longer"}

# On a phone: the match and its confidence, the selection and its fair odds,
# and the day, band, league and the price in small print.
SLATE_ROLES = ["meta", "meta", "meta", "title", "sub", "end", "end2 label",
               "meta label", "meta label", "meta label"]


def _slate_section(picks):
    """One row per price band per match day, for the next few days."""
    slate = picks.get("slate") or []
    if not slate:
        return ""

    days = []
    for pick in slate:
        if pick["day"] not in days:
            days.append(pick["day"])

    rows = []
    for day in days:
        when = datetime.strptime(day, "%Y-%m-%d")
        for pick in [p for p in slate if p["day"] == day]:
            band = BAND_LABEL.get(pick["band"], pick["band"])
            flag = ('<span class="tag warn">new team</span>'
                    if pick.get("new_team") else "")
            edge = pick.get("edge")
            rows.append([
                _kickoff(pick.get("kickoff"), f"{when:%a %d %b}"),
                f'<span class="tag">{c.e(band)}</span> '
                f'<span class="note">{pick["band_low"]:g}&ndash;{pick["band_high"]:g}</span>',
                c.e(pick.get("competition_name") or pick["competition"]),
                c.e(pick["match"]) + flag,
                c.e(pick["selection"]),
                f'<strong>{_pct(pick["prob"])}</strong>',
                _num(pick["fair_odds"]),
                NONE if pick.get("odds") is None else _num(pick["odds"]),
                # Shown next to the offer, because an offer below fair odds is
                # a bet priced against you however likely it is.
                NONE if edge is None else
                f'<span style="color:var(--{"pos" if edge > 0 else "neg"})">'
                f'{edge * 100:+.1f}%</span>',
                NONE if pick.get("hit_rate") is None else _pct(pick["hit_rate"]),
            ])

    return f"""<section class="card" id="match-days">
  <h2>The next {len(days)} match days</h2>
  <p class="note">The strongest selection in each price band, for each day. All
  of them are written into the record the moment they appear here — Saturday's
  pick is logged on Thursday, at Thursday's price, and never revised. Three
  bands rather than one because they test the forecast at three different
  confidence levels, and because one pick a day needs ten months to reach a
  sample worth reading.</p>
  {c.table(["Day", "Band", "League", "Match", "Selection", "Confidence",
            "Fair", "Offered", "Edge", "Band record"], rows, numeric_from=5,
           raw=True, blank=NONE, roles=SLATE_ROLES)}
</section>"""


def _acca_recorded_note(acca, legs):
    """That every size is in the record, and when the default went down.

    Until 11 September 2026 only the default was, and the dropdown mixed one
    bet that would be graded with four that would not. Now each size is written
    down the first time it appears in a day, and History follows each one.
    """
    when = ""
    written = clock.parse((acca or {}).get("recorded_at"))
    if written is not None:
        when = (f" Today's {legs}-leg slip went down on {_moment(written)} and "
                f"has not been revised since.")
    return (f'<p class="note">Every size is written into the record the first '
            f'time it appears each day and graded afterwards — History keeps '
            f'a separate record for each.{when}</p>')


def _accumulator_section(picks):
    """The safest accumulator that still pays something."""
    accas = picks.get("accumulators") or {}
    if not accas:
        return ""
    target = picks.get("acca_target", cf_config.ACCA_TARGET_ODDS)
    default = picks.get("acca_default", str(cf_config.ACCA_LEGS))
    if default not in accas:
        default = sorted(accas)[0]

    options = "".join(
        f'<option value="{c.e(legs)}"{" selected" if legs == default else ""}>'
        f'{c.e(legs)} legs</option>' for legs in sorted(accas))

    return f"""<section class="card" id="accumulator">
  <h2>Accumulator pick</h2>
  <p class="note">Of every accumulator paying at least {target:g}, this is the one
  most likely to land. Each leg has to clear that target's n-th root on its own,
  so no single long shot carries the slip, and every leg comes from a different
  fixture — two selections on one match are correlated, and multiplying them
  overstates the whole thing.</p>
  {_acca_recorded_note(accas.get(default), default)}
  <div class="filters">
    <label class="visually-hidden" for="acca-size">Legs per slip</label>
    <select id="acca-size">{options}</select>
    <span class="count" id="acca-summary"></span>
  </div>
  <div class="tablewrap"><table class="stack">
    <thead><tr><th>Date</th><th class="col-league">League</th><th>Match</th>
    <th>Selection</th><th class="num">Confidence</th><th class="num">Fair</th>
    <th class="num col-offered">Offered</th></tr></thead>
    <tbody id="acca-body"></tbody>
  </table></div>
  <div class="accanums" id="acca-totals"></div>
</section>"""


# What a selection carries to the browser, in payload order. `home_team`,
# `away_team` and `implied_resid` are deliberately absent: they ride along in
# picks.json for analysis, and no line of hub.js has ever read them.
CARD_COLUMNS = ["date", "competition", "match", "key", "group", "selection",
                "prob", "fair_odds", "odds", "edge", "hit_rate", "hit_rate_n",
                "new_team", "validated", "kickoff", "priced_at"]

# The six that repeat themselves: thirteen dates, thirty-one competitions,
# three hundred fixtures and forty markets, spread over every row on the card.
CARD_INTERNED = ("date", "competition", "match", "key", "group", "selection",
                 "kickoff", "priced_at")

# Sent as 0/1 rather than true/false. Four characters a row each, twice a row,
# on six thousand rows.
CARD_FLAGS = ("new_team", "validated")


def _packed(rows, columns, interned=(), flags=()):
    """Rows for the browser, as arrays against one list of column names.

    At close to six thousand selections the repeated JSON key names came to
    more than half the card's payload — more than every value in it put
    together — and the strings that repeat go the same way, because thirteen
    dates copied out six thousand times is thirteen dates and a lot of
    quotation marks. Those in `interned` are sent once and pointed at. charts.js
    turns every block of this shape back into row objects as it reads the page
    data, so nothing after it knows the rows ever travelled any other way.
    """
    tables: dict[str, list] = {name: [] for name in interned}
    seen: dict[str, dict] = {name: {} for name in interned}

    def intern(name, value):
        if value not in seen[name]:
            seen[name][value] = len(tables[name])
            tables[name].append(value)
        return seen[name][value]

    return {
        "columns": list(columns),
        "tables": tables,
        "flags": list(flags),
        "rows": [[intern(name, row.get(name)) if name in seen
                  else int(bool(row.get(name))) if name in flags
                  else row.get(name)
                  for name in columns] for row in rows],
    }


def _card_payload(picks):
    """Only what the table needs, and only rows worth showing."""
    rows = [row for row in picks["selections"] if (row["prob"] or 0) >= CONF_FLOOR]
    rows.sort(key=lambda row: -(row["prob"] or 0))
    return {
        **_packed(rows, CARD_COLUMNS, CARD_INTERNED, CARD_FLAGS),
        "ceilings": picks.get("ceilings", {}),
        "groups": picks.get("groups", {}),
        "competitions": picks.get("competitions", []),
    }


# -- 0. landing ------------------------------------------------------------

def _landing_pick(picks):
    """Today's headline pick, rendered for someone who arrived cold."""
    best = (picks or {}).get("best_pick")
    if not best:
        return ('<div class="lpick none">No pick on the board right now — either '
                'the next match day has nothing in the price range worth singling '
                'one out in, or the next fixtures have not been priced yet.</div>')
    offered = (f'<div><div class="k">Offered</div><div class="v">'
               f'{_num(best.get("odds"))}</div></div>' if best.get("odds") else "")
    when = ""
    if best.get("day"):
        try:
            when = f" · {datetime.strptime(best['day'], '%Y-%m-%d'):%a %d %b}"
        except ValueError:
            when = ""
    # Sentence case, not tracked capitals. It was one of eight eyebrows on a
    # page entitled to two, and it was the least load-bearing of them.
    return f"""<div class="lpick">
  <div>
    <div class="band">Best pick of the day</div>
    <div class="fixture">{c.e(best.get('match', ''))}</div>
    <div class="meta">{c.e(best.get('competition_name') or best.get('competition', ''))}{when}</div>
    <div class="sel">{c.e(best.get('selection', ''))}</div>
  </div>
  <div class="nums">
    <div><div class="k">Confidence</div><div class="v">{_pct(best.get('prob'))}</div></div>
    <div><div class="k">Fair odds</div><div class="v">{_num(best.get('fair_odds'))}</div></div>
    {offered}
  </div>
</div>"""


def _calibration_points(ctx):
    """The pooled reliability curve, as the landing chart plots it."""
    table = ctx.get("reliability")
    if table is None or table.empty:
        return []
    pooled = table[table["scope"] == "all"]
    return [{"band": row.band, "n": int(row.n),
             "predicted": float(row.predicted), "actual": float(row.actual),
             "ci_low": float(row.ci_low), "ci_high": float(row.ci_high)}
            for row in pooled.itertuples()]


def _landing_stats(ctx):
    """The record, stated before any claim about the method.

    Read from the ledger and the dataset rather than written down, so the page
    cannot end up quoting a number nothing produced.

    One figure leads and three support it, rather than four abreast. The lead
    is the calibration record, because that is the claim the site actually
    makes and it rests on a million graded selections. The daily ledger sits
    among the supporting three at its true size: a few hundred settled bets is
    not the headline, and formatting it like one would be the kind of
    overstatement this page exists to argue against.
    """
    points = _calibration_points(ctx)
    lead = ""
    if points:
        graded = sum(p["n"] for p in points)
        worst = max(abs(p["actual"] - p["predicted"]) for p in points)
        lead = (f'<div class="lstat lead">'
                f'<div class="v">{graded:,}</div>'
                f'<div class="k">Graded selections behind the calibration</div>'
                f'<div class="m">Worst band off by {worst * 100:.2f} points, '
                f'out of sample</div></div>')

    cells = []
    frame = ctx.get("ledger")
    if frame is not None and not frame.empty:
        head = ledger.summary(frame)
        cells.append((f"{head['wins']}\u2013{head['losses']}", "Daily pick record",
                      f"{head['pending']} still to play"))
    picks = ctx.get("picks") or {}
    if picks.get("n_fixtures"):
        cells.append((f"{picks['n_fixtures']:,}", "Fixtures priced now",
                      f"{picks.get('n_selections', 0):,} selections"))
    data = ctx.get("data")
    if data:
        cells.append((f"{data['matches']:,}", "Matches behind it",
                      f"{data['competitions']} competitions"))
    if not lead and not cells:
        return ""
    return ('<div class="lstats">' + lead + "".join(
        f'<div class="lstat"><div class="v">{v}</div><div class="k">{k}</div>'
        f'<div class="m">{m}</div></div>' for v, k, m in cells) + "</div>")


def _landing_calibration(links, ctx):
    """The site's own argument, drawn once, on the front door."""
    points = _calibration_points(ctx)
    if not points:
        return ""
    worst = max(abs(p["actual"] - p["predicted"]) for p in points)
    # Counted, not asserted: this sentence used to say "all" whatever the
    # bands did, on the page whose whole case is claims checked against records.
    inside = sum(abs(p["actual"] - p["predicted"]) <= 0.01 for p in points)
    inside_text = (f"All {len(points)} bands land" if inside == len(points)
                   else f"{inside} of {len(points)} bands land")
    return f"""
<div class="lsection lcal">
  <h2>Does an 85% pick win 85% of the time?</h2>
  <div class="lcal-body">
    <div class="chart" id="calibration"></div>
    <div class="lcal-note">
      <p>Every graded selection, bucketed by what it claimed and plotted against
      what then happened. A dot on the dashed line is a band that came in exactly
      where it said it would; the shaded strip is one percentage point either
      side of it.</p>
      <p>{inside_text} inside that strip. The worst is off by
      <strong>{worst * 100:.2f} points</strong>. Dot size is the number of bets
      behind each one.</p>
      <p><a href="{links.href('reliability')}">The same thing market by market</a>,
      and where each one stops being checked.</p>
    </div>
  </div>
</div>"""


def _landing_record_limit(ctx):
    """How small the daily record is, in its own numbers: a sentence calling it
    young was still there three hundred picks later."""
    frame = ctx.get("ledger")
    head = ledger.summary(frame) if frame is not None and not frame.empty else None
    graded = sum(point["n"] for point in _calibration_points(ctx))
    count = (f"{_picks(head['wins'] + head['losses'])} graded so far"
             if head else "One pick per price band per match day")
    behind = f"the {graded:,} selections" if graded else "the selections"
    return (f"<li><strong>The daily record is a small sample.</strong> {count}, "
            f"against {behind} behind the reliability tables. It is shown at its "
            f"real size, and proves far less than they do.</li>")


def page_landing(links, ctx):
    picks = ctx.get("picks") or {}

    # The order is carried by the wording rather than by 01/02/03/04 markers
    # above each card. It is a real sequence, so it should read as one; it does
    # not need four more tracked-capital labels on a page that had eight of
    # them and was entitled to two.
    #
    # Four cards of prose was the wrong shape: the cards could have been
    # shuffled and nothing would have broken, which is the tell that a layout
    # is not carrying its content. This is a pipeline — each stage takes the
    # number the stage above it produced and hands it on — so it is drawn as
    # one. The rail is the ordering, which is why there are no 01/02/03
    # markers; the rail turns from hairline to accent at the calibration,
    # because that is the stage where the number starts being worth trusting
    # and it stays trustworthy afterwards.
    #
    # Each stage names what it takes in and what it puts out. That line is
    # literally what the code at that stage does, not a caption.
    steps = [
        ("First, the market price",
         "bookmakers' price", "fair probability", "",
         "Every number starts from the bookmakers' own. Raw <code>1/odds</code> "
         "sums to about 1.07, and counting that margin as information is the "
         "easiest way to fool yourself \u2014 so it is removed first. The card "
         "is priced on the current line; everything it was checked against, "
         "on the closing one."),
        ("Then a model, walked forward",
         "goals and shots", "model probability", "",
         "Team strengths are estimated from goals and shots on target with a "
         "low-score correction, refitted as the season moves, and every match "
         "is predicted using only what was known before it kicked off."),
        ("Then the calibration",
         "model probability", "calibrated probability", "pivot",
         "The raw number is fitted to what actually happened, on folds it never "
         "saw. That is the step which makes \u201c62%\u201d mean 62% instead of "
         "meaning \u201cconfident\u201d."),
        ("Finally, written down and graded",
         "calibrated probability", "a graded record", "trusted",
         "One pick per price band per match day goes into a ledger before "
         "kick-off and is settled against the result afterwards. The record on "
         "this page is that file, not a backtest."),
    ]
    step_html = "".join(
        f'<div class="lstep {state}">'
        f'<div class="rail" aria-hidden="true"></div>'
        f'<div class="what"><h3>{c.e(title)}</h3>'
        f'<div class="io">{c.e(takes)} <span class="arrow">&rarr;</span> '
        f'{c.e(makes)}</div></div>'
        f'<p>{body}</p></div>'
        for title, takes, makes, state, body in steps)

    return c.layout(links, "Football Betting Hub", "index", f"""
<div class="lhero">
  <div class="eyebrow">CALIBRATED FOOTBALL PROBABILITIES</div>
  <h1>How likely it is. <em>Not</em> what to bet.</h1>
  <p class="lead">Every pick is written down before kick-off and graded against
  the result afterwards, in public, whichever way it goes.</p>
  <div class="lactions">
    <a class="btn primary" href="{links.href('card')}">See today's card</a>
    <a class="btn ghost" href="{links.href('reliability')}">Is 85% really 85%?</a>
  </div>
  {_landing_pick(picks)}
</div>

{_landing_stats(ctx)}

{_landing_calibration(links, ctx)}

<div class="lsection">
  <h2 class="lead">Four steps, and the third is the one that matters.</h2>
  <div class="lsteps">{step_html}</div>
</div>

<div class="lsection">
  <h2 class="lead">The limits are the product too.</h2>
  <div class="llimits"><ul>
    <li><strong>It will not tell you a bet is good value.</strong> A calibrated
    probability says how often something happens. Whether the price on offer is
    worth taking is a different question, and it needs a price this does not
    always have.</li>
    <li><strong>It is mostly the market.</strong> The bookmakers' line carries
    most of the forecast by design; the model's job is to add to it without
    damaging it. Measured out of sample over every season on file, it does not
    beat the closing line — it keeps up with it.</li>
    {_landing_record_limit(ctx)}
    <li><strong>It is research, not advice.</strong> Nothing here accounts for
    your stake, your book, or your ability to get the price shown.</li>
  </ul></div>
</div>

<div class="lcta">
  <div>
    <h2>The card is rebuilt every day</h2>
    <p>Results, model, calibration and prices refresh on a schedule, and the
    day's pick goes out before its match kicks off.</p>
  </div>
  <div class="lactions">
    <a class="btn primary" href="{links.href('card')}">Open the card</a>
    <a class="btn ghost" href="{links.href('method')}">Read the method</a>
  </div>
</div>
""", show_head=False,
                    page_data={"calibration": _calibration_points(ctx)})


# -- 1. the card -----------------------------------------------------------

def page_card(links, ctx):
    picks = ctx["picks"]
    if not picks:
        return c.layout(
            links, "Card", "card",
            c.empty("No card yet.", "It appears once the upcoming fixtures have "
                                    "been priced."),
            subtitle="The selections most likely to land.")

    payload = _card_payload(picks)
    floor = round(cf_config.MIN_CONFIDENCE * 100)    # where the slider starts
    # Counted off the selections rather than off the payload: the payload rows
    # are packed arrays now, and this number belongs to the page anyway.
    strong = [r for r in picks["selections"]
              if (r["prob"] or 0) >= cf_config.MIN_CONFIDENCE and r.get("validated")]
    by_match = len({r["match"] for r in strong})

    kpi = c.kpis([
        ("Fixtures priced", f"{picks['n_fixtures']}", picks.get("first_date", "")),
        ("Prices", *_price_ages(picks)),
        (f"At {cf_config.MIN_CONFIDENCE:.0%} or better", f"{len(strong):,}",
         f"on {by_match} fixtures"),
        ("Calibrated on", f"{picks.get('calibrated_on', 0):,}",
         "historical matches"),
    ])

    groups = "".join(f'<option value="{c.e(key)}">{c.e(label)}</option>'
                     for key, label in payload["groups"].items())
    # Sorted by the name people read, not the code they do not.
    comps = "".join(f'<option value="{c.e(code)}">{c.e(name)}</option>'
                    for code, name in sorted(payload["competitions"].items(),
                                             key=lambda kv: kv[1]))

    slate, accumulator = _slate_section(picks), _accumulator_section(picks)
    jump = c.jump_links([target for target in (
        ("best-pick", "Best pick"),
        ("match-days", "Next match days") if slate else None,
        ("accumulator", "Accumulator") if accumulator else None,
        ("full-card", "Every selection")) if target])

    body = f"""
{jump}
{kpi}

{_best_pick_section(picks)}

{slate}

{accumulator}

<section class="card" id="full-card">
  <h2>The card</h2>
  <p class="note">Ranked by calibrated probability. One selection per fixture by
  default, because Over 1.5 and Home &minus;1.5 in the same match are nearly the
  same bet — stacking them makes a card look far more diversified than it is.</p>
  <p class="note"><strong>Offered</strong> and <strong>Edge</strong> are blank
  wherever the price feed does not quote that market. It carries 1X2 and, where
  they are quoted, Over/Under 1.5, 2.5 and 3.5. Handicaps, team
  totals, BTTS and corners are priced here and nowhere else, so there is no
  offer to compare against. <strong>Fair</strong> is always filled in: it is what
  the price would have to be for the bet to break even.</p>

  <div class="filters">
    <label class="visually-hidden" for="f-q">Search team or match</label>
    <input id="f-q" type="search" placeholder="Search team or match" size="22">
    <label class="visually-hidden" for="f-comp">League</label>
    <select id="f-comp"><option value="all">All leagues</option>{comps}</select>
    <label class="visually-hidden" for="f-group">Market</label>
    <select id="f-group"><option value="all">All markets</option>{groups}</select>
    <label class="pill"><input id="f-min" type="range" min="{CONF_FLOOR * 100:.0f}" max="99"
      value="{floor}" step="1"> <span id="f-min-v">{floor}%</span> confidence</label>
    <label class="pill"><input id="f-odds" type="range" min="100" max="{ODDS_CAP}" value="100"
      step="{ODDS_STEP}"> <span id="f-odds-v">1.00</span> fair odds</label>
    <label class="pill"><input id="f-one" type="checkbox" checked> one per fixture</label>
    <label class="pill"><input id="f-priced" type="checkbox"> only with a price</label>
    <label class="pill"><input id="f-unval" type="checkbox"> show unverified</label>
    <span class="count" id="f-count"></span>
  </div>

  <div class="tablewrap tall"><table class="sticky cardtable stack" id="cardtable">
    <thead><tr>
      <th><span class="visually-hidden">On the slip</span></th>
      <th class="nowrap">{_sort("kickoff", "Date", "asc")}</th>
      <th class="col-league">{_sort("league", "League", "asc")}</th>
      <th>Match</th><th>Selection</th>
      <th class="num" aria-sort="descending">{_sort("prob", "Confidence")}</th>
      <th class="num">{_sort("fair", "Fair", "asc")}</th>
      <th class="num col-offered">{_sort("odds", "Offered")}</th>
      <th class="num col-edge">{_sort("edge", "Edge")}</th>
      <th class="col-band">{_sort("band", "Band record")}</th>
    </tr></thead>
    <tbody id="card-body"></tbody>
  </table></div>
  <button type="button" class="more" id="card-more" hidden>Show more</button>

  <div class="acca" id="acca" hidden>
    <div class="legs" id="acca-legs"></div>
    <div class="nums">
      <div><div class="k">Combined chance</div><div class="v" id="acca-prob">{NONE}</div></div>
      <div><div class="k">Fair odds</div><div class="v" id="acca-fair">{NONE}</div></div>
      <div><div class="k">Offered</div><div class="v" id="acca-offered">{NONE}</div></div>
      <button id="acca-clear">Clear</button>
    </div>
    <div class="warn" id="acca-warn" hidden></div>
  </div>
</section>

<section class="card">
  <h2>Confidence is not value</h2>
  <p class="note">The top of any such card is a wall of 96% picks at fair odds of
  1.04, and those are the prices bookmakers get most right. <strong>Edge</strong> is
  the only column about money, and it only exists where the fixture feed quotes a
  price — 1X2 and the goal totals. Lower the confidence slider and drag the
  fair-odds one up to ask the more useful question: of the bets that actually
  pay something, which are the safest?</p>
  {c.next_links(links, [
      ("reliability", "Is 85% really 85%?", "the out-of-sample record"),
      ("fixtures", "Every fixture", "all markets, match by match"),
      ("evidence", "Why not chase value?", "the backtest that says don't")])}
</section>
"""
    return c.layout(links, "Card", "card", body,
                    page_data={"card": payload,
                               "accumulators": picks.get("accumulators") or {}},
                    subtitle="The selections most likely to land, ranked by a "
                             "probability that has been checked against what happened.",
                    badges=[f"{picks['n_fixtures']} fixtures",
                            f"{picks['n_selections']:,} selections",
                            _built_badge(picks.get("built"))])


# -- 2. fixtures -----------------------------------------------------------

# key, column header, and the class that decides whether it survives a narrow
# window. 1X2 and Over 2.5 are the markets people actually look for; the rest
# go rather than push the table into a sideways scroll.
HEADLINE = [("1x2_home", "Home", ""), ("1x2_draw", "Draw", ""),
            ("1x2_away", "Away", ""), ("btts_yes", "BTTS", "col-extra"),
            ("ou1.5_over", "O1.5", "col-extra"), ("ou2.5_over", "O2.5", ""),
            ("ou3.5_over", "O3.5", "col-extra")]


def _sort(key, label, first="desc"):
    """A column header hub.js sorts by: `key` is what it sorts on, `first` the
    way a first click orders it — the likeliest and the soonest first."""
    first = ' data-first="asc"' if first == "asc" else ""
    return (f'<button type="button" class="sort" data-sort="{c.e(key)}"{first}>'
            f'{c.e(label)}</button>')


def _day_label(day):
    """A day's pager button reads "Tue 1 Sep"; a string that is no date as is."""
    stamp = pd.to_datetime(day, errors="coerce")
    # The day by hand: "%-d" is the unpadded one, and Windows does not know it.
    return str(day) if pd.isna(stamp) else f"{stamp:%a} {stamp.day} {stamp:%b}"


def page_fixtures(links, ctx):
    picks = ctx["picks"]
    if not picks:
        return c.layout(links, "Fixtures", "fixtures",
                        c.empty("No fixtures priced yet.",
                                "They appear once the upcoming fixtures have "
                                "been priced."),
                        subtitle="Every upcoming match, market by market.")

    wanted = {key for key, _, _ in HEADLINE}
    matches: dict[str, dict] = {}
    for row in picks["selections"]:
        entry = matches.setdefault(row["match"], {
            "date": row["date"], "kickoff": row.get("kickoff"),
            "competition": row["competition"],
            "competition_name": row.get("competition_name") or row["competition"],
            "match": row["match"], "new_team": row["new_team"], "probs": {}})
        if row["key"] in wanted:
            entry["probs"][row["key"]] = row["prob"]

    # One page per match day. A weekend across thirty-odd leagues is most of the
    # card on its own, and one list running every day into the next put the day
    # you wanted a long scroll below the one you did not.
    days = sorted({entry["date"] for entry in matches.values()})
    page_of = {day: index for index, day in enumerate(days)}
    per_day = {day: sum(entry["date"] == day for entry in matches.values())
               for day in days}

    # Built by hand rather than through `c.table`, because each row carries the
    # match name as an attribute: clicking one expands every market for that
    # fixture, and matching on the rendered cell text would break the moment a
    # tag or an accent got in the way.
    rows = []
    # In kick-off order within each day, now that the day shows the time.
    for entry in sorted(matches.values(),
                        key=lambda m: (m["date"], m.get("kickoff") or "", m["match"])):
        # Each figure carries its column's name, for the phone layout where
        # the header row is gone and the figures sit under the match.
        cells = "".join(
            f'<td class="num {css}" data-label="{label}">'
            f'{_pct(entry["probs"].get(key), 0)}</td>'
            for key, label, css in HEADLINE)
        flag = ' <span class="tag warn">new team</span>' if entry["new_team"] else ""
        page = page_of[entry["date"]]
        # The name is a button so the row opens from the keyboard too: a click
        # anywhere on the row still does it, and Enter or Space on the name
        # arrives as that same click.
        rows.append(
            f'<tr data-match="{c.e(entry["match"])}" data-page="{page}"'
            f'{" hidden" if page else ""}>'
            f'<td class="nowrap fx-date">{_kickoff(entry["kickoff"], entry["date"])}</td>'
            f'<td class="col-league fx-league">{c.e(entry["competition_name"])}</td>'
            f'<td class="fx-match"><button type="button" class="fx-open" '
            f'aria-expanded="false">{c.e(entry["match"])}</button>{flag}</td>'
            f'{cells}</tr>')

    headers = "".join(f'<th class="num {css}">{_sort(key, label)}</th>'
                      for key, label, css in HEADLINE)
    fixture_table = f"""<div class="tablewrap"><table class="fixtures">
    <thead><tr><th class="nowrap" aria-sort="ascending">{_sort("kickoff", "Date", "asc")}</th>
    <th class="col-league">{_sort("league", "League", "asc")}</th>
    <th>{_sort("match", "Match", "asc")}</th>{headers}</tr></thead>
    <tbody>{''.join(rows)}</tbody></table></div>"""
    day_pager = c.pager(
        [(str(page_of[day]),
          f'{c.e(_day_label(day))} <span class="n">{per_day[day]}</span>')
         for day in days], "Match days")

    body = f"""
<section class="card">
  <h2>{len(rows)} fixtures</h2>
  <p class="note">The headline markets for every match on the card, one match day
  at a time; the search looks across all of them. Click a match, or tab to it and
  press Enter, to see its selections at {CONF_FLOOR:.0%} confidence or better, ranked. “New team”
  means one side has no history in this competition — a promoted club or a cup
  tie — so the price is carrying almost the whole forecast.</p>
  <div class="filters">
    <label class="visually-hidden" for="fx-q">Search team or match</label>
    <input id="fx-q" type="search" placeholder="Search team or match" size="22">
    <span class="count" id="fx-count"></span>
  </div>
  <div class="paged">
    {day_pager}
    {fixture_table}
  </div>
</section>
"""
    return c.layout(links, "Fixtures", "fixtures", body,
                    page_data={"card": _card_payload(picks)},
                    subtitle="Every upcoming match, market by market.",
                    badges=[f"{len(rows)} fixtures"])


# -- 3. history ------------------------------------------------------------

OUTCOME_LABEL = {"won": ("good", "Won"), "lost": ("critical", "Lost"),
                 "void": ("neutral", "Void"), "pending": ("neutral", "Pending"),
                 # Not a result. The match never arrived, and saying so is the
                 # whole point of the state: "Pending" on a bet from six weeks
                 # ago reads as a bet that might still land.
                 ledger.NO_RESULT: ("neutral", "No result")}

# Rows per page of the two books. Both grow every match day and are never
# trimmed. Only the newest page of each is written into the file; every row
# travels in the page data and hub.js draws the page asked for. With every row
# in the file, and the single picks in it twice, once for all bands and once
# for their own, the page had reached 25,000 elements and grew by the day.
# A slip lists every leg and runs to several lines where a single takes one,
# hence fewer.
PICKS_PER_PAGE = 50
SLIPS_PER_PAGE = 30


def _rounded(value, digits):
    """A figure as the page prints it, or None where there is not one. Rounded
    here so that Python and the browser print the same digits: they settle a
    tie differently, and rounded there is no tie left to settle."""
    return None if value is None or value != value else round(float(value), digits)


def _figure(value, digits, unit=""):
    return NONE if value is None else f"{value:.{digits}f}{unit}"


def _outcome_cell(outcome):
    state, label = OUTCOME_LABEL.get(outcome, ("neutral", outcome))
    return f'<span style="color:var(--{state})">{c.e(label)}</span>'


def _older_note(total, per_page, noun):
    """For a reader without scripts, who has the newest page and no other."""
    if total <= per_page:
        return ""
    return (f'<noscript><p class="note">These are the latest {per_page} of '
            f'{total:,} {noun}. The older ones need JavaScript.</p></noscript>')

# On a phone: the day a slip was issued and its result, its figures in small
# print, then its legs underneath at full width.
SLIP_ROLES = ["title", "block", "meta label", "meta label", "meta label", "end"]

# The bands the single-pick picker offers after "All bands", in its order.
PICK_BANDS = ("main", "safe", "value")

# On a phone: the match and its result, the selection and its score, then the
# day, band, league and the two figures in small print.
SINGLE_ROLES = ["meta", "meta", "meta", "title", "sub", "meta label",
                "meta label", "end2", "end"]


def _single_rows(frame):
    """Every single pick, newest first, as the page shows it."""
    rows = []
    for row in frame.sort_values("day", ascending=False, kind="stable").itertuples():
        rows.append({
            "day": str(row.day),
            "band": row.band if isinstance(row.band, str) else "main",
            # `nan or fallback` returns the nan — NaN is truthy — so the check
            # has to be explicit rather than an `or`.
            "league": (row.competition_name if isinstance(row.competition_name, str)
                       else row.competition),
            "match": row.match, "selection": row.selection,
            "prob": _rounded(row.prob * 100, 1), "fair": _rounded(row.fair_odds, 2),
            "score": (None if row.home_goals != row.home_goals
                      else f"{int(row.home_goals)}–{int(row.away_goals)}"),
            "outcome": row.outcome if isinstance(row.outcome, str) else "pending",
        })
    return rows


def _single_cells(row):
    """One pick's cells. hub.js draws the older pages, from the same rows, and
    its `pickCells` has to say the same."""
    return [c.e(row["day"]),
            f'<span class="tag">{c.e(BAND_LABEL.get(row["band"], row["band"]))}</span>',
            c.e(row["league"]), c.e(row["match"]), c.e(row["selection"]),
            _figure(row["prob"], 1, "%"), _figure(row["fair"], 2),
            row["score"] or NONE, _outcome_cell(row["outcome"])]


def _singles_payload(rows):
    return _packed(rows, ["day", "band", "league", "match", "selection", "prob",
                          "fair", "score", "outcome"],
                   interned=("day", "band", "league", "match", "selection",
                             "score", "outcome"))


def _singles_section(rows):
    """Every single pick, all bands together or one band at a time."""
    recorded = {row["band"] for row in rows}
    present = [band for band in PICK_BANDS if band in recorded]
    picker = ""
    # One band needs no picker: "All bands" and that band are the same list.
    if len(present) > 1:
        options = '<option value="all" selected>All bands</option>' + "".join(
            f'<option value="{band}">{BAND_LABEL[band]}</option>' for band in present)
        picker = f"""<div class="filters">
    <label class="visually-hidden" for="pick-book-band">Price band</label>
    <select id="pick-book-band">{options}</select>
  </div>"""

    table = c.paged_table(
        ["Day", "Band", "League", "Match", "Selection", "Confidence", "Fair",
         "Score", "Result"], [_single_cells(row) for row in rows[:PICKS_PER_PAGE]],
        total=len(rows), per_page=PICKS_PER_PAGE, pages_label="Pages of single picks",
        numeric_from=5, raw=True, roles=SINGLE_ROLES, blank=NONE)

    return f"""
<section class="card">
  <h2>Every single pick</h2>
  <p class="note">Written down before kick-off and never edited afterwards. One
  per price band per match day, so Saturday's picks are logged on Thursday at
  Thursday's price: a later build of the card before the match keeps the first
  answer, because a ledger that follows whichever pick currently looks best
  would show a flattering history and mean nothing.</p>
  {picker}
  {_older_note(len(rows), PICKS_PER_PAGE, "picks")}
  <div id="pick-book">{table}</div>
</section>"""


def _slip_rows(frame):
    """Every slip of every size, newest first, as the page shows it."""
    rows = []
    for row in frame.sort_values("issued", ascending=False, kind="stable").itertuples():
        rows.append({
            "day": str(row.issued), "size": int(row.legs),
            "legs": [(_day_label(leg.get("date", "")), leg.get("match", ""),
                      leg.get("selection", ""),
                      None if leg.get("prob") is None else _rounded(leg["prob"] * 100, 0))
                     for leg in ledger.acca_legs(row._asdict())],
            "prob": _rounded(row.probability * 100, 1),
            "fair": _rounded(row.fair_odds, 2),
            "landed": (None if row.legs_won != row.legs_won
                       else f"{int(row.legs_won)}/{int(row.legs)}"),
            "outcome": row.outcome if isinstance(row.outcome, str) else "pending",
        })
    return rows


def _slip_cells(row):
    """One slip's cells; `slipCells` in hub.js, for the older pages."""
    return [c.e(row["day"]), _slip_legs(row["legs"]), _figure(row["prob"], 1, "%"),
            _figure(row["fair"], 2), row["landed"] or NONE,
            _outcome_cell(row["outcome"])]


def _slips_payload(rows):
    """The slips, and the legs they are made of, each leg sent once.

    A day's slips are built from the same few selections, so a leg usually sits
    on several of them; a slip names its legs by their place in the list.
    """
    legs: list[tuple] = []
    place: dict[tuple, int] = {}
    for row in rows:
        for leg in row["legs"]:
            if leg not in place:
                place[leg] = len(legs)
                legs.append(leg)
    columns = ["day", "match", "selection", "prob"]
    return {
        "slips": _packed([{**row, "legs": [place[leg] for leg in row["legs"]]}
                          for row in rows],
                         ["day", "size", "legs", "prob", "fair", "landed", "outcome"],
                         interned=("day", "landed", "outcome")),
        "legs": _packed([dict(zip(columns, leg)) for leg in legs], columns,
                        interned=("day", "match", "selection")),
    }


def _acca_history_section(frame):
    """The accumulator's own book, kept apart from the single picks.

    They are different bets with different failure modes — a four-leg slip at
    33% and a single at 62% cannot share a hit rate without both becoming
    meaningless — so they never share a total either.
    """
    if frame is None or frame.empty:
        return """
<section class="card">
  <h2>Accumulator picks</h2>
  <div class="empty">No accumulator recorded yet.<div class="hint">A slip of
  each size is written down every day the card is built.</div></div>
</section>"""

    sizes = ledger.acca_summary_by_legs(frame)
    shown = next((size["legs"] for size in sizes
                  if size["legs"] == cf_config.ACCA_LEGS), sizes[0]["legs"])
    heads = "".join(_acca_head(size, hidden=size["legs"] != shown) for size in sizes)
    rows = [row for row in _slip_rows(frame) if row["size"] == shown]
    table = c.paged_table(
        ["Issued", "Selections", "Chance", "Fair", "Landed", "Result"],
        [_slip_cells(row) for row in rows[:SLIPS_PER_PAGE]], total=len(rows),
        per_page=SLIPS_PER_PAGE, pages_label="Pages of slips", numeric_from=2,
        raw=True, classes="slips", blank=NONE, roles=SLIP_ROLES)

    # One size needs no picker, and would only look like a control that does
    # nothing. It stays hidden until a second size has been written down.
    picker = ""
    if len(sizes) > 1:
        options = "".join(
            f'<option value="{size["legs"]}"'
            f'{" selected" if size["legs"] == shown else ""}>'
            f'{size["legs"]} legs</option>' for size in sizes)
        picker = f"""<div class="filters">
    <label class="visually-hidden" for="acca-book-size">Legs per slip</label>
    <select id="acca-book-size">{options}</select>
  </div>"""

    return f"""
<section class="card">
  <h2>Accumulator picks</h2>
  <p class="note">A separate book. A four-leg slip at 33% and a single at 62%
  have nothing to say to each other, so they never share a hit rate or a total —
  and nor do two slip sizes, so each keeps its own record, starting the day it
  was first written down. A void leg drops out and the slip settles on what is
  left, as a bookmaker would.</p>
  {picker}
  {heads}
  {_older_note(len(rows), SLIPS_PER_PAGE, f"{shown}-leg slips")}
  <div id="acca-book">{table}</div>
</section>"""


def _acca_head(head, hidden=False):
    """One slip size's record in numbers; the slips are in the table under it."""
    since = f"since {pd.Timestamp(head['since']):%d %b}" if head.get("since") else ""
    short = f"{head['short']} settled a leg short" if head.get("short") else ""
    return f"""<div class="acca-head" data-legs="{head['legs']}"{" hidden" if hidden else ""}>
  {c.kpis([
      ("Record", f"{head['wins']}&ndash;{head['losses']}",
       f"{head['pending']} still to play"),
      ("Hit rate", _pct(head["hit_rate"]),
       f"said {_pct(head['expected'])}" if head["expected"] is not None else ""),
      ("Legs landing", (f"{head['average_legs_won']:.1f} of "
                        f"{head['average_legs']:.0f}")
       if head["average_legs_won"] is not None else NONE, "on average"),
      ("Slips recorded", f"{head['recorded']}",
       " &middot; ".join(part for part in (since, short) if part)),
  ])}
</div>"""


def _slip_legs(legs):
    """A slip's legs, one to a line: when, the match, the bet, its chance, as
    `_slip_rows` put them.

    They used to be one run-on sentence of "match: selection" joined by
    bullets, which on a five-leg slip is a paragraph you have to read twice to
    find where one bet ends and the next begins.
    """
    items = []
    for day, match, selection, prob in legs:
        items.append(
            f'<li><span class="d">{c.e(day)}</span>'
            f'<span class="m">{c.e(match)}</span>'
            f'<span class="s">{c.e(selection)}</span>'
            f'<span class="p">{_figure(prob, 0, "%")}</span></li>')
    return f'<ul class="slip-legs">{"".join(items)}</ul>' if items else NONE


def _settled_note(head):
    """What the settled count is made of, where it is not all results."""
    parts = [f"{head['void']} void" if head.get("void") else "",
             f"{head['no_result']} with no result" if head.get("no_result") else ""]
    return ", ".join(part for part in parts if part) or "graded against the result"


def _no_result_note(head):
    if not head.get("no_result"):
        return ""
    return c.status_block(
        "neutral", f"{_picks(head['no_result'])} settled with no result",
        "Their match was never played within the week a postponed fixture is "
        "still counted as the same one, and the league has since played on "
        "past it. The stake is returned, so these sit outside the hit rate and "
        "outside the P&amp;L — but they are closed, not waiting.")


def _results_behind_note(frame, data):
    """Pending because the match has not been played, or because nobody fetched
    the result? The page should say which.

    The distinction matters: one is patience, the other is a job nobody ran —
    and for six days they looked identical, which is how a broken fetch went
    unnoticed while every row on the page sat at "pending".
    """
    if data is None or frame is None or frame.empty:
        return ""
    by_comp = data.get("last_by_competition") or {}
    fallback = pd.Timestamp(str(data["last"])[:10])
    pending = frame[frame["outcome"].fillna("pending") == "pending"].copy()
    if pending.empty:
        return ""
    pending["day_ts"] = pd.to_datetime(pending["day"], errors="coerce")
    pending["league_last"] = [
        pd.Timestamp(by_comp.get(str(comp), str(fallback.date())))
        for comp in pending["competition"]
    ]
    waiting = pending[(pending["day_ts"] < clock.today())
                      & (pending["day_ts"] > pending["league_last"])]
    if waiting.empty:
        return ""

    names = {comp: name if isinstance(name, str) else comp
             for comp, name in zip(waiting["competition"], waiting["competition_name"])}
    behind = ", ".join(
        f"{c.e(names[comp])} to {pd.Timestamp(by_comp.get(str(comp), fallback)):%d %b}"
        for comp in sorted(names)[:4])
    return c.status_block(
        "warning",
        f"{_picks(len(waiting))} {'is' if len(waiting) == 1 else 'are'} waiting on "
        "results that have not arrived",
        f"Their matches have been played, but the results file for those "
        f"leagues stops earlier ({behind}). Some sources publish a few days "
        f"late, and these settle once the results arrive.")


def page_history(links, ctx):
    frame = ctx["ledger"]
    accas = ctx.get("accas")
    empty_ledger = frame is None or frame.empty
    empty_accas = accas is None or accas.empty
    if empty_ledger and empty_accas:
        return c.layout(
            links, "History", "history",
            c.empty("Nothing recorded yet.",
                    "The picks for the next few match days are written down the "
                    "first time the card is built, and graded once the "
                    "results arrive."),
            subtitle="What the daily picks have actually done.")
    if empty_ledger:
        return c.layout(links, "History", "history",
                        _acca_history_section(accas),
                        page_data=_history_payload([], accas),
                        subtitle="What the daily picks have actually done.")

    head = ledger.summary(frame)

    verdict = _history_verdict(head)

    behind_note = _results_behind_note(frame, ctx.get("data"))
    no_result_note = _no_result_note(head)

    overdue_note = ""
    if head.get("overdue"):
        overdue_note = c.status_block(
            "warning", f"{_picks(head['overdue'])} never settled",
            "Their matches should have been played by now, so the result is not "
            "being found — usually a club the results file spells differently. "
            f"Days affected: {', '.join(head['overdue_days'][:5])}.")

    # The page used to carry a profit figure and a running P&L curve. Both
    # needed an offered price, and the feed quotes 1X2 and the goals totals and
    # nothing else, so 27 of 30 settled picks had none: the money was computed
    # over three bets while the record beside it was computed over thirty. Two
    # numbers an order of magnitude apart, side by side, both unlabelled.
    #
    # Neither is missed. The claim this site makes is that a probability means
    # what it says, and testing that needs a result, not a price.
    unpriced_note = ""

    # The z-score and the drift to the closing line were on this page once, in
    # the tables and the figures above them. Both are true, and both are for
    # whoever is working on the model rather than for a reader: `fb.py history`
    # prints them. What a reader gets is the record, what it claimed, and the
    # chart.
    bands = ledger.summary_by_band(frame)
    band_section = ""
    if len(bands) > 1:
        band_section = f"""
<section class="card">
  <h2>By price band</h2>
  <p class="note">Pooling the bands hides the failure worth catching: a forecast
  can be honest at 70% and overconfident at 40%. Read <em>did</em> against
  <em>said</em> in each row, not the money.</p>
  {_record_table("Band", [(BAND_LABEL.get(row["band"], row["band"]), row)
                          for row in bands])}
</section>"""

    singles = _single_rows(frame)
    curve = ledger.record_curve(frame)
    record_section = _record_section(curve)
    market_section = _market_section(frame)

    body = f"""
<section class="card">
  <div class="verdict">
    <div>
      <div class="hero-label">What the picks did</div>
      <div class="hero">{head['wins']}&ndash;{head['losses']}
        <span class="ci">{_pct(head['hit_rate'])} landed against
        {_pct(head['expected'])} claimed &middot;
        {head['pending']} still to play</span></div>
    </div>
    {verdict}
  </div>
</section>

{c.kpis([
    ("Landed", _pct(head["hit_rate"]),
     f"said {_pct(head['expected'])}" if head["expected"] is not None else ""),
    ("Settled", f"{head['settled']}", _settled_note(head)),
])}
{behind_note}
{no_result_note}
{overdue_note}
{unpriced_note}
{record_section}
{band_section}
{market_section}

{_singles_section(singles)}

{_acca_history_section(accas)}
"""
    return c.layout(links, "History", "history", body,
                    page_data={"record": _packed(curve, CURVE_COLUMNS,
                                                 interned=("day", "match", "selection"),
                                                 flags=("won",)),
                               **_history_payload(singles, accas)},
                    subtitle="Every best pick of the day, written down before "
                             "the match and graded afterwards.",
                    badges=[f"{head['recorded']} pick"
                            + ("s" if head["recorded"] != 1 else ""),
                            f"{head['settled']} settled",
                            "graded on the result, not on a price"])


# What charts.js draws the record from: the picks in the order they were played.
CURVE_COLUMNS = ["day", "match", "selection", "prob", "won", "wins", "expected", "sd"]


def _history_payload(singles, accas):
    """Every row of the two books, and what their codes are called."""
    slips = [] if accas is None or accas.empty else _slip_rows(accas)
    return {"picks": _singles_payload(singles), **_slips_payload(slips),
            "labels": {"band": BAND_LABEL, "outcome": OUTCOME_LABEL}}


# On a phone: the band or market and what it did, its record and what it
# said, then what is pending in small print.
BAND_ROLES = ["title", "sub", "end", "end2 label", "meta label"]


def _record_table(first, rows):
    """A record split one way: (name, summary) per row, as `ledger.summary`."""
    return c.table(
        [first, "Record", "Did", "Said", "Pending"],
        [[c.e(name), f"{row['wins']}&ndash;{row['losses']}", _pct(row["hit_rate"]),
          _pct(row["expected"]), str(row["pending"])] for name, row in rows],
        numeric_from=1, raw=True, blank=NONE, roles=BAND_ROLES)


def _record_section(curve):
    """The record drawn pick by pick: wins less claims, inside the spread an
    honest forecast would show. charts.js draws it from the page data."""
    if len(curve) < 2:
        return ""
    return """
<section class="card">
  <h2>Wins against the claim, pick by pick</h2>
  <p class="note">The line is the running count of wins less the running sum of
  what the picks claimed, in the order they were played: on zero, the record is
  exactly where it said it would be. The shaded band is where an honest
  forecast sits about 95 times in 100 at any one point, and it widens as picks
  are added, because a count of wins spreads as the claims pile up. A line
  that leaves it and stays out is a claim that is not the truth.</p>
  <div class="chart" id="record"></div>
</section>"""


def _market_section(frame):
    """The record one market at a time, most settled first."""
    rows = ledger.summary_by_market(frame)
    if len(rows) < 2:
        return ""
    return f"""
<section class="card">
  <h2>By market</h2>
  <p class="note">The calibrators are fitted one market at a time, and a market
  that has gone wrong on its own can hide inside a band's pooled record.</p>
  {_record_table("Market", [(GROUPS.get(row["group"], row["group"]), row)
                            for row in rows])}
</section>"""


def _history_verdict(head):
    """Say plainly how little a short record proves.

    Keyed off how far the wins sit from what the claims added up to, in
    standard errors, rather than off whether the record is ahead. A run of
    wins and a run of losses are the same event at this sample size, and
    saying so is the point of the page. It was a Wilson interval on the pooled
    hit rate once; that treats picks claiming 45% and 77% as one coin, which
    is wider than the truth when the claims are spread — as the bands make
    sure they are.
    """
    settled = head["settled"]
    if settled == 0:
        return c.status_block("neutral", "Nothing settled yet",
                              "The first pick is still waiting on its match.")

    z, expected = head.get("z"), head.get("expected_wins")
    if z is None or z != z or expected is None:
        return c.status_block("neutral", f"{settled} settled, nothing to read yet",
                              "A hit rate needs a few dozen results before it "
                              "says anything at all.")

    # The picks that won or lost. A void or a match with no result is settled
    # too, but it is in neither of the two numbers this one is set beside.
    decided = head["wins"] + head["losses"]
    count = (f"{head['wins']} landed against {expected:.1f} claimed, "
             f"over {_picks(decided)} won or lost")
    if decided < 100:
        return c.status_block(
            "warning", "Far too early to read anything into this",
            f"{count}. At this size an honest forecast and a dishonest one land "
            "in much the same place. A hit rate starts meaning something in the "
            "hundreds; the reliability tables get there, this does not.")
    if abs(z) <= 2:
        return c.status_block("good", "Landing where it said it would", f"{count}.")
    if z > 0:
        return c.status_block(
            "warning", "Landing more often than it said it would",
            f"{count}. Modest rather than wrong, which costs a reader nothing — "
            "but it is still a claim that is not the truth.")
    return c.status_block(
        "critical", "Landing less often than it said it would",
        f"{count}. Falling this far short is something an honest forecast does "
        "about one time in forty, and worth finding the cause of.")


# -- 4. reliability --------------------------------------------------------

# On a phone: the band and what it did, how far that was from what it said,
# then the count and the interval in small print. The per-market table hub.js
# draws is laid out the same way.
RELIABILITY_ROLES = ["title", "meta label", "end2 label", "end label", "sub",
                     "meta label"]

# The market and how far up it is checked, with the reason it stops under it.
CEILING_ROLES = ["title", "end", "sub"]


def _overstated_note(names):
    """Which markets stop because they overstated themselves, from the record."""
    if not names:
        return "Right now the first applies to none of them."
    listed = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return f"Right now the first applies to {c.e(listed)}."


def _band_gap(gap):
    """A band's miss in points, and past two of them a word for which way —
    the colour alone said it, to anyone who could tell the colours apart.
    Overstating is the failure that matters; understating is modesty. hub.js
    draws the per-market table the same way."""
    text = f"{gap * 100:+.2f}pp"
    if abs(gap) <= 0.02:
        return f'<span style="color:var(--text-secondary)">{text}</span>'
    state, word = ("critical", "overstated") if gap < 0 else ("warning", "understated")
    return (f'<span style="color:var(--{state})">{text}</span>'
            f'<span class="tag {state}">{word}</span>')


def page_reliability(links, ctx):
    table = ctx["reliability"]
    if table is None or table.empty:
        return c.layout(links, "Reliability", "reliability",
                        c.empty("No reliability record yet.",
                                "It appears once the forecasts have been "
                                "calibrated against results."),
                        subtitle="Whether the confidence numbers are true.")

    overall = table[table["scope"] == "all"]
    rows = []
    for row in overall.itertuples():
        rows.append([row.band, f"{int(row.n):,}", _pct(row.predicted), _pct(row.actual),
                     _band_gap(row.actual - row.predicted),
                     f"{_pct(row.ci_low)} – {_pct(row.ci_high)}"])

    worst = overall.assign(gap=(overall["actual"] - overall["predicted"]).abs())
    worst_gap = float(worst["gap"].max()) if len(worst) else 0.0
    total = int(overall["n"].sum())

    # From the table on this page, with the reason each walk stopped where it
    # did — the note above the table used to name the failing markets by hand.
    ceilings = picks_mod.group_ceilings(table)
    reasons = picks_mod.ceiling_reasons(table)
    ceiling_rows = [[GROUPS.get(group, group),
                     "no ceiling" if value >= 0.999 else _pct(value, 0),
                     reasons.get(group, "")]
                    for group, value in sorted(ceilings.items(), key=lambda kv: kv[1])]
    overstated = sorted(GROUPS.get(g, g) for g, why in reasons.items()
                        if why == picks_mod.OVERSTATED)

    scopes = sorted(set(table["scope"]) - {"all"})
    options = "".join(f'<option value="{c.e(s)}">{c.e(GROUPS.get(s, s))}</option>'
                      for s in scopes)
    detail_rows = []
    for row in table[table["scope"] != "all"].itertuples():
        detail_rows.append({
            "scope": row.scope, "band": row.band, "n": int(row.n),
            "predicted": float(row.predicted), "actual": float(row.actual),
            "ci_low": float(row.ci_low), "ci_high": float(row.ci_high)})

    body = f"""
{c.kpis([
    ("Graded selections", f"{total:,}", "out of sample"),
    ("Worst band gap", f"{worst_gap * 100:.2f}pp", "predicted vs actual"),
    ("Bands", f"{len(overall)}",
     f"{overall['band_low'].min():.0%} up to 100%" if len(overall) else ""),
])}

<section class="card">
  <h2>Does an 80% pick win 80% of the time?</h2>
  <p class="note">Every graded selection, bucketed by what it claimed. Each band's
  interval is Wilson rather than the normal approximation, because the bands that
  matter most sit near 95% where a normal interval runs past 1.0 and stops meaning
  anything.</p>
  {c.table(["Band", "Bets", "Said", "Did", "Gap", "95% interval"], rows,
           numeric_from=1, raw=True, roles=RELIABILITY_ROLES)}
</section>

<section class="card">
  <h2>Where the numbers stop being checked</h2>
  <p class="note">Each market is trusted only as far up as its own record supports,
  and the walk up its bands stops for one of two reasons: the band above
  <em>overstated itself</em>, or too few bets that high have been graded to say.
  {_overstated_note(overstated)} Picks above the ceiling are dropped from the
  card.</p>
  {c.table(["Market", "Checked up to", "Why it stops here"], ceiling_rows, numeric_from=1,
           roles=CEILING_ROLES)
   if ceiling_rows else '<div class="empty">No ceilings computed yet.</div>'}
</section>

<section class="card">
  <h2>By market</h2>
  <p class="note">The pooled table can hide a market that fails on its own. Pick one.</p>
  <div class="filters">
    <label class="visually-hidden" for="rel-scope">Market</label>
    <select id="rel-scope">{options}</select>
    <span class="count" id="rel-count"></span>
  </div>
  <div class="tablewrap"><table class="stack">
    <thead><tr><th>Band</th><th class="num">Bets</th><th class="num">Said</th>
    <th class="num">Did</th><th class="num">Gap</th><th>95% interval</th></tr></thead>
    <tbody id="rel-body"></tbody>
  </table></div>
</section>
"""
    return c.layout(links, "Reliability", "reliability", body,
                    page_data={"reliability": detail_rows},
                    subtitle="A confidence number is only worth reading next to the "
                             "record of what that confidence has been worth.",
                    badges=[f"{total:,} graded selections", "walk-forward",
                            "one curve per line"])


# -- 4. evidence -----------------------------------------------------------

VERDICT_TEXT = {
    "good": ("good", "An edge, on an adequate sample",
             "The bootstrap interval excludes zero."),
    "warning": ("warning", "An edge, but on a thin sample",
                "The interval excludes zero on fewer than 200 bets."),
    "critical": ("critical", "No demonstrated edge",
                 "The interval includes zero, so nothing has been shown."),
    "losing": ("losing", "Reliably loses money",
               "The interval lies entirely below zero."),
    "none": ("neutral", "No bets", "Nothing qualified."),
}


# Ten findings in a row, all the same shape, is where a reader stops reading.
# They already carry a state, and the state is the honest grouping: two say the
# thesis fails, three say the rescues fail with it, two describe where the bets
# came from, and three survive. Headings that say what each group found, rather
# than "Critical" and "Warning", because the finding is more use than the label.
INSIGHT_GROUPS = [
    ("critical", "The two findings that settle it"),
    ("warning", "Three rescues that did not survive"),
    ("neutral", "Where the bets actually came from"),
    ("good", "What held up anyway"),
]


def _grouped_insights(insights):
    """The evidence cards, chunked by verdict instead of stacked ten deep."""
    out = []
    for state, heading in INSIGHT_GROUPS:
        members = [i for i in insights if i.get("state") == state]
        if not members:
            continue
        out.append(f'<h3 class="insight-group">{c.e(heading)}</h3>')
        out.extend(c.insight_card(i, heading_level="h4") for i in members)
    # Anything with an unexpected state still gets rendered rather than dropped.
    seen = {s for s, _ in INSIGHT_GROUPS}
    rest = [i for i in insights if i.get("state") not in seen]
    if rest:
        out.append('<h3 class="insight-group">Everything else</h3>')
        out.extend(c.insight_card(i, heading_level="h4") for i in rest)
    return "".join(out)


def page_evidence(links, ctx):
    evidence = ctx["evidence"]
    if not evidence:
        return c.layout(links, "Evidence", "evidence",
                        c.empty("No evidence built yet.",
                                "It appears once the value-betting backtest "
                                "has run."),
                        subtitle="The value-betting verdict this project is built on.")

    head = evidence["summary"]
    state, title, detail = VERDICT_TEXT.get(head["verdict"], VERDICT_TEXT["none"])
    low, high = head["ci"]

    market_columns = ["Market", "Bets", "Win rate", "Avg odds", "ROI", "95% CI"]
    market_rows = [[row["market"], f"{row['n']:,}", _pct(row["win_rate"]),
                    _num(row["avg_odds"]), f"{row['roi']:+.2f}%",
                    f"[{row['ci'][0]:+.1f}%, {row['ci'][1]:+.1f}%]"]
                   for row in evidence["by_market"]]
    sweep_columns = ["Band", "Bets", "Win rate", "ROI", "95% CI"]
    sweep_rows = [[row["band"], f"{row['n']:,}", _pct(row["win_rate"]),
                   f"{row['roi']:+.2f}%",
                   f"[{row['ci'][0]:+.1f}%, {row['ci'][1]:+.1f}%]"]
                  for row in evidence["sweep"]]

    insights = _grouped_insights(evidence["insights"])

    body = f"""
<section class="card">
  <div class="verdict">
    <div>
      <div class="hero-label">Return on investment</div>
      <div class="hero">{head['roi']:+.2f}%
        <span class="ci">95% CI [{low:+.2f}%, {high:+.2f}%] over
        {head['n']:,} bets</span></div>
    </div>
    {c.status_block(state, title, detail)}
  </div>
</section>

{c.kpis([
    ("Bets placed", f"{head['n']:,}", f"{evidence['n_matches']:,} matches"),
    ("Win rate", _pct(head['win_rate']), f"{head['wins']:,} winners"),
    ("Net P&amp;L", f"{head['pnl']:+,.0f}", f"staked {head['staked']:,.0f}"),
    ("Average claimed edge", _pct(head['avg_edge']), "model vs de-vigged price"),
])}

<section class="card">
  <h2>Equity curve</h2>
  <p class="note">Cumulative profit, every bet in order. A flat-to-drifting line on
  a sample this size is the signature of no edge — not of bad luck.</p>
  <div class="chart" id="equity"></div>
</section>

<section class="card">
  <h2>By period</h2>
  <p class="note">The same bets split into four consecutive stretches. An edge that
  only exists in one of them is a story about that period.</p>
  <div class="chart" id="periods"></div>
</section>

<h2 style="margin:30px 0 14px">What the backtest actually says</h2>
{insights}

<section class="card">
  <h2>By market</h2>
  {c.table(market_columns, market_rows, numeric_from=1,
           roles=c.figure_roles(market_columns))}
</section>

<section class="card">
  <h2>Odds band sweep</h2>
  <p class="note">Widening the band buys sample size and costs accuracy, monotonically.
  It is a diagnostic, not a dial: picking the best-scoring row would be fitting a
  parameter to the test set.</p>
  {c.table(sweep_columns, sweep_rows, numeric_from=1,
           roles=c.figure_roles(sweep_columns))}
</section>
"""
    return c.layout(links, "Evidence", "evidence", body,
                    page_data={"equity": evidence["equity"],
                               "periods": evidence["by_period"]},
                    subtitle="This half asked whether a model can beat the closing "
                             "line. It cannot — which is exactly why the other half "
                             "uses the line instead of fighting it.",
                    badges=[f"{evidence['n_matches']:,} matches",
                            f"{evidence['n_competitions']} leagues",
                            "closing odds", "walk-forward"])


# -- 5. method -------------------------------------------------------------

def page_method(links, ctx):
    data = ctx["data"]
    evidence = ctx["evidence"] or {}
    coverage = [[row[0], f"{row[1]:,}", row[2], row[3]]
                for row in evidence.get("coverage", [])]

    span = (f"{data['first']} to {data['last']}" if data else "no data yet")
    body = f"""
<section class="card">
  <h2>Two halves, one dataset</h2>
  <p class="note">The same {data['matches'] if data else 0:,} matches feed both. The
  value half asks whether the model can out-forecast the closing price; the answer
  is no, decisively, and that answer is what licenses the confidence half to treat
  the closing price as its best input rather than its opponent.</p>
  <ol>
    <li><strong>Fetch.</strong> Results and closing odds for every competition
    covered, and current prices for the fixtures still to come, refreshed each
    day.</li>
    <li><strong>De-vig.</strong> Consensus prices, power method. It removes margin
    from longshots rather than spreading it evenly, which halves the calibration
    error against the usual proportional scaling.</li>
    <li><strong>Reprice the market.</strong> Fit a pair of Poisson means and a
    Dixon-Coles rho until the score matrix reproduces the quoted 1X2 and totals.
    Every market nobody quotes — BTTS, Over 1.5, team totals, handicaps — is then
    read off that same matrix, so the whole card is internally consistent.</li>
    <li><strong>Let a model speak where the price is silent.</strong> Attack and
    defence for every team, rated on goals and shots on target, recent matches
    counting most. Where the match result and the total are both quoted, the price
    alone did better than any mix with the model, so the model stays out. Where
    nobody quotes a total, the match result still follows the price, and the
    model has half the say on how many goals to expect.</li>
    <li><strong>Calibrate.</strong> One smooth curve per line — over 2.5, home over
    1.5, over 9.5 corners — fitted only on earlier matches. It barely touches the
    markets that lean on a price and does the most for corners, which lean on one
    least.</li>
    <li><strong>Check, then cap.</strong> Every market is trusted only as far as its
    own out-of-sample record supports.</li>
  </ol>
</section>

<section class="card">
  <h2>What it cannot do</h2>
  <ul>
    <li>No injuries, lineups, weather, motivation or fixture congestion. The model
    sees goals, shots on target and corners; the price sees everything else, which is
    most of why the price has the last word wherever there is one.</li>
    <li>Corners have no price of their own. The market reaches them only through
    how open it expects the match to be, and they are trusted only as high as
    their own record supports.</li>
    <li>A team with no history in its division is carried by the price, and is
    flagged on the card: its corners, and its goals where no total is quoted, rest
    on an average side's numbers.</li>
    <li>The card is priced on the line of the day it is built, a day or two
    before kick-off, and everything above was checked on closing prices, which
    know more. Calibrating on the earlier prices instead was tried and bought
    nothing: they lean the same way, and only know less.</li>
    <li>Accumulator maths assumes independent fixtures. Legs from one match are not
    independent, which is why the tray warns when you tick two.</li>
    <li>Nothing here is a claim of profit.</li>
  </ul>
</section>

<section class="card">
  <h2>Data</h2>
  <p class="note">{span}. Closing prices throughout the history — the sharpest
  number a bookmaker publishes. Backtesting against opening prices flatters a
  model that is really just slower than the market. The card itself is priced on
  the current line.</p>
  {c.table(["Competition", "Matches", "From", "To"], coverage, numeric_from=1)
   if coverage else '<div class="empty">No coverage listed yet.</div>'}
</section>
"""
    badges = []
    if data:
        badges = [f"{data['matches']:,} matches", f"{data['competitions']} competitions",
                  span]
    return c.layout(links, "Method", "method", body,
                    subtitle="How a price becomes a probability you can check.",
                    badges=badges)


BUILDERS = {
    "index": page_landing,
    "card": page_card,
    "fixtures": page_fixtures,
    "history": page_history,
    "reliability": page_reliability,
    "evidence": page_evidence,
    "method": page_method,
}


def page_not_found(links):
    """What an address with nothing at it says. Not in `BUILDERS`: it is in no
    menu and no sitemap, and needs no data."""
    return c.layout(links, "Page not found", "404", f"""
<section class="card">
  <h2>There is nothing at this address</h2>
  <p class="note">The link may be old or mistyped. These are the pages people
  usually want.</p>
  {c.next_links(links, [
      ("card", "Today's card", "the selections most likely to land"),
      ("fixtures", "Every fixture", "all markets, match by match"),
      ("history", "The record", "what the daily picks have done")])}
</section>""", listed=False)


def render(page, links, ctx=None):
    ctx = build_context() if ctx is None else ctx
    return BUILDERS[page](links, ctx)
