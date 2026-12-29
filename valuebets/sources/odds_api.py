"""The Odds API — current and upcoming odds.

Free tier: 500 credits/month. /sports and /events cost ZERO credits, so this
module uses them for discovery and validates a sport key before spending
anything. /odds costs [markets] x [regions]. Historical endpoints need a paid
plan and cost 10x, which is why backtesting uses football_data_uk instead.

Every response carries x-requests-remaining / x-requests-used / x-requests-last,
so cost is tracked exactly rather than estimated.
"""

import gzip
import json
import re
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

from .. import config, files
from confidence.teams import normalize

USER_AGENT = "value-bets-mvp/0.3"

# The API turns a burst away with 429 Too Many Requests and serves the same
# request a moment later. The paced fetch asks for thirty-odd fixture lists
# back to back, in under two seconds: from late September a handful were
# refused, and so was the /sports call in front of a purchase, which skipped
# every price left to buy that day — on six days out of ten. A refused request
# is asked again after these pauses, or after Retry-After when it says.
RATE_LIMIT_PAUSES = (1, 2, 4, 8)


class Client:
    def __init__(self, key=None, session=None):
        self.key = key or config.ODDS_API_KEY
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})
        self.remaining = None
        self.used = None
        self.last_cost = 0

    @staticmethod
    def _is_free(path):
        """Only /sports and the live /events listing are free.

        Matching loosely here (e.g. `"/sports" in path`) would treat
        /sports/{sport}/odds as free and skip the credit floor entirely, which
        is exactly the call the floor exists to guard.
        """
        if path.startswith("/historical"):
            return False  # historical/events costs 1 credit
        return path == "/sports" or path.endswith("/events")

    def get(self, path, params=None):
        if (not self._is_free(path) and self.remaining is not None
                and self.remaining < config.ODDS_API_MIN_CREDITS):
            raise SystemExit(
                f"Odds API credits ({self.remaining}) below floor "
                f"({config.ODDS_API_MIN_CREDITS}). Raise ODDS_API_MIN_CREDITS in .env "
                f"to override.")

        # The key rides in the query string — the API takes it nowhere else —
        # so every error requests raises from here quotes it. Scrubbed where
        # it is raised, and `from None`, because the original would otherwise
        # print in full as the context of the clean one.
        params = dict(params or {}, apiKey=self.key)
        for pause in (*RATE_LIMIT_PAUSES, None):
            try:
                resp = self.session.get(f"{config.ODDS_API_BASE}{path}", params=params,
                                        timeout=30)
            except requests.RequestException as exc:
                raise config.scrubbed(exc, self.key) from None
            if resp.status_code != 429 or pause is None:
                break
            asked = resp.headers.get("Retry-After", "")
            time.sleep(min(int(asked), 60) if asked.isdigit() else pause)

        for attr, header in (("remaining", "x-requests-remaining"), ("used", "x-requests-used")):
            value = resp.headers.get(header)
            if value is not None:
                setattr(self, attr, int(float(value)))
        self.last_cost = int(float(resp.headers.get("x-requests-last", 0)))

        if resp.status_code == 401:
            raise SystemExit("Odds API rejected the key (401). Check ODDS_API_KEY in .env.")
        if resp.status_code == 422:
            raise SystemExit("Odds API rejected the request (422): "
                             + config.redact(resp.text[:200], self.key))
        try:
            resp.raise_for_status()
        except requests.HTTPError as exc:
            raise config.scrubbed(exc, self.key) from None
        return resp.json()

    def report(self):
        return f"credits used {self.used}, remaining {self.remaining}"


def consensus_prices(event, method="best"):
    """Collapse many bookmakers' h2h prices into one set.

    "best"   highest price per outcome (what you'd get, shopping around)
    "median" robust consensus, closer to the true market price

    These are NOT interchangeable. Measured on 39 EPL bookmakers, best-price
    overround is ~0.998 (shopping strips the margin, and can even imply an arb)
    while the median is ~1.065 — the real ~6.5% margin. De-vig the consensus to
    get a fair probability; settle at the best price.
    """
    per_outcome: dict[str, list[float]] = {}
    for book in event.get("bookmakers", []):
        for market in book.get("markets", []):
            if market.get("key") != "h2h":
                continue
            for outcome in market.get("outcomes", []):
                per_outcome.setdefault(outcome["name"], []).append(outcome["price"])

    if not per_outcome:
        return None, 0
    if method == "median":
        prices = {k: float(np.median(v)) for k, v in per_outcome.items()}
    else:
        prices = {k: max(v) for k, v in per_outcome.items()}
    return prices, len(event.get("bookmakers", []))


def totals_prices(event, line, method="best"):
    """Over/Under prices at a specific line, across bookmakers.

    Books quote several lines; only quotes at exactly `line` are comparable, so
    the rest are ignored rather than blended. Returns (over, under) or None.
    """
    over: list[float] = []
    under: list[float] = []
    for book in event.get("bookmakers", []):
        for market in book.get("markets", []):
            if market.get("key") not in ("totals", "alternate_totals"):
                continue
            for outcome in market.get("outcomes", []):
                if outcome.get("point") is None or abs(float(outcome["point"]) - line) > 1e-9:
                    continue
                (over if outcome["name"].lower() == "over" else under).append(outcome["price"])

    if not over or not under:
        return None
    pick = (lambda v: float(np.median(v))) if method == "median" else max
    return pick(over), pick(under)


def _overround(prices, home, away):
    try:
        return round(1 / prices[home] + 1 / prices["Draw"] + 1 / prices[away], 4)
    except (KeyError, TypeError, ZeroDivisionError):
        return None


def list_sports(client=None):
    client = client or Client()
    return client.get("/sports")  # free


def list_events(sport_key, client=None):
    """One league's upcoming fixtures, without prices. Costs ZERO credits.

    What decides which leagues are worth paying for today: a league with
    nothing kicking off soon can wait. The response still carries the quota
    headers, so the client learns what is left without spending any of it.
    """
    client = client or Client()
    return client.get(f"/sports/{sport_key}/events")  # free


# One region. `eu,uk` cost four credits a league and `eu` costs two, and what
# the second region added was measured before it was dropped: over 1,122
# events, the de-vigged 1X2 moved 0.36 points on average (0.88 at the 95th
# percentile) and the 2.5 total 0.20, with no lean either way and the same
# totals coverage. A price three to seven days old had moved 2.24. So the UK
# books went, and the credits they cost buy fresher prices instead. The
# exchange stays through its EU copy, and Pinnacle is in `eu`.
REGIONS = "eu"
MARKETS = "h2h,totals"


def credits(regions=REGIONS, markets=MARKETS):
    """What one league's /odds call costs: markets times regions."""
    return len(markets.split(",")) * len(regions.split(","))


_RESPONSE = r"odds_{sport}_\d{{8}}T\d{{6}}Z\.json"


def keep_response(sport_key, events, when=None):
    """Keep the raw response, gzipped, beside the league's earlier ones.

    Nothing reads these. They are the per-bookmaker detail the parsed files
    collapse to a best and a median price, kept for what only they can answer:
    what a second region adds, how often a line is quoted. Plain, a response
    averaged 121 KB, and paced fetching makes a couple of hundred a month;
    gzipped it is 6 KB. A plain one written before this is compressed
    the next time its league is fetched, and removed only once the compressed
    copy reads back the same. Failing at any of that never fails the fetch.
    """
    when = when or datetime.now(timezone.utc)
    raw = config.RAW_DIR
    files.write_gzip(raw / f"odds_{sport_key}_{when:%Y%m%dT%H%M%SZ}.json.gz",
                     json.dumps(events))
    plain_name = re.compile(_RESPONSE.format(sport=re.escape(sport_key)))
    for plain in sorted(raw.glob(f"odds_{sport_key}_*.json")):
        if not plain_name.fullmatch(plain.name):
            continue                       # another league whose key starts the same
        try:
            text = plain.read_text(encoding="utf-8")
            packed = plain.with_name(plain.name + ".gz")
            files.write_gzip(packed, text)
            if gzip.decompress(packed.read_bytes()).decode("utf-8") == text:
                plain.unlink()
        except (OSError, ValueError):
            continue


def fetch_odds(sport_key, regions=REGIONS, markets=MARKETS, price_method="best",
               totals_lines=(2.5, 1.5, 3.5), client=None):
    """Current odds for upcoming matches. Costs [markets] x [regions] credits.

    `totals_lines` costs nothing to extend. One `totals` request returns every
    line the bookmakers are quoting, and the price is paid per market rather
    than per line, so the only question is which of them we bother to read.
    Measured over 1,122 events of raw responses on disk: 2.5 is quoted on 88%
    of fixtures, 3.5 on 19.5%, 1.5 on 7.2%. The model prices 0.5, 1.5, 2.5,
    3.5 and 4.5; of those, 0.5 and 4.5 are never quoted, so these three are all
    there is to take. 3.5 was being discarded despite being quoted more than
    twice as often as the 1.5 line that was not.
    """
    config.require("ODDS_API_KEY")
    config.ensure_dirs()
    client = client or Client()

    sports = list_sports(client)  # free; validates the key before spending
    valid = {s["key"] for s in sports}
    if sport_key not in valid:
        soccer = sorted(s["key"] for s in sports if s.get("group") == "Soccer")
        raise SystemExit(f"Unknown sport '{sport_key}'. In-season soccer keys:\n  "
                         + "\n  ".join(soccer))

    expected = len(markets.split(",")) * len(regions.split(","))
    print(f"Fetching {sport_key} odds ({regions} / {markets}) - costs ~{expected} credits")

    events = client.get(f"/sports/{sport_key}/odds",
                        params={"regions": regions, "markets": markets, "oddsFormat": "decimal"})
    print(f"  cost {client.last_cost} credits, {client.report()}")

    keep_response(sport_key, events)

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for event in events:
        best, n_books = consensus_prices(event, "best")
        consensus, _ = consensus_prices(event, "median")
        if not best or not consensus:
            continue
        home, away = event["home_team"], event["away_team"]
        if any(p.get(k) is None for p in (best, consensus) for k in (home, away, "Draw")):
            continue

        primary = consensus if price_method == "median" else best
        totals_cols = {}
        for line in totals_lines:
            tag = f"{line:g}".replace(".", "")
            tb = totals_prices(event, line, "best")
            tc = totals_prices(event, line, "median")
            if not tb or not tc:
                continue
            totals_cols[f"over{tag}_odds"] = tb[0]
            totals_cols[f"under{tag}_odds"] = tb[1]
            totals_cols[f"over{tag}_odds_cons"] = tc[0]
            totals_cols[f"under{tag}_odds_cons"] = tc[1]

        rows.append({
            **totals_cols,
            # Odds move; a backtest needs the observation time, not just the date.
            "fetched_at": now,
            "date": event["commence_time"][:10],
            "commence_time": event["commence_time"],
            "sport": sport_key,
            # Filled in by the caller, which knows every league's code
            # (`hub.leagues.BY_SPORT`); this module knows none of them.
            "competition": None,
            "home_team": home,
            "away_team": away,
            "home_odds": primary[home],
            "draw_odds": primary["Draw"],
            "away_odds": primary[away],
            "home_odds_cons": consensus[home],
            "draw_odds_cons": consensus["Draw"],
            "away_odds_cons": consensus[away],
            "n_bookmakers": n_books,
            "overround": _overround(primary, home, away),
            "overround_cons": _overround(consensus, home, away),
        })

    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["date"] = pd.to_datetime(frame["date"])
        frame["home_key"] = frame.home_team.map(normalize)
        frame["away_key"] = frame.away_team.map(normalize)
    return frame
