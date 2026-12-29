#!/usr/bin/env python
"""fb — Football Hub. One entry point for both halves.

    python fb.py serve            the site on localhost (start here)
    python fb.py export           the same site as static files

The site only reads files. These rebuild them, in this order:

    python fb.py fetch results    results + closing odds (free)
    python fb.py fetch leagues    which leagues could be priced (free)
    python fb.py fetch odds       upcoming prices (spends Odds API credits)
    python fb.py model            walk-forward over every finished match
    python fb.py calibrate        fit calibrators + reliability record
    python fb.py card             price the upcoming fixtures
    python fb.py best             best pick of the day + accumulator pick
    python fb.py history          what the daily pick has actually done
    python fb.py evidence         re-run the value-betting backtest
    python fb.py evaluate         reliability tables, printed
    python fb.py sweep            how much the closing line deserves
    python fb.py backtest-slate   choose the slate again over the history
    python fb.py check-ledger     the ledger is the committed one plus new rows

    python fb.py run              all of it unattended, then Telegram
    python fb.py notify           send the current best pick to Telegram
    python fb.py telegram         one-time Telegram setup check
"""

import argparse
import io
import sys

import pandas as pd

# Windows consoles default to cp1252, which cannot encode a Turkish "s" with a
# cedilla — so printing a card containing Gazisehir Gaziantep killed the whole
# command with a UnicodeEncodeError. Team names come from twenty countries;
# the console has to speak UTF-8.
for stream in (sys.stdout, sys.stderr):
    if isinstance(stream, io.TextIOWrapper):     # not when a test captures it
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except ValueError:
            pass


def _show(frame, floats=4):
    if frame is None or len(frame) == 0:
        print("  (nothing to show)")
        return
    with pd.option_context("display.width", 200, "display.max_columns", 40,
                           "display.max_rows", 250,
                           "display.float_format", f"{{:.{floats}f}}".format):
        print(frame.to_string(index=False))


def cmd_serve(args):
    from hub.server import serve
    serve(port=args.port, open_browser=not args.no_open)


def cmd_export(args):
    from hub.export import export
    out = export(args.out)
    print(f"Static site -> {out}")
    print("Open index.html, or publish the folder as-is.")


def cmd_fetch(args):
    from hub import pipeline
    if args.what == "results":
        pipeline.fetch_results(refresh_all=args.all)
    elif args.what == "leagues":
        pipeline.discover_leagues()
    else:
        pipeline.fetch_odds(sports=args.sports.split(",") if args.sports else None)


def cmd_model(args):
    from hub import pipeline
    pipeline.rebuild_model(refit_days=args.refit_days,
                           competitions=args.competitions.split(",")
                           if args.competitions else None, full=args.full)


def cmd_calibrate(args):
    from hub import pipeline
    pipeline.recalibrate(weight=args.weight, folds=args.folds)


def cmd_card(args):
    from confidence import config as cf_config
    from hub import card
    floor = (cf_config.MIN_CONFIDENCE if args.min_confidence is None
             else args.min_confidence)
    payload = card.build(weight=args.weight)
    rows = [r for r in payload["selections"]
            if r["prob"] >= floor and r["validated"]]
    seen, shortlist = set(), []
    for row in sorted(rows, key=lambda r: -r["prob"]):
        if row["match"] in seen:
            continue
        seen.add(row["match"])
        shortlist.append(row)
    print(f"\n{len(shortlist)} fixtures with a selection at or above "
          f"{floor:.0%}\n")
    _show(pd.DataFrame(shortlist[:args.limit])[
        ["date", "competition", "match", "selection", "prob", "fair_odds",
         "odds", "edge", "hit_rate"]])


def cmd_best(args):
    """The two headline picks, from the card already on disk."""
    from hub import artifacts
    payload = artifacts.load_picks()
    if not payload:
        raise SystemExit("No card yet — run `python fb.py card` first.")

    best = payload.get("best_pick")
    from confidence import config as cf_config
    low, high = payload.get("best_band", [cf_config.BEST_ODDS_MIN, cf_config.BEST_ODDS_MAX])
    print(f"\n== Best pick of the day  ({low:g}-{high:g})\n")
    if not best:
        print("  Nothing in that price range on the next match day.")
    else:
        print(f"  {best['match']}  ({best.get('competition_name') or best['competition']}"
              f", {best['date']})")
        print(f"  {best['selection']}")
        print(f"  confidence {best['prob']:.1%}   fair {best['fair_odds']:.2f}"
              + (f"   offered {best['odds']:.2f}" if best.get("odds") else "")
              + (f"   edge {best['edge']:+.1%}" if best.get("edge") is not None else ""))
        if best.get("hit_rate") is not None:
            print(f"  this band has landed {best['hit_rate']:.1%} over "
                  f"{int(best.get('hit_rate_n') or 0):,} historical bets")

    slate = payload.get("slate") or []
    if slate:
        days = sorted({pick["day"] for pick in slate})
        print(f"\n== The next {len(days)} match days\n")
        for day in days:
            print(f"  {day}")
            for pick in [p for p in slate if p["day"] == day]:
                offered = ("" if pick.get("odds") is None
                           else f"  offered {pick['odds']:.2f}")
                print(f"    {pick['band']:<6} {pick['match']:<44} "
                      f"{pick['selection']:<28} {pick['prob']:.1%} @ "
                      f"{pick['fair_odds']:.2f}{offered}")

    accas = payload.get("accumulators") or {}
    key = str(args.legs) if args.legs else payload.get("acca_default",
                                                       str(cf_config.ACCA_LEGS))
    acca = accas.get(key)
    print(f"\n== Accumulator pick  ({key} legs, target "
          f"{payload.get('acca_target', cf_config.ACCA_TARGET_ODDS):g})\n")
    if not acca:
        print("  No accumulator of that size clears the target.")
        return
    for leg in acca["selections"]:
        print(f"  {leg['date']}  {leg['match']:<44} {leg['selection']:<28} "
              f"{leg['prob']:.1%}  @ {leg['fair_odds']:.2f}")
    print(f"\n  combined chance {acca['probability']:.1%}   "
          f"fair {acca['fair_odds']:.2f}"
          + (f"   offered {acca['offered_odds']:.2f}" if acca.get("offered_odds") else ""))


def cmd_history(args):
    from hub import ledger
    frame = ledger.load()
    if frame.empty:
        raise SystemExit("No picks recorded yet — run `python fb.py card`.")

    head = ledger.summary(frame)
    aside = ", ".join(part for part in (
        f"{head['void']} void" if head["void"] else "",
        f"{head['no_result']} with no result" if head["no_result"] else "") if part)
    columns = ["day", "band", "match", "selection", "prob", "fair_odds", "outcome"]
    _show(frame.sort_values(["day", "band"], ascending=False)[columns])
    closing = ledger.load_closing()
    moved = ledger.drift_by_band(closing)
    for band in ledger.summary_by_band(frame):
        if band["settled"]:
            line = (f"  {band['band']:<6} {band['wins']}-{band['losses']}"
                    f"   did {band['hit_rate']:.1%} vs said {band['expected']:.1%}"
                    f"   z {band['z']:+.2f}")
            close = moved.get(band["band"]) or {}
            if close.get("n"):
                line += (f"   close {close['drift_pp']:+.1f}pp"
                         + (f" ± {close['se_pp']:.1f}" if close["se_pp"] else "")
                         + f" on {close['n']}")
            print(line)
    print(f"\n  record {head['wins']}-{head['losses']}"
          + (f" ({aside})" if aside else "")
          + f", {head['pending']} pending")
    if head["hit_rate"] is not None:
        print(f"  landed {head['wins']} against {head['expected_wins']:.1f} claimed "
              f"({head['hit_rate']:.1%} against {head['expected']:.1%}): "
              f"z {head['z']:+.2f}, Brier {head['brier']:.4f}, "
              f"on {head['settled']} settled pick(s)")
    pooled = ledger.drift(closing)
    if pooled["n"]:
        print(f"  at the close the same selections stood at {pooled['close']:.1%} "
              f"against {pooled['claimed']:.1%} claimed: "
              f"{pooled['drift_pp']:+.1f}pp"
              + (f" ± {pooled['se_pp']:.1f}" if pooled["se_pp"] else "")
              + f" on {pooled['n']} pick(s) with a closing line")

    accas = ledger.load_accas()
    if not accas.empty:
        print("\n== Accumulator picks (a separate book)\n")
        _show(accas.sort_values(["issued", "legs"], ascending=False)[
            ["issued", "legs", "probability", "fair_odds", "outcome",
             "legs_won"]])
        print()
        # One line per size: a two-leg slip and a six-leg one share no total.
        for acca in ledger.acca_summary_by_legs(accas):
            line = (f"  {acca['legs']} legs  record {acca['wins']}-{acca['losses']}"
                    + (f" ({acca['short']} settled a leg short)" if acca["short"] else "")
                    + f", {acca['pending']} pending, since {acca['since']}")
            if acca["hit_rate"] is not None:
                line += (f"   landed {acca['hit_rate']:.1%} against "
                         f"{acca['expected']:.1%} claimed")
            print(line)


def cmd_evidence(args):
    from hub import evidence
    payload = evidence.build()
    head = payload["summary"]
    print(f"\n{head['n']:,} bets, ROI {head['roi']:+.2f}% "
          f"95% CI [{head['ci'][0]:+.2f}%, {head['ci'][1]:+.2f}%] — {head['verdict']}")


def cmd_evaluate(args):
    from hub import pipeline
    tables = pipeline.evaluation_tables(weight=args.weight, folds=args.folds)
    print("\n== Does the number mean what it says? (out of sample)\n")
    _show(tables["reliability"])
    print("\n== By market group\n")
    _show(tables["groups"])
    print("\n== Against the closing line it is built from\n")
    _show(tables["versus_market"], floats=5)
    if len(tables["rps"]):
        print("\n== Ranked probability score on 1X2 (lower is better)\n")
        _show(tables["rps"], floats=5)
    print("\n== Internal consistency after calibrating each group separately\n")
    _show(tables["coherence"], floats=5)


def cmd_backtest_slate(args):
    """Choose the slate again over the whole history, out of sample, and grade it.

    The measurement every change to the model or the picker should be judged
    on: not Brier over every selection, but what the slate actually publishes
    — does a band that claims 62% land 62% when the picker chooses it. See
    `confidence.slate_backtest` for how it keeps to time.
    """
    from confidence import config as cf_config, slate_backtest
    from hub import leagues
    from valuebets import files

    if not cf_config.PREDICTIONS_CSV.exists():
        raise SystemExit("No predictions yet — run `python fb.py model` first.")
    predictions = pd.read_csv(cf_config.PREDICTIONS_CSV, parse_dates=["date"])
    # The leagues a price feed quotes are the only ones the live card can
    # choose from; the calibration behind them is built on all of them.
    competitions = None if args.all_competitions else set(leagues.SPORT_KEYS)

    def run(tiebreak):
        print(f"\nReplaying the slate {'with' if tiebreak else 'without'} the tie-break "
              f"({predictions['date'].min():%b %Y} to {predictions['date'].max():%b %Y})")
        return slate_backtest.replay(predictions, weight=args.weight, tiebreak=tiebreak,
                                     competitions=competitions,
                                     progress=print if args.verbose else None)

    # What the card does, unless told otherwise.
    tiebreak = cf_config.PICK_TIEBREAK or args.tiebreak
    chosen = run(tiebreak=tiebreak)
    if chosen.empty:
        raise SystemExit("Not enough history to choose anything out of sample.")
    print(f"\n== {len(chosen):,} picks on {chosen['date'].nunique():,} match days, "
          f"{chosen['date'].min()} to {chosen['date'].max()}\n")
    _show(slate_backtest.summary(chosen, "band"))
    print("\n== By market\n")
    _show(slate_backtest.summary(chosen, "group"))
    print("\n== By year\n")
    _show(slate_backtest.summary(chosen.assign(year=chosen["date"].str[:4]), "year"))

    if args.compare_tiebreak:
        other = run(tiebreak=not tiebreak)
        on, off = (chosen, other) if tiebreak else (other, chosen)
        with_it = slate_backtest.summary(on, "band").set_index("band")
        without = slate_backtest.summary(off, "band").set_index("band")
        # Which days it chose a different bet on, the rest being the same pick.
        both = on.merge(off, on=["date", "band"], how="outer", suffixes=("", "_plain"))
        differs = both[(both["match"] != both["match_plain"])
                       | (both["key"] != both["key_plain"])]
        changed = differs.groupby("band").size()
        changed["all"] = len(differs)
        print("\n== What the tie-break is worth, band by band (points)\n")
        _show(pd.DataFrame({
            "picks": with_it["picks"],
            "changed": changed.reindex(with_it.index).fillna(0).astype(int),
            "landed_with": with_it["landed"] * 100,
            "landed_without": without["landed"] * 100,
            "hit_rate_gain": (with_it["landed"] - without["landed"]) * 100,
            "gap_with": with_it["gap_pp"], "gap_without": without["gap_pp"],
        }).reset_index(), floats=2)

    out = cf_config.REPORT_DIR / "slate_backtest.csv"
    files.write_csv(chosen, out, index=False, float_format="%.5f")
    print(f"\nEvery pick -> {out}")


def cmd_sweep(args):
    from hub import pipeline
    print("Fusion weight on the market-implied matrix "
          "(0 = model alone, 1 = closing line alone):\n")
    _show(pipeline.sweep_market_weight(folds=args.folds), floats=5)


# --------------------------------------------------------------------------
# unattended
# --------------------------------------------------------------------------

def _expected_failures():
    """The failures a stage is allowed to have without anything being wrong.

    A guard saying there is no data or no key (SystemExit), a provider having
    a bad afternoon (anything requests raises), Telegram refusing a message.
    Everything else is a bug in this code.
    """
    from requests import RequestException

    from hub.notify import NotifyError
    return (SystemExit, RequestException, NotifyError)


def _annotate(level, message):
    """A line the Actions summary shows at the top of the run. Nothing locally."""
    import os
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::{level}::{' '.join(str(message).split())}")


def _output(name, value):
    """A result the workflow's later jobs can read. Nothing locally."""
    import os
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as out:
            out.write(f"{name}={value}\n")


def _step(label, fn, required=False, skipped=None, broken=None):
    """One stage of an unattended run: timed, and survivable unless required.

    A scheduled job that dies on a provider's bad afternoon refreshes nothing
    and says nothing. Optional stages log the failure and let the run continue
    on yesterday's copy of that data.

    But only a provider's failure is an afternoon. A stage that fails on a bug
    used to be logged the same way — "skipped", one line, exit 0 — so a
    KeyError in the model rebuild left a green run publishing a card built on
    last week's model, and nothing anywhere said so. A bug is still survived,
    so the card and the ledger go out on yesterday's data; but it prints its
    traceback, it lands in `broken`, and `cmd_run` exits non-zero for it.
    """
    import traceback
    from datetime import datetime

    from valuebets.config import redact
    print(f"\n[{datetime.now():%H:%M:%S}] {label}")
    try:
        fn()
        return True
    except (Exception, SystemExit) as exc:        # SystemExit: the "no data" guards
        if required:
            raise
        # Redacted here as well as where the errors are raised: this is the
        # line every failure of an unattended run ends up printed through.
        message = f"{type(exc).__name__}: {redact(exc)}"
        if isinstance(exc, _expected_failures()):
            print(f"  [!] skipped - {message}")
            _annotate("warning", f"{label}: skipped - {message}")
            if skipped is not None:
                skipped.append(label)
        else:
            print(f"  [!!] FAILED ON A BUG - {message}")
            print(redact(traceback.format_exc()))
            _annotate("error", f"{label}: failed on a bug - {message}")
            if broken is not None:
                broken.append(label)
        return False


def _odds_age_days():
    """How long ago the prices were fetched, in days, or None if never.

    Only `--odds-every` reads this now. It was the whole rule once — buy every
    league whenever the newest price was eight days old — and it survives as
    the override for a whole-plan fetch; an unattended run otherwise pays for
    the leagues that play soon, at the pace the quota allows.

    Read from `fetched_at` inside the files rather than their timestamps on
    disk, because a modification time says when this machine last wrote the
    file, not when the prices were taken. On a CI runner the two disagree
    completely: a fresh checkout has no files at all, so every run would look
    overdue and spend the month's credits in a week, while a restored cache
    would look newly written and never refresh at all.
    """
    from datetime import datetime, timezone

    import pandas as pd

    from valuebets import config

    newest = None
    for path in config.DATA_DIR.glob("odds_*.csv"):
        try:
            stamps = pd.to_datetime(pd.read_csv(path, usecols=["fetched_at"])
                                    ["fetched_at"], errors="coerce", utc=True)
        except (ValueError, KeyError, OSError):
            continue                   # a file without the column tells us nothing
        latest = stamps.max()
        if pd.notna(latest) and (newest is None or latest > newest):
            newest = latest
    if newest is None:
        return None                    # nothing on file: fetching is the point
    return (datetime.now(timezone.utc) - newest.to_pydatetime()).total_seconds() / 86400


def _evidence_is_stale(today=None):
    """Whether the value-betting evidence is due to be worked out again.

    Due when there are results it has not seen and it is `evidence.EVERY_DAYS`
    old or more. Both are read out of the artifact, which records the rows of
    history.csv it was built from and the day it was built -- not from either
    file's modification time. A runner restores both from a cache, so their
    timestamps say when a tarball was unpacked rather than when the numbers
    were worked out, and an evidence page that never rebuilds looks exactly
    like one that is up to date.

    An artifact written before either was recorded is treated as due, so it is
    brought forward once.
    """
    import json
    from datetime import datetime, timezone

    from hub.artifacts import EVIDENCE_JSON
    from hub.evidence import EVERY_DAYS, _history_rows

    if not EVIDENCE_JSON.exists():
        return True
    try:
        head = json.loads(EVIDENCE_JSON.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return True
    built_from = head.get("source_rows")
    if built_from is None:
        return True
    if int(built_from) == _history_rows():
        return False
    built_on = pd.to_datetime(head.get("built_on"), errors="coerce")
    today = pd.Timestamp(today or datetime.now(timezone.utc).date())
    return pd.isna(built_on) or (today - built_on).days >= EVERY_DAYS


def cmd_run(args):
    """Every step, in dependency order, with nobody watching.

    Prices come first: the card reads its fixture list out of the odds files,
    so without a fetch the upcoming matches all eventually kick off and the
    card has nothing to price.
    """
    from datetime import datetime
    from hub import card, evidence, ledger, notify as tg, pipeline

    started = datetime.now()
    skipped: list[str] = []
    broken: list[str] = []

    def step(label, fn):
        return _step(label, fn, skipped=skipped, broken=broken)

    print(f"=== Football Hub run {started:%Y-%m-%d %H:%M:%S} ===")

    if not args.skip_fetch:
        step("Fetching results and closing odds", lambda: pipeline.fetch_results())

        sports = args.sports.split(",") if args.sports else None
        if args.no_odds:
            print("\nSkipping prices (--no-odds); the card will use the fixtures "
                  "already on file.")
        elif sports is None and args.odds_every is None:
            # The default: only the leagues that play soon, at the pace the
            # month's quota allows. See `pipeline.fetch_odds_paced`.
            step("Fetching prices for the leagues that play soon (free to plan, "
                 "paced to the quota)", lambda: pipeline.fetch_odds_paced())
        else:
            # Asked for by name: these leagues, or everything once the newest
            # price is older than --odds-every days.
            age = _odds_age_days()
            if args.odds_every is not None and age is not None and age < args.odds_every:
                print(f"\nPrices are {age:.1f} days old and the threshold is "
                      f"{args.odds_every}; not spending credits today. "
                      f"Force with --odds-every 0.")
            else:
                step("Fetching prices", lambda: pipeline.fetch_odds(sports=sports))

    if args.skip_model:
        print("\nSkipping the model rebuild (--skip-model).")
    else:
        step("Rebuilding the model", lambda: pipeline.rebuild_model())
        step("Recalibrating", lambda: pipeline.recalibrate())

    # Required: the card is what a notification is about. Sending yesterday's
    # pick because today's build failed is worse than sending nothing.
    _step("Pricing the card", lambda: card.build(), required=True)
    step("Measuring the ledger against the closing line (free)",
         lambda: ledger.write_closing())

    if args.no_notify:
        print("\nSkipping Telegram (--no-notify).")
    else:
        step("Sending the best pick to Telegram",
             lambda: _notify(tg, only_if_changed=args.only_if_changed))

    if args.no_evidence:
        print("\nSkipping the evidence rebuild (--no-evidence).")
    elif args.force_evidence or _evidence_is_stale():
        # Free, but the slowest thing here, which is why it runs after the
        # notification rather than in front of it.
        step("Rebuilding the value-betting evidence (no credits, ~10 min)",
             lambda: evidence.build())
    else:
        print(f"\nEvidence is current, or less than {evidence.EVERY_DAYS} days old; "
              f"not rebuilding. Force with --force-evidence.")

    # A provider's bad afternoon still exits 0: the card was rebuilt, which is
    # what the run is for. A bug does not — the card went out on yesterday's
    # data to keep the site whole, and the exit code is what makes somebody
    # look. The tally is here so a skimmed log shows which it was.
    minutes = (datetime.now() - started).total_seconds() / 60
    tail = f", {len(skipped)} skipped: {'; '.join(skipped)}" if skipped else ""
    if broken:
        tail += f", {len(broken)} FAILED ON A BUG: {'; '.join(broken)}"
    print(f"\n=== done in {minutes:.1f} min{tail} ===")
    # Whether the day is finished with. A stage a provider let down is worth
    # another try from a later slot; one that failed on a bug would only fail
    # on it again, and turn the run red once more each time.
    _output("complete", "false" if skipped else "true")
    return 1 if broken else 0


def cmd_check_ledger(args):
    """Is each book on disk the committed one, with rows added and blanks filled?

    The two ledgers are the only files here that cannot be rebuilt, and the
    daily run reaches them by a route with two weak points: the data cache is
    saved even after a failed run, so it can bring back a book that run cut
    short, and the commit step commits whatever it finds. Before that commit
    this refuses a book that breaks the append-only rules (`ledger.changes`);
    right after the cache is restored, `--restore` replaces such a book with
    the committed one instead of refusing, so the run goes on from the record
    rather than from the damage.
    """
    import subprocess
    from io import StringIO
    from pathlib import Path

    from hub import ledger
    from valuebets import config, files

    books = ((ledger.LEDGER_CSV, ledger.SETTLEMENT),
             (ledger.ACCA_CSV, ledger.ACCA_SETTLEMENT))
    refused = 0
    for path, settlement in books:
        name = Path(path).relative_to(config.PROJECT_ROOT).as_posix()
        shown = subprocess.run(["git", "show", f"{args.against}:{name}"],
                               capture_output=True, cwd=config.PROJECT_ROOT)
        if shown.returncode != 0:
            print(f"{name}: not in {args.against}, so nothing to hold it to")
            continue
        committed = shown.stdout.decode("utf-8")
        before = pd.read_csv(StringIO(committed), dtype=str, keep_default_na=False)
        try:
            after = pd.read_csv(path, dtype=str, keep_default_na=False)
            problems = ledger.changes(before, after, settlement)
        except (OSError, ValueError) as exc:          # missing, or cut off mid-row
            after, problems = None, [f"unreadable: {type(exc).__name__}: {exc}"]

        if not problems:
            added = len(after) - len(before)
            print(f"{name}: ok, {added} row(s) added since {args.against}")
            continue
        print(f"{name}: not the committed book plus new rows")
        for problem in problems[:10]:
            print(f"  {problem}")
        if len(problems) > 10:
            print(f"  ... and {len(problems) - 10} more")
        if args.restore:
            files.write_text(path, committed, newline="")
            print(f"  restored from {args.against}")
            _annotate("warning", f"{name} was damaged and has been restored from "
                                 f"{args.against}: {problems[0]}")
        else:
            refused += 1
            _annotate("error", f"{name} breaks the append-only rules, not committing: "
                               f"{problems[0]}")
    return 1 if refused else 0


def _notify(tg, only_if_changed=False, dry_run=False, full=False):
    result = tg.notify(only_if_changed=only_if_changed, dry_run=dry_run, full=full)
    print({
        "sent": lambda: f"  sent to {', '.join(result['chats'])}",
        "unchanged": lambda: "  same pick as last time - not sent again "
                             "(drop --only-if-changed to send anyway)",
        "dry-run": lambda: "  dry run, nothing sent:\n\n" + result["text"],
        "unconfigured": lambda: "  [!] no Telegram credentials. Add "
                                "TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID to .env "
                                "(see: python fb.py telegram --whoami)",
        "no-card": lambda: "  [!] no card yet - run `python fb.py card` first",
    }[result["status"]]())
    return result


def cmd_notify(args):
    from hub import notify as tg
    # A missing card or a refused chat is a configuration problem, not a bug;
    # say what to do about it instead of printing a traceback.
    try:
        _notify(tg, only_if_changed=args.only_if_changed, dry_run=args.dry_run,
                full=args.full)
    except tg.NotifyError as exc:
        raise SystemExit(str(exc)) from None


def cmd_telegram(args):
    from hub import notify as tg
    try:
        _telegram(tg, args)
    except tg.NotifyError as exc:
        raise SystemExit(str(exc)) from None


def _telegram(tg, args):
    """One-time setup helper: prove the token works and find the chat id."""
    from valuebets import config
    if not config.TELEGRAM_BOT_TOKEN:
        raise SystemExit("No TELEGRAM_BOT_TOKEN in .env. Get one from @BotFather "
                         "in Telegram (/newbot), then paste it into .env.")

    me = tg.get_me()
    print(f"Bot: @{me.get('username')} ({me.get('first_name')})")

    if args.test:
        chats = tg.send_message("Football Hub is connected. The best pick will "
                                "arrive here after each run.")
        print(f"Test message sent to {', '.join(chats)}")
        return

    found = tg.discover_chats()
    if not found:
        print(f"\nNo chats yet. Open Telegram, send @{me.get('username')} any "
              f"message, then run this again.\nFor a channel, add the bot as an "
              f"ADMINISTRATOR (a channel will not accept it as a plain member) "
              f"and post once.")
        return
    print("\nChats that have messaged the bot:\n")
    for chat in found:
        print(f"  TELEGRAM_CHAT_ID={chat['id']:<16} {chat['type']:<10} {chat['name']}")
    print("\nPaste the id you want into .env, then: python fb.py telegram --test")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="fb", description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("serve", help="run the local site")
    p.add_argument("--port", type=int, default=8756)
    p.add_argument("--no-open", action="store_true", help="do not open a browser")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("export", help="write the site as static files")
    p.add_argument("--out", default="site")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("fetch", help="download data")
    p.add_argument("what", choices=["results", "odds", "leagues"],
                   help="'leagues' only asks what is available — it is free")
    p.add_argument("--all", action="store_true",
                   help="re-download finished seasons too, not just the live one")
    p.add_argument("--sports", default=None,
                   help="comma-separated Odds API keys; default is the plan "
                        "from `fetch leagues`, or whatever is already tracked")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("model", help="walk-forward over every finished match")
    p.add_argument("--refit-days", type=int, default=None)
    p.add_argument("--competitions", default=None, help="comma-separated subset")
    p.add_argument("--full", action="store_true",
                   help="walk the whole history, not only each league's last weeks")
    p.set_defaults(func=cmd_model)

    p = sub.add_parser("calibrate", help="fit calibrators and the reliability record")
    p.add_argument("--weight", type=float, default=None)
    p.add_argument("--folds", type=int, default=5)
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("card", help="price the upcoming fixtures")
    p.add_argument("--weight", type=float, default=None)
    p.add_argument("--min-confidence", type=float, default=None,
                   help="the card's own floor (confidence.config.MIN_CONFIDENCE) "
                        "unless given")
    p.add_argument("--limit", type=int, default=25)
    p.set_defaults(func=cmd_card)

    p = sub.add_parser("best", help="best pick of the day + accumulator pick")
    p.add_argument("--legs", type=int, default=None, help="accumulator size")
    p.set_defaults(func=cmd_best)

    p = sub.add_parser("history", help="the daily pick's record against its claims")
    p.set_defaults(func=cmd_history)

    p = sub.add_parser("evidence", help="re-run the value-betting backtest")
    p.set_defaults(func=cmd_evidence)

    p = sub.add_parser("evaluate", help="reliability tables")
    p.add_argument("--weight", type=float, default=None)
    p.add_argument("--folds", type=int, default=5)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("backtest-slate",
                       help="choose the slate again over the history, out of sample")
    p.add_argument("--weight", type=float, default=None,
                   help="market fusion weight (default: the configured one)")
    p.add_argument("--tiebreak", action="store_true",
                   help="choose with the per-selection price record, which the "
                        "card has off (PICK_TIEBREAK)")
    p.add_argument("--compare-tiebreak", action="store_true",
                   help="replay twice, and print what the tie-break changes")
    p.add_argument("--all-competitions", action="store_true",
                   help="let every league be chosen from, not only the priced ones")
    p.add_argument("--verbose", action="store_true", help="a line per month")
    p.set_defaults(func=cmd_backtest_slate)

    p = sub.add_parser("sweep", help="sweep the market fusion weight")
    p.add_argument("--folds", type=int, default=5)
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("run", help="fetch, rebuild, re-price and notify")
    p.add_argument("--sports", default=None,
                   help="comma-separated Odds API keys to buy now, instead of the "
                        "leagues that play soon")
    p.add_argument("--skip-fetch", action="store_true",
                   help="rebuild and notify from the data already on disk")
    p.add_argument("--no-odds", action="store_true",
                   help="spend no Odds API credits this run")
    p.add_argument("--odds-every", type=float, default=None, metavar="DAYS",
                   help="buy the whole plan at once if the newest price is older "
                        "than this (0 forces it); default is to buy only the "
                        "leagues that play soon, paced to the monthly quota")
    p.add_argument("--skip-model", action="store_true",
                   help="skip the walk-forward rebuild and recalibration")
    p.add_argument("--no-notify", action="store_true")
    p.add_argument("--no-evidence", action="store_true",
                   help="skip the value-betting backtest even if it is due")
    p.add_argument("--force-evidence", action="store_true",
                   help="rebuild the backtest now, not only once a week")
    p.add_argument("--only-if-changed", action="store_true",
                   help="stay quiet when the pick is the same as last time")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("check-ledger",
                       help="refuse a ledger that is not the committed one plus new rows")
    p.add_argument("--against", default="HEAD", help="the commit to hold it to")
    p.add_argument("--restore", action="store_true",
                   help="put the committed book back instead of refusing")
    p.set_defaults(func=cmd_check_ledger)

    p = sub.add_parser("notify", help="send the current best pick to Telegram")
    p.add_argument("--only-if-changed", action="store_true")
    p.add_argument("--dry-run", action="store_true",
                   help="print the message instead of sending it")
    p.add_argument("--full", action="store_true",
                   help="the long version: band, reliability, the other bands, "
                        "the accumulator and the record")
    p.set_defaults(func=cmd_notify)

    p = sub.add_parser("telegram", help="one-time Telegram setup check")
    p.add_argument("--whoami", action="store_true",
                   help="list chats that have messaged the bot (default)")
    p.add_argument("--test", action="store_true", help="send a test message")
    p.set_defaults(func=cmd_telegram)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
