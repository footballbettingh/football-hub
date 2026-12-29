"""Calibration — making "80%" mean 80%.

A probability that ranks bets correctly can still be wrong in level: a model
that says 85% whenever the truth is 78% sorts its picks perfectly and misleads
you about every one of them. Since the entire product here is a number the user
is meant to *trust*, level matters more than rank.

Beta calibration (Kull, Silva Filho and Flach, 2017): a smooth curve with three
numbers in it, two for how far to stretch or pull in each end and one for the
level. It is flexible enough for the errors these forecasts make — too sure at
the top, too shy at the bottom, off by a constant — it includes "change
nothing", and it is never allowed to reorder the picks.

It was isotonic regression, a staircase of up to 150 steps, which can take any
shape and pays for it: each step rests on a few hundred matches and carries
their luck. Over 46,580 matches out of sample, on the same forecasts, the
smooth curve scores better on every market (Brier -0.00010 over all of them, 7
standard errors). The average selection's claim against its record is level,
0.38 points off before and 0.41 after: what the staircase added was noise, not
a wrong level. The curve also has an answer past the last thing it has seen,
which the staircase had to be given by hand.

Every number reported in the evaluation comes from a curve fitted on matches
that finished BEFORE the ones it scores.

One curve per line, learned on one side of it — see `Calibrators` and
`calibration_scope`. It was one per market group, which pooled lines that err
in opposite directions.
"""

import json
import re

import numpy as np

from .markets import group_of

MIN_SAMPLES = 2000        # below this a line keeps the identity map
EPS = 1e-4


class Beta:
    """A smooth monotone map from raw probability to calibrated probability.

        log-odds out = a * log(p) - b * log(1 - p) + c

    a = b = 1 and c = 0 hands the probability back unchanged. `a` governs the
    low end, `b` the high end; neither may be negative, so a higher claim never
    comes out as a lower one.
    """

    def __init__(self, a=1.0, b=1.0, c=0.0, n=0):
        self.a, self.b, self.c = float(a), float(b), float(c)
        self.n = int(n)

    @property
    def is_identity(self):
        return (self.a, self.b, self.c) == (1.0, 1.0, 0.0)

    @classmethod
    def fit(cls, probs, outcomes, min_samples=MIN_SAMPLES):
        probs = np.asarray(probs, dtype=float)
        outcomes = np.asarray(outcomes, dtype=float)
        keep = np.isfinite(probs) & np.isfinite(outcomes)
        probs, outcomes = probs[keep], outcomes[keep]
        if len(probs) < min_samples:
            return cls(n=len(probs))

        features = np.column_stack([*_ends(probs), np.ones(len(probs))])
        used = [0, 1, 2]
        while True:
            theta = np.zeros(3)
            theta[used] = _logistic(features[:, used], outcomes,
                                    np.array([1.0, 1.0, 0.0])[used])
            # A negative slope would bend the curve back on itself. Leave that
            # end out and fit the rest again, which is how the paper does it.
            if theta[:2].min() >= 0:
                a, b, c = theta
                return cls(a, b, c, n=len(probs))
            used.remove(int(np.argmin(theta[:2])))

    def __call__(self, probs):
        probs = np.asarray(probs, dtype=float)
        if self.is_identity:
            return probs
        low, high = _ends(probs)
        return np.clip(_sigmoid(self.a * low + self.b * high + self.c), EPS, 1 - EPS)

    def to_dict(self):
        return {"a": round(self.a, 6), "b": round(self.b, 6), "c": round(self.c, 6),
                "n": self.n}

    @classmethod
    def from_dict(cls, blob):
        return cls(blob["a"], blob["b"], blob["c"], blob.get("n", 0))


def _ends(probs):
    """log(p) and -log(1 - p): the two halves of the log-odds."""
    probs = np.clip(probs, EPS, 1 - EPS)
    return np.log(probs), -np.log1p(-probs)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _logistic(features, outcomes, start, steps=50):
    """Logistic regression by Newton's method.

    `start` is also a prior worth about one match: nothing beside the thousands
    a line has, and enough to keep the answer finite when every one of them
    went the same way.
    """
    theta = start.copy()
    for _ in range(steps):
        fitted = _sigmoid(features @ theta)
        slope = features.T @ (outcomes - fitted) - (theta - start)
        curve = (features * (fitted * (1 - fitted))[:, None]).T @ features
        step = np.linalg.solve(curve + np.eye(len(start)), slope)
        theta = theta + step
        if np.abs(step).max() < 1e-8:
            break
    return theta


class Isotonic:
    """A curve from a calibration file written before `Beta`: read and applied,
    never fitted. The cached data folder holds such a file until the next
    `fb.py calibrate` replaces it."""

    def __init__(self, x, y, n=0):
        self.x, self.y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        self.n = int(n)

    @property
    def is_identity(self):
        return len(self.x) == 2 and self.x[0] == 0.0 and self.y[0] == 0.0

    def __call__(self, probs):
        probs = np.asarray(probs, dtype=float)
        if self.is_identity:
            return probs
        out = np.interp(probs, self.x, self.y)
        # np.interp holds the end knots' level outside the fitted range. Past
        # them the curve may go on pulling an overstated claim in, in a
        # straight line to (1, 1) or (0, 0), but never pushes a claim further
        # out than both the raw value and the last fitted level.
        x0, y0, x1, y1 = self.x[0], self.y[0], self.x[-1], self.y[-1]
        if x1 < 1.0:
            to_one = y1 + (probs - x1) * (1.0 - y1) / (1.0 - x1)
            out = np.where(probs > x1,
                           np.minimum(to_one, np.maximum(probs, y1)), out)
        if x0 > 0.0:
            to_zero = probs * y0 / x0
            out = np.where(probs < x0,
                           np.maximum(to_zero, np.minimum(probs, y0)), out)
        return np.clip(out, EPS, 1 - EPS)

    def to_dict(self):
        return {"x": [round(v, 6) for v in self.x],
                "y": [round(v, 6) for v in self.y], "n": self.n}

    @classmethod
    def from_dict(cls, blob):
        return cls(blob["x"], blob["y"], blob.get("n", 0))


# Selections whose probabilities always add to one with a partner's. Each pair
# gets one curve, learned on the first of the two; the second is one minus it.
_PAIRED = re.compile(r"(ou[\d.]+|tt[\d.]+_(?:home|away)|corners[\d.]+)_(over|under)")
_PAIRS = {
    "btts_yes": ("btts", False), "btts_no": ("btts", True),
    "dnb_home": ("dnb", False), "dnb_away": ("dnb", True),
    # -1.5 for one side is exactly the complement of +1.5 for the other.
    "hcp_home-1.5": ("hcp_home-1.5", False), "hcp_away+1.5": ("hcp_home-1.5", True),
    "hcp_away-1.5": ("hcp_away-1.5", False), "hcp_home+1.5": ("hcp_away-1.5", True),
}


def calibration_scope(key):
    """(scope, flipped): which curve calibrates a selection, and whether from
    the other side of it.

    A line and its complement share one curve: `ou2.5_under` is calibrated as
    one minus the curve of `ou2.5_over`. Selections with no single partner —
    the three results, the three double chances — share one curve per market,
    as every market did before.
    """
    match = _PAIRED.fullmatch(key)
    if match:
        return match.group(1), match.group(2) == "under"
    return _PAIRS.get(key, (group_of(key), False))


class Calibrators:
    """One curve per line — or per market, where a market has no lines.

    It was one per market group, pooling every line and both sides of each:
    a 0.60 on over 8.5 corners and a 0.60 on under 10.5 went through the same
    curve. A monotone curve can only move a probability one way, so wherever
    the lines of a market err in opposite directions — corners do, being more
    spread out than a Poisson allows, which leaves the low lines' overs too
    high and the high lines' too low — the pooled curve can mend neither. One
    curve per line can, and learning it on one side and deriving the other as
    its complement keeps over and under summing to one, as the pooled curve
    did by being symmetric. A line has a probability on every match, so the
    sample is the whole history rather than a sliver of it.
    """

    def __init__(self, by_scope=None, meta=None):
        self.by_scope = by_scope or {}
        self.meta = meta or {}

    @classmethod
    def fit(cls, keys, probs, results, mask=None, min_samples=MIN_SAMPLES, meta=None):
        """`probs` and `results` are the [match, selection] arrays; `mask`
        restricts the fit to rows whose result was known in time."""
        rows = np.ones(len(probs), dtype=bool) if mask is None else np.asarray(mask)
        columns: dict[str, list[int]] = {}
        for index, key in enumerate(keys):
            scope, flipped = calibration_scope(key)
            columns.setdefault(scope, [])
            if not flipped:
                columns[scope].append(index)
        scopes = {}
        for scope, own in sorted(columns.items()):
            p = probs[np.ix_(rows, own)].ravel()
            r = results[np.ix_(rows, own)].ravel().astype(float)
            valid = (r >= 0) & np.isfinite(p)
            scopes[scope] = Beta.fit(p[valid], r[valid], min_samples)
        return cls(scopes, meta)

    def calibrate(self, key, probs):
        """Calibrated probabilities for one selection, or the raw ones where
        nothing was fitted for it."""
        probs = np.asarray(probs, dtype=float)
        scope, flipped = calibration_scope(key)
        curve = self.by_scope.get(scope)
        if curve is None:
            # A calibration file written before the curves went per line holds
            # one per market group, applied to each selection as it stands.
            curve = self.by_scope.get(group_of(key))
            return probs if curve is None else curve(probs)
        return 1.0 - curve(1.0 - probs) if flipped else curve(probs)

    def apply(self, keys, probs):
        out = np.array(probs, dtype=np.float64, copy=True)
        for index, key in enumerate(keys):
            column = out[:, index]
            finite = np.isfinite(column)
            if finite.any():
                column[finite] = self.calibrate(key, column[finite])
        return out

    def to_json(self):
        return json.dumps({"meta": self.meta,
                           "scopes": {s: c.to_dict() for s, c in self.by_scope.items()}},
                          indent=1)

    def save(self, path):
        path.write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path):
        blob = json.loads(path.read_text(encoding="utf-8"))
        stored = blob.get("scopes", blob.get("groups", {}))
        return cls({s: (Isotonic if "x" in c else Beta).from_dict(c)
                    for s, c in stored.items()}, blob.get("meta", {}))


def walk_forward(keys, probs, results, dates, n_folds=5, min_samples=MIN_SAMPLES):
    """Calibrate each chronological fold using only earlier folds.

    Returns (calibrated_probs, scored_mask). The first fold has nothing to
    learn from, so it is left raw and excluded from `scored_mask` — reporting
    it would quietly credit the calibrator with matches it never saw.
    """
    dates = np.asarray(dates)
    order = np.argsort(dates, kind="stable")
    folds = np.array_split(order, n_folds)

    calibrated = np.array(probs, dtype=np.float64, copy=True)
    scored = np.zeros(len(probs), dtype=bool)
    for index in range(1, len(folds)):
        train = np.concatenate(folds[:index])
        mask = np.zeros(len(probs), dtype=bool)
        mask[train] = True
        fitted = Calibrators.fit(keys, probs, results, mask, min_samples)
        block = fitted.apply(keys, probs[folds[index]])
        calibrated[folds[index]] = block
        scored[folds[index]] = True
    return calibrated, scored
