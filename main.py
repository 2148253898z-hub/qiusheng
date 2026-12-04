#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (make.fun).

Reads one JSON line per case, {"timestamps": [...], "values": [...]},
from each .in file in MAKEFUN_INPUT_DIR (default /input) and writes one
JSON line, {"label": ..., "onset_time": ...}, to the matching .out file
(same stem) in MAKEFUN_OUTPUT_DIR (default /output).

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Onset is in days, null unless the label is a change.

Method, working in log10 amplitude and judging fits in raw amplitude:
  * readings below a detected floor level are inactive and ignored, so
    gaps and low floor blocks do not look like changes;
  * fewer than 15 active readings, or an active span under 14 days,
    is insufficient_data;
  * the active series is cut into about 30 time bins; a step, a rise
    and a spike are fitted on the bin medians and the best fit wins,
    judged by raw-amplitude error and by size in log space;
  * the onset is the bin boundary where the change starts, refined by
    a two-level (or flat-plus-line) fit on the raw readings in a fixed
    +-15 day window around it;
  * a change claimed near the very end, with too little after it to
    confirm it, is insufficient_data (rule C) or no_change instead.
"""

import json
import math
import os
import sys

SIG = 0.055            # significance threshold, dex
STEP_MIN = 0.05        # smallest step worth considering, dex
SPIKE_MIN = 0.12       # smallest spike elevation worth considering, dex
SPIKE_PEAK = 0.15      # spike peak needed for the spike to win, dex
SPIKE_RETURN = 0.10    # largest return allowed for a spike win, dex
MIN_BINS_SIDE = 3      # bins required on each side of a step/rise split
REFINE_HALF = 15.0     # refinement window half-width, days
REFINE_MAX_MOVE = 20.0  # largest onset move the refinement may make, days


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def _log10(v):
    if v is None or not math.isfinite(v) or v <= 0:
        return math.log10(1e-6)
    return math.log10(v)


def _floor_threshold(ys):
    """Log-value threshold; readings below it are floor / inactive.

    The floor is a tight low cluster separated from the active values
    by a clear gap.  Returns None when no floor is found.
    """
    s = sorted(ys)
    n = len(s)
    for i in range(n - 1):
        if s[i + 1] - s[i] > 0.35 and s[i] < -0.7 and i + 1 >= 2:
            return 0.5 * (s[i] + s[i + 1])
    if n >= 5:
        med = _median(s)
        k = max(1, n // 5)
        low = _median(s[:k])
        if med - low > 0.5 and low < -0.7:
            return 0.5 * (med + low)
    return None


def _make_bins(ta, ya, va):
    """Cut the active series into about 30 time bins.

    Each bin keeps its centre (median time), median log value, median
    raw value, reading count, and first / last reading time.  Empty
    bins are dropped.
    """
    span = ta[-1] - ta[0]
    width = max(1.0, span / 30.0)
    nb = int(math.ceil(span / width))
    if nb < 1:
        nb = 1
    groups = [[] for _ in range(nb)]
    for t, y, v in zip(ta, ya, va):
        b = int((t - ta[0]) / width)
        if b < 0:
            b = 0
        elif b >= nb:
            b = nb - 1
        groups[b].append((t, y, v))
    bins = []
    for g in groups:
        if not g:
            continue
        ts = [x[0] for x in g]
        bins.append({
            "centre": _median(ts),
            "med_log": _median([x[1] for x in g]),
            "med_raw": _median([x[2] for x in g]),
            "count": len(g),
            "t_first": ts[0],
            "t_last": ts[-1],
        })
    return bins


def _sse_levels(bins, cuts):
    """Raw-amplitude SSE of a piecewise-constant fit on bin medians.

    cuts splits the bins into groups; each group's level is the median
    of its bins' raw medians.
    """
    total = 0.0
    start = 0
    for cut in list(cuts) + [len(bins)]:
        group = bins[start:cut]
        if not group:
            return float("inf")
        level = _median([b["med_raw"] for b in group])
        for b in group:
            total += (b["med_raw"] - level) ** 2
        start = cut
    return total


def _fit_step(bins):
    """Best upward step: split with >= MIN_BINS_SIDE bins each side."""
    n = len(bins)
    best = None
    for k in range(MIN_BINS_SIDE, n - MIN_BINS_SIDE + 1):
        left = bins[:k]
        right = bins[k:]
        d = _median([b["med_log"] for b in right]) - _median(
            [b["med_log"] for b in left])
        if d < STEP_MIN:
            continue
        sse = _sse_levels(bins, [k])
        if best is None or sse < best["sse"]:
            best = {"sse": sse, "k": k, "diff": d}
    return best


def _fit_rise(bins):
    """Best rise: flat left, then a line in value, continuous at split."""
    n = len(bins)
    best = None
    for k in range(MIN_BINS_SIDE, n - MIN_BINS_SIDE + 1):
        left = bins[:k]
        right = bins[k:]
        level = _median([b["med_raw"] for b in left])
        if level <= 0:
            continue
        t_split = 0.5 * (bins[k - 1]["t_last"] + bins[k]["t_first"])
        num = 0.0
        den = 0.0
        for b in right:
            dt = b["centre"] - t_split
            num += dt * (b["med_raw"] - level)
            den += dt * dt
        if den <= 0:
            continue
        slope = num / den
        if slope <= 0:
            continue
        sse = 0.0
        for b in left:
            sse += (b["med_raw"] - level) ** 2
        for b in right:
            pred = level + slope * (b["centre"] - t_split)
            sse += (b["med_raw"] - pred) ** 2
        end_val = level + slope * (right[-1]["centre"] - t_split)
        if end_val <= 0:
            continue
        amount = math.log10(end_val) - math.log10(level)
        if best is None or sse < best["sse"]:
            best = {"sse": sse, "k": k, "amount": amount,
                    "level": level, "slope": slope, "t_split": t_split}
    return best


def _fit_spike(bins):
    """Best spike: an elevated middle that returns to the old level."""
    n = len(bins)
    best = None
    for k1 in range(2, n - 2):
        for k2 in range(k1 + 1, n - 1):
            left = bins[:k1]
            mid = bins[k1:k2]
            right = bins[k2:]
            if len(right) < 2:
                continue
            if mid[-1]["t_last"] - mid[0]["t_first"] < 2.0:
                continue
            lm = _median([b["med_log"] for b in left])
            mm = _median([b["med_log"] for b in mid])
            rm = _median([b["med_log"] for b in right])
            peak = mm - lm
            ret = abs(rm - lm)
            if peak < SPIKE_MIN or ret > SPIKE_MIN:
                continue
            sse = _sse_levels(bins, [k1, k2])
            if best is None or sse < best["sse"]:
                best = {"sse": sse, "k1": k1, "k2": k2,
                        "peak": peak, "ret": ret}
    return best


def _refine_onset(ta, va, coarse, kind):
    """Refine the onset on raw readings in a fixed +-15 day window.

    Candidate splits run between consecutive window readings; the
    split minimising the window error wins.  Step and spike use two
    median levels, rise uses a flat median left plus a line in value.
    Medians keep a few wild readings from dragging the levels.  The
    refined onset is accepted only if it stays within 20 days of the
    coarse one, so the window (and the error) stays comparable across
    candidates.  Very dense windows are thinned to 300 readings so
    the search stays fast.
    """
    win = [(t, v) for t, v in zip(ta, va) if abs(t - coarse) <= REFINE_HALF]
    if len(win) < 4:
        return coarse
    if len(win) > 300:
        step = len(win) / 300.0
        win = [win[int(i * step)] for i in range(300)]
    ts = [w[0] for w in win]
    vs = [w[1] for w in win]
    n = len(win)
    best = None
    for i in range(2, n - 1):
        t_split = 0.5 * (ts[i - 1] + ts[i])
        left = vs[:i]
        right = vs[i:]
        level = _median(left)
        if kind == "rise":
            if level <= 0:
                continue
            num = 0.0
            den = 0.0
            for t, v in zip(ts[i:], right):
                dt = t - t_split
                num += dt * (v - level)
                den += dt * dt
            if den <= 0:
                continue
            slope = num / den
            if slope <= 0:
                continue
            sse = sum((v - level) ** 2 for v in left)
            for t, v in zip(ts[i:], right):
                sse += (v - (level + slope * (t - t_split))) ** 2
        else:
            rlevel = _median(right)
            sse = (sum((v - level) ** 2 for v in left)
                   + sum((v - rlevel) ** 2 for v in right))
        if best is None or sse < best[0]:
            best = (sse, t_split)
    if best is None:
        return coarse
    onset = best[1]
    if abs(onset - coarse) > REFINE_MAX_MOVE:
        return coarse
    return onset


def _rule_c_insufficient(ta, ya, onset):
    """Rule C: a clear upward departure only at the very end, with 2-5
    elevated readings and under 7 days from its start to the end, is
    insufficient data.  A lone glitch, or a rise that falls back
    before the end, does not trigger it."""
    pre_idx = [i for i, t in enumerate(ta) if t < onset]
    post_idx = [i for i, t in enumerate(ta) if t >= onset]
    if not pre_idx or not post_idx:
        return False
    baseline = _median([ya[i] for i in pre_idx])
    post_ys = [ya[i] for i in post_idx]
    elev = [y > baseline + SIG for y in post_ys]
    # Count elevated readings that sit in runs of >= 2 (lone glitches
    # do not count).
    counted = 0
    run = 0
    for e in elev:
        if e:
            run += 1
        else:
            if run >= 2:
                counted += run
            run = 0
    if run >= 2:
        counted += run
    if counted < 2 or counted > 5:
        return False
    # The departure must reach the very end (not a transient that fell
    # back) and be under 7 days from its start to the last reading.
    if not elev[-1]:
        return False
    first_elev = post_idx[elev.index(True)]
    last_pre = pre_idx[-1]
    midpoint = 0.5 * (ta[last_pre] + ta[first_elev])
    return ta[-1] - midpoint < 7.0


def solve(ts, vs):
    """Classify one series; return (label, onset_time or None)."""
    pairs = sorted(zip(ts, vs))
    if len(pairs) < 4:
        return "insufficient_data", None
    t_all = [p[0] for p in pairs]
    v_all = [p[1] for p in pairs]
    y_all = [_log10(v) for v in v_all]
    thr = _floor_threshold(y_all)
    if thr is None:
        ta = t_all
        ya = y_all
        va = v_all
    else:
        keep = [i for i, y in enumerate(y_all) if y >= thr]
        ta = [t_all[i] for i in keep]
        ya = [y_all[i] for i in keep]
        va = [v_all[i] for i in keep]
    # Rules A / B: too few active readings, or too short an active span.
    if len(ta) < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    bins = _make_bins(ta, ya, va)
    if len(bins) < 2 * MIN_BINS_SIDE:
        return "no_change", None
    med_logs = [b["med_log"] for b in bins]
    log_range = max(med_logs) - min(med_logs)
    flat_sse = _sse_levels(bins, [])

    step = _fit_step(bins)
    rise = _fit_rise(bins)
    spike = _fit_spike(bins)
    step_diff = step["diff"] if step else 0.0
    rise_amt = rise["amount"] if rise else 0.0
    spike_peak = spike["peak"] if spike else 0.0

    # Nothing worth calling a change.
    if log_range < SIG and spike_peak < SPIKE_PEAK:
        return "no_change", None
    if step_diff < SIG and rise_amt < SIG and spike_peak < SPIKE_PEAK:
        return "no_change", None

    # A spike wins when it is tall, returns, and beats flat and step/rise.
    if spike is not None:
        sr_sse = float("inf")
        if step is not None:
            sr_sse = min(sr_sse, step["sse"])
        if rise is not None:
            sr_sse = min(sr_sse, rise["sse"])
        if (spike["peak"] >= SPIKE_PEAK and spike["ret"] < SPIKE_RETURN
                and spike["sse"] < 0.70 * flat_sse
                and spike["sse"] < 0.85 * sr_sse):
            k1 = spike["k1"]
            coarse = 0.5 * (bins[k1 - 1]["t_last"] + bins[k1]["t_first"])
            onset = _refine_onset(ta, va, coarse, "spike")
            post_n = sum(1 for t in ta if t >= onset)
            if post_n < 7:
                return "insufficient_data", None
            onset = max(t_all[0], min(t_all[-1], round(onset, 4)))
            return "spike_recovery", onset

    # Rise beats step only when it is big and clearly the better fit.
    kind = None
    k = None
    if rise is not None and rise_amt >= max(SPIKE_PEAK, SIG):
        step_sse = step["sse"] if step else float("inf")
        if rise["sse"] < 0.85 * step_sse:
            kind = "rise"
            k = rise["k"]
    if kind is None and step is not None and step_diff >= SIG:
        kind = "step"
        k = step["k"]
    if kind is None and rise is not None and rise_amt >= SIG:
        kind = "rise"
        k = rise["k"]
    if kind is None:
        return "no_change", None

    coarse = 0.5 * (bins[k - 1]["t_last"] + bins[k]["t_first"])
    onset = _refine_onset(ta, va, coarse, kind)

    # Confirmation: enough readings on both sides of the onset.
    pre = [t for t in ta if t < onset]
    post = [t for t in ta if t >= onset]
    pre_span = (max(pre) - min(pre)) if len(pre) >= 2 else 0.0
    post_span = (max(post) - min(post)) if len(post) >= 2 else 0.0
    if len(pre) < 6 or pre_span < 10.0:
        return "no_change", None
    if len(post) < 7 or post_span < 14.0:
        if _rule_c_insufficient(ta, ya, onset):
            return "insufficient_data", None
        if len(post) < 7:
            return "insufficient_data", None
        return "no_change", None

    label = "sustained_rise" if kind == "rise" else "step_stable"
    onset = max(t_all[0], min(t_all[-1], round(onset, 4)))
    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        ts = data.get("timestamps", [])
        vs = data.get("values", [])
        label, onset = solve(ts, vs)
        out = {"label": label, "onset_time": onset}
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"),
                  "w", encoding="utf-8") as f:
            f.write(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
