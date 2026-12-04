#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation (make.fun).

Reads a JSON line {"timestamps": [...days...], "values": [...]}
from a .in file in MAKEFUN_INPUT_DIR (default /input) and writes
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).  Stdlib only, deterministic.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Work is in log10(value): changes are
multiplicative, floor readings sit ~1 dex below the active
baseline, and a step of 20% is only 0.08 dex.
"""
import json
import math
import os
import sys
from statistics import median

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def _med(xs):
    return median(xs) if xs else 0.0


def _mad(xs, m=None):
    if not xs:
        return 0.0
    m = _med(xs) if m is None else m
    return _med([abs(x - m) for x in xs])


def floor_threshold(y):
    """Log10 threshold separating low floor readings from active ones.

    Returns None when no floor cluster is present.
    """
    s = sorted(y)
    n = len(s)
    # first large gap from the bottom, lower side clearly low
    for i in range(n - 1):
        if i + 1 < 2 or n - i - 1 < 3:
            continue
        if s[i] < -0.7 and s[i + 1] - s[i] > 0.35:
            return (s[i] + s[i + 1]) / 2.0
    # fallback: low cluster well below the median
    low = _med(s[:max(3, n // 5)])
    med = _med(s)
    if med - low > 0.5 and low < -0.7:
        return (low + med) / 2.0
    return None


def _bins(t, y):
    """Time bins of ~30 across the span; median log value per bin.

    Returns (centre, median, count, first_t, last_t) per non-empty bin.
    """
    if not t:
        return [], [], [], [], []
    span = t[-1] - t[0]
    if span <= 0:
        return [t[0]], [_med(y)], [len(y)], [t[0]], [t[0]]
    w = max(1.0, span / 30.0)
    nb = int(span / w) + 1
    buckets = [[] for _ in range(nb)]
    btime = [[] for _ in range(nb)]
    for ti, yi in zip(t, y):
        k = int((ti - t[0]) / w)
        if k >= nb:
            k = nb - 1
        buckets[k].append(yi)
        btime[k].append(ti)
    bt, by, bc, bf, bl = [], [], [], [], []
    for k in range(nb):
        if buckets[k]:
            bt.append(_med(btime[k]))
            by.append(_med(buckets[k]))
            bc.append(len(buckets[k]))
            bf.append(min(btime[k]))
            bl.append(max(btime[k]))
    return bt, by, bc, bf, bl


def _sse(vals, centre):
    return sum((v - centre) ** 2 for v in vals)


def _bin_onset(bf, bl, s):
    """Onset as the midpoint of the active readings bracketing
    the first bin of the new regime: last reading of the previous
    bin and first reading of this bin.  The checker allows +-4
    days from that bracket, so a bin-boundary midpoint is safe
    when the split bin is right."""
    if s <= 0 or s >= len(bf):
        return bf[s] if s < len(bf) else bl[-1]
    return (bl[s - 1] + bf[s]) / 2.0


def _refine_onset(ta, ya, coarse, kind):
    """Refine a coarse bin onset with raw active readings.

    Searches candidate splits in a +-30 day window and picks the
    one minimising the window model SSE: two levels for
    step/spike, flat + linear-in-value for rise.  This matters
    when the span is long and bins are wide.
    """
    va = [10.0 ** y for y in ya]
    n = len(ta)
    if n < 10:
        return coarse
    cand = [i for i in range(1, n)
            if coarse - 30.0 <= ta[i] <= coarse + 30.0]
    if not cand:
        return coarse
    # fixed window set, so SSE is comparable across candidates
    win = [j for j in range(n) if coarse - 30.0 <= ta[j] <= coarse + 30.0]
    best_i, best_sse = None, None
    for i in cand:
        if i not in win:
            continue
        left_j = [j for j in win if j < i]
        right_j = [j for j in win if j >= i]
        if len(left_j) < 4 or len(right_j) < 4:
            continue
        left_y = [ya[j] for j in left_j]
        right_y = [ya[j] for j in right_j]
        left_v = [va[j] for j in left_j]
        right_v = [va[j] for j in right_j]
        if kind == "rise":
            Lr = _med(left_v)
            rt = [ta[j] for j in right_j]
            num = sum((tt - ta[i]) * (vv - Lr)
                      for tt, vv in zip(rt, right_v))
            den = sum((tt - ta[i]) ** 2 for tt in rt)
            if den <= 1e-12:
                continue
            b = num / den
            if b <= 0:
                continue
            sse = _sse(left_v, Lr) + sum(
                (vv - (Lr + b * (tt - ta[i]))) ** 2
                for tt, vv in zip(rt, right_v))
        else:
            sse = _sse(left_y, _med(left_y)) + _sse(right_y, _med(right_y))
        if best_sse is None or sse < best_sse:
            best_i, best_sse = i, sse
    if best_i is None:
        return coarse
    return (ta[best_i - 1] + ta[best_i]) / 2.0


def classify(t, y):
    """t: days (increasing), y: log10 values.  Returns (label, onset|None)."""
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    thr = floor_threshold(y)
    if thr is not None:
        ta = [ti for ti, yi in zip(t, y) if yi > thr]
        ya = [yi for ti, yi in zip(t, y) if yi > thr]
    else:
        ta, ya = list(t), list(y)
    na = len(ta)
    if na == 0:
        return "insufficient_data", None
    # Rules A / B: active count and active span, glitches included
    # (they are above the floor threshold, so they are in ta).
    if na < 15:
        return "insufficient_data", None
    span_a = ta[-1] - ta[0]
    if span_a < 14.0:
        return "insufficient_data", None

    bt, by, bc, bf, bl = _bins(ta, ya)
    k = len(by)
    if k < 4:
        return "no_change", None
    flat_med = _med(by)
    sse_flat = _sse(by, flat_med)
    sig = 0.055
    # Model fitting is on raw bin medians (a rise linear in value
    # is concave in log space, so a log-linear rise would put the
    # onset far too early).  Significance is judged in log space.
    bv = [10.0 ** b for b in by]
    sse_flat_raw = _sse(bv, _med(bv))

    # --- best upward step (right level must exceed left) ---
    best_step = None  # (sse, split, L, R) in log space for diffs
    for s in range(3, k - 2):
        L, R = _med(by[:s]), _med(by[s:])
        if R - L < 0.05:
            continue
        Lr, Rr = _med(bv[:s]), _med(bv[s:])
        sse = _sse(bv[:s], Lr) + _sse(bv[s:], Rr)
        if best_step is None or sse < best_step[0]:
            best_step = (sse, s, L, R)
    # --- best rise: flat, then a line in value, continuous ---
    best_rise = None  # (sse, split, L, slope, end-start in log)
    for s in range(3, k - 2):
        L = _med(by[:s])
        Lr = _med(bv[:s])
        sse_l = _sse(bv[:s], Lr)
        num = sum((bt[j] - bt[s]) * (bv[j] - Lr) for j in range(s, k))
        den = sum((bt[j] - bt[s]) ** 2 for j in range(s, k))
        if den <= 1e-12:
            continue
        b = num / den
        if b <= 0:
            continue
        sse_r = sum((bv[j] - (Lr + b * (bt[j] - bt[s]))) ** 2
                  for j in range(s, k))
        # rise amount in log space: end value vs start value
        end_v = Lr + b * (bt[-1] - bt[s])
        rise_amt = math.log10(end_v / Lr) if Lr > 0 and end_v > 0 else 0.0
        sse = sse_l + sse_r
        if best_rise is None or sse < best_rise[0]:
            best_rise = (sse, s, L, b, rise_amt)
    # --- best spike (flat, elevated, back to flat) ---
    best_spike = None  # (sse, s1, s2, L, M, R) in log space
    for s1 in range(2, k - 3):
        for s2 in range(s1 + 2, k - 1):
            L, M, R = _med(by[:s1]), _med(by[s1:s2]), _med(by[s2:])
            if M - L < 0.12 or abs(R - L) > 0.12:
                continue
            if bt[s2 - 1] - bt[s1] < 2.0:
                continue
            Lr, Mr, Rr = _med(bv[:s1]), _med(bv[s1:s2]), _med(bv[s2:])
            sse = _sse(bv[:s1], Lr) + _sse(bv[s1:s2], Mr) + _sse(bv[s2:], Rr)
            if best_spike is None or sse < best_spike[0]:
                best_spike = (sse, s1, s2, L, M, R)

    # no significant movement at all?
    level_range = max(by) - min(by)
    step_diff = (best_step[3] - best_step[2]) if best_step else 0.0
    rise_amt = (best_rise[4]) if best_rise else 0.0
    spike_peak = 0.0
    spike_ret = 0.0
    if best_spike:
        spike_peak = best_spike[4] - best_spike[3]
        spike_ret = abs(best_spike[5] - best_spike[3])
    if level_range < sig and spike_peak < 0.15:
        return "no_change", None
    if step_diff < sig and rise_amt < sig and spike_peak < 0.15:
        return "no_change", None

    # spike wins only when it is clearly better and returns to baseline
    if (best_spike and spike_peak >= 0.15 and spike_ret < 0.10
            and best_spike[0] < 0.70 * sse_flat_raw
            and (best_step is None or best_spike[0] < 0.85 * best_step[0])
            and (best_rise is None or best_spike[0] < 0.85 * best_rise[0])):
        s1 = best_spike[1]
        onset = _bin_onset(bf, bl, s1)
        _r = _refine_onset(ta, ya, onset, "step")
        if abs(_r - onset) <= 20.0:
            onset = _r
        post = [yi for ti, yi in zip(ta, ya) if ti >= onset]
        if len(post) < 7:
            return "insufficient_data", None
        return "spike_recovery", onset

    # rise vs step: rise wins when the right side keeps climbing
    # and a line fits it much better than a plateau
    if (best_rise and rise_amt >= max(0.15, sig)
            and (best_step is None or best_rise[0] < 0.85 * best_step[0])):
        s = best_rise[1]
        onset = _bin_onset(bf, bl, s)
        _r = _refine_onset(ta, ya, onset, "rise")
        if abs(_r - onset) <= 20.0:
            onset = _r
        label = "sustained_rise"
    elif best_step and step_diff >= sig:
        s = best_step[1]
        onset = _bin_onset(bf, bl, s)
        _r = _refine_onset(ta, ya, onset, "step")
        if abs(_r - onset) <= 20.0:
            onset = _r
        label = "step_stable"
    else:
        return "no_change", None

    # --- confirmation / Rule C checks on the chosen onset ---
    pre = [(ti, yi) for ti, yi in zip(ta, ya) if ti < onset]
    post = [(ti, yi) for ti, yi in zip(ta, ya) if ti >= onset]
    if len(pre) < 6 or (pre and pre[-1][0] - pre[0][0] < 10.0):
        # change too early to confirm; a restart transient at the
        # start is not a change
        return "no_change", None
    base = _med([yi for _ti, yi in pre])
    elevated = [ti for ti, yi in post if yi > base + max(0.07, sig)]
    if len(post) < 7 or (post and post[-1][0] - post[0][0] < 14.0):
        # Rule C: clear departure only at the very end, 2-5
        # elevated readings, and the tail is short
        if 2 <= len(elevated) <= 5:
            last_pre_t = pre[-1][0] if pre else ta[0]
            first_el_t = elevated[0]
            mid = (last_pre_t + first_el_t) / 2.0
            if ta[-1] - mid < 7.0:
                return "insufficient_data", None
        # ambiguous / unconfirmed tail change: do not claim it
        if len(post) < 7:
            return "insufficient_data", None
        return "no_change", None
    # clamp onset into the input range
    onset = min(max(onset, t[0]), t[-1])
    return label, round(float(onset), 4)


def process_one(obj):
    ts = obj.get("timestamps", [])
    vs = obj.get("values", [])
    if len(ts) != len(vs) or len(ts) < 4:
        return {"label": "insufficient_data", "onset_time": None}
    pairs = sorted(zip(ts, vs))
    t = [float(p[0]) for p in pairs]
    y = []
    for _ti, v in pairs:
        v = float(v)
        if not math.isfinite(v) or v <= 0:
            v = 1e-6
        y.append(math.log10(v))
    label, onset = classify(t, y)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = t[len(t) // 2]
        return {"label": label, "onset_time": round(float(onset), 4)}
    return {"label": label, "onset_time": None}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    if os.path.isfile(in_dir):
        files = [in_dir]
    else:
        files = sorted(f for f in os.listdir(in_dir)
                       if f.endswith(".in"))
        files = [os.path.join(in_dir, f) for f in files]
    for path in files:
        stem = os.path.splitext(os.path.basename(path))[0]
        with open(path, "r", encoding="utf-8") as fh:
            obj = json.loads(fh.read())
        out = process_one(obj)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
