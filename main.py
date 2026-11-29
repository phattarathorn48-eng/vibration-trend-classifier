# Vibration trend classifier: floor removal, glitch removal, then step / ramp / spike / none tests on log amplitude.
import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change", "insufficient_data")
MIN_ACTIVE = 15
MIN_SPAN = 14.0
MIN_STEP = 0.15      # log-amplitude change needed (about 16 percent)
MIN_CHI = 30.0       # gain in units of noise variance
SPIKE_ELEV = 0.25    # log elevation of a spike window
SPIKE_MIN_READINGS = 3
SPIKE_RUN = 0.15     # log elevation over baseline that counts as spike reading
SPIKE_RECOVER = 0.25


def floor_threshold(vals):
    # Inactive readings sit far below the active level: cut at the largest log gap that lies below the median.
    med = sorted(vals)[len(vals) // 2]
    s = sorted(vals)
    best_r, cut = 1.5, 0.0
    for a, b in zip(s, s[1:]):
        if a > 0 and b <= med and b / a >= best_r:
            best_r, cut = b / a, math.sqrt(a * b)
    return cut


def rolling_median(y, w=2):
    out = []
    n = len(y)
    for i in range(n):
        seg = sorted(y[max(0, i - w): min(n, i + w + 1)])
        out.append(seg[len(seg) // 2])
    return out


class Sums:
    """Prefix sums for O(1) segment SSE of constant and linear fits."""

    def __init__(self, t, y):
        n = len(t)
        self.P = {k: [0.0] * (n + 1) for k in ("t", "y", "tt", "ty", "yy")}
        for i in range(n):
            self.P["t"][i + 1] = self.P["t"][i] + t[i]
            self.P["y"][i + 1] = self.P["y"][i] + y[i]
            self.P["tt"][i + 1] = self.P["tt"][i] + t[i] * t[i]
            self.P["ty"][i + 1] = self.P["ty"][i] + t[i] * y[i]
            self.P["yy"][i + 1] = self.P["yy"][i] + y[i] * y[i]

    def seg(self, a, b):
        return {k: self.P[k][b] - self.P[k][a] for k in self.P}

    def sse_const(self, a, b):
        if b - a <= 0:
            return 0.0
        s = self.seg(a, b)
        m = b - a
        return max(0.0, s["yy"] - s["y"] ** 2 / m)

    def sse_lin(self, a, b):
        if b - a <= 0:
            return 0.0
        s = self.seg(a, b)
        m = b - a
        sxx = s["tt"] - s["t"] ** 2 / m
        syy = s["yy"] - s["y"] ** 2 / m
        sxy = s["ty"] - s["t"] * s["y"] / m
        if sxx <= 1e-12:
            return syy
        return max(0.0, syy - sxy * sxy / sxx)


def ramp_onset(t, y, ys):
    # onset = midpoint after the last reading still within one step size of the early level
    n = len(y)
    ref = sorted(ys[:max(5, n // 4)])[max(5, n // 4) // 2]
    thr = ref + MIN_STEP
    last_low = -1
    for i in range(n):
        if ys[i] <= thr:
            last_low = i
    j = last_low + 1
    if j <= 0 or j >= n:
        return t[0] if j <= 0 else t[n - 1]
    return (t[j - 1] + t[j]) / 2


def classify(t, v):
    n_all = len(v)
    thr = floor_threshold(v)
    keep = [i for i in range(n_all) if v[i] > thr]
    if len(keep) < MIN_ACTIVE or (t[keep[-1]] - t[keep[0]]) < MIN_SPAN:
        return "insufficient_data", None
    ta = [t[i] for i in keep]
    ya = [math.log(v[i]) for i in keep]
    # glitches: isolated readings far from their local median (counted for rule A/B, excluded from fits)
    rm = rolling_median(ya, 2)
    idx = [i for i in range(len(ya)) if abs(ya[i] - rm[i]) <= 0.6]
    t = [ta[i] for i in idx]
    y = [ya[i] for i in idx]
    n = len(y)
    if n < MIN_ACTIVE or t[-1] - t[0] < MIN_SPAN:
        return "insufficient_data", None

    diffs = sorted(abs(y[i + 1] - y[i]) for i in range(n - 1))
    sigma = max(0.02, 1.4826 * diffs[len(diffs) // 2] / math.sqrt(2))
    S = Sums(t, y)
    sse0 = S.sse_const(0, n)
    base = sorted(y)[n // 2]

    # spike: a run of readings clearly above the baseline, then recovery to the pre-spike level
    d = [yy - base for yy in y]
    # 2 sigma per reading keeps a real spike in one run; the 3 sigma mean-elevation test below rejects noise runs
    run_thr = max(SPIKE_RUN, 2 * sigma)
    runs = []
    cur = None
    for i in range(n):
        if d[i] >= run_thr:
            if cur is None:
                cur = [i, i]
            else:
                cur[1] = i
        elif cur is not None:
            runs.append(cur)
            cur = None
    if cur is not None:
        runs.append(cur)
    runs = [r for r in runs if r[1] - r[0] + 1 >= SPIKE_MIN_READINGS]
    if runs:
        a, b = max(runs, key=lambda r: sum(d[r[0]:r[1] + 1]))
        cnt = b - a + 1
        if a >= 6 and n - a >= 7 and t[n - 1] - t[a] >= 14.0 and t[a] - t[0] >= 10.0 and t[b] - t[a] >= 1.0:
            ref = sum(y[:a]) / a
            el = sum(y[a:b + 1]) / cnt - ref
            post = y[b + 1:]
            if (el >= max(SPIKE_ELEV, 3 * sigma) and len(post) >= 3
                    and abs(sum(post) / len(post) - ref) < SPIKE_RECOVER):
                onset = (t[a - 1] + t[a]) / 2
                return "spike_recovery", round(onset, 4)

    rm_s = rolling_median(y, 1)
    # step: best constant split with the brief's pre/post constraints
    best_step = None
    for k in range(6, n - 6):
        if t[k - 1] - t[0] < 10.0 or t[n - 1] - t[k] < 14.0:
            continue
        g = sse0 - (S.sse_const(0, k) + S.sse_const(k, n))
        if best_step is None or g > best_step[0]:
            best_step = (g, k)
    # ramp: flat level until knot k, then a line starting from that level (continuous hinge)
    best_ramp = None
    P = S.P
    tot = {key: P[key][n] for key in P}
    for k in range(6, n - 6):
        if t[k - 1] - t[0] < 10.0 or t[n - 1] - t[k] < 14.0:
            continue
        m = n - k
        mu = P["y"][k] / k
        tau = t[k]
        Y = tot["y"] - P["y"][k]
        T = tot["t"] - P["t"][k]
        TY = tot["ty"] - P["ty"][k]
        TT = tot["tt"] - P["tt"][k]
        YY = tot["yy"] - P["yy"][k]
        rh = TY - tau * Y - mu * T + mu * m * tau
        hh = TT - 2 * tau * T + m * tau * tau
        if hh <= 1e-12:
            continue
        rr = YY - 2 * mu * Y + m * mu * mu
        b = rh / hh
        sse = S.sse_const(0, k) + max(0.0, rr - rh * rh / hh)
        g = sse0 - sse
        rise = b * (t[n - 1] - tau)
        if rise <= 0:
            continue
        if best_ramp is None or g > best_ramp[0]:
            best_ramp = (g, k, rise)

    cand = []
    if best_step is not None:
        g, k = best_step
        mag = abs((sum(y[k:]) / (n - k)) - (sum(y[:k]) / k))
        if g / sigma ** 2 >= MIN_CHI and mag >= MIN_STEP:
            onset = (t[k - 1] + t[k]) / 2
            cand.append((g, "step_stable", round(onset, 4)))
    if best_ramp is not None:
        g, k, rise = best_ramp
        if g / sigma ** 2 >= MIN_CHI and rise >= MIN_STEP:
            onset = ramp_onset(t, y, rm_s)
            cand.append((g, "sustained_rise", round(onset, 4)))
    if not cand:
        # rule C: a short clear departure only at the very end is too little data to judge
        q = max(5, n // 4)
        ref = sorted(rm_s[:q])[q // 2]
        tail = 0
        # "clear" departure must also clear the noise, else noisy tails trip it
        while tail < n and rm_s[n - 1 - tail] > ref + max(MIN_STEP, 3 * sigma):
            tail += 1
        if 2 <= tail <= 5 and n - tail - 1 >= 0:
            mid = (t[n - tail - 1] + t[n - tail]) / 2
            if t[n - 1] - mid < 7.0:
                return "insufficient_data", None
        return "no_change", None
    cand.sort(key=lambda c: -c[0])
    _, label, onset = cand[0]
    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        with open(os.path.join(in_dir, name), encoding="utf-8") as f:
            data = json.loads(f.read())
        t = [float(x) for x in data["timestamps"]]
        v = [float(x) for x in data["values"]]
        label, onset = classify(t, v)
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
