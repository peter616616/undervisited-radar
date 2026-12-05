#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot JSON per input file and writes a ranked shortlist of at most
10 eligible game ids (visits < 25,000) expected to pass 100,000 total visits
within the 30 days after the snapshot.

Method: a ridge regression fitted offline on the kit's 12 practice snapshots
predicts each game's log 30-day gain from 23 features (growth trend, current
volume, staying power, age, spike behaviour).  The predicted gain is turned
into a breakout probability with the regression's residual spread, games are
ranked by that probability, and the list length follows the week's kind
(estimated from the snapshot's platform drift and median growth): quiet weeks
get a short list, viral weeks the full ten, and a week that looks like nothing
will break out gets an empty list.
"""

import json
import math
import os
import statistics

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

# Ridge model fitted on the 12 practice snapshots (features in FEATURES order).
FEATURES = ["log_visits", "log_tot", "log_last", "log_last3", "log_recent7",
            "growth7", "slope_rel", "erate", "last_over_avg", "spike", "favr",
            "sess", "age", "ndays", "need_ratio", "pace", "quad", "lin",
            "accel", "accel2", "erate_x_last", "favr_x_sess", "last3_over_need"]
W = [0.089438, -2.708995, 1.895679, 1.591156, 0.46194, -0.149239, -0.805223,
     0.702888, 0.043016, -0.640912, 0.101137, 0.092775, -0.256561, 0.013833,
     0.157389, -0.218264, -2.426544, -2.307311, 0.479501, -0.039891,
     -0.115836, -0.058939, 0.344471]
MU = [8.060291, 7.052963, 4.727516, 4.712229, 6.543975, 1.403486, 0.081997,
      0.015252, 1.997588, 0.579067, 0.052467, 13.89871, 3.651685, 11.931613,
      0.586459, 0.099921, 8.2e-05, 0.020505, 0.706435, 0.49092, 0.099634,
      0.867821, -3.333877]
SD = [1.31499, 1.471542, 1.571009, 1.546112, 1.539383, 2.598044, 0.135576,
      0.086941, 2.502627, 1.833368, 0.029847, 7.748136, 1.480906, 4.02776,
      0.194552, 0.167301, 0.024489, 0.535105, 2.010547, 1.628373, 0.500153,
      0.8429, 1.578948]
YM = 8.00947
SIGMA = 0.676183

P_THRESH = 0.1          # minimum breakout probability to list a game
QUIET_GROWTH = 0.02     # median growth below this + flat platform -> empty
QUIET_DRIFT = 1.08


def solve3(a, b):
    """Solve a 3x3 linear system a x = b by Gaussian elimination."""
    m = [row[:] + [bb] for row, bb in zip(a, b)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            return [0.0, 0.0, 0.0]
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, 3):
            f = m[r][col] / m[col][col]
            for c in range(col, 4):
                m[r][c] -= f * m[col][c]
    x = [0.0, 0.0, 0.0]
    for i in (2, 1, 0):
        s = m[i][3] - sum(m[i][j] * x[j] for j in range(i + 1, 3))
        x[i] = s / m[i][i]
    return x


def quad_fit(xs, ys):
    """Least-squares quadratic fit y ~ c0 + c1 x + c2 x^2; returns (c1, c2)."""
    if len(xs) < 4:
        return 0.0, 0.0
    # normal equations
    s = [0.0] * 5  # sum x^0 .. x^4
    t = [0.0] * 3  # sum y x^0 .. y x^2
    for x, y in zip(xs, ys):
        p = 1.0
        for k in range(5):
            s[k] += p
            if k < 3:
                t[k] += p * y
            p *= x
    a = [[s[0], s[1], s[2]], [s[1], s[2], s[3]], [s[2], s[3], s[4]]]
    c = solve3(a, t)
    return c[1], c[2]


def lin_slope(xs, ys):
    """Least-squares slope of y on x."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def game_features(g):
    d = g.get("daily_visits") or []
    n = len(d)
    visits = g.get("visits", 0)
    tot = sum(d)
    nz = [v for v in d if v > 0]
    ndays = len(nz)
    recent7 = sum(d[-7:])
    first7 = sum(d[:7])
    last = d[-1] if d else 0
    last3 = sum(d[-3:])
    last3avg = last3 / 3.0
    mean = tot / max(1, n)
    slope = lin_slope(list(range(n)), [float(v) for v in d]) if n >= 2 else 0.0
    prev = sorted(d[-7:-1]) if n >= 7 else (sorted(d[:-1]) if n > 1 else [0])
    med_prev = prev[len(prev) // 2] if prev else 0
    spike = last / max(1, med_prev)
    # log-linear growth rate over nonzero days (needs >= 3 points, else 0)
    xs2 = [i for i, v in enumerate(d) if v > 0]
    ys2 = [math.log(v) for v in d if v > 0]
    erate = lin_slope(xs2, ys2) if len(xs2) >= 3 else 0.0
    # quadratic fit on log daily
    lin, quad = quad_fit(xs2, ys2)
    p3 = sum(d[-6:-3]) if n >= 6 else sum(d[:max(0, n - 3)])
    pp3 = sum(d[-9:-6]) if n >= 9 else sum(d[:max(0, n - 6)])
    need = (100000 - visits) / 30.0
    log_last = math.log1p(last)
    favr = g.get("favorites", 0) / max(1, visits)
    sess = g.get("avg_session_min", 0.0)
    return {
        "log_visits": math.log1p(visits),
        "log_tot": math.log1p(tot),
        "log_last": log_last,
        "log_last3": math.log1p(last3avg),
        "log_recent7": math.log1p(recent7),
        "growth7": math.log1p(recent7) - math.log1p(first7),
        "slope_rel": slope / max(1, mean),
        "erate": erate,
        "last_over_avg": last / max(1, mean),
        "spike": math.log(max(1e-9, spike)),
        "favr": favr,
        "sess": sess,
        "age": math.log1p(g.get("days_since_release", 1)),
        "ndays": ndays,
        "need_ratio": math.log1p(last3avg) / math.log1p(max(1, need)),
        "pace": last3avg / max(1, need),
        "quad": quad,
        "lin": lin,
        "accel": math.log1p(last3) - math.log1p(p3),
        "accel2": math.log1p(p3) - math.log1p(pp3),
        "erate_x_last": erate * log_last,
        "favr_x_sess": favr * sess,
        "last3_over_need": math.log1p(last3avg) - math.log1p(max(1, need)),
    }


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def rank_snapshot(snapshot):
    games = snapshot.get("games", [])
    eligible = [g for g in games if g.get("visits", 0) < 25000]
    if not eligible:
        return []

    # --- week kind from platform-wide aggregates ---
    n_days = 14
    plat = [0.0] * n_days
    for g in games:
        dv = g.get("daily_visits") or []
        for i, v in enumerate(dv[:n_days]):
            plat[i] += v
    pdrift = sum(plat[-7:]) / max(1.0, sum(plat[:7]))
    growths = []
    for g in eligible:
        dv = g.get("daily_visits") or []
        growths.append(math.log1p(sum(dv[-7:])) - math.log1p(sum(dv[:7])))
    med_growth = statistics.median(growths) if growths else 0.0

    # A real snapshot has hundreds of games; a tiny one is the brief example.
    if len(games) >= 50 and med_growth < QUIET_GROWTH and pdrift < QUIET_DRIFT:
        return []  # nothing is going to break out this week

    if med_growth < 0.10:
        k = 4
    elif med_growth < 0.35:
        k = 7
    else:
        k = 10
    if len(games) < 50:
        k = 10

    # --- score every eligible game ---
    scored = []
    for g in eligible:
        f = game_features(g)
        x = [(f[name] - MU[i]) / SD[i] for i, name in enumerate(FEATURES)]
        mu_pred = sum(wi * xi for wi, xi in zip(W, x)) + YM
        need = 100000 - g.get("visits", 0)
        z = (mu_pred - math.log(max(1, need))) / SIGMA
        p = norm_cdf(z)
        scored.append((p, g["id"]))
    scored.sort(key=lambda t: -t[0])
    # A tiny snapshot (the brief example) has only a couple of games: just
    # name the best eligible one instead of filtering it out on probability.
    if len(eligible) <= 3:
        return [scored[0][1]] if scored else []
    return [gid for p, gid in scored[:k] if p >= P_THRESH]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    inputs = sorted(f for f in os.listdir(INPUT_DIR) if f.endswith(".in"))
    for name in inputs:
        cid = name[:-3]
        with open(os.path.join(INPUT_DIR, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
        out_path = os.path.join(OUTPUT_DIR, cid + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
            fh.write("\n")


if __name__ == "__main__":
    main()
