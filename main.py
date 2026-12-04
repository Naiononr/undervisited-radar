#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Takes one snapshot (JSON) from /input/<id>.in -- or a path given on the
command line -- and writes {"ranked": [...]} with at most 10 game ids to
/output/<id>.out. A game is eligible when it has fewer than 25,000 total
visits, and the list is the set of eligible games most likely to pass
100,000 visits within 30 days.

How it works (the model was fitted offline on the 12 public practice
snapshots):
  * For every game we derive per-game statistics from its 14 daily visit
    counts: the recent daily level, a log-linear growth slope over all
    active days and another over the last 7, a spike ratio (peak day over
    the median active day), the favorites share, session length, age,
    headroom to 100k visits, the recent level against the early level,
    and a 30-day projection of total visits under the shrunk growth rate.
  * A logistic model converts those statistics into a breakout
    probability for each game.
  * A second ordering comes from the 30-day projection alone, leaving
    one-day spike games out. The two orderings are merged with a Borda
    fusion (average of the two ranks).
  * How many games to pick depends on a week-strength index built from
    the median eligible-game growth slope and the share of fast growers:
    dead weeks pick nothing, quiet weeks pick 2, normal weeks 4 or 7,
    viral weeks 10.
  * A young-launch fade guard halves the probability of a launch at most
    4 days old whose steep slope is not backed by its 7-day slope (or
    whose last day already fell), so a launch spike that is already
    fading does not take a top slot.

Deterministic, standard library only, no network, no randomness.
"""

import json
import math
import os
import sys

TARGET = 100000
ELIGIBLE_MAX = 25000
HORIZON = 30

# Logistic-regression weights fitted on the 12 practice snapshots
# (2325 eligible games, 68 breakouts), gradient descent, L2 = 1.0.
W = [0.226365, 0.54963, 0.069158, -0.254428, 0.280999, 0.337342,
     -0.05402, 0.41585, 0.238467, 0.087742, -0.048242, 0.507029,
     0.171182, -0.805866, -0.150853, 0.353719, 0.27398, -0.307366]
B = -4.524485
MU = [4.712229, 0.010027, 0.009617, 0.648472, 0.052467, 2.459892,
      3.572775, -3.121327, 0.18216, 1.182269, 0.095484, 9.149902,
      11.931613, 0.218736, 0.107868, 1.071303, 0.015252, -0.000699]
SD = [1.546112, 0.048689, 0.086936, 0.798512, 0.029847, 0.620091,
      1.581743, 1.258465, 0.639712, 0.489785, 0.293882, 1.377879,
      4.02776, 0.212211, 0.648801, 0.423574, 0.086941, 0.108177]


def game_stats(g):
    """Per-game statistics computed from the 14 daily visit counts."""
    dv = g.get("daily_visits") or []
    act = [v for v in dv if v > 0]
    nact = len(act)
    med = sorted(act)[nact // 2] if act else 0
    spike = (max(act) / max(1.0, med)) if act else 0.0
    last3 = sum(dv[-3:]) / 3.0 if dv else 0.0
    last7 = sum(dv[-7:]) / 7.0 if dv else 0.0
    xs = [i for i, v in enumerate(dv) if v > 0]
    ys = [math.log(v) for v in dv if v > 0]
    slope = 0.0
    slope7 = 0.0
    resid = 0.0
    if len(xs) >= 3:
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        den = sum((x - mx) ** 2 for x in xs)
        if den:
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
        inter = my - slope * mx
        resid = math.sqrt(
            sum((y - (inter + slope * x)) ** 2 for x, y in zip(xs, ys))
            / len(xs))
        xs2 = xs[-7:]
        ys2 = ys[-7:]
        mx2 = sum(xs2) / len(xs2)
        my2 = sum(ys2) / len(ys2)
        den2 = sum((x - mx2) ** 2 for x in xs2)
        if den2:
            slope7 = (sum((x - mx2) * (y - my2) for x, y in zip(xs2, ys2))
                      / den2)
    return {
        "dv": dv, "act": act, "nact": nact, "med": med, "spike": spike,
        "last3": last3, "last7": last7, "slope": slope, "slope7": slope7,
        "resid": resid,
    }


def project_30d(g, st):
    """Projected total visits 30 days out: the recent daily level grown
    at the shrunk log-linear rate, with the growth rate itself decaying
    3% per day, rate floored at -3% and capped at 15%."""
    shrink = st["nact"] / (st["nact"] + 8.0)
    gr = st["slope"] * shrink
    gr = max(-0.03, min(0.15, gr))
    total = 0.0
    rate = st["last3"]
    for _ in range(HORIZON):
        total += rate
        rate *= (1.0 + gr)
        gr *= 0.97
    return g["visits"] + total


def features(g, st, proj):
    """The 18 model inputs, in the same order as W / MU / SD."""
    dv = st["dv"]
    act = st["act"]
    a7 = act[-7:]
    a_first = act[:7]
    vis = g["visits"]
    favr = g["favorites"] / max(1, vis)
    need = (TARGET - vis) / 30.0
    cov = st["last3"] / max(1.0, need)
    shrink = st["nact"] / (st["nact"] + 8.0)
    mean_a7 = sum(a7) / len(a7) if a7 else 0.0
    mean_first = sum(a_first) / len(a_first) if a_first else 0.0
    return [
        math.log1p(st["last3"]),
        st["slope"] * shrink,
        st["slope7"] * shrink,
        math.log(max(1.0, st["spike"])),
        favr,
        math.log(max(0.5, g["avg_session_min"])),
        math.log(g["days_since_release"]),
        math.log(max(0.01, cov)),
        math.log(max(0.01, mean_a7 / max(1.0, mean_first))),
        st["last3"] / max(1.0, st["last7"]),
        1.0 if g["days_since_release"] <= 3 else 0.0,
        math.log(max(1.0, proj)),
        float(st["nact"]),
        st["resid"],
        math.log(max(0.01, st["last3"] / max(1.0, st["med"]))),
        (dv[-1] / max(1.0, st["last3"])) if dv else 0.0,
        st["slope"],
        st["slope7"] - st["slope"],
    ]


def breakout_prob(feats):
    """Logistic probability from the standardized feature vector."""
    z = B
    for wi, mu, sd, x in zip(W, MU, SD, feats):
        z += wi * (x - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def week_strength(games, elig_stats):
    """Platform-wide signal: how strongly the whole snapshot is growing.
    Dead weeks drift flat or down and almost no game has a real positive
    slope; viral weeks drift up and a third of games grow fast."""
    if not games:
        return -99.0
    n = len(games[0].get("daily_visits") or [])
    if n == 0:
        return -99.0
    half = n // 2
    tot = [0] * n
    for g in games:
        dv = g.get("daily_visits") or []
        for i, v in enumerate(dv[:n]):
            tot[i] += v
    drift = sum(tot[half:]) / max(1, sum(tot[:half]))
    slopes = sorted(s["slope"] for s in elig_stats)
    med_slope = slopes[len(slopes) // 2] if slopes else 0.0
    frac_pos = (sum(1 for s in slopes if s > 0.05) / len(slopes)) if slopes else 0.0
    # drift is kept out: on the practice weeks it overlaps between kinds,
    # while median slope + share of fast growers separate cleanly.
    return 100.0 * med_slope + 5.0 * frac_pos


def pick_count(strength):
    if strength < -0.15:
        return 0  # dead week: any pick scores 0, empty scores 1
    if strength < 1.0:
        return 2  # quiet week: 2-4 breakouts
    if strength < 1.6:
        return 4  # normal week, low end
    if strength < 3.0:
        return 7  # normal week, high end
    return 10  # viral week: 11-18 breakouts


def ranks_desc(values):
    order = sorted(range(len(values)), key=lambda i: -values[i])
    r = [0] * len(values)
    for pos, i in enumerate(order):
        r[i] = pos + 1
    return r


def rank_games(games):
    eligible = [g for g in games if g["visits"] < ELIGIBLE_MAX]
    if not eligible:
        return []
    stats = [game_stats(g) for g in eligible]
    probs = []
    projs = []
    for g, st in zip(eligible, stats):
        proj = project_30d(g, st)
        p = breakout_prob(features(g, st, proj))
        # Young-launch fade guard: a launch at most 4 days old whose steep
        # 14-day slope is not confirmed by the 7-day slope is usually a
        # launch spike already fading, not a breakout. Down-weight it so
        # a steadier game takes the top slot instead. The 7-day slope
        # cannot confirm anything for a 3-4-day-old game -- it is computed
        # over the same few active days -- so a most-recent-day decline
        # (last day below the day before) counts as fading too: p01's #1
        # pick was exactly such a launch (411, 700, 1106, 982) whose
        # slope7 == slope, so the slope-only guard never fired.
        dv = g.get("daily_visits") or []
        fading = st["slope7"] <= 0.0 or st["slope7"] < 0.5 * st["slope"]
        if len(dv) >= 2 and dv[-1] < dv[-2]:
            fading = True
        if g["days_since_release"] <= 4 and st["slope"] > 0.10 and fading:
            p *= 0.5
        probs.append(p)
        # One-day spike games are excluded from the projection ranking:
        # their last-3-days level is a fading spike, not a base rate.
        projs.append(-1e18 if st["spike"] > 5.0 else proj)
    strength = week_strength(games, stats)
    k = pick_count(strength)
    if k == 0:
        return []
    rl = ranks_desc(probs)
    rp = ranks_desc(projs)
    # Borda fusion: mean of the two ranks, stable sort keeps file order
    # for exact ties, so output bytes are deterministic.
    order = sorted(range(len(eligible)),
                   key=lambda i: 0.5 * rl[i] + 0.5 * rp[i])
    return [eligible[i]["id"] for i in order[:k]]


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        in_dir = "/input"
        out_dir = "/output"
        ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if not ins:
            return 1
        name = ins[0]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        os.makedirs(out_dir, exist_ok=True)
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    ranked = rank_games(snap.get("games") or [])
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
