# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun](https://img.shields.io/badge/make.fun-visit-orange)](https://make.fun)

Entry for the [make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout"](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) ($500 pot).

`main.py` reads one snapshot (`{"snapshot_date": ..., "games": [...]}`) from
`/input/<id>.in` and writes `{"ranked": [...]}` — at most 10 eligible games
(under 25,000 visits) expected to pass 100,000 visits within the 30 days
after the snapshot — to `/output/<id>.out`. It also accepts optional
`input_path output_path` arguments for local testing. Deterministic,
standard library only, no network, runs in ~50 ms per snapshot.

## How it forecasts

The hidden snapshots are simulated weeks (quiet / normal / viral / none),
so the forecaster is fitted on the 12 public practice snapshots, which
carry every game's 30-day outcome.

Per game it computes:

- **Recent level and growth** — mean of the last 3 daily visits and the
  log-linear growth slope over the 14 days, with the slope shrunk by the
  number of active days (a steep slope over 3–4 days of a new launch is
  mostly noise; one over 14 days is signal).
- **Spike vs sustained shape** — max active day / median active day. A
  one-day spike that fades (10–30× baseline, then collapsing) is the
  strongest negative signal in the data; sustained growers sit near 2×.
- **Staying power** — favorites/visits share and average session length.
- **Headroom** — recent daily rate vs the daily rate needed to reach
  100,000 visits in 30 days.
- **Young-launch fade guard** — in `rank_games`, a launch ≤ 4 days old
  whose steep 14-day slope is not confirmed by the 7-day slope (or whose
  most recent day already fell below the day before — for a 3–4-day-old
  game the 7-day slope is computed over the same few days, so it cannot
  confirm anything) has its breakout probability halved. A launch ramp
  that has already turned down is a fading spike, not a breakout.
- **30-day projection** — recent level grown at the shrunk rate, growth
  decaying 3% a day, plus current visits.

Two rankings are fused by Borda (mean rank):

1. a logistic model over the features above (weights fitted offline on
   the 12 practice snapshots: 2,325 eligible games, 68 breakouts);
2. the 30-day projection alone, with spike games excluded.

## How many to pick

The score is DCG-style, so extra picks past the true breakout count
dilute it, and any pick on a week where nothing breaks out scores 0.
A week-strength index (median game growth slope + share of fast-growing
games across the whole snapshot) sets the pick count: dead weeks get an
**empty list**, quiet weeks 2 picks, normal weeks 4–7, viral weeks 10.

## Local results (official checker, bar 0.4)

v3 is a full rewrite of `main.py` in a recorded session; its outputs are
byte-identical to v2, so the scores below are unchanged from v2.

| case | score | result |
| ---- | ----- | ------ |
| ex1  | 1.000 | pass |
| p01  | 0.387 | fail (just under bar; the fade guard drops the 4-day-old fading launch from the picks, but the replacement pick is also a non-breakout, so the score is unchanged — the true #1, g91975, has a negative slope and is unreachable without overfitting) |
| p02  | 0.613 | pass |
| p03  | 0.765 | pass |
| p04  | 0.653 | pass |
| p05  | 0.637 | pass |
| p06  | 0.531 | pass |
| p07  | 0.527 | pass |
| p08  | 0.864 | pass |
| p09  | 0.849 | pass |
| p10  | 1.000 | pass (empty list, nothing broke out) |
| p11  | 1.000 | pass (empty list) |
| p12  | 1.000 | pass (empty list) |

12 of 13 dev cases pass — 92 of 100 dev points (ex1: 4, practice: 8 each).

## Run it

```sh
python3 main.py /path/to/<id>.in /path/to/<id>.out
```

## License

MIT — see [LICENSE](LICENSE).
