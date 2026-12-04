# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dedi048454/makefun-radar-roblox-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dedi048454/makefun-radar-roblox-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout"](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) ($500).

## What it does

`main.py` (Python 3.13, standard library only) reads one JSON snapshot of
Roblox game records from `/input/<id>.in` and writes a ranked shortlist
of at most 10 game ids to `/output/<id>.out`: the games under 25,000
total visits most likely to pass 100,000 visits within the 30 days after
the snapshot, likeliest first. An empty list is a valid answer and is
what the program writes when the week looks like one where nothing
breaks out.

## How it works

A logistic-regression forecaster fitted on the 12 public practice
snapshots scores every eligible game. The features capture what the
practice data shows separates breakouts from the rest:

- **Level** — the robust recent level (median of the last 3 daily
  counts) and the multiple of that level the game still needs to reach
  100k. Games needing 1.5-4x their current level break out most often.
- **Growth** — the log-linear slope of the daily series after a 3-day
  median filter, which kills one-day spikes, plus the recent slope.
  A spike on the last day or two looks like growth but fades within
  days; steady growth across all 14 days is the real signal.
- **Staying power** — favorites share and session length, interacted
  with the slope, because growth only pays when it persists.
- **Age** — no game older than 60 days broke out in any practice
  snapshot (such games are never picked); mid-age games (15-60 days)
  with a high level are the strongest band, and day-one launches with
  a strong first day are the next best.
- **The week's drift** — the platform total's slope and the share of
  growing games, which tells a viral week from a quiet one.

The list length is chosen to maximise the expected score under the
scoring rule (a correct pick earns 1/log2(rank+1); the score is divided
by those weights summed over max(picks, breakouts)): only picks with a
modelled probability of at least 0.20 are considered. When the platform
total is flat or falling and few games are growing, the answer is the
empty list — the only answer that scores on a week where nothing breaks
out.

## Practice results (official checker, 2 s cap each)

| case | kind | score | bar 0.4 |
|------|------|-------|---------|
| ex1  | example | 1.00 | pass |
| p01  | quiet | 0.23 | fail |
| p02  | quiet | 0.47 | pass |
| p03  | quiet | 0.77 | pass |
| p04  | normal | 0.49 | pass |
| p05  | quiet | 0.64 | pass |
| p06  | normal | 0.64 | pass |
| p07  | viral | 0.49 | pass |
| p08  | viral | 1.00 | pass |
| p09  | viral | 0.78 | pass |
| p10  | none | 1.00 | pass |
| p11  | none | 1.00 | pass |
| p12  | none | 1.00 | pass |

12 of 13 pass; the one miss (p01) is a quiet week whose two breakouts
were both marginal (one a declining new launch, one that only just
cleared 100k). Runtime is about 0.05 s per case, deterministic.

## Run locally

```sh
python3 main.py /path/to/snapshot.in /tmp/out
```

With no arguments the program reads every `/input/*.in` and writes the
matching `/output/*.out`, as the grader runs it. No third-party packages
are needed.

## Limits of the model

About a fifth of the practice breakouts were "late risers": flat at the
snapshot and only starting to rise inside the 30 days after it, which
nothing in the snapshot shows. They are unpredictable by construction,
so the forecaster ignores them and spends its picks on the games whose
growth is already visible. A few practice breakouts were also decided
by a few thousand visits either side of the 100k line, so quiet weeks
stay the hardest: the model still picks the best-probability games
there, but with a shorter list, since every pick past the (small)
number of breakouts dilutes the score.
