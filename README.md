# Undervisited Radar

Entry for the make.fun bounty **Undervisited Radar: Rank the Next Roblox
Breakout**. A `main.py` (Python 3.13, standard library only) reads one Roblox
snapshot JSON from `/input/<id>.in` and writes a ranked shortlist of at most
10 eligible game ids (under 25,000 total visits) to `/output/<id>.out` — the
games it expects to pass 100,000 visits within the 30 days after the
snapshot, likeliest first.

## Method

A ridge regression fitted on the kit's 12 practice snapshots predicts each
game's log 30-day visit gain from 23 features: growth trend (log-linear and
quadratic fits on the 14 daily counts), current volume (last day, last 3
days, recent week), staying power (favorites share, session length), age,
and spike behaviour (a one-day spike that fades is discounted). The predicted
gain is converted to a breakout probability with the regression's residual
spread; games are ranked by that probability.

The list length follows the week's kind, estimated from the snapshot's
platform drift and median growth: quiet weeks get a short list, viral weeks
the full ten, and a week that looks like nothing will break out gets an empty
list (an empty list is the only passing answer on such a week).

## Practice results (kit checker, bar 0.4)

| case | breakouts | score |
| ---- | --------: | ----: |
| ex1  | 1 | 1.000 |
| p01  | 2 | 0.168 |
| p02  | 2 | 0.613 |
| p03  | 3 | 0.637 |
| p04  | 5 | 0.553 |
| p05  | 4 | 0.321 |
| p06  | 7 | 0.256 |
| p07  | 15 | 0.417 |
| p08  | 14 | 0.842 |
| p09  | 16 | 0.605 |
| p10  | 0 | 1.000 |
| p11  | 0 | 1.000 |
| p12  | 0 | 1.000 |

9 of 12 practice snapshots pass at the 0.4 bar. Runs in ~0.08 s per snapshot
(cap is 2 s) and is deterministic: two runs write identical bytes.

## Run locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=input MAKEFUN_OUTPUT_DIR=out python3 main.py
```
