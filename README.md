[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/hilmadenada/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/hilmadenada/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Bounty: https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4

# Undervisited Radar — entry

## Method

A gradient-boosted tree ensemble (200 depth-3 trees, scikit-learn
`HistGradientBoostingClassifier`, learning rate 0.1) fitted offline on the
kit's 12 practice snapshots (2,325 eligible games, 70 breakouts). Each
eligible game (under 25,000 visits) is turned into 27 features from its
14 daily visit counts plus favorites share, session length, age and total
visits:

- **Level**: log of last-day, last-3-day, last-7-day and median-last-5
  daily visits — how big the game already is.
- **Growth**: log-linear slopes over all 14 days, over the non-zero days,
  over the last 7 days and the first 7 days, plus last-3 vs previous-3 and
  last-4 vs previous-4 ratios — is it accelerating?
- **Shape / staying power**: R² of the log-linear fits (smooth sustained
  growth vs noisy series), spike ratio (max day vs median — one-day spikes
  fade), last-day vs max day, favorites/visits ratio and average session
  length (both correlate with persistence), days since release, and the
  visits still needed to reach 100,000.

The model outputs an estimated breakout probability. Games are ranked by
it, and only games at or above **0.45** are listed (at most 10). Below
that the answer is an empty list: on a week where nothing breaks out any
pick scores 0, so silence is the right answer there. The 0.45 cut was
chosen by leave-one-snapshot-out validation: on the 12 practice weeks the
strongest game of a no-breakout week scored at most 0.37, while the
weakest breakout week still had a game at 0.56.

## Validation (leave-one-snapshot-out, threshold 0.45)

Mean score 0.66 across the 12 practice snapshots; 11 of 12 pass the 0.2
bar, 10 of 12 pass 0.4, 8 of 12 pass 0.6, and all 3 no-breakout weeks
correctly produce an empty list. The one miss is p01 (a quiet week whose
two breakouts are borderline cases). In-sample the fitted model scores
1.0 on every practice snapshot, as expected — the honest estimate is the
leave-one-out figure above.

## Files

- `main.py` — the program (Python 3 standard library only, deterministic,
  no network). Reads each `*.in` file in `/input`, writes the matching
  `*.out` file in `/output` as `{"ranked": [...]}`.
- `weights.json` — the fitted trees (baseline log-odds, 200 trees of
  [feature, threshold, left, right, leaf value, is-leaf] nodes) and the
  0.45 threshold. Plain JSON data, not code.
