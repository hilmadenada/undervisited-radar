#!/usr/bin/env python3
"""Undervisited Radar: rank the games under 25,000 visits most likely to pass
100,000 visits within 30 days of the snapshot.

Method: a gradient-boosted tree ensemble (200 depth-3 trees, fitted offline on
the kit's 12 practice snapshots) scores each eligible game from its 14 daily
visit counts and its favorites/session/age signals. The score is the model's
estimated breakout probability. Games are ranked by that probability, and
only games at or above 0.45 are listed (at most 10). Below that threshold the
answer is an empty list: on weeks where nothing is really breaking out, any
pick scores 0, so staying silent is the correct play.

Repair (2026-12-06): a malformed snapshot file, a game with no id, or a game
whose feature values cannot be parsed no longer aborts the whole run — that
file or game is skipped with a warning, and the remaining inputs are still
ranked. The ranking logic itself is unchanged.

Pure standard library, deterministic (fixed trees, ties broken by game id),
no network, no randomness. Reads every *.in file in the input directory
(default /input) and writes the matching *.out file in the output directory
(default /output). Optional args: main.py [input_dir] [output_dir].
"""

import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
THRESHOLD = 0.45

# Feature order must match the order used when the trees were fitted.
FEATURES = [
    "log_last", "log_l3", "log_l7", "log_med5", "s_nz", "s_all", "s_rec",
    "s_first", "r2_nz", "r2_all", "ratio_l7_f7", "ratio_l3_l7", "fav",
    "sess", "log_days", "log_visits", "log_need", "spike", "last_over_max",
    "nz", "cv", "l3_over_prev3", "l4_over_prev4", "level_x_slope",
    "log_last_x_srec", "first_nz", "last3_minus_l7",
]


def _ols(xs, ys):
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, 0.0
    s = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    inter = my - s * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (inter + s * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return s, r2


def features(g):
    d = [max(0, int(x)) for x in g.get("daily_visits") or []]
    if not d:
        d = [0]
    n = len(d)
    v = int(g.get("visits") or 0)
    half = n // 2
    first = d[:half]
    second = d[half:]
    idx = [i for i, x in enumerate(d) if x > 0]
    if len(idx) >= 2:
        s_nz, r2_nz = _ols(idx, [math.log(d[i] + 1) for i in idx])
    else:
        s_nz, r2_nz = 0.0, 0.0
    s_all, r2_all = _ols(list(range(n)), [math.log(x + 1) for x in d])
    s_rec, _ = _ols(list(range(len(second))), [math.log(x + 1) for x in second])
    s_first, _ = _ols(list(range(len(first))), [math.log(x + 1) for x in first])
    l3 = sum(d[-3:]) / 3.0
    l7 = sum(second) / len(second) if second else 0.0
    f7 = sum(first) / len(first) if first else 0.0
    med5 = statistics.median(d[-5:])
    med = statistics.median([x for x in d if x > 0]) if idx else 0
    need = (100000 - v) / 30.0
    fav = max(0.0, float(g.get("favorites") or 0) / max(1, v))
    sess = max(0.0, float(g.get("avg_session_min") or 0))
    spike = math.log(max(d) / max(1, med)) if med > 0 else 3.0
    mean_d = sum(d) / n
    cv = statistics.pstdev(d) / max(1.0, mean_d)
    return [
        math.log(d[-1] + 1),                 # log_last
        math.log(l3 + 1),                    # log_l3
        math.log(l7 + 1),                    # log_l7
        math.log(med5 + 1),                  # log_med5
        s_nz,                                # s_nz
        s_all,                               # s_all
        s_rec,                               # s_rec
        s_first,                             # s_first
        r2_nz,                               # r2_nz
        r2_all,                              # r2_all
        math.log((l7 + 1) / (f7 + 1)),       # ratio_l7_f7
        math.log((l3 + 1) / (l7 + 1)),       # ratio_l3_l7
        fav,                                 # fav
        sess,                                # sess
        math.log(max(1, int(g.get("days_since_release") or 1))),  # log_days
        math.log(v + 1),                     # log_visits
        math.log(need) if need > 0 else 0.0,  # log_need
        spike,                               # spike
        d[-1] / max(1, max(d)),              # last_over_max
        float(len(idx)),                     # nz
        cv,                                  # cv
        math.log((sum(d[-3:]) + 1) / (sum(d[-6:-3]) + 1)),  # l3_over_prev3
        math.log((sum(d[-4:]) + 1) / (sum(d[-8:-4]) + 1)),  # l4_over_prev4
        math.log(l3 + 1) * max(0.0, s_nz),   # level_x_slope
        math.log(d[-1] + 1) * s_rec,         # log_last_x_srec
        float(idx[0] if idx else n),         # first_nz
        math.log(l3 + 1) - math.log(l7 + 1),  # last3_minus_l7
    ]


def load_model():
    with open(os.path.join(HERE, "weights.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def predict(model, feats):
    raw = model["baseline"]
    for nodes in model["trees"]:
        i = 0
        while True:
            f, thr, left, right, val, is_leaf = nodes[i]
            if is_leaf:
                raw += val
                break
            i = left if feats[f] <= thr else right
    return 1.0 / (1.0 + math.exp(-raw)) if raw >= 0 else math.exp(raw) / (1.0 + math.exp(raw))


def rank_snapshot(snap, model):
    best = {}
    for g in snap.get("games") or []:
        try:
            visits = int(float(g.get("visits")))
        except (TypeError, ValueError):
            continue
        if visits >= 25000:
            continue
        gid = g.get("id")
        if gid is None or str(gid) == "":
            continue
        try:
            p = predict(model, features(g))
        except (TypeError, ValueError):
            continue
        gid = str(gid)
        if gid not in best or p > best[gid]:
            best[gid] = p
    scored = sorted(best.items(), key=lambda t: (-t[1], t[0]))
    return [gid for gid, p in scored if p >= THRESHOLD][:10]


def main(argv):
    input_dir = (
        argv[1]
        if len(argv) > 1
        else os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    )
    output_dir = (
        argv[2]
        if len(argv) > 2
        else os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    )
    model = load_model()
    try:
        names = sorted(os.listdir(input_dir))
    except OSError:
        return 0
    os.makedirs(output_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(input_dir, name)
        out_path = os.path.join(output_dir, name[:-3] + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                snap = json.load(fh)
            ranked = rank_snapshot(snap, model)
        except (OSError, ValueError, AttributeError, TypeError) as exc:
            print(f"warning: skipping unreadable input {name}: {exc}", file=sys.stderr)
            continue
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
        os.chmod(out_path, 0o644)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
