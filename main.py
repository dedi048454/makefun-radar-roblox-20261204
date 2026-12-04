#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

The program reads one JSON snapshot of Roblox game records (an object with
"snapshot_date" and "games"; each game carries id, name, creator, visits,
favorites, avg_session_min, days_since_release and 14 daily visit counts)
and writes a ranked shortlist of at most 10 game ids most likely to pass
100,000 total visits within the 30 days after the snapshot.

How it works
------------
A logistic-regression forecaster, fitted on the 12 public practice
snapshots, scores every game under 25,000 visits.  The features capture
what the practice data shows separates breakouts from the rest:

* level -- the robust recent level (median of the last 3 days) and the
  multiple of that level the game still needs to reach 100k;
* growth -- the log-linear slope of the daily series after a 3-day
  median filter, which kills one-day spikes, plus the recent slope;
* staying power -- favorites share and session length, interacted with
  the slope, because growth only pays when it persists;
* age -- games older than 60 days never broke out in practice, while
  mid-age games (15-60 days) with a high level are the strongest band,
  and day-one launches with a strong first day are the next best;
* the week's drift -- the platform total's slope and the share of
  growing games, which tells a viral week from a quiet one.

The list length is chosen to maximise the expected score under the
scoring rule (a correct pick earns 1/log2(rank+1); the score is divided
by those weights summed over max(picks, breakouts)): only picks with a
modelled probability of at least 0.20 are considered -- a higher floor
than the raw optimum, because the estimated number of breakouts runs
high in quiet weeks and every extra pick past it dilutes the score --
and when the week looks like one where nothing breaks out (platform
total flat or falling and few games growing) the answer is the empty
list, which is the only answer that scores on such a week.

The program is deterministic, uses only the standard library, and reads
/input/<id>.in, writing /output/<id>.out (with an optional input/output
path on the command line for local testing).  Under the kit's process
driver those two directories arrive as the MAKEFUN_INPUT_DIR and
MAKEFUN_OUTPUT_DIR environment variables instead of mounts, and the
program honours them when they are set.
"""

import json
import math
import os
import sys

TARGET = 100000
ELIGIBLE_MAX = 25000
DAYS_AHEAD = 30
P_FLOOR = 0.20
GATE_TOT_SLOPE = 0.010
GATE_FRAC_GROW = 0.285
MAX_PICKS = 10

# Fitted logistic-regression weights (trained on the 12 public practice
# snapshots; leave-one-snapshot-out score 8.30/12 at the 0.4 bar, with
# all three no-breakout weeks answered by an empty list).
INTERCEPT = -4.80037253763515
# (feature, coefficient, mean, std) -- standardisation from the fit.
WEIGHTS = (
    ("log_level3", 0.18783386045101672, 4.699452282472806, 1.5318461106258),
    ("log_last", 0.3401332833299079, 4.727516067341359, 1.5710085786189376),
    ("log_need3", -0.16073660168659507, 3.3770811235877933, 1.605577035623687),
    ("slope_med", 0.0665639352472328, 0.014976695219579318, 0.07756529844508932),
    ("slope", 0.054789783811741266, 0.015985638200266168, 0.10017538114710008),
    ("slope_rec", -0.3151740436218135, 0.016718316881114238, 0.13109954563426598),
    ("spike_last", 0.055594003807774704, 1.3553231330568547, 3.078275772860713),
    ("spike_max", -0.48981321398164657, 1.9647405320959015, 1.4992617168642839),
    ("last3_ratio", 0.12905540872382756, 1.1259459396421883, 0.5891552931022231),
    ("fav", 0.3360686022687735, 0.05078885745850984, 0.025647939545651966),
    ("sess", 0.1639579748872665, 13.898709677419369, 7.748135707201991),
    ("log_age", 0.06402143322409592, 3.5727746340272803, 1.5817431155028097),
    ("growth", -0.14958274686955914, 0.22349745971848767, 0.6638344196616767),
    ("inc", 0.317702355916424, 0.4556823487146062, 0.193914969723175),
    ("is_mid", 0.012328108113350961, 0.35870967741935483, 0.47962177259280186),
    ("is_old", -0.1026047624455523, 0.37333333333333335, 0.4836895239257903),
    ("is_age1", 0.12227375456455378, 0.022365591397849462, 0.14786944146535164),
    ("is_new", 0.14357624310958245, 0.12731182795698925, 0.33332195610135823),
    ("slope_x_fav", 0.1659312778743, 0.008116989649548897, 0.044602563573659486),
    ("slope_x_sess", 0.09553473582626663, 0.022603841525898814, 0.12315238752080858),
    ("level_x_slope", 0.5034102941478193, 0.09374668150776747, 0.4462752289008543),
    ("drift", 0.18514445275313454, 0.025950172235783005, 0.02198625266360117),
    ("frac_grow", 0.4759130316400636, 0.32415436770769135, 0.062454170184114484),
    ("need_sweet", 0.25314555473253486, 0.09419354838709677, 0.2920977983986584),
    ("need_low", -0.2002048410588645, 0.00989247311827957, 0.09896773258938317),
    ("age1_level", 0.2174544227342844, 0.12657773664902633, 0.8521694249204814),
    ("mid_level", 0.3926712663724994, 1.7974420711894525, 2.5088024581054627),
)

RANK_W = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]


def _median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def _log_slope(vals):
    """Least-squares slope of log(v + 1) against day index."""
    n = len(vals)
    if n < 2:
        return 0.0
    ys = [math.log(v + 1.0) for v in vals]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for x, y in enumerate(ys):
        dx = x - mx
        num += dx * (y - my)
        den += dx * dx
    return num / den if den else 0.0


def _medfilt3(vals):
    """3-day running median; a one-day spike survives in at most one window."""
    n = len(vals)
    out = []
    for i in range(n):
        lo = i - 1 if i > 0 else 0
        hi = i + 2 if i + 2 < n else n
        out.append(_median(vals[lo:hi]))
    return out


def _snapshot_features(games):
    """Platform drift: slope of total daily visits, share of growing games."""
    if not games:
        return 0.0, 0.0
    n_days = 0
    for g in games:
        d = g.get("daily_visits") or []
        n_days = max(n_days, len(d))
    tot = []
    for i in range(n_days):
        s = 0
        for g in games:
            d = g.get("daily_visits") or []
            if i < len(d):
                s += d[i]
        tot.append(s)
    tot_slope = _log_slope(tot)
    growing = 0
    for g in games:
        if _log_slope(g.get("daily_visits") or []) > 0.05:
            growing += 1
    frac_grow = growing / len(games)
    return tot_slope, frac_grow


def _game_features(g, drift, frac_grow):
    raw = g.get("daily_visits") or [0]
    d = []
    for v in raw:
        try:
            d.append(float(v))
        except Exception:
            d.append(0.0)
    if not d:
        d = [0.0]
    n = len(d)
    fnz = next((i for i, v in enumerate(d) if v > 0), n - 1)
    eff = d[fnz:]
    m = len(eff)
    last = d[-1]
    level3 = _median(eff[-3:]) if m >= 3 else float(last)
    mean_eff = sum(eff) / max(1, m)
    mf = _medfilt3(eff)
    s_med = _log_slope(mf)
    s_all = _log_slope(eff)
    s_rec = _log_slope(mf[-7:]) if m >= 4 else s_med
    last3 = sum(eff[-3:]) / 3.0 if m >= 3 else mean_eff
    if m >= 2:
        fh = sum(eff[: m // 2])
        sh = sum(eff[m // 2:])
    else:
        fh = sh = mean_eff
    visits = g.get("visits", 0)
    fav_raw = g.get("favorites", 0) / max(1, visits)
    fav = fav_raw if fav_raw < 0.10 else 0.10
    sess = g.get("avg_session_min", 0.0)
    age = g.get("days_since_release", 1)
    need_mult = (TARGET - visits) / (DAYS_AHEAD * max(1.0, level3))
    if need_mult < 1e-9:
        need_mult = 1e-9
    log_level = math.log(level3 + 1.0)
    return {
        "log_level3": log_level,
        "log_last": math.log(last + 1.0),
        "log_need3": math.log(need_mult),
        "slope_med": s_med,
        "slope": s_all,
        "slope_rec": s_rec,
        "spike_last": last / max(1.0, level3),
        "spike_max": max(eff) / max(1.0, mean_eff),
        "last3_ratio": last3 / max(1.0, mean_eff),
        "fav": fav,
        "sess": sess,
        "log_age": math.log(age) if age > 0 else 0.0,
        "growth": math.log((sh + 1.0) / (fh + 1.0)),
        "inc": sum(1 for i in range(1, m) if eff[i] > eff[i - 1]) / max(1, m - 1),
        "is_mid": 1.0 if 15 <= age <= 60 else 0.0,
        "is_old": 1.0 if age > 60 else 0.0,
        "is_age1": 1.0 if age == 1 else 0.0,
        "is_new": 1.0 if age <= 4 else 0.0,
        "slope_x_fav": s_med * fav * 10.0,
        "slope_x_sess": s_med * sess / 10.0,
        "level_x_slope": log_level * s_med,
        "drift": drift,
        "frac_grow": frac_grow,
        "need_sweet": 1.0 if 1.5 <= need_mult <= 4.0 else 0.0,
        "need_low": 1.0 if need_mult < 1.5 else 0.0,
        "age1_level": (1.0 if age == 1 else 0.0) * log_level,
        "mid_level": (1.0 if 15 <= age <= 60 else 0.0) * log_level,
    }


def _probability(feats):
    z = INTERCEPT
    for name, coef, mu, sd in WEIGHTS:
        z += coef * (feats[name] - mu) / sd
    if z > 30.0:
        z = 30.0
    elif z < -30.0:
        z = -30.0
    return 1.0 / (1.0 + math.exp(-z))


def _choose(order, probs, b_est):
    """Pick the list length maximising the expected score."""
    b_round = int(round(b_est))
    best_score = 0.0
    best_picks = []
    for k in range(0, MAX_PICKS + 1):
        picks = [gid for gid, _ in order[:k] if probs[gid] >= P_FLOOR]
        exp_num = sum(probs[gid] * RANK_W[i] for i, gid in enumerate(picks))
        span = max(len(picks), min(b_round, MAX_PICKS))
        den = sum(RANK_W[:span]) if span > 0 else 1.0
        exp_score = exp_num / den if den else 0.0
        if exp_score > best_score:
            best_score = exp_score
            best_picks = picks
    return best_picks


def rank_snapshot(snap):
    games = snap.get("games") or []
    drift, frac_grow = _snapshot_features(games)
    # A week where nothing breaks out is slower and weaker still: the
    # platform total is flat or falling and few games are growing.  The
    # only answer that scores on such a week is the empty list.
    if drift < GATE_TOT_SLOPE and frac_grow < GATE_FRAC_GROW:
        return []
    scored = []
    for g in games:
        if not isinstance(g, dict) or "id" not in g:
            continue
        if g.get("visits", 0) >= ELIGIBLE_MAX:
            continue
        try:
            feats = _game_features(g, drift, frac_grow)
            p = _probability(feats)
        except Exception:
            # One malformed record must not lose the whole case.
            continue
        # No game older than 60 days broke out in any practice snapshot.
        if g.get("days_since_release", 0) > 60:
            p = 0.0
        scored.append((g["id"], p))
    if not scored:
        return []
    order = sorted(scored, key=lambda t: (-t[1], t[0]))
    probs = dict(scored)
    return _choose(order, probs, sum(probs.values()))


def main(argv):
    pairs = []
    if len(argv) > 1:
        # Local testing: main.py <input> [<output>]; without <output> the
        # answer goes to stdout.
        pairs.append((argv[1], argv[2] if len(argv) > 2 else None))
    else:
        # Under the process driver the /input and /output mounts arrive
        # as environment variables instead (MAKEFUN_INPUT_DIR and
        # MAKEFUN_OUTPUT_DIR); in Docker they are real mounts, so fall
        # back to the literal paths there.
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
        names = sorted(os.listdir(in_dir)) if os.path.isdir(in_dir) else []
        for name in names:
            if name.endswith(".in"):
                pairs.append((os.path.join(in_dir, name),
                              os.path.join(out_dir, name[:-3] + ".out")))
    for in_path, out_path in pairs:
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                snap = json.load(fh)
        except Exception:
            snap = {"games": []}
        picks = rank_snapshot(snap) if isinstance(snap, dict) else []
        text = json.dumps({"ranked": picks})
        if out_path:
            parent = os.path.dirname(out_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
        else:
            sys.stdout.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
