#!/usr/bin/env python3
"""Undervisited Radar challenger (entry-i): re-author of the live entry's
projection-first design, with the key parameters as named constants for tuning.

Design (from the design brief, fresh implementation):
- Eligible = visits < 25,000.
- Clean the daily series: fading-spike removal, then spike cap.
- Level = median of last-3 nonzero daily visits.
- Growth = log-linear slope over the full live history, damped and ramped.
- 30-day projection with decay (growth halves every DECAY_HALF_LIFE days),
  future capped at FUTURE_CAP_MULT x level, discounted by level credibility.
- Per-pick floor, top-projection gate, platform none-gate, adaptive list
  length k from platform median growth, viral list bonus.
- Deterministic, stdlib only. Reads /input/<id>.in, writes /output/<id>.out.
"""
import json
import math
import os
import statistics
import sys

# ---------------------------------------------------------------- knobs
# Defaults = the SWEPT config (coordinate descent on arbiter-1 + arbiter-2,
# 120 weeks, with the public validate as a hard 13/13 gate; beats the live
# entry on both arbiter sets: a1 0.780 (+0.058), a2 0.802 (+0.057).
# Key findings: a tight future cap (40x) wins synthetic but breaks real
# data (3/100 validate) -- the synthetic breakouts project 2-10x higher
# than real ones, so the cap cannot transfer; the win comes instead from
# the deep-shrink gate (plat_med < -0.018 -> empty, overridable by a very
# strong individual projection >= 400k) plus mean-projection, floor 90k,
# top 110k, none-margin 0.20, k-formula 0.06/60. VIRAL_BONUS and the
# level-credibility discount swept OFF (both hurt); CAP_FLOOR stayed 0
# (a floor re-breaks none weeks). DAMP_MODE "sqrt_cap" == "none" given
# the ramp. Full sweep log: ~/workspace/radar-entry-i-sweep/.
CFG = {
    "ELIG_MAX": 25000,          # eligible while visits < this
    "BREAKOUT": 100000,         # breakout threshold (visits + next 30d)
    "FADE_JUMP": 3.0,           # jump > this x prev-3 median = fading spike
    "SPIKE_CAP": 3.0,           # cap a day at this x live median
    "DAMP_MODE": "sqrt_cap",    # "sqrt_cap" | "sqrt" | "none"
    "RAMP_MIN_DAYS": 7,         # no growth credit under this many live days
    "RAMP_FULL_DAYS": 14,       # trust ramps live_days / this above the min
    "DECAY_HALF_LIFE": 20,      # growth halves every this many days
    "PROJ_MODE": "mean",        # "sum" | "end30" | "mean"
    "PICK_FLOOR": 90000,        # a pick must project >= this
    "TOP_MIN": 110000,          # the top projection must clear this
    "NONE_MARGIN": 0.2,         # platform gate: max proj must clear
                                # BREAKOUT * (1 + this) when shrinking
    "PLAT_GATE_THRESH": -0.018, # deep-shrink gate: empty when platform
                                # median growth is below this (None = off)
    "PLAT_GATE_OVERRIDE": 400000,  # ...unless the top projection clears this
    "K_ADD": 0.06,              # k = round((plat_med + K_ADD) * K_MULT) + K_BASE
    "K_MULT": 60,
    "K_BASE": 3,
    "VIRAL_BONUS": 0,           # extra picks when platform is hot (swept off)
    "VIRAL_THRESH": 0.01,       # platform median growth above this = viral
    "FUTURE_CAP_MULT": 150,     # future visits capped at this x level
    "CAP_FLOOR": 0,             # ...but never below this absolute future
    "CRED_DAYS": 10 ** 9,       # level credibility window (swept off)
    "PROJ_DAYS": 30,            # projection horizon
}

BASE_CFG = dict(CFG)


def _median(xs):
    return statistics.median(xs) if xs else 0.0


def clean_series(vals, fade_jump):
    """Remove fading spikes: a jump > fade_jump x the prev-3 median whose
    next day already falls back (a decaying tail) is replaced, with its
    decaying tail, by the prev-3 median baseline. Genuine ramps keep rising,
    so the decay condition protects them."""
    v = [float(x) for x in vals]
    orig = list(v)
    n = len(v)
    i = 3
    while i < n:
        med = _median(v[i - 3:i])
        if med > 0 and v[i] > fade_jump * med and i + 1 < n and orig[i + 1] < orig[i]:
            v[i] = med
            j = i + 1
            while j < n and orig[j] > med and orig[j] < orig[j - 1]:
                v[j] = med
                j += 1
        i += 1
    return v


def cap_series(v, spike_cap):
    """Cap each day at spike_cap x the median of the live (nonzero) days."""
    nz = [x for x in v if x > 0]
    if not nz:
        return v
    med = _median(nz)
    cap = spike_cap * med
    return [x if x <= cap else cap for x in v]


def log_slope(v):
    """Log-linear slope over the nonzero days; returns (slope, live_days)."""
    pts = [(i, math.log(x)) for i, x in enumerate(v) if x > 0]
    m = len(pts)
    if m < 2:
        return 0.0, m
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] * p[0] for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    den = m * sxx - sx * sx
    if den == 0:
        return 0.0, m
    return (m * sxy - sx * sy) / den, m


def damped_slope(slope, live_days, cfg):
    """Damping + launch ramp on a raw slope."""
    mode = cfg["DAMP_MODE"]
    if mode == "sqrt_cap":
        damp = min(1.0, math.sqrt(live_days / 7.0))
    elif mode == "sqrt":
        damp = math.sqrt(live_days / 7.0)
    else:  # "none"
        damp = 1.0
    if live_days < cfg["RAMP_MIN_DAYS"]:
        ramp = 0.0
    else:
        ramp = min(1.0, live_days / float(cfg["RAMP_FULL_DAYS"]))
    return slope * damp * ramp


def project(level, g, visits, cfg):
    """Projected visits + next PROJ_DAYS days. Daily level compounds at the
    (decaying) growth rate; future is capped and credibility-discounted."""
    days = cfg["PROJ_DAYS"]
    half = cfg["DECAY_HALF_LIFE"]
    lev = level
    future = 0.0
    if cfg["PROJ_MODE"] == "sum":
        for t in range(1, days + 1):
            lev *= math.exp(g * (0.5 ** (t / half)))
            future += lev
    elif cfg["PROJ_MODE"] == "end30":
        for t in range(1, days + 1):
            lev *= math.exp(g * (0.5 ** (t / half)))
        future = days * lev
    else:  # "mean": 30 days at the average of start/end level
        for t in range(1, days + 1):
            lev *= math.exp(g * (0.5 ** (t / half)))
        future = days * (level + lev) / 2.0
    future = min(future, max(cfg["FUTURE_CAP_MULT"] * level, cfg["CAP_FLOOR"]))
    cred = min(1.0, level * cfg["CRED_DAYS"] / max(1.0, float(visits)))
    return visits + future * cred


def solve(snapshot, cfg=None):
    cfg = cfg or CFG
    games = snapshot.get("games", [])
    elig_max = cfg["ELIG_MAX"]

    # Platform median growth from established games (raw slopes).
    plat = []
    for g in games:
        if g["visits"] >= elig_max:
            v = cap_series(clean_series(g["daily_visits"], cfg["FADE_JUMP"]),
                           cfg["SPIKE_CAP"])
            s, _ = log_slope(v)
            plat.append(s)
    plat_med = _median(plat) if plat else 0.0

    cands = []  # (projection, id)
    for g in games:
        if g["visits"] >= elig_max:
            continue
        v = cap_series(clean_series(g["daily_visits"], cfg["FADE_JUMP"]),
                       cfg["SPIKE_CAP"])
        nz = [x for x in v if x > 0]
        if not nz:
            continue
        level = _median(nz[-3:])
        if level <= 0:
            continue
        s, m = log_slope(v)
        geff = damped_slope(s, m, cfg)
        proj = project(level, geff, g["visits"], cfg)
        if proj >= cfg["PICK_FLOOR"]:
            cands.append((proj, str(g["id"])))
    if not cands:
        return []
    max_proj = max(p for p, _ in cands)
    if max_proj < cfg["TOP_MIN"]:
        return []
    if plat_med < 0 and max_proj < cfg["BREAKOUT"] * (1.0 + cfg["NONE_MARGIN"]):
        return []
    # Deep-shrink gate: when the whole platform is falling hard, no game
    # breaks out (the synthetic none weeks sit at plat_med ~ -0.030, quiet
    # weeks at ~ -0.010; the real none weeks at ~ -0.024, real quiet at
    # >= -0.012). A very strong individual projection overrides it: a game
    # projecting far past every none-week false positive is a real breakout
    # even on a shrinking platform.
    if (cfg["PLAT_GATE_THRESH"] is not None and plat_med < cfg["PLAT_GATE_THRESH"]
            and (cfg["PLAT_GATE_OVERRIDE"] is None
                 or max_proj < cfg["PLAT_GATE_OVERRIDE"])):
        return []
    k = int(round((plat_med + cfg["K_ADD"]) * cfg["K_MULT"])) + cfg["K_BASE"]
    k = max(0, min(10, k))
    if plat_med > cfg["VIRAL_THRESH"]:
        k = min(10, k + cfg["VIRAL_BONUS"])
    cands.sort(key=lambda t: -t[0])
    return [gid for _, gid in cands[:k]]


def main():
    if len(sys.argv) >= 3:
        jobs = [(sys.argv[1], sys.argv[2])]
    else:
        in_dir = "/input"
        out_dir = "/output"
        os.makedirs(out_dir, exist_ok=True)
        jobs = []
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                jobs.append((os.path.join(in_dir, name),
                             os.path.join(out_dir, name[:-3] + ".out")))
    for in_path, out_path in jobs:
        with open(in_path, "r", encoding="utf-8") as f:
            snapshot = json.load(f)
        ranked = solve(snapshot)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": ranked}))


if __name__ == "__main__":
    main()
