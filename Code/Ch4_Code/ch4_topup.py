"""Top up cached erasure results from a 5000-shot run to 10000 shots.

For every delta in the SHOTS_FROM cache file whose settings match this run (coarse shots, coarse grid, fine
span), the fine-grid points are sampled again with SHOTS_FROM more shots and a different seed, the failure
counts of the two independent samples are pooled, and the pairwise crossings are recomputed. The coarse pass
is not repeated: it does not depend on the fine-grid shot count, so the fine grid is the same either way.
Records already at SHOTS_TO (e.g. the 6-ring deltas run at 10000 before the switch) are copied unchanged.
The pooled records go into the SHOTS_TO cache file that ch4_thresholds.threshold_vs_delta reads, so setting
SHOTS_ERASE = SHOTS_TO in Ch4.ipynb afterwards reloads everything without resampling.

Uses ch4_thresholds.failure_rate as is: same noise, decoder (ERASE_METHOD) and threshold fit.
Resumable: deltas already in the SHOTS_TO file with matching settings are skipped.

    python ch4_topup.py                     # all three codes
    python ch4_topup.py sixring hexagon     # only these
"""
import json
import os
import sys
import time

import numpy as np

import ch4_thresholds as T

# --- must match the full run in Ch4.ipynb -------------------------------------------------------------
T.N_WORKERS = 8
T.TIME_MULT = 2
T.ERASE_METHOD = "decoder"
COARSE_SHOTS = 2000
COARSE_PS = T.COARSE_PS["erase"][T.COARSE_PS["erase"] < 0.26]   # the capped erasure coarse grid
FINE_SPAN = T.FINE_SPAN["erase"]
RUNS = [("sixring", [12, 16, 20]), ("hexagon", [12, 18, 24]), ("hexagonmod2", [12, 18, 24])]
SHOTS_FROM, SHOTS_TO = 5000, 10000
SEED = 2027            # failure_rate's default is 2026: a different seed gives an independent sample
# ---------------------------------------------------------------------------------------------------------


def cache_path(code, Ls, shots, data_dir=T.DATA_DIR):
    """The file threshold_vs_delta uses for erasure results (same naming)."""
    tag = "L" + "-".join(map(str, sorted(Ls))) + ("" if code == "sixring" else f"_t{T.TIME_MULT}") \
        + f"_{T.ERASE_METHOD}"
    return os.path.join(data_dir, f"{code}_erase_{tag}_shots{shots}.jsonl")


def read(path, want):
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if all(r.get(k) == v for k, v in want.items()):
                out[r["delta"]] = r
    return out


def topup(code, Ls, src, dst, want, shots_from, shots_to, seed):
    find_crossing = T.notebook("sixring")["find_crossing"]
    have, done = read(src, want), read(dst, want)
    print(f"{T.CODE_NAMES[code]}: {len(have)} deltas in {os.path.basename(src)}, "
          f"{len(done)} already in {os.path.basename(dst)}", flush=True)
    for d in sorted(have):
        if d in done:
            continue
        r = dict(have[d])
        if r["shots"] == shots_to:
            r.setdefault("source", f"copied from {os.path.basename(src)}")
        elif r["shots"] != shots_from or r["curves"] is None:
            print(f"  delta = {d:.3f}: skipped ({r['shots']} shots, "
                  f"{'no fine grid' if r['curves'] is None else 'unexpected shot count'})", flush=True)
            continue
        else:
            t0, extra = time.time(), shots_to - shots_from
            new = [[T.failure_rate(code, L, "erase", p, d, extra, seed=seed) for p in r["ps"]] for L in r["Ls"]]
            # pool failure counts: (rate * shots) is an integer count for each sample
            curves = [((np.round(np.array(c0) * shots_from) + np.round(np.array(c1) * extra)) / shots_to).tolist()
                      for c0, c1 in zip(r["curves"], new)]
            r.update(shots=shots_to, curves=curves,
                     crossings=[find_crossing(np.array(r["ps"]), np.array(curves[i]), np.array(curves[i + 1]))
                                for i in range(len(r["Ls"]) - 1)],
                     seconds=r["seconds"] + time.time() - t0,
                     topup=dict(seed=seed, shots=extra, base_shots=shots_from, base_curves=have[d]["curves"],
                                base_crossings=have[d]["crossings"], seconds=time.time() - t0))
        with open(dst, "a") as f:
            f.write(json.dumps(r) + "\n")
        cr = ", ".join("--" if x is None else f"{100 * x:.3f}%" for x in r["crossings"])
        how = f"topped up ({r['topup']['seconds']:.0f}s)" if "topup" in r else "copied"
        print(f"  delta = {d:.3f}: {how}, crossings {cr}", flush=True)


if __name__ == "__main__":
    want = T._settings(COARSE_SHOTS, COARSE_PS, FINE_SPAN)
    only = sys.argv[1:]
    for code, Ls in RUNS:
        if only and code not in only:
            continue
        topup(code, Ls, cache_path(code, Ls, SHOTS_FROM), cache_path(code, Ls, SHOTS_TO), want,
              SHOTS_FROM, SHOTS_TO, SEED)
    sys.exit(0)
