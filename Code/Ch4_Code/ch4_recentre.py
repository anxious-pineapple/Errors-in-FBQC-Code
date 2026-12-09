"""Re-centre one delta's fine grid when the coarse pass locked onto a spurious low-p crossing.

Bias-tailored Floquet code, p_erase, delta = 0.25 (5000 shots): on the coarse grid the L = 12 / 18 difference
flips sign at p = 7.43% from 1-2 failures in 2000 shots, then flips back at 8.68% where L = 12 has just reached
0.0150, above find_crossing's min_rate = 0.01, so the noise flip was reported as the crossing (7.48%) and the fine
grid (6.0-9.0%) missed the real transition (between 11.83% and 13.81% on the same coarse data).

This keeps the saved coarse curves, runs the same find_crossing on them starting after the spurious bracket (so it
finds the real crossing), and samples the fine grid around it exactly as two_pass does: same fine span, shots,
seeds (failure_rate's default), decoder and crossings. The record is appended to the same cache file (the loader
keeps the last matching line per delta), with a 'recentred' field saying what was done.

    python ch4_recentre.py
"""
import json
import os
import time

import numpy as np

import ch4_thresholds as T

# --- must match the full run in Ch4.ipynb ---------------------------------------------------------------
T.N_WORKERS = 8
T.TIME_MULT = 2
T.ERASE_METHOD = "decoder"
COARSE_SHOTS = 2000
COARSE_PS = T.COARSE_PS["erase"][T.COARSE_PS["erase"] < 0.26]
FINE_SPAN = T.FINE_SPAN["erase"]
CODE, LS, NOISE, DELTA, SHOTS = "hexagonmod2", [12, 18, 24], "erase", 0.25, 5000
# ---------------------------------------------------------------------------------------------------------

path = os.path.join(T.DATA_DIR, f"{CODE}_erase_L{'-'.join(map(str, LS))}_t{T.TIME_MULT}_{T.ERASE_METHOD}_shots{SHOTS}.jsonl")
want = T._settings(COARSE_SHOTS, COARSE_PS, FINE_SPAN)
recs = [r for r in map(json.loads, open(path)) if r["delta"] == DELTA and all(r.get(k) == v for k, v in want.items())]
old = recs[-1]
if "recentred" in old:
    raise SystemExit(f"delta = {DELTA} already re-centred (centre {100 * old['centre']:.3f}%)")

find_crossing = T.notebook("sixring")["find_crossing"]
ps_c = np.array(old["coarse_ps"])
a, b = (np.array(old["coarse"][str(L)]) for L in LS[:2])
# first index after the bracket the spurious crossing came from
start = int(np.searchsorted(ps_c, old["centre"])) + 1
centre = find_crossing(ps_c[start - 1:], a[start - 1:], b[start - 1:]) if start < len(ps_c) else None
assert centre is not None and centre > 0.1, f"no real crossing found after p = {100 * ps_c[start - 1]:.2f}%: {centre}"
print(f"{T.CODE_NAMES[CODE]}, delta = {DELTA}: spurious centre {100 * old['centre']:.3f}% -> "
      f"coarse crossing {100 * centre:.3f}% (searched from p = {100 * ps_c[start - 1]:.2f}%)", flush=True)

t0 = time.time()
ps = np.round(centre * np.linspace(*FINE_SPAN), 6)
curves = [T.sweep(CODE, L, NOISE, DELTA, ps, SHOTS) for L in LS]
r = dict(old, centre=centre, ps=ps.tolist(), curves=[c.tolist() for c in curves],
         crossings=[find_crossing(ps, curves[i], curves[i + 1]) for i in range(len(LS) - 1)],
         seconds=old["seconds"] + time.time() - t0,
         recentred=dict(reason="coarse find_crossing locked onto a shot-noise sign flip at low p",
                        spurious_centre=old["centre"], spurious_ps=old["ps"], spurious_curves=old["curves"],
                        searched_from_p=float(ps_c[start - 1]), seconds=time.time() - t0))
with open(path, "a") as f:
    f.write(json.dumps(r) + "\n")
r["fss"] = T.fss(r)
T.summary({DELTA: r}, f"re-centred ({(time.time() - t0) / 3600:.2f} h)")
