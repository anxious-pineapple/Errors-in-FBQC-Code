"""Hexagon §14c: the Lx = 18 x 21 p_meas crossing vs δ, both sizes at the SAME n_cycles (8, 14, 28).

δ biases the fusion outcomes exactly as in the notebook's §11 (X_aX_b flipped at 2 (1 - δ) p, Z_aZ_b at
2 δ p; regular fusion; bias-aware matching weights). δ in steps of 1/16. Instead of a two-pass search, every
(n_cycles, Lx, δ) curve is taken on one 9-point p grid, 0.8x-1.2x a centre interpolated from §14b's
crossings (hexagon_meas_threshold_vs_delta_time2x.csv); a δ whose curves don't cross there gets an
extension grid on the side the curves point to.

Two changes from the notebook, needed to run both sizes at one n_cycles:

* Sparse structure. Checks are kept as index lists and the matcher is built straight from them (one edge
  per outcome, as the notebook's build_outcome_matching asserts), not from Stim's DEM. --validate checks this
  gives exactly the notebook's checks and matcher.
* Multi-pass marching logicals. Vertical/Horizontal Z march one column per 2 timesteps, so one pass only
  closes when n_cycles is a multiple of x_max. Otherwise the march is continued for m passes until it
  returns to its start (m = x_max / gcd(n_cycles, x_max)). With m = 1 it is the notebook's marching_row.
  --validate checks at small sizes with m = 3, 5, 7 that all six rows are deterministic (has_flow), are
  independent of the checks, and with the checks span every deterministic parity. With m EVEN the rows are
  still deterministic but span only 4 of the 6 logical dimensions, so such (Lx, n_cycles) are refused: Lx = 18
  needs even n_cycles.

Outputs (in bias_threshold/):  hexagon_meas_fixed_cycles_curves.jsonl  (every curve; re-runs skip done ones)
                               hexagon_meas_fixed_cycles_18x21.csv      (crossings)
Usage (from Ch4_Code/):  python bias_threshold/fixed_cycles_delta_sweep.py [--validate]
"""
import csv
import json
import math
import os
import sys
import time

import numpy as np
import pymatching

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dense_delta_sweep as D
from long_time_delta_sweep import fast_point_colour_edge

N_CYCLES = [8, 14, 28]
SIZES = [18, 21]
DELTAS = np.round(np.linspace(0, 1, 17), 4)
SPAN = (0.8, 1.2, 9)
N_WORKERS = 4
CURVES = os.path.join(HERE, "hexagon_meas_fixed_cycles_curves.jsonl")
OUT_CSV = os.path.join(HERE, "hexagon_meas_fixed_cycles_18x21.csv")
PRIOR = os.path.join(HERE, "hexagon_meas_threshold_vs_delta_time2x.csv")


# ---------------------------------------------------------------- structure
def marching_row_multi(ns, net, st, records, nmeas, axis, start, t0, kind_own, kind_ext, direction=-1):
    """The notebook's marching_row, continued for m passes round time until the march closes."""
    length = net.Lx if axis == 0 else net.Ly
    m = length // math.gcd(3 * st.n_cycles, length)
    native_map = ns["NATIVE_OF_X"] if axis == 0 else ns["NATIVE_OF_Y"]
    col_points = {}
    for p in net.points:
        col_points.setdefault(p[axis], []).append(p)
    v = np.zeros(nmeas, dtype=np.uint8)
    for k in range(m * st.total_t):
        t = (t0 + k) % st.total_t
        colour, native = ns["STEP_SCHEDULE"][t % 6]
        pos = (start + direction * (k // 2)) % length
        is_own = colour == native_map[pos % 3]
        seen = set()
        for p in col_points.get(pos, []):
            edge = ns["point_colour_edge"](net, p, colour)
            if is_own:
                key = frozenset(edge)
                if key in seen:
                    continue
                seen.add(key)
            rxx, rzz = ns["find_record"](records, t, colour, native, *edge)
            v[rxx if (kind_own if is_own else kind_ext) == "XX" else rzz] ^= 1
    return v


def logicals(ns, net, st, rec, nm):
    """closed_form_logicals with multi-pass marching rows (identical to the notebook's when m = 1)."""
    return np.array([
        ns["timelike_row"](net, st, rec, nm, c0=0, steps=[1, 2, 3], mode="anti"),
        ns["timelike_row"](net, st, rec, nm, c0=1, steps=[4, 5, 6], mode="native"),
        marching_row_multi(ns, net, st, rec, nm, axis=0, start=3, t0=0, kind_own="XX", kind_ext="ZZ"),
        marching_row_multi(ns, net, st, rec, nm, axis=1, start=2, t0=0, kind_own="XX", kind_ext="ZZ"),
        ns["build_stationary"](net, st, rec, nm, axis=0, p0=0, p1=1),
        ns["build_stationary"](net, st, rec, nm, axis=1, p0=2, p1=3)], dtype=np.uint8)


def check_index_lists(ns, st, records):
    """hexagon_check_rows as index lists (each index appears once: the notebook XORs, so a repeat would cancel)."""
    net, out = st.net, []
    for (hex_colour, centre) in net.hexagons:
        by_colour = ns["hexagon_boundary_by_colour"](net, hex_colour, centre)
        for xz in ("X", "Z"):
            for c in range(st.n_cycles):
                idx = set()
                for (c_off, step) in ns["DETECTOR_PATTERNS"][(hex_colour, xz)]:
                    colour, native = ns["STEP_SCHEDULE"][step - 1]
                    kind = native if xz == "Z" else ("ZZ" if native == "XX" else "XX")
                    t = (6 * (c + c_off) + (step - 1)) % st.total_t
                    for (p, r) in by_colour[colour]:
                        rxx, rzz = ns["find_record"](records, t, colour, native, p, r)
                        idx ^= {rxx if kind == "XX" else rzz}
                out.append(np.array(sorted(idx), dtype=np.int64))
    return out


def padded(idx_lists, pad):
    w = max(len(i) for i in idx_lists)
    A = np.full((len(idx_lists), w), pad, dtype=np.int64)
    for r, i in enumerate(idx_lists):
        A[r, :len(i)] = i
    return A


def parities(block, chk_pad, log_idx):
    """(dets, obs) for a block of shots: XOR over each row's indices, 8 shots per byte."""
    packed = np.packbits(block, axis=0)
    packed = np.concatenate([packed, np.zeros((packed.shape[0], 1), np.uint8)], axis=1)   # pad column = 0
    dets = np.bitwise_xor.reduce(packed[:, chk_pad], axis=2)
    obs = np.stack([np.bitwise_xor.reduce(packed[:, i], axis=1) for i in log_idx], axis=1)
    n = block.shape[0]
    return np.unpackbits(dets, axis=0, count=n), np.unpackbits(obs, axis=0, count=n)


def structure(ns, x_max, n_cycles, shots):
    t0 = time.time()
    assert (x_max // math.gcd(n_cycles, x_max)) % 2 == 1, "even number of marching passes: 2 logicals missing"
    net = ns["HexLattice"](x_max, x_max)
    st = ns["Spacetime"](net, n_cycles=n_cycles)
    circ, rec, nm = ns["build"](st, 0.0)
    chk = check_index_lists(ns, st, rec)
    lg = logicals(ns, net, st, rec, nm)
    log_idx = [np.flatnonzero(r) for r in lg]
    # outcome -> its two checks -> one matching edge, carrying the logicals it is in
    owners = [[] for _ in range(nm)]
    for r, idx in enumerate(chk):
        for i in idx:
            owners[i].append(r)
    assert all(len(o) == 2 for o in owners), "every outcome should be in exactly two checks"
    in_log = [set() for _ in range(nm)]
    for k, idx in enumerate(log_idx):
        for i in idx:
            in_log[i].add(k)
    matcher = pymatching.Matching()
    outcome_edge = {}
    for i in range(nm):
        u, v = owners[i]
        matcher.add_edge(u, v, fault_ids=in_log[i], weight=1.0)     # a repeated (u, v) pair raises
        outcome_edge[i] = (u, v, frozenset(in_log[i]))
    is_xx = np.zeros(nm, dtype=bool)
    is_xx[[ixx for ixx, _ in rec.values()]] = True                  # X_aX_b = 1st record (regular fusion)
    sampler = circ.compile_sampler(seed=ns["SEED_BIAS"], skip_reference_sample=True)
    chk_pad = padded(chk, nm)
    d0, o0 = parities(sampler.sample(64).astype(np.uint8), chk_pad, log_idx)
    assert not d0.any() and not o0.any(), "a check or logical is not deterministic"
    raw = sampler.sample(shots).view(np.uint8)                       # bool -> 0/1 bytes, no copy
    print(f"  [Lx={3 * x_max} n_cycles={n_cycles}: outcomes={nm}, checks={len(chk)}, "
          f"{matcher.num_edges} edges, deterministic on 64 shots ({time.time() - t0:.0f}s)]", flush=True)
    return dict(matcher=matcher, outcome_edge=outcome_edge, is_xx=is_xx, raw=raw, chk_pad=chk_pad,
                log_idx=log_idx, nmeas=nm, n_checks=len(chk))


def meas_curve(ns, S, x_max, n_cycles, delta, ps, block=2000):
    """Logical failure rate (any of 6) vs p_meas at fixed δ, bias-aware weights, as §13's bias_meas_p_sweep."""
    rates = []
    for p in ps:
        q_xx, q_zz = ns["slot_split"](p, delta)
        q = np.where(S["is_xx"], q_xx, q_zz).astype(np.float32)
        rng = np.random.default_rng((ns["SEED_BIAS"], x_max, n_cycles, int(round(p * 1e6)),
                                     int(round(delta * 1e4)), 13))
        shots = S["raw"].shape[0]
        dets = np.empty((shots, S["n_checks"]), np.uint8)
        obs = np.empty((shots, len(S["log_idx"])), np.uint8)
        for s0 in range(0, shots, block):
            blk = S["raw"][s0:s0 + block] ^ (rng.random((min(block, shots - s0), S["nmeas"]),
                                                        dtype=np.float32) < q)
            dets[s0:s0 + block], obs[s0:s0 + block] = parities(blk.view(np.uint8), S["chk_pad"], S["log_idx"])
        ns["reweight_matching"](S, q_xx, q_zz, 0.0)
        pred = ns["decode_batch_parallel"](S["matcher"], dets, n_workers=N_WORKERS)
        rates.append(float(np.any(pred != obs, axis=1).mean()))
    return rates


# ---------------------------------------------------------------- bookkeeping
def load_curves():
    """{(n_cycles, Lx, δ): {p: rate}}"""
    out = {}
    if os.path.exists(CURVES):
        with open(CURVES) as f:
            for line in f:
                e = json.loads(line)
                out.setdefault((e["n_cycles"], e["Lx"], e["delta"]), {}).update(zip(e["ps"], e["rates"]))
    return out


def crossing(ns, curves, nc, d):
    a, b = curves.get((nc, 18, d), {}), curves.get((nc, 21, d), {})
    ps = sorted(set(a) & set(b))
    return ns["find_crossing"](ps, [a[p] for p in ps], [b[p] for p in ps]) if ps else None


def prior_centre(d):
    rows = [r for r in csv.DictReader(open(PRIOR))]
    ds = np.array([float(r["delta"]) for r in rows])
    cs = np.array([np.mean([float(r["cross_12x18"]), float(r["cross_18x24"])]) for r in rows])
    return float(np.interp(d, ds, cs))


def grids(ns, curves, nc):
    """{δ: p grid still to run}: the base grid, then an extension on the side the curves point to."""
    todo = {}
    for d in map(float, DELTAS):
        base = list(np.round(prior_centre(d) * np.linspace(*SPAN), 6))
        have = curves.get((nc, 18, d), {})
        if not all(p in curves.get((nc, L, d), {}) for p in base for L in SIZES):
            todo[d] = base
        elif crossing(ns, curves, nc, d) is None:
            ps = sorted(set(have) & set(curves.get((nc, 21, d), {})))
            below = curves[(nc, 21, d)][ps[-1]] < have[ps[-1]]   # bigger code still better at the top end
            todo[d] = list(np.round(ps[-1] * np.array([1.1, 1.2, 1.3, 1.45, 1.6]), 6) if below
                           else np.round(ps[0] * np.array([0.9, 0.8, 0.7, 0.6, 0.5]), 6))
    return todo


def write_csv(ns, curves):
    with open(OUT_CSV, "w") as f:
        f.write("n_cycles,delta,cross_18x21\n")
        for nc in N_CYCLES:
            for d in map(float, DELTAS):
                x = crossing(ns, curves, nc, d)
                f.write(f"{nc},{d},{'' if x is None else f'{x:.6g}'}\n")


# ---------------------------------------------------------------- checks
def validate(ns):
    """Sparse structure == notebook's at a commensurate size; multi-pass logicals sound where m is odd > 1."""
    net = ns["HexLattice"](4, 4)
    st = ns["Spacetime"](net, n_cycles=8)
    _, rec, nm = ns["build"](st)
    dense, _ = ns["hexagon_check_rows"](st, rec, nm)
    assert [list(np.flatnonzero(r)) for r in dense] == [list(i) for i in check_index_lists(ns, st, rec)]
    lg_nb = ns["closed_form_logicals"](net, st, rec, nm)
    assert np.array_equal(lg_nb, logicals(ns, net, st, rec, nm))
    print("  Lx=12, n_cycles=8: sparse checks and logicals == notebook's", flush=True)
    S = structure(ns, 4, 8, 2000)
    m_nb, _, _ = ns["build_outcome_matching"](st, dense, lg_nb, 0.010)
    rng = np.random.default_rng(5)
    blk = S["raw"] ^ (rng.random(S["raw"].shape) < 0.01).astype(np.uint8)
    dets, _ = parities(blk, S["chk_pad"], S["log_idx"])
    assert np.array_equal(dets, ns["rows_to_parities_packed"](blk, dense))
    edges = lambda m: sorted((min(u, v), max(u, v), tuple(sorted(d.get("fault_ids", ())))) for u, v, d in m.edges())
    assert edges(m_nb) == edges(S["matcher"]), "direct matcher should have exactly the DEM matcher's edges"
    w_nb, w_me = m_nb.edges()[0][2]["weight"], S["matcher"].edges()[0][2]["weight"]
    n_pred = n_w = 0
    for s in range(dets.shape[0]):                     # uniform weights: predictions may differ only by ties
        a, wa = m_nb.decode(dets[s], return_weight=True)
        b, wb = S["matcher"].decode(dets[s], return_weight=True)
        n_pred += not np.array_equal(a, b)
        n_w += not np.isclose(wa / w_nb, wb / w_me)
    assert n_w == 0
    print(f"  Lx=12, n_cycles=8: direct matcher has the DEM matcher's edges; on 2000 noisy shots the matching "
          f"weight always agrees, predictions differ (ties) on {n_pred}", flush=True)

    for x_max, nc in ((3, 2), (5, 3), (7, 3)):          # m = 3, 5, 7
        net = ns["HexLattice"](x_max, x_max)
        st = ns["Spacetime"](net, n_cycles=nc)
        circ, rec, nm = ns["build"](st)
        ch, _ = ns["hexagon_check_rows"](st, rec, nm)
        lg = logicals(ns, net, st, rec, nm)
        tgt = lambda v: " xor ".join(f"rec[{int(j) - nm}]" for j in np.flatnonzero(v))
        flows = all(circ.has_flow(ns["stim"].Flow(f"1 -> {tgt(v)}")) for v in lg)
        rc = ns["rank"](ch)
        r_all = ns["rank"](np.concatenate([ch, lg]))
        n_det = ns["deterministic_parities"](circ, nm).shape[0] if nm <= 3000 else None
        m = 3 * x_max // math.gcd(3 * nc, 3 * x_max)
        print(f"  Lx={3 * x_max}, n_cycles={nc} (m={m}): has_flow all 6: {flows}; rank checks {rc}, "
              f"+ logicals {r_all}; deterministic parities {n_det}", flush=True)
        assert flows and r_all == rc + 6 and n_det in (None, r_all)
    print("validate: OK", flush=True)


def main():
    os.chdir(os.path.dirname(HERE))
    ns = D.load_notebook("hexagon")
    ns["point_colour_edge"] = fast_point_colour_edge(ns)
    if "--validate" in sys.argv:
        validate(ns)
        return
    t_all = time.time()
    for nc in N_CYCLES:
        for _ in range(3):                                   # base grid, then up to two extensions
            curves = load_curves()
            todo = grids(ns, curves, nc)
            if not todo:
                break
            for L in SIZES:
                S = structure(ns, L // 3, nc, ns["SHOTS_BIAS_MEAS"])
                for d, ps in todo.items():
                    ps = [p for p in ps if p not in curves.get((nc, L, d), {})]
                    if not ps:
                        continue
                    t0 = time.time()
                    rates = meas_curve(ns, S, L // 3, nc, d, ps)
                    with open(CURVES, "a") as f:
                        f.write(json.dumps(dict(n_cycles=nc, Lx=L, delta=d, ps=ps, rates=rates,
                                                shots=int(S["raw"].shape[0]))) + "\n")
                    print(f"n_cycles={nc} Lx={L} δ={d:.4f}: {len(ps)} pts ({time.time() - t0:.0f}s, "
                          f"total {(time.time() - t_all) / 3600:.2f} h)", flush=True)
                del S
                ns["_reweight_state"].clear()
            write_csv(ns, load_curves())
        curves = load_curves()
        print(f"n_cycles={nc} done: " + "  ".join(
            f"{d:.3f}:{'--' if (x := crossing(ns, curves, nc, float(d))) is None else f'{x * 100:.3f}%'}"
            for d in DELTAS), flush=True)
    write_csv(ns, load_curves())
    print("done", flush=True)


if __name__ == "__main__":
    main()
