"""Threshold sweeps behind Ch4.ipynb: 6-ring, Floquet (hexagon) and bias-tailored Floquet (HexagonMOD2) codes.

Each code's *structure* (check matrix, logical matrix, and which outcome of every fusion is its
X_aX_b outcome) comes from that code's walkthrough notebook: the notebook's own definition cells are
executed (stdout hidden) and its own builders are called. Structures are cached in ch4_data/structures/,
so each size is built once (the big sizes take a long time to build).

Everything after that is shared by the three codes, so they are run identically:

* Noise model: the notebooks' outcome bias. A fusion's X_aX_b outcome is flipped (or erased) with
  probability 2 (1 - delta) p and its Z_aZ_b outcome with 2 delta p. delta = 0.5 is the unbiased model.
* Measurement error: every outcome is one edge of the decoding graph. Flips are sampled directly
  (the noiseless circuit's checks and logicals are deterministic, so only the flips matter) and
  decoded with MWPM, each edge weighted log((1 - q)/q) for its own flip rate q. This is the matcher
  HexagonMOD2 §10 builds and the one the sixring/hexagon notebooks reweight into.
* Heralded erasure (p_meas = 0), ERASE_METHOD = "decoder" (default): the walkthroughs' §7 decoder. Each
  erased outcome is replaced by a random bit, and every shot is decoded with MWPM after setting its erased
  outcomes' edges to weight 0 (restored afterwards). ERASE_METHOD = "exact" instead averages sixring
  §10's exact failure probability 1 - 2^-k (k = independent logicals carried by cycles of erased edges),
  which is that decoder's failure rate in expectation, much faster and with less variance.
* Threshold at each delta: the notebooks' two-pass search (coarse grid at the two smallest sizes, then a
  fine grid around their crossing at every size), then sixring §8's global finite-size-scaling fit
  `fss_threshold` on the fine curves. The curves saturate at 1 - 2^-k_max, where k_max is the number of
  logicals the noisy outcomes can reach at that delta (4 of 6 for the 6-ring at delta = 1). The fit uses it.

Every sampled curve is saved to ch4_data/*.jsonl and reloaded on a re-run.
"""
import contextlib
import io
import json
import multiprocessing as mp
import os
import sys
import time
import types

import nbformat
import numpy as np
import pymatching
from scipy.sparse import csr_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "ch4_data")
STRUCT_DIR = os.path.join(DATA_DIR, "structures")

# (notebook, [(cell index, cut marker)]): a cell is executed up to the first line starting with the
# marker (whole cell if None). Only definition cells; their small demos run too (some later
# definitions use demo-built tables, e.g. the hexagon notebooks' NATIVE_OF_X).
NOTEBOOKS = {
    "sixring": ("sixring_fbqc_walkthrough.ipynb", [
        (2, None), (4, None), (5, None), (12, None), (15, None), (17, None), (18, None),
        (27, "for _L in"), (34, None), (81, None), (98, "# --- check against")]),
    "hexagon": ("Hexagon_fbqc_walkthrough.ipynb", [
        (1, None), (3, None), (14, None), (18, None), (19, None), (29, None), (31, None),
        (33, None), (35, None), (37, None), (41, None)]),
    "hexagonmod2": ("HexagonMOD2_fbqc_walkthrough.ipynb", [
        (1, None), (3, None), (10, None), (12, None), (14, None), (18, None), (20, None),
        (22, "probe = circ.copy()"), (24, None), (26, None), (28, None)]),
}
# names each notebook must define once loaded (fails loudly if the notebook's cells have moved)
REQUIRED = {
    "sixring": ["Net", "build", "check_rows", "logical_rows", "find_crossing", "fss_threshold",
                "fss_model", "erasure_fail_exact"],
    "hexagon": ["HexLattice", "Spacetime", "build", "hexagon_check_rows", "closed_form_logicals"],
    "hexagonmod2": ["HexLattice", "Spacetime", "build", "check_rows", "CHECK_SPEC", "build_logicals",
                    "internal_crossing_tables", "NATIVE_OF_X", "NATIVE_OF_Y"],
}
CODE_NAMES = {"sixring": "6-ring", "hexagon": "Floquet code", "hexagonmod2": "bias-tailored Floquet code"}

# Time extent of the two Floquet codes: n_cycles = TIME_MULT * x_max (4 Lx timesteps at 2). The walkthroughs'
# sections 6-13 use 1, but Hexagon §14b showed that at delta = 1 the time direction is then the shortest
# way round (Lx/2 flips vs 2Lx/3 in space) and the delta = 1 threshold does not converge; at 2, space
# sets the distance at every delta. Both codes' closed-form logicals stay deterministic and independent
# at 2 (checked at Lx = 6, 9, 12). The 6-ring uses the walkthrough's Lk = L.
TIME_MULT = 2

_ns = {}


def notebook(name):
    """The namespace left by running `name`'s definition cells (loaded once per session)."""
    if name in _ns:
        return _ns[name]
    path, cells = NOTEBOOKS[name]
    nb = nbformat.read(os.path.join(HERE, path), as_version=4)
    # a registered module, so anything the notebook pickles for a forked pool resolves by name
    mod = types.ModuleType(f"_ch4_nb_{name}")
    sys.modules[mod.__name__] = mod
    ns = mod.__dict__
    t0, cwd = time.time(), os.getcwd()
    os.chdir(HERE)       # the notebooks' relative paths are relative to Ch4_Code/
    try:
        for idx, cut in cells:
            src = nb.cells[idx].source
            if cut is not None:
                lines = src.split("\n")
                src = "\n".join(lines[:next(i for i, l in enumerate(lines) if l.startswith(cut))])
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(src, f"<{path} cell {idx}>", "exec"), ns)
    finally:
        os.chdir(cwd)
    missing = [n for n in REQUIRED[name] if n not in ns]
    if missing:
        raise RuntimeError(f"{path}: definitions {missing} not found -- have its cells moved? "
                           f"Update NOTEBOOKS['{name}'] in ch4_thresholds.py.")
    print(f"[loaded {path} definitions ({time.time() - t0:.0f}s)]", flush=True)
    _ns[name] = ns
    return ns


# --------------------------------------------------------------------------------------------
# structures
# --------------------------------------------------------------------------------------------

def _build_sixring(L):
    ns = notebook("sixring")
    n = ns["Net"](L)
    _, rec, nm = ns["build"](n, 0.0)
    ch = ns["check_rows"](n, rec, nm)
    lg = ns["logical_rows"](n, rec, nm)
    xx = [ixx for ixx, _ in rec.values()]         # sixring §2: a fusion's 1st record is X_aX_b
    return ch, lg, nm, xx


def _build_hexagon(Lx):
    ns = notebook("hexagon")
    x = Lx // 3
    net = ns["HexLattice"](x, x)
    st = ns["Spacetime"](net, n_cycles=TIME_MULT * x)
    _, rec, nm = ns["build"](st)
    ch, _ = ns["hexagon_check_rows"](st, rec, nm)
    lg = ns["closed_form_logicals"](net, st, rec, nm)
    xx = [ixx for ixx, _ in rec.values()]         # regular fusion: 1st record is X_aX_b
    return ch, lg, nm, xx


def _build_hexagonmod2(Lx):
    ns = notebook("hexagonmod2")
    x = Lx // 3
    net = ns["HexLattice"](x, x)
    st = ns["Spacetime"](net, n_cycles=TIME_MULT * x)
    assert ns["internal_crossing_tables"](net, 0)[0] == ns["NATIVE_OF_X"]
    assert ns["internal_crossing_tables"](net, 1)[0] == ns["NATIVE_OF_Y"]
    _, rec, nm = ns["build"](st)                   # §4 plain circuit (no H-fusions)
    ch, _ = ns["check_rows"](st, rec, nm, spec=ns["CHECK_SPEC"])
    lg = np.array(list(ns["build_logicals"](net, st, rec, nm).values()), np.uint8)
    xx = [ixx for ixx, _ in rec.values()]         # §10's xx_outcome_mask for the plain circuit
    return ch, lg, nm, xx


_BUILDERS = {"sixring": _build_sixring, "hexagon": _build_hexagon, "hexagonmod2": _build_hexagonmod2}
_structs = {}


def _tag(code, L):
    """File tag of one (code, size): the Floquet codes' time extent is part of it."""
    return f"L{L}" if code == "sixring" else f"L{L}_t{TIME_MULT}"


def check_size(code, L):
    if code == "sixring":
        assert L % 2 == 0 and L >= 6, f"6-ring needs an even L >= 6 (got {L})"
    else:
        assert L % 3 == 0 and L >= 6, f"{CODE_NAMES[code]} needs Lx a multiple of 3, >= 6 (got {L})"


def structure(code, L):
    """Decoding graph of one (code, size): every outcome is an edge (u, v) between two checks,
    carrying a bitmask of the logicals it is in. Built from the notebook once, then cached on disk."""
    key = (code, L, TIME_MULT)
    if key in _structs:
        return _structs[key]
    check_size(code, L)
    path = os.path.join(STRUCT_DIR, f"{code}_{_tag(code, L)}.npz")
    if os.path.exists(path):
        z = np.load(path)
        u, v, mask, is_xx = z["u"], z["v"], z["mask"], z["is_xx"]
        n_nodes, n_logs = int(z["n_nodes"]), int(z["n_logs"])
    else:
        t0 = time.time()
        ch, lg, nm, xx = _BUILDERS[code](L)
        ch, lg = np.asarray(ch, np.uint8), np.asarray(lg, np.uint8)
        r, c = np.nonzero(ch)
        o = np.lexsort((r, c))
        assert np.array_equal(c[o], np.repeat(np.arange(nm), 2)), \
            "every outcome should sit in exactly two checks"
        ends = r[o].reshape(nm, 2)
        u, v = ends[:, 0].astype(np.int64), ends[:, 1].astype(np.int64)
        mask = (lg.astype(np.int64) << np.arange(lg.shape[0])[:, None]).sum(axis=0)
        is_xx = np.zeros(nm, dtype=bool)
        is_xx[xx] = True
        assert is_xx.sum() == nm // 2
        n_nodes, n_logs = ch.shape[0], lg.shape[0]
        del ch, lg
        os.makedirs(STRUCT_DIR, exist_ok=True)
        np.savez_compressed(path, u=u, v=v, mask=mask, is_xx=is_xx, n_nodes=n_nodes, n_logs=n_logs)
        print(f"  [built {CODE_NAMES[code]} L={L}: {len(u)} outcomes, {n_nodes} checks "
              f"({time.time() - t0:.0f}s), saved {os.path.relpath(path, HERE)}]", flush=True)
    nm = len(u)
    cols = np.arange(nm)
    H = csr_matrix((np.ones(2 * nm, np.uint8), (np.r_[u, v], np.r_[cols, cols])), shape=(n_nodes, nm))
    lr, lc = np.nonzero((mask[None, :] >> np.arange(n_logs)[:, None]) & 1)
    Lg = csr_matrix((np.ones(len(lr), np.uint8), (lr, lc)), shape=(n_logs, nm))
    _structs[key] = S = dict(code=code, L=L, u=u, v=v, mask=mask, is_xx=is_xx, nmeas=nm,
                             n_nodes=n_nodes, n_logs=n_logs, H=H, Lg=Lg)
    return S


def rates(S, p, delta):
    """Per-outcome rate: 2 (1 - delta) p on X_aX_b outcomes, 2 delta p on Z_aZ_b outcomes."""
    return np.where(S["is_xx"], 2 * (1 - delta) * p, 2 * delta * p)


def k_max(S, delta):
    """Number of independent logicals the noisy outcomes can reach at this delta: the curves
    saturate at 1 - 2^-k_max (e.g. 4 of 6 for the 6-ring at delta = 1, sixring §9)."""
    G = dict(S, n_logs=S["n_logs"])
    reach = (rates(S, 0.1, delta) > 0)[None, :]
    return int(notebook("sixring")["erasure_fail_exact"](G, reach)[1][0])


# --------------------------------------------------------------------------------------------
# sampling (forked workers; the structure and matcher are inherited copy-on-write)
# --------------------------------------------------------------------------------------------

N_WORKERS = 4
W_NEVER = 40.0         # weight for an outcome that never flips (pymatching drops edges above its cap)
POOL_MIN_WORK = 5e7    # shots x outcomes below which one point runs in-process: forking a pool per point
                       # costs more than it saves for small sizes (and a lot more when the machine is swapping)
ERASE_METHOD = "decoder"   # "decoder": per-shot reweighted MWPM (§7); "exact": sixring §10's 1 - 2^-k
W_ERASE = float(np.log((1 - 1e-9) / 1e-9))   # uniform weight of unerased edges (§7's p_meas = 1e-9)
_state = {}


def _meas_task(args):
    seed, n = args
    S, q, m = _state["S"], _state["q"], _state["matcher"]
    rng = np.random.default_rng(seed)
    fails = 0
    for s0 in range(0, n, 500):
        f = (rng.random((min(500, n - s0), S["nmeas"]), dtype=np.float32) < q).astype(np.uint8)
        dets = (S["H"] @ f.T).T & 1
        obs = (S["Lg"] @ f.T).T & 1
        fails += int(np.any(m.decode_batch(dets) != obs, axis=1).sum())
    return fails


def _erase_task(args):
    seed, n = args
    S, q = _state["S"], _state["q"]
    rng = np.random.default_rng(seed)
    fail_exact = notebook("sixring")["erasure_fail_exact"]
    total = 0.0
    for s0 in range(0, n, 500):
        erased = rng.random((min(500, n - s0), S["nmeas"]), dtype=np.float32) < q
        total += float(fail_exact(S, erased)[0].sum())
    return total


def erasure_matcher(S):
    """One edge per outcome at uniform weight W_ERASE, carrying the logicals it is in (§7's matcher).
    Per shot, the erased outcomes' edges are set to weight 0 and restored after decoding."""
    if "erase_matcher" not in S:
        nm = S["nmeas"]
        pairs = np.minimum(S["u"], S["v"]) * S["n_nodes"] + np.maximum(S["u"], S["v"])
        assert len(np.unique(pairs)) == nm, "two outcomes share a pair of checks: no 1:1 outcome <-> edge"
        fids = [set(np.flatnonzero((int(m) >> np.arange(S["n_logs"])) & 1).tolist()) for m in S["mask"]]
        m = pymatching.Matching()
        for i in range(nm):
            m.add_edge(int(S["u"][i]), int(S["v"][i]), fault_ids=fids[i], weight=W_ERASE)
        assert m.num_detectors == S["n_nodes"] and m.num_edges == nm
        S["erase_matcher"], S["fault_ids"] = m, fids
    return S["erase_matcher"]


def _erase_decode_task(args):
    seed, n = args
    S, q = _state["S"], _state["q"]
    m, fids = erasure_matcher(S), S["fault_ids"]
    u, v = S["u"].tolist(), S["v"].tolist()
    rng = np.random.default_rng(seed)
    fails = 0
    for s0 in range(0, n, 500):
        b = min(500, n - s0)
        erased = rng.random((b, S["nmeas"]), dtype=np.float32) < q
        # an erased outcome is replaced by a random bit: wrong with probability 1/2
        f = (erased & (rng.random(erased.shape, dtype=np.float32) < 0.5)).astype(np.uint8)
        dets = np.ascontiguousarray((S["H"] @ f.T).T & 1)
        obs = (S["Lg"] @ f.T).T & 1
        for s in range(b):
            idx = np.flatnonzero(erased[s]).tolist()
            for i in idx:
                m.add_edge(u[i], v[i], fault_ids=fids[i], weight=0.0, merge_strategy="replace")
            pred = m.decode(dets[s])
            for i in idx:
                m.add_edge(u[i], v[i], fault_ids=fids[i], weight=W_ERASE, merge_strategy="replace")
            fails += bool(np.any(pred != obs[s]))
    return fails


def failure_rate(code, L, noise, p, delta, shots, seed=2026, n_workers=None):
    """Logical failure rate (any of the 6 logicals) at one (p, delta)."""
    S = structure(code, L)
    q = rates(S, p, delta)
    assert q.max() < 0.5 or noise == "erase", "flip rate >= 1/2: lower p"
    _state.update(S=S, q=q.astype(np.float32))
    if noise == "meas":
        w = np.where(q > 0, np.log((1 - q) / np.where(q > 0, q, 1.0)), W_NEVER)
        _state["matcher"] = pymatching.Matching.from_check_matrix(S["H"], weights=w, faults_matrix=S["Lg"])
        task = _meas_task
    elif ERASE_METHOD == "decoder":
        erasure_matcher(S)               # built before forking, so every worker inherits it
        task = _erase_decode_task
    else:
        task = _erase_task
    work = shots * S["nmeas"] * (30 if task is _erase_decode_task else 1)    # per-shot decoding is ~30x dearer
    n_workers = n_workers or N_WORKERS
    n_tasks = max(1, min(4 * n_workers, shots // 250))
    sizes = np.diff(np.linspace(0, shots, n_tasks + 1).astype(int))
    ss = np.random.SeedSequence([seed, sum(map(ord, code)), L, int(noise == "meas"),
                                 int(round(p * 1e7)), int(round(delta * 1e4))])
    tasks = list(zip(ss.spawn(n_tasks), sizes.tolist()))
    if n_workers > 1 and n_tasks > 1 and work >= POOL_MIN_WORK:
        with mp.get_context("fork").Pool(n_workers) as pool:
            out = pool.map(task, tasks)
    else:
        out = [task(t) for t in tasks]
    return float(sum(out)) / shots


def sweep(code, L, noise, delta, ps, shots):
    return np.array([failure_rate(code, L, noise, p, delta, shots) for p in ps])


# --------------------------------------------------------------------------------------------
# threshold vs delta
# --------------------------------------------------------------------------------------------

COARSE_PS = {"meas": np.round(np.geomspace(0.003, 0.08, 15), 6),
             "erase": np.round(np.geomspace(0.04, 0.35, 15), 6)}
FINE_SPAN = {"meas": (0.75, 1.25, 11), "erase": (0.8, 1.2, 11)}     # centre x linspace(*span)


def _settings(coarse_shots, coarse_ps, fine_span):
    return dict(coarse_shots=int(coarse_shots), coarse_ps=[float(x) for x in coarse_ps],
                fine_span=list(fine_span))


def two_pass(code, noise, delta, Ls, shots, coarse_shots, coarse_ps, fine_span):
    """Coarse grid at the two smallest sizes -> their crossing -> fine grid around it at every size.
    If the two smallest sizes do not cross on the coarse grid, the next pair is tried."""
    find_crossing = notebook("sixring")["find_crossing"]
    t0 = time.time()
    coarse, centre = {}, None
    for a, b in zip(Ls[:-1], Ls[1:]):
        for L in (a, b):
            if L not in coarse:
                coarse[L] = sweep(code, L, noise, delta, coarse_ps, coarse_shots)
        centre = find_crossing(coarse_ps, coarse[a], coarse[b])
        if centre is not None:
            break
    r = dict(delta=float(delta), Ls=list(Ls), shots=int(shots), centre=centre,
             coarse={str(L): c.tolist() for L, c in coarse.items()},
             k_max=[k_max(structure(code, L), delta) for L in Ls], ps=None, curves=None,
             crossings=[None] * (len(Ls) - 1), **_settings(coarse_shots, coarse_ps, fine_span))
    if centre is not None:
        ps = np.round(centre * np.linspace(*fine_span), 6)
        curves = [sweep(code, L, noise, delta, ps, shots) for L in Ls]
        r.update(ps=ps.tolist(), curves=[c.tolist() for c in curves],
                 crossings=[find_crossing(ps, curves[i], curves[i + 1]) for i in range(len(Ls) - 1)])
    r["seconds"] = time.time() - t0
    return r


def p_max(r):
    """Saturation value of the failure curves, 1 - 2^-k_max. If the sizes disagree on k_max
    (seen at small odd Lx), the largest size's value is used."""
    return 1 - 2.0 ** -r["k_max"][-1]


def fss(r):
    """Sixring §8's global FSS fit to one delta's fine curves. None if there are none or it fails."""
    if r["curves"] is None:
        return None
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            return notebook("sixring")["fss_threshold"](
                {L: (r["ps"], c) for L, c in zip(r["Ls"], r["curves"])}, r["shots"],
                p_max=p_max(r), plot=False)
        except (RuntimeError, ValueError):
            return None


def threshold_vs_delta(code, noise, Ls, deltas, shots, coarse_shots=2000, coarse_ps=None, fine_span=None):
    """{delta: result} for one code and noise. Each result holds the coarse and fine curves, the
    pairwise crossings and, under 'fss', the global fit (p_c, p_c_err_scaled, popt, ...).
    Deltas already in ch4_data/ with the same sizes, shots and grids are reloaded, not resampled."""
    Ls = sorted(Ls)
    for L in Ls:
        check_size(code, L)
    coarse_ps = COARSE_PS[noise] if coarse_ps is None else np.asarray(coarse_ps)
    fine_span = FINE_SPAN[noise] if fine_span is None else fine_span
    want = _settings(coarse_shots, coarse_ps, fine_span)
    os.makedirs(DATA_DIR, exist_ok=True)
    tag = "L" + "-".join(map(str, Ls)) + ("" if code == "sixring" else f"_t{TIME_MULT}") \
        + (f"_{ERASE_METHOD}" if noise == "erase" else "")
    path = os.path.join(DATA_DIR, f"{code}_{noise}_{tag}_shots{shots}.jsonl")
    results = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if all(r.get(k) == v for k, v in want.items()):
                    results[r["delta"]] = r
    todo = [float(d) for d in deltas if float(d) not in results]
    print(f"{CODE_NAMES[code]}, {noise}, L = {Ls}, {shots} shots: "
          f"{len(deltas) - len(todo)} delta(s) reloaded, {len(todo)} to sample", flush=True)
    for d in todo:
        r = two_pass(code, noise, d, Ls, shots, coarse_shots, coarse_ps, fine_span)
        with open(path, "a") as f:
            f.write(json.dumps(r) + "\n")
        results[d] = r
        cr = ", ".join("--" if x is None else f"{100 * x:.3f}%" for x in r["crossings"])
        print(f"  delta = {d:.3f}: crossings {cr}  ({r['seconds']:.0f}s)", flush=True)
    out = {}
    for d in sorted(float(x) for x in deltas):
        out[d] = dict(results[d], fss=fss(results[d]))
    return out


def threshold(r):
    """(p_th, error) for one delta: the FSS p_c with its chi2-scaled error, or the mean of the
    pairwise crossings (error = half their spread) if the fit is unavailable."""
    if r["fss"] is not None:
        return r["fss"]["p_c"], r["fss"]["p_c_err_scaled"]
    xs = [x for x in r["crossings"] if x is not None]
    if not xs:
        return None, None
    return float(np.mean(xs)), (max(xs) - min(xs)) / 2


def fit_curve(r, L, ps):
    """The global FSS fit evaluated at size L, for drawing through one curve's points."""
    ps = np.asarray(ps, dtype=float)
    return notebook("sixring")["fss_model"](np.vstack([ps, np.full_like(ps, L)]), *r["fss"]["popt"],
                                            p_max=p_max(r))


def summary(res, title=""):
    """One line per delta: pairwise crossings, FSS p_c (chi2-scaled error), nu, chi2/dof."""
    Ls = next(iter(res.values()))["Ls"]
    pairs = [f"{a}x{b}" for a, b in zip(Ls[:-1], Ls[1:])]
    print(title)
    print(f"{'delta':>6} | " + " ".join(f"{p:>8}" for p in pairs)
          + f" | {'p_th':>8} {'+-':>7} {'nu':>5} {'chi2/dof':>8}")
    for d, r in res.items():
        cr = " ".join(f"{'--' if x is None else f'{100 * x:.3f}%':>8}" for x in r["crossings"])
        p, e = threshold(r)
        f = r["fss"]
        tail = (f"{100 * p:>7.3f}% {100 * e:>6.3f}% " if p is not None else f"{'--':>8} {'':>7} ") + \
               (f"{f['nu']:>5.2f} {f['chi2_dof']:>8.2f}" if f else "  (no FSS fit: crossing mean)")
        print(f"{d:>6.3f} | {cr} | {tail}")
