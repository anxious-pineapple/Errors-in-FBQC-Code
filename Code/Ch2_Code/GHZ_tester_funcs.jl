# Helpers for GHZ_tester.ipynb: other ways to contract the GHZ cylinder than ghz_grid_measure's column sweep.
# Nothing here changes MPOFuncs; every function takes (tops, pairs, gsites, nq) as returned by ghz_grid_herald.
#
#   ghz_network            the tensors of Tr(O P ρ), in the order ghz_grid_measure absorbs them
#   network_order          a contraction tree from OMEinsumContractionOrders (greedy or TreeSA), using only dims
#   contract_tree          contract ITensors along such a tree
#   ghz_measure_tree       Tr(O P ρ) along a tree (the tree can be reused for every Pauli string)
#   sweep_cost             (flops, peak) of ghz_grid_measure's order, for comparison with network_order
#   boundary_after         the exact column-sweep boundary (ghz_grid_measure's val) after mode m
#   ring_spectra           singular values of a boundary across every cut of its ring of legs
#   ghz_measure_bmps       Tr(O P ρ) with the boundary kept as a truncated MPS (boundary MPS)
#   ghz_measure_bmps_w     the same with the herald / operator transitions reweighted (use this one: at large n
#                          the plain version's relative cutoff can truncate the heralded part away)
#   ghz_results_with       ghz_grid_results with any measure function (same keys)
#   ghz_results_sym        the same, measuring once per orbit of the ring's cyclic shift

using MPOFuncs, ITensors, ITensorMPS, LinearAlgebra
import Random
using OMEinsumContractionOrders
const OECO = OMEinsumContractionOrders

# ---------------------------------------------------------------------------------------------------------------
# The network

# Tensors of Tr(O P ρ) (O = nothing: Tr(P ρ)), exactly those ghz_grid_measure multiplies into val, in its order.
# names[k] says which grid tensor ts[k] is: "S3@5" = signal rail 3 at mode 5, "O1@5" its qubit's operator,
# "P1@5" = ancilla pair 1.
function ghz_network(tops, pairs, gsites, nq, op_cols=nothing)
    ts = ITensor[]; names = String[]
    for m in 1:size(tops, 2), q in 1:nq
        for (k, r) in enumerate((2q - 1, 2q))
            push!(ts, isnothing(op_cols) ? tops[r, m] * delta(gsites[r, m], gsites[r, m]') : tops[r, m])
            push!(names, "S$r@$m")
            if !isnothing(op_cols) && k == 1
                push!(ts, swapprime(op_cols[m][q], 0 => 1)); push!(names, "O$q@$m")
            end
        end
        push!(ts, pairs[q, m]); push!(names, "P$q@$m")
    end
    return ts, names
end

# ---------------------------------------------------------------------------------------------------------------
# Contraction order from the dimensions only

idxlabel(i::Index) = string(id(i)) * "_" * string(plev(i))

# A contraction tree for the network ts (only the index dims are used). alg = :greedy or :treesa.
# Returns (tree, flops, peak), peak = the largest intermediate tensor in numbers.
function network_order(ts; alg=:treesa, ntrials=3, niters=50, seed=1)
    ixs = [[idxlabel(i) for i in inds(t)] for t in ts]
    sd = Dict(idxlabel(i) => dim(i) for t in ts for i in inds(t))
    code = OECO.EinCode(ixs, String[])
    opt = alg == :greedy ? GreedyMethod() : TreeSA(ntrials=ntrials, niters=niters)
    Random.seed!(seed)
    tree = optimize_code(code, sd, opt)
    cc = contraction_complexity(tree, sd)
    return tree, 2.0^cc.tc, 2.0^cc.sc
end

# Cost of contracting ts one tensor at a time in the given order into a running tensor (what ghz_grid_measure
# does with val): (flops, peak), peak = the largest running tensor in numbers. Only the index dims are used.
function sweep_cost(ts, order=eachindex(ts))
    cur = Index[]; flops = 0.0; peak = 1.0
    for k in order
        t = collect(inds(ts[k]))
        flops += prod(Float64.(dim.(union(cur, t))); init=1.0)
        cur = symdiff(cur, t)
        peak = max(peak, prod(Float64.(dim.(cur)); init=1.0))
    end
    return flops, peak
end

# Contract ITensors along a NestedEinsum tree: leaves are positions in ts.
contract_tree(ts, tree::OECO.NestedEinsum) =
    tree.tensorindex != -1 ? ts[tree.tensorindex] : foldl(*, (contract_tree(ts, a) for a in tree.args))

# Tr(O P ρ) along a tree. The tree depends only on which tensors share which bonds and their dims, which are the
# same for every Pauli string of the same length, so one tree (from network_order on any of them) serves all.
function ghz_measure_tree(tops, pairs, gsites, nq, op_cols, tree)
    ts, _ = ghz_network(tops, pairs, gsites, nq, op_cols)
    return scalar(contract_tree(ts, tree))
end

# ---------------------------------------------------------------------------------------------------------------
# The exact boundary and its spectrum

# ghz_grid_measure's val after modes 1..m (an ITensor whose legs are the bonds from mode m to m+1).
function boundary_after(tops, pairs, gsites, nq, op_cols, m_end)
    val = ITensor(1.0)
    for m in 1:m_end
        sig(r) = isnothing(op_cols) ? tops[r, m] * delta(gsites[r, m], gsites[r, m]') : tops[r, m]
        for q in 1:nq
            val *= sig(2q - 1)
            isnothing(op_cols) || (val *= swapprime(op_cols[m][q], 0 => 1))
            val *= sig(2q)
            val *= pairs[q, m]
        end
    end
    return val
end

# The legs of a boundary in ring order: for each qubit q, its two photon links, its operator link (if any), its
# herald counter. Found by tags, so it works for any boundary_after output.
function ring_legs(val, nq)
    legs = Index[]
    is = collect(inds(val))
    pick(f) = (k = findfirst(f, is); k === nothing ? nothing : is[k])
    for q in 1:nq
        for r in (2q - 1, 2q)
            push!(legs, pick(i -> hastags(i, "Link") && hastags(i, "r=$r")))
        end
        o = pick(i -> hastags(i, "op") && hastags(i, "q=$q")); o === nothing || push!(legs, o)
        push!(legs, pick(i -> hastags(i, "herald") && hastags(i, "r=$(2nq + 2q)")))
    end
    length(legs) == length(is) || error("ring_legs: found $(length(legs)) of $(length(is)) legs")
    return legs
end

# Singular values of the boundary across the cut between legs[1:k] and legs[k+1:end], for k = 1..L-1 (the cuts an
# open MPS along the ring would have). Normalised so that the largest is 1.
function ring_spectra(val, nq)
    legs = ring_legs(val, nq)
    out = Vector{Vector{Float64}}()
    for k in 1:length(legs)-1
        _, S, _ = svd(val, legs[1:k])
        s = diag(array(S)); push!(out, s ./ s[1])
    end
    return out, legs
end

# The smallest bond dimension that keeps the discarded weight Σ_{k>χ} σ_k² / Σ σ_k² below tol on a cut.
chi_needed(s, tol) = (w = cumsum(reverse(s .^ 2)) ./ sum(s .^ 2); count(>(tol), reverse(w)) |> x -> max(x, 1))

# ---------------------------------------------------------------------------------------------------------------
# Boundary MPS

# Group one mode's tensors into ring blocks: for qubit q, block Q_q = S(2q-1) [* O_q] * S(2q) and block P_q.
# Ring order Q1 P1 Q2 P2 ... Qn Pn, and Pn closes back on Q1.
function mode_blocks(tops, pairs, gsites, nq, op_cols, m)
    sig(r) = isnothing(op_cols) ? tops[r, m] * delta(gsites[r, m], gsites[r, m]') : tops[r, m]
    blocks = ITensor[]
    for q in 1:nq
        Q = sig(2q - 1)
        isnothing(op_cols) || (Q *= swapprime(op_cols[m][q], 0 => 1))
        Q *= sig(2q)
        push!(blocks, Q, pairs[q, m])
    end
    return blocks
end

# Tr(O P ρ) with the boundary between modes kept as an open MPS of 2n sites around the ring (one site per block,
# its site index = that block's legs to the next mode, combined). After each mode it is compressed by
# ITensorMPS.truncate! to maxdim χ / cutoff. Returns (value, largest bond dimension used).
#
# Absorbing mode m: site k of the boundary is contracted with block k (summing the legs between the modes). The
# ring bonds between neighbouring blocks become extra MPS bonds, and the ring-closing bond (Pn - Q1) is carried
# through every site with a delta so that the chain stays open. The bonds are then combined and the MPS
# compressed.
function ghz_measure_bmps(tops, pairs, gsites, nq, op_cols; maxdim=64, cutoff=1e-12, verbose=false)
    M = size(tops, 2); L = 2nq
    B = nothing                      # Vector{ITensor}, open MPS; B[k] has the legs of block k towards mode m+1
    maxbond = 1
    for m in 1:M
        blk = mode_blocks(tops, pairs, gsites, nq, op_cols, m)
        T = B === nothing ? blk : [B[k] * blk[k] for k in 1:L]
        # the ring-closing bond between block L and block 1 (the others link neighbouring sites already)
        close = commoninds(blk[L], blk[1])
        # carry the closing bond through sites 2..L-1 with copies
        if !isempty(close)
            cl = collect(close)
            copies = [sim.(cl) for _ in 1:L-1]          # copies[k] sits on the bond between site k and k+1
            T[1] = replaceinds(T[1], cl => copies[1])
            for k in 2:L-1
                for (a, b) in zip(copies[k-1], copies[k]); T[k] *= delta(a, b); end
            end
            T[L] = replaceinds(T[L], cl => copies[L-1])
        end
        # combine all bonds between site k and k+1 into one link
        for k in 1:L-1
            cb = commoninds(T[k], T[k+1])
            if length(cb) > 1
                C = combiner(cb...; tags="Link,l=$k")
                T[k] *= C; T[k+1] *= dag(C)
            end
        end
        # site index of block k = its legs to the next mode (none at the last mode)
        if m < M
            ψ = MPS(T)
            truncate!(ψ; maxdim=maxdim, cutoff=cutoff)
            B = [ψ[k] for k in 1:L]
            maxbond = max(maxbond, maximum(linkdims(ψ)))
            verbose && println("mode $m: boundary MPS link dims ", linkdims(ψ))
        else
            return scalar(foldl(*, T)), maxbond
        end
    end
end

# ---------------------------------------------------------------------------------------------------------------
# ghz_grid_results with any contraction method

# meas(op_cols) must return Tr(O P ρ) for the operator columns op_cols (nothing: Tr(P ρ)). Otherwise the same as
# MPOFuncs.ghz_grid_results (same keys, same signs), so the two can be compared entry by entry.
function ghz_results_with(meas, gsites, nq; signs)
    prob = real(meas(nothing))
    els = MPOFuncs.ghz_group(nq)
    vals = map(el -> real(el.phase * meas(bell_grid_op(el.str, gsites)) / prob), els)
    sv = signs .* vals
    res = Dict{String, Float64}("prob" => prob, "leak" => 1 - sv[findfirst(el -> el.str == "I"^nq, els)])
    for (el, s, v) in zip(els, signs, sv)
        res[(s * el.phase < 0 ? "-" : "") * el.str] = v
    end
    for a in 0:1, yb in 0:2^(nq-1)-1
        y = [0; digits(yb, base=2, pad=nq-1)]
        E = Base.join(q == 1 ? (a == 1 ? 'Z' : 'I') : (y[q] == 1 ? 'X' : 'I') for q in 1:nq)
        res["p_" * E] = sum(sv[k] * (-1)^(sum(els[k].z .* y) + a * els[k].f) for k in eachindex(els)) / 2^nq
    end
    return res
end

ghz_results_bmps(tops, pairs, gsites, nq; signs, maxdim=64, cutoff=1e-12) =
    ghz_results_with(op -> first(ghz_measure_bmps(tops, pairs, gsites, nq, op; maxdim, cutoff)), gsites, nq; signs)

# largest |a[k] - b[k]| over the keys of a reference result dict
maxdiff(a, ref) = maximum(abs(a[k] - ref[k]) for k in keys(ref))

# ---------------------------------------------------------------------------------------------------------------
# Using the ring's shift symmetry

# The circuit maps to itself under q -> q+1 (links i -> i+1, all photons identical), so a Pauli string and its
# cyclic shifts have the same value. canon(str) = the smallest of its rotations: one measurement per orbit.
canon(str) = minimum(Base.join(str[mod1(k + s, length(str))] for k in 1:length(str)) for s in 0:length(str)-1)

# As ghz_results_with, but each value is measured once per orbit of cyclic shifts and copied to the rest.
# check = true also measures every element and errors if any orbit is not constant (to verify the symmetry).
function ghz_results_sym(meas, gsites, nq; signs, check=false)
    els = MPOFuncs.ghz_group(nq)
    cache = Dict{String, Float64}()
    prob = real(meas(nothing))
    raw(str) = real(meas(bell_grid_op(str, gsites)) / prob)
    vals = map(els) do el
        c = canon(el.str)
        v = get!(() -> raw(c), cache, c)
        if check
            v2 = raw(el.str); abs(v2 - v) < 1e-9 || error("shift symmetry broken: $(el.str) $v2 vs $c $v")
        end
        el.phase * v
    end
    sv = signs .* vals
    res = Dict{String, Float64}("prob" => prob, "leak" => 1 - sv[findfirst(el -> el.str == "I"^nq, els)])
    for (el, s, v) in zip(els, signs, sv)
        res[(s * el.phase < 0 ? "-" : "") * el.str] = v
    end
    for a in 0:1, yb in 0:2^(nq-1)-1
        y = [0; digits(yb, base=2, pad=nq-1)]
        E = Base.join(q == 1 ? (a == 1 ? 'Z' : 'I') : (y[q] == 1 ? 'X' : 'I') for q in 1:nq)
        res["p_" * E] = sum(sv[k] * (-1)^(sum(els[k].z .* y) + a * els[k].f) for k in eachindex(els)) / 2^nq
    end
    return res, length(cache)
end

# ---------------------------------------------------------------------------------------------------------------
# Rescaling the 2-state counters so that truncation keeps the heralded part

# Each herald counter (and each operator link) goes 1 -> 2 exactly once along the cylinder on every term that
# survives the end conditions. Multiplying that transition by λ (μ for the operator links) multiplies Tr(O P ρ) by
# exactly λ^n (μ^n), but boosts the heralded part of the boundary relative to the unheralded part, which otherwise
# dominates its norm by ~1/prob and gets truncated away (relative cutoff) at large n.

# T with its elements weighted by w[a, b] over its (left link, right link) states; a missing link has the state
# fixed by the end condition (1 on the left at the first mode, 2 on the right at the last).
function weight_transition(T, left, right, λ)
    w = [1.0 λ; 0.0 1.0]                       # w[a, b]: a = left state, b = right state
    if left !== nothing && right !== nothing
        l2, r2 = sim(left), sim(right)
        W = ITensor(zeros(2, 2, 2, 2), left, right, l2, r2)
        for a in 1:2, b in 1:2; W[left => a, right => b, l2 => a, r2 => b] = w[a, b]; end
        return replaceinds(T * W, [l2, r2] => [left, right])
    elseif right !== nothing                   # first mode: left state 1
        r2 = sim(right); W = ITensor(zeros(2, 2), right, r2)
        for b in 1:2; W[right => b, r2 => b] = w[1, b]; end
        return replaceinds(T * W, r2 => right)
    elseif left !== nothing                    # last mode: right state 2
        l2 = sim(left); W = ITensor(zeros(2, 2), left, l2)
        for a in 1:2; W[left => a, l2 => a] = w[a, 2]; end
        return replaceinds(T * W, l2 => left)
    end
    return T
end

# pairs with each herald counter's 1 -> 2 transition weighted by λ
function weight_pairs(pairs, nq, λ)
    M = size(pairs, 2); out = copy(pairs)
    for q in 1:nq, m in 1:M
        r = 2nq + 2q                            # ancilla row of A_q2 (the one-photon herald), see ghz_links
        ci = filter(i -> hastags(i, "herald") && hastags(i, "r=$r"), collect(inds(pairs[q, m])))
        left = findfirst(i -> hastags(i, "c=$(m-1)"), ci); right = findfirst(i -> hastags(i, "c=$m"), ci)
        out[q, m] = weight_transition(pairs[q, m], left === nothing ? nothing : ci[left],
                                      right === nothing ? nothing : ci[right], λ)
    end
    return out
end

# op_cols with each operator link's 1 -> 2 transition (where the Pauli acts) weighted by μ
function weight_ops(op_cols, nq, μ)
    M = length(op_cols)
    out = [copy(c) for c in op_cols]
    for m in 1:M, q in 1:nq
        li = filter(i -> hastags(i, "op") && hastags(i, "q=$q"), collect(inds(op_cols[m][q])))
        left = findfirst(i -> hastags(i, "l=$(m-1)"), li); right = findfirst(i -> hastags(i, "l=$m"), li)
        out[m][q] = weight_transition(op_cols[m][q], left === nothing ? nothing : li[left],
                                      right === nothing ? nothing : li[right], μ)
    end
    return out
end

# ghz_measure_bmps on the reweighted network, with the known factor divided back out.
function ghz_measure_bmps_w(tops, pairs, gsites, nq, op_cols; λ=1.0, μ=1.0, kw...)
    pw = λ == 1 ? pairs : weight_pairs(pairs, nq, λ)
    ow = (op_cols === nothing || μ == 1) ? op_cols : weight_ops(op_cols, nq, μ)
    v, b = ghz_measure_bmps(tops, pw, gsites, nq, ow; kw...)
    return v / (λ^nq * (op_cols === nothing ? 1.0 : μ^nq)), b
end
