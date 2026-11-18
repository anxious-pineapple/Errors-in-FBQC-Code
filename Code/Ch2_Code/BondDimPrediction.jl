###
# Predicts the bond dimension of the photon-capture MPO from the g⁽¹⁾ matrix in the site basis of the chain.
# Spontaneous emission only: ρ must hold at most one excitation and no vacuum-photon coherence, which the driven emitter
# (PhotonGenDriving.jl) breaks. check_assumptions tests this on the actual state.
#
# With g[i, j] = Tr(ρ aⱼ† aᵢ) and p₀ the vacuum weight, cutting the chain into L | R gives
#   ρ = p₀ |0⟩⟨0|⊗|0⟩⟨0| + a Ĝ_L⊗|0⟩⟨0| + b |0⟩⟨0|⊗Ĝ_R + (g_LR term) + (its adjoint)
# with a = ‖g_LL‖, b = ‖g_RR‖ (Frobenius). The first three terms are the 2×2 block [p₀ b; a 0], the "population sector".
# The g_LR term and its adjoint act on orthogonal operators, so each singular value of g_LR appears twice.
#
# Tests: BondDimPrediction_test.jl. Comparison with the simulation: BondDimPrediction_run.jl.
###

using MPOFuncs, ITensors, ITensorMPS, LinearAlgebra
using KrylovKit: eigsolve
import QuantumOptics as QO

#-------------------------------------------------------------------------
# State

# capture_photon with the emitter kept. Same loop, step for step, as MPOFuncs.capture_photon, which traces the emitter out
# before returning, but with no final_cutoff or hist_cutoff, so sys is as the last step left it. The fifth value used to be ρ
# from before the last step's truncate!; capture_photon no longer has that truncate!, so it is now just sys again.
function capture_photon_full(no_cavs, depha, gamma, dt, t_final; progress=true, progress_every=1.0, cutoff=1e-12,
                             t_min=1e-8, dt_start=t_min/10, min_dt=1e-12, couplings=nothing, tol=1e-4)
    g_f, eigenvals = isnothing(couplings) ? MPOFuncs.photon_couplings(no_cavs, depha, gamma, dt, t_final; t_min=t_min) : couplings

    sys_sites = siteinds("Qudit", no_cavs+1, dim=2)
    input_list = repeat(["Ground",], no_cavs+1)
    input_list[1] = "Excite1"
    sys = MPO(sys_sites, input_list)

    t = 0.0
    t_hist = [t]
    linkdims_hist = [linkdims(sys)]
    t_start = time()
    last_print = -Inf
    ops = MPOFuncs.operator_builder(sys_sites, g_f, sqrt(gamma), depha/2)
    p_ = (sys_sites, ops, sqrt(gamma), depha, something(cutoff, 1e-12))
    h = dt_start

    while t < t_final
        sys_, dt_, h = cash_karppe(sys, MPOFuncs.drho, t, min(h, t_final - t); tol=tol, p_=p_, max_dt=dt*10, min_dt=min_dt)
        t += dt_
        sys = sys_/trace(sys_, sys_sites)
        push!(t_hist, t)
        push!(linkdims_hist, linkdims(sys))

        if progress && (time() - last_print >= progress_every || t >= t_final)
            MPOFuncs.print_progress(t, t_final, dt_, maxlinkdim(sys), t_start)
            last_print = time()
        end
    end
    progress && println()

    return sys, sys_sites, eigenvals, (t_hist, linkdims_hist), sys
end

# Dense ρ with index i - 1 read in binary: bit k - 1 is the occupation of site k. Needs dim-2 sites.
function dense_rho(ρ, s)
    all(==(2), dim.(s)) || error("dense_rho: expects two-level sites")
    T = reduce(*, [ρ[i] for i in eachindex(s)])
    d = 2^length(s)
    return reshape(Array(T, prime.(s)..., s...), d, d)
end

one_photon_idx(n) = [1 + 2^(i-1) for i in 1:n]        # index of |1ᵢ⟩ in dense_rho's ordering

# g[i, j] = Tr(ρ aⱼ† aᵢ) = ⟨1ᵢ|ρ|1ⱼ⟩ with a two-level lowering operator on every site, emitter included.
# Site basis of the chain: no diagonalisation or rotation.
g1_sites(ρ_dense, n) = (idx = one_photon_idx(n); ρ_dense[idx, idx])

# Everything the prediction assumes, as numbers, so that a failure gets reported rather than absorbed.
function check_assumptions(ρ_dense, n)
    idx = one_photon_idx(n)
    d = size(ρ_dense, 1)
    g = g1_sites(ρ_dense, n)
    multi = [i for i in 1:d if count_ones(i-1) >= 2]
    kept = vcat(1, idx)
    outside = trues(d, d)
    outside[kept, kept] .= false
    return (g_antihermitian = norm(g - g'),
            trace_minus_1 = abs(tr(ρ_dense) - 1),
            trace_imag = abs(imag(tr(ρ_dense))),
            tr_g = real(tr(g)),
            p0 = 1 - real(tr(g)),
            rho_00 = real(ρ_dense[1, 1]),
            pop_multi = sum(real, diag(ρ_dense)[multi]),
            max_abs_pop_multi = maximum(abs, diag(ρ_dense)[multi]),
            weight_outside = norm(ρ_dense[outside]) / norm(ρ_dense),
            vacuum_coherence = maximum(abs, ρ_dense[1, idx]),
            min_eigenvalue = minimum(eigvals(Hermitian((ρ_dense + ρ_dense') / 2))))
end

#-------------------------------------------------------------------------
# Prediction

# Predicted spectrum at the bond with k sites to the left: the spectrum is s_pop, plus s_coh counted twice.
function predicted_spectrum(g, p0, k)
    g_LL, g_LR, g_RR = g[1:k, 1:k], g[1:k, k+1:end], g[k+1:end, k+1:end]
    a, b = norm(g_LL), norm(g_RR)
    return (s_pop = svdvals([p0 b; a 0.0]), s_coh = svdvals(g_LR))
end

full_spectrum(s_pop, s_coh) = sort(vcat(s_pop, s_coh, s_coh); rev=true)

chi_above(s_pop, s_coh, thr) = count(>(thr), s_pop) + 2 * count(>(thr), s_coh)

# "exact": threshold 1e-12 × largest predicted value, i.e. rank up to rounding
chi_exact(s_pop, s_coh) = chi_above(s_pop, s_coh, 1e-12 * maximum(vcat(s_pop, s_coh)))

# The convention of NDTensors.truncate! as MPOFuncs reaches it (truncate!(sys; cutoff) → svd with default
# use_relative_cutoff = true on dense tensors): working up from the smallest s, drop values while the running sum of dropped
# s² stays ≤ cutoff × Σ all s². So cutoff is a cumulative weight relative to this bond's ‖ρ‖², not a threshold on s, and it
# can split a pair s, s and give an odd χ. Keeps at least one value.
function chi_truncated(s_pop, s_coh, cutoff)
    P = full_spectrum(s_pop, s_coh) .^ 2
    scale = sum(P)
    n = length(P)
    dropped = zero(scale)
    while n > 1 && dropped + P[n] <= cutoff * scale
        dropped += P[n]
        n -= 1
    end
    return n
end

# The threshold on s that chi_truncated amounts to at this bond: the largest value it dropped
function dropped_up_to(s_pop, s_coh, cutoff)
    s = full_spectrum(s_pop, s_coh)
    n = chi_truncated(s_pop, s_coh, cutoff)
    return n == length(s) ? 0.0 : s[n+1]
end

# Actual operator Schmidt values across bond k. The MPO has to be canonical here: an MPO's raw link tensors are gauge
# dependent, so this moves the orthogonality centre to k and takes the SVD there, without truncating.
function mpo_schmidt(ρ, s, k)
    m = orthogonalize(ρ, k)
    T = m[k] * m[k+1]
    L = k == 1 ? (s[1], s[1]') : (commonind(m[k], m[k-1]), s[k], s[k]')
    _, S, _ = svd(T, L...)
    return sort([S[i, i] for i in 1:minimum(dim.(inds(S)))]; rev=true)
end

# Operator Schmidt values straight from the dense matrix, for the test: reshape ρ[(iL, iR), (jL, jR)] to [(iL, jL), (iR, jR)]
function dense_schmidt(ρ_dense, n, k)
    dL, dR = 2^k, 2^(n-k)
    M = permutedims(reshape(ρ_dense, dL, dR, dL, dR), (1, 3, 2, 4))
    return svdvals(reshape(M, dL^2, dR^2))
end

#-------------------------------------------------------------------------
# Independent g, from the emitter alone

# The correlation matrix and modes as built inside MPOFuncs.g2, which doesn't return them. Returns t, the quadrature weights,
# C with C[i, j] = ⟨σ₊(tⱼ)σ₋(tᵢ)⟩, the no_cavs largest nᵢ, the modes vᵢ(t) (columns) and uⱼ = vⱼ^(j-1), the mode reaching
# cavity j in g2's recursion.
function emitter_correlations(gamma, deph, t_fin, dt, no_cavs; ε_res=1e-10)
    b = QO.SpinBasis(1//2)
    a, at = QO.sigmam(b), QO.sigmap(b)
    H = 0.0 * at * a
    J = [sqrt(gamma)*a, sqrt(deph/2)*QO.sigmaz(b)]
    ts = [0:dt:t_fin;]
    N = length(ts)
    C = zeros(ComplexF64, N, N)
    ρ₀ = QO.projector(QO.spinup(b))
    _, ρt = QO.timeevolution.master(ts, ρ₀, H, J; dt=dt)
    for i = 1:N-1
        C[i, i:end] = QO.timecorrelations.correlation(ts[1:(N-i+1)], ρt[i], H, J, at, a)
    end
    C[N, N] = real(QO.expect(at*a, ρt[end]))
    C = C + C' - Diagonal(diag(C))

    w = MPOFuncs.quad_weights(N, dt)
    sw = sqrt.(w)
    Cw = Hermitian(sw .* C .* sw')
    vals, vecs, info = eigsolve(Cw, ones(ComplexF64, N), no_cavs, :LR; ishermitian=true, tol=1e-12,
                                krylovdim=max(30, 2no_cavs + 10))
    info.converged < no_cavs && @warn "only $(info.converged) of $no_cavs modes converged"
    n_i = max.(real.(vals[1:no_cavs]), 0.0)
    v = reduce(hcat, vecs[1:no_cavs]) ./ sw

    V = copy(v)
    for j = 1:no_cavs
        u = V[:, j]
        Nj = MPOFuncs.cumul_int(abs2.(u), dt)
        k0 = findfirst(Nj .> ε_res)
        r = k0:N
        for i = j+1:no_cavs
            overlap = MPOFuncs.cumul_int(conj.(u) .* V[:, i], dt)
            V[r, i] .-= u[r] .* overlap[r] ./ Nj[r]
            V[1:k0-1, i] .= 0.0
        end
    end
    return (ts=ts, w=w, C=C, n_i=n_i, v=v, u=V)
end

# g[i, j] = ∫∫ conj(mᵢ(t)) mⱼ(t') ⟨a†(t') a(t)⟩ dt dt', for the modes m in the columns of `modes`
project_g1(C, w, modes) = (Wm = w .* modes; Wm' * C * Wm)

# Chain-ordered g from the correlation matrix: site 1 is the emitter at t_final, sites 2.. are the modes.
# Only magnitudes are comparable with the MPO, since each mode carries an arbitrary phase from the eigensolver.
function g1_independent(ec, gamma, modes)
    n = size(modes, 2)
    g = zeros(ComplexF64, n+1, n+1)
    g[2:end, 2:end] = project_g1(ec.C, ec.w, modes)
    g[1, 1] = ec.C[end, end]
    # ⟨aⱼ† σ₋(T)⟩ = √γ ∫ mⱼ(t') ⟨σ₊(t')σ₋(T)⟩ dt'
    g[1, 2:end] = sqrt(gamma) * transpose(transpose(ec.C[end, :]) * (ec.w .* modes))
    g[2:end, 1] = conj.(g[1, 2:end])
    return g
end
