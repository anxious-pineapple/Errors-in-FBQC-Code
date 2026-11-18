###
# capture_photon (src/MPOFuncs.jl) written out step by step, in the style of g2_function_test.jl:
#   1. parameters
#   2. g2: emitter correlation -> temporal modes vᵢ(t) -> virtual-cavity couplings gᵢ(t)
#   3. K, K†, L₀, L₀† as MPOs (operator_builder) and dρ/dt (drho)
#   4. adaptive Cash-Karp time evolution of emitter + cavities (cash_karppe / k_gen)
#   5. trace out the emitter -> photon state in the cavities, compared against the g2 mode occupations
#   6. τ sweep: sections 2-5 for several pulse widths plus the undriven emitter, compared in one figure
# The emitter starts in the ground state and is excited by a Gaussian pulse Ω(t) (σ₊ + σ₋)/2, in both g2 and the MPO.
# Run it top to bottom in the REPL, or include it. For only the sweep, run section 1 and then section 6.
###

using QuantumOptics, LinearAlgebra, Interpolations, Plots
using ITensors, ITensorMPS
using KrylovKit: eigsolve
import Optim
using PrettyTables, Printf, DelimitedFiles
using MPOFuncs      # trace, print_progress, Cash-Karp tableau, and the "Ground"/"Excite1"/"Sz" Qudit ops

########################################################
# 1. Parameters

gamma = 1.0
deph = 0.01
t_fin = 20.0
dt = 0.01           # evolver's reference step: max step is 10·dt
dt_g2 = dt / 5      # grid step for the couplings after the pulse (as in photon_couplings); dt_fine = τ/10 during it
no_cavs = 4
Δ = 0.0             # emitter detuning
ε_res = 1e-10       # mode j is only resolved once it has carried ε_res of its photon
# Gaussian pulse width (standard deviation); 0.01 is 10 ps for a 1 ns lifetime
τ = 0.05 # tru also 5 times as much

ode_tol = 1e-8      # abstol and reltol of the QuantumOptics solves in g2
cutoff = 1e-12      # truncation of ρ after each step and inside drho
tol = 1e-4          # Cash-Karp per-step error tolerance
dt_start = 1e-5     # first step tried (couplings diverge as 1/√t at t = 0)
min_dt = 1e-12      # step size floor; at the floor the step is accepted regardless of error
max_dt = 10 * dt

########################################################
# 2. Couplings gᵢ(t)  (g2)

basis = SpinBasis(1//2)
a = sigmam(basis)
at = sigmap(basis)

# Gaussian drive H_dr(t) = Ω(t) (σ₊ + σ₋)/2, centred at t0 with standard deviation τ (set in section 1).
# Pulse area ∫Ω dt = Ω0·τ·√(2π), so Ω0 = π/(τ√(2π)) is a π-pulse.
t0 = 5*τ
Ω0 = π / (τ*sqrt(2π))     # starting guess, optimised below

# D[√κ σz] damps the coherence at 2κ since σz² = I, so κ = deph/2 gives a dephasing rate of deph
J = [sqrt(gamma)*a, sqrt(deph/2)*sigmaz(basis)]

# Piecewise-uniform grid: step dt_fine through the pulse [0, t_pulse], dt_g2 after it. Assumes the pulse lies in
# [0, t_pulse] (t0 ≥ 5τ). Each piece is a range, so the couplings below can use one cubic spline per piece.
dt_fine = τ / 10
t_pulse = t0 + 5τ
r_fine = range(0, t_pulse; length=round(Int, t_pulse/dt_fine) + 1)
r_coarse = range(t_pulse, t_fin; length=round(Int, (t_fin - t_pulse)/dt_g2) + 1)
n_fine = length(r_fine)
t_list = [r_fine; r_coarse[2:end]]
t_size = length(t_list)
corel_m = zeros(ComplexF64, t_size, t_size)

# emitter starts in the ground state (spinup is the excited state), the pulse excites it
ρ₀ = dm(spindown(basis))

# Optimise Ω0 for maximum excitation: the emitter decays (and dephases) during the pulse, so the best amplitude
# is slightly above the π-pulse. Maximises the population left once the pulse is over (t0 + 5τ), not the peak
# during it: the peak rewards over-rotated pulses that reach ~1 mid-pulse and are then driven back down.
function excitation(Ω0_)
    H_ = TimeDependentSum(Δ => at*a, (t -> Ω0_ * exp(-(t-t0)^2 / (2*τ^2)) / 2) => at + a)
    _, ρs = timeevolution.master_dynamic([0.0, t0 + 5τ], ρ₀, H_, J; dtmax=τ/10, abstol=ode_tol, reltol=ode_tol)
    return real(QuantumOptics.expect(at*a, ρs[end]))
end
res = Optim.optimize(x -> -excitation(x), 0.5Ω0, 1.5Ω0)    # Brent's method on a bracket around the π-pulse
Ω0 = Optim.minimizer(res)
excitation(Ω0)

Ω(t) = Ω0 * exp(-(t-t0)^2 / (2*τ^2))
H = TimeDependentSum(Δ => at*a, (t -> Ω(t)/2) => at + a)

# dtmax = τ so the adaptive solver can't step over the pulse
tout, ρt_master = timeevolution.master_dynamic(t_list, ρ₀, H, J; dtmax=τ, abstol=ode_tol, reltol=ode_tol)
# Quantum regression: ⟨σ₊(tⱼ)σ₋(tᵢ)⟩ = Tr[σ₊ ρₐ(tⱼ)], with ρₐ evolved from σ₋ρ(tᵢ) at tᵢ under the same H.
# H depends on absolute time, so each evolution starts at tᵢ (timecorrelations.correlation assumes constant H).
for i=1:t_size-1
    _, ρa = timeevolution.master_dynamic(t_list[i:end], a*ρt_master[i], H, J; dtmax=τ, abstol=ode_tol, reltol=ode_tol)
    corel_m[i,i:end] = QuantumOptics.expect(at, ρa)
end
# last diagonal entry is the population left in the emitter at t_fin
corel_m[t_size,t_size] = real(QuantumOptics.expect(at*a, ρt_master[end]))
# Row i holds ⟨σ₊(tⱼ)σ₋(tᵢ)⟩ for j ≥ i. Since ⟨σ₊(s)σ₋(t)⟩* = ⟨σ₊(t)σ₋(s)⟩ the lower triangle is the adjoint
corel_m = corel_m + corel_m' - Diagonal(diag(corel_m))

# 4th-order quadrature (exact for cubics): g2's uniform rule applied to each piece of the grid separately, one-sided
# at the ends of each piece. Stencils never cross the fine -> coarse junction: a cubic through points with a jump
# in step size gives negative weights there, which break √w below. rules[k] = (indices, weights) for interval k.
function piece_rule(n, h, k)
    k == 1   ? (1:4, [9, 19, -5, 1] .* h/24) :
    k == n-1 ? (n:-1:n-3, [9, 19, -5, 1] .* h/24) :
               (k-1:k+2, [-1, 13, 13, -1] .* h/24)
end
rules = [[piece_rule(n_fine, step(r_fine), k) for k in 1:n_fine-1];
         [(idx .+ (n_fine-1), c) for (idx, c) in (piece_rule(length(r_coarse), step(r_coarse), k) for k in 1:length(r_coarse)-1)]]

# cumulative integral ∫₀ᵗ y on the grid
function cumul_int(y, rules)
    I = zeros(eltype(y), length(y))
    for (k, (idx, c)) in enumerate(rules)
        I[k+1] = I[k] + sum(c .* y[idx])
    end
    return I
end

# Weights w with Σₖ wₖ yₖ = cumul_int(y, rules)[end]
function quad_weights(n, rules)
    w = zeros(n)
    for (idx, c) in rules
        w[idx] .+= c
    end
    return w
end

# Modes solve ∫ C(t,t') v(t') dt' = n v(t); with x = √w·v this is the Hermitian problem (√w C √w) x = n x.
# Only the no_cavs largest are needed, found by Lanczos (as photon_couplings does with n_eig = no_cavs).
sw = sqrt.(quad_weights(t_size, rules))
Cw = Hermitian(sw .* corel_m .* sw')
vals, vecs, info = eigsolve(Cw, ones(ComplexF64, t_size), no_cavs, :LR;
                            ishermitian=true, tol=1e-12, krylovdim=max(30, 2no_cavs + 10))
eigenvals = max.(real.(vals[1:no_cavs]), 0.0)    # photon number in each mode
eigens = reduce(hcat, vecs[1:no_cavs]) ./ sw      # columns: mode functions vᵢ(t), ∫|vᵢ|²dt = 1
sum(eigenvals)

# Mode functions (each made real by removing its arbitrary global phase) over the emission, zoomed on the pulse,
# and the photon number nᵢ in each mode
realify(v) = (k = argmax(abs.(v)); real.(v .* conj(v[k]) ./ abs(v[k])))
mode_cols = [colorant"#2a78d6", colorant"#eb6834", colorant"#1baf7a", colorant"#eda100",
             colorant"#e87ba4", colorant"#008300", colorant"#6250d6", colorant"#e34948"]
z_all = t_list .<= min(t_fin, 6)
z_pulse = t_list .<= t_pulse + 0.15
p_v = plot(title="Mode functions vᵢ(t)", xlabel="t (1/γ)", ylabel="vᵢ(t)")
p_vz = plot(title="Pulse window (centre t0 = $t0, width τ = $τ)", xlabel="t (1/γ)", ylabel="vᵢ(t)")
for i in 1:min(no_cavs, length(mode_cols))
    v = realify(eigens[:, i])
    plot!(p_v, t_list[z_all], v[z_all]; lw=2, color=mode_cols[i], label="v$i, n=$(round(eigenvals[i], sigdigits=3))")
    plot!(p_vz, t_list[z_pulse], v[z_pulse]; lw=2, color=mode_cols[i], label="v$i")
end
vline!(p_vz, [t0]; color=:gray50, ls=:dash, label="pulse centre")
p_n = scatter(1:no_cavs, max.(eigenvals, 1e-16); yscale=:log10, color=mode_cols[1], ms=7, msw=0, label="",
              title="Mode photon numbers nᵢ (Σ = $(round(sum(eigenvals), sigdigits=5)))", xlabel="mode i",
              ylabel="nᵢ", xticks=1:no_cavs)
p_modes = plot(p_v, p_vz, p_n; layout=@layout([a; b c]), size=(1200, 850), left_margin=6Plots.mm, bottom_margin=5Plots.mm)
display(p_modes)

# Virtual-cavity chain in closed form: with uⱼ the mode reaching cavity j and Nⱼ(t) = ∫₀ᵗ |uⱼ|²,
#   gⱼ = -uⱼ*/√Nⱼ,   vᵢ^(j) = vᵢ^(j-1) - uⱼ ∫₀ᵗ uⱼ* vᵢ^(j-1) / Nⱼ(t)
# Mode j is only resolved once it has carried ε_res of its photon (Nⱼ > ε_res, from grid point k0); before that
# gⱼ = 0 (cavity j not yet coupled) and the later modes are set to 0. The modes start with the pulse, not at t = 0,
# so gⱼ is stored directly (no √t factor / 1/√t continuation as in the undriven g2).
V = copy(eigens)                         # V[:,i] holds vᵢ^(j), updated as each cavity j is added
G = zeros(ComplexF64, t_size, no_cavs)   # gⱼ on the grid
gv_f = [;]
for j=1:no_cavs
    u = V[:, j]
    N = cumul_int(abs2.(u), rules)
    k0 = findfirst(N .> ε_res)
    r = k0:t_size
    G[r, j] = -conj.(u[r]) ./ sqrt.(N[r])
    for i=j+1:no_cavs
        overlap = cumul_int(conj.(u) .* V[:, i], rules)     # ∫₀ᵗ uⱼ* vᵢ^(j-1)
        V[r, i] .-= u[r] .* overlap[r] ./ N[r]
        V[1:k0-1, i] .= 0.0
    end
    # one spline per uniform piece; both pass through the grid point at t_pulse, so gⱼ is continuous there
    G_fine = cubic_spline_interpolation(r_fine, G[1:n_fine, j]; extrapolation_bc=Line())
    G_coarse = cubic_spline_interpolation(r_coarse, G[n_fine:end, j]; extrapolation_bc=Line())
    push!(gv_f, t -> t <= t_pulse ? G_fine(t) : G_coarse(t))
end
plot(t_list, abs.(G); label=permutedims(["|g$j|" for j in 1:no_cavs]), xlabel="t (1/γ)", xscale=:log10, xlims=(dt_fine, t_fin))

########################################################
# 3. Operators and dρ/dt  (operator_builder, drho)

# Site 1 is the emitter c (2 levels: the drive c + c† would otherwise excite it to a non-existent |2⟩),
# sites 2..no_cavs+1 the cavities aᵢ (qutrits, 0-2 photons)
sys_sites = [siteind("Qudit", 1; dim=2); [siteind("Qudit", i; dim=3) for i in 2:no_cavs+1]]
rg = sqrt(gamma)
κ = deph / 2

# dρ/dt = Kρ + ρK† + L₀ρL₀† + κσzρσz,  L₀ = √γ c + Σᵢ gᵢ aᵢ,  K = -iH(t) - ½L₀†L₀ - ½κ,
#   H(t) = Δ c†c + Ω(t)/2 (c + c†)   (same H as g2)
#   K = -½[2iH(t) + γ c†c + Σᵢ|gᵢ|²aᵢ†aᵢ + 2√γ Σᵢ gᵢ* aᵢ†c + 2 Σ_{i>j} gᵢ* gⱼ aᵢ†aⱼ + κ]
# (the module uses γ c c†, which on a 3-level emitter is γ(1 + c†c) and only adds -γρ; on 2 levels it would be
#  γ(1 - c†c), the wrong sign, so c†c is used here)
# K is a bond-dimension-3 MPO: state 1 = nothing placed yet, 2 = annihilator placed, 3 = done.
# W[a, b, :, :] is the local operator for the transition a -> b. L₀ is the same with states 1, 2 only.
# H(t) acts on the emitter only, so it sits in W[1, 3] of site 1 and the bond dimension stays 3.
mat(name, s) = array(op(name, s), s', s)
Id = [mat("I", s) for s in sys_sites]
A = [mat("A", s) for s in sys_sites]
Ad = [mat("Adag", s) for s in sys_sites]
AdA = Ad[1] * A[1]
n_s = length(sys_sites)
lK = [Index(3, "Link,l=$k") for k in 1:n_s-1]
lL = [Index(2, "Link,l=$k") for k in 1:n_s-1]

# the end sites keep row 1 / column `last` of W
function to_mpo(Ws, links, last)
    T = Vector{ITensor}(undef, n_s)
    T[1] = ITensor(Ws[1][1, :, :, :], links[1], sys_sites[1]', sys_sites[1])
    for k in 2:n_s-1
        T[k] = ITensor(Ws[k], links[k-1], links[k], sys_sites[k]', sys_sites[k])
    end
    T[n_s] = ITensor(Ws[n_s][:, last, :, :], links[n_s-1], sys_sites[n_s]', sys_sites[n_s])
    return MPO(T)
end

# (K, K†, L₀, L₀†) with the couplings at time t
function ops(t)
    g = [gv_f[i](t) for i in 1:n_s-1]
    WK = Vector{Array{ComplexF64,4}}(undef, n_s)
    WL = Vector{Array{ComplexF64,4}}(undef, n_s)
    for k in 1:n_s
        d = size(Id[k], 1)
        W = zeros(ComplexF64, 3, 3, d, d)
        V = zeros(ComplexF64, 2, 2, d, d)
        for b in 1:3
            W[b, b, :, :] = Id[k]
        end
        V[1, 1, :, :] = V[2, 2, :, :] = Id[k]
        if k == 1
            W[1, 2, :, :] = rg * A[1]
            H_t = Δ * AdA + Ω(t)/2 * (A[1] + Ad[1])
            W[1, 3, :, :] = 2im * H_t + rg^2 * AdA + κ * Id[1]
            V[1, 2, :, :] = rg * A[1]
        else
            gk = g[k-1]
            W[1, 2, :, :] = gk * A[k]
            W[2, 3, :, :] = 2 * conj(gk) * Ad[k]
            W[1, 3, :, :] = abs2(gk) * (Ad[k] * A[k])
            V[1, 2, :, :] = gk * A[k]
        end
        WK[k], WL[k] = W, V
    end
    K = -0.5 * to_mpo(WK, lK, 3)
    L_0 = to_mpo(WL, lL, 2)
    return K, swapprime(conj(K), 1, 0), L_0, swapprime(conj(L_0), 1, 0)
end

function drho(rho, t)
    K, Kd, L_0, L_0d = ops(t)
    terms = [apply(K, rho; alg="naive", cutoff=cutoff),
             apply(rho, Kd; alg="naive", cutoff=cutoff),
             # L₀ρL₀† as one exact product, truncated once at the end, so the result stays Hermitian
             apply(apply(L_0, rho; alg="naive", truncate=false), L_0d; alg="naive", cutoff=cutoff)]
    if deph != 0
        L_1 = op("Sz", sys_sites[1])
        push!(terms, κ*conj(swapprime(apply(L_1, swapprime(conj(apply(L_1, rho; cutoff=cutoff)), 1, 0); cutoff=cutoff), 1, 0)))
    end
    # add all terms in one call truncated at cutoff (plain + only compresses at 1e-15)
    return +(terms...; cutoff=cutoff)
end

########################################################
# 4. Time evolution with adaptive Cash-Karp  (cash_karppe, k_gen)

# initial state: emitter and cavities in the ground state, the pulse excites the emitter
sys = MPO(sys_sites, repeat(["Ground",], no_cavs+1))

# Cash-Karp tableau: nodes, stage weights, 5th-order weights, embedded 4th-order weights
CK_a = MPOFuncs.CK_a
CK_b = MPOFuncs.CK_b
CK_c = MPOFuncs.CK_c
CK_cꜛ = MPOFuncs.CK_cꜛ
safety = 0.9
weighted(w, ks) = [w[i] * ks[i] for i in eachindex(w) if w[i] != 0]

t = 0.0
h = dt_start                     # proposed size of the next step
t_hist = [t]
linkdims_hist = [linkdims(sys)]
n_rejected = 0
t_start = time()
last_print = -Inf

while t < t_fin
    global t, h, sys, n_rejected, last_print
    # steps of at most τ/2 until the pulse is over, so it can't be stepped over
    dt_try = max(min(h, t < t_pulse ? τ/2 : max_dt, t_fin - t), min_dt)
    # accept/reject: retry with a smaller step until the error estimate ‖ρ₅ - ρ₄‖ ≤ tol
    while true
        # the six stages kᵢ = dt·dρ/dt(ρ + Σⱼ bᵢⱼkⱼ, t + aᵢdt)
        k_s = [dt_try * drho(sys, t)]
        for i=2:6
            sys⁻ = +(sys, (k_s .* CK_b[i])...; cutoff=cutoff)
            push!(k_s, dt_try * drho(sys⁻, t + CK_a[i]*dt_try))
        end
        err = norm(+(weighted(CK_cꜛ .- CK_c, k_s)...; cutoff=cutoff))
        if err <= tol || dt_try <= min_dt
            sys = +(sys, weighted(CK_c, k_s)...; cutoff=cutoff)
            t += dt_try
            h = min(dt_try * min(5.0, safety * (tol/max(err, eps(tol)))^0.2), max_dt)
            break
        end
        n_rejected += 1
        dt_try = max(dt_try * max(0.1, safety * (tol/err)^0.25), min_dt)
    end
    sys = sys / trace(sys, sys_sites)
    truncate!(sys; cutoff=cutoff)
    push!(t_hist, t)
    push!(linkdims_hist, linkdims(sys))

    if time() - last_print >= 1.0 || t >= t_fin
        MPOFuncs.print_progress(t, t_fin, t_hist[end] - t_hist[end-1], maxlinkdim(sys), t_start)
        last_print = time()
    end
end
println()
n_rejected

plot(t_hist, maximum.(linkdims_hist); xlabel="t (1/γ)", ylabel="max bond dim χ", label="")

########################################################
# 5. Trace out the emitter -> photon state in the cavities

photon = MPO(no_cavs)
photon[1] = sys[1] * delta(sys_sites[1], sys_sites[1]') * sys[2]
for i=2:no_cavs
    photon[i] = deepcopy(sys[i+1])
end
photon_sites = sys_sites[2:end]
photon /= trace(photon, photon_sites)

# photon number in each cavity, compare with the mode occupations eigenvals
# (MPOFuncs.capture_photon is undriven, so it is no longer a reference here)
n_cav = [real(MPOFuncs.measure_a(photon, photon_sites, i)) for i in 1:no_cavs]
[n_cav eigenvals]
sum(n_cav), sum(eigenvals)

# Fock-level populations ⟨n|ρᵢ|n⟩ of each cavity's reduced state, n = 0, 1, 2 (other cavities traced out).
# Levels the site doesn't have are 0 (capture_photon's undriven cavities are 2-level).
function level_pop(rho, sites, i, n)
    n < dim(sites[i]) || return 0.0
    P = ITensor(1.0)
    for k in eachindex(sites)
        proj = k == i ? onehot(sites[k]' => n+1) * onehot(sites[k] => n+1) : delta(sites[k], sites[k]')
        P = P * proj * rho[k]
    end
    return real(scalar(P))
end
pops = [level_pop(photon, photon_sites, i, n) for i in 1:no_cavs, n in 0:2]    # rows: cavity, columns: level
pretty_table(pops; header=["|0⟩", "|1⟩", "|2⟩"], row_labels=["cavity $i" for i in 1:no_cavs],
             formatters=ft_printf("%.3e"))


# log scale: |1⟩ in the first cavity is ~1, |2⟩ is ~1e-5
lev_cols = [colorant"#2a78d6", colorant"#eb6834", colorant"#1baf7a"]
p_lev = plot(xlabel="cavity", ylabel="population ⟨n|ρᵢ|n⟩", yscale=:log10, xticks=1:no_cavs, legend=:outerright,
             title="Cavity Fock-level populations at t = $t_fin for deph=$deph", grid=:y, gridalpha=0.15)
for n in 0:2
    scatter!(p_lev, 1:no_cavs, max.(pops[:, n+1], 1e-16); color=lev_cols[n+1], ms=7, msw=0, label="|$n⟩")
end
p_lev

########################################################
# 6. τ sweep: cavity populations for several pulse widths vs the undriven emitter
# With run_sweep = true, sections 2-5 are re-run for each τ in τ_list (taken from this file's own text, so always the
# code above), then MPOFuncs.capture_photon gives the undriven reference (emitter starts excited, no pulse; its g2
# uses QuantumOptics' default tolerances). The results go to sweep_dir. The figure is always drawn from the saved
# files, so with run_sweep = false it is just redrawn. The settings below replace section 1's, and after a sweep the
# globals of sections 2-5 hold the last τ. Run section 1 first.

run_sweep = false
τ_list = [0.01, 0.05, 0.1]
no_cavs = 10
t_fin = 10.0        # e^-10 of the excitation is left in the emitter
ode_tol = 1e-10
cutoff = 1e-12
tol = 1e-5
sweep_tag = "deph$(deph)_cavs$(no_cavs)_tfin$(t_fin)_cut$(cutoff)_tol$(tol)"
repo_dir = normpath(joinpath(dirname(pathof(MPOFuncs)), ".."))
sweep_dir = joinpath(repo_dir, "Data", "PhotonGenDriving", sweep_tag)

if run_sweep
    mkpath(sweep_dir)
    this_file = joinpath(repo_dir, "Code", "Ch2_Code", "PhotonGenDriving.jl")
    src = readlines(this_file)
    sections_2to5 = join(src[findfirst(startswith("# 2. Couplings"), src):findfirst(startswith("# 6. τ sweep"), src)-2], "\n")
    for τs in τ_list
        global τ = τs
        println("\n==== τ = $τ")
        include_string(Main, sections_2to5, this_file)
        # columns: |0⟩ |1⟩ |2⟩ ⟨n⟩ nᵢ (g2);  run info: Ω0, Σ⟨n⟩, Σnᵢ, final χ, peak χ, rejected steps
        writedlm(joinpath(sweep_dir, "tau$(τ).csv"), [pops n_cav eigenvals], ',')
        writedlm(joinpath(sweep_dir, "tau$(τ)_info.csv"),
                 [Ω0 sum(n_cav) sum(eigenvals) maxlinkdim(photon) maximum(maximum.(linkdims_hist)) n_rejected], ',')
        GC.gc()
    end
    println("\n==== undriven")
    photon_u, sites_u, eig_u, (t_hist_u, ld_hist_u) = capture_photon(no_cavs, deph, gamma, dt, t_fin; cutoff=cutoff,
                                                                      tol=tol, progress=false)
    pops_u = [level_pop(photon_u, sites_u, i, n) for i in 1:no_cavs, n in 0:2]
    n_u = [real(MPOFuncs.measure_a(photon_u, sites_u, i)) for i in 1:no_cavs]
    writedlm(joinpath(sweep_dir, "undriven.csv"), [pops_u n_u eig_u], ',')
    writedlm(joinpath(sweep_dir, "undriven_info.csv"),
             [NaN sum(n_u) sum(eig_u) maxlinkdim(photon_u) maximum(maximum.(ld_hist_u)) NaN], ',')
end

# Figure: one-photon and two-photon population of each cavity, per case, with the value written up from each marker
sweep_cases = [("undriven", "undriven"); [("τ = $τs", "tau$(τs)") for τs in τ_list]]
if all(isfile(joinpath(sweep_dir, f * ".csv")) for (_, f) in sweep_cases)
    sw_data = [readdlm(joinpath(sweep_dir, f * ".csv"), ',') for (_, f) in sweep_cases]
    sw_info = [readdlm(joinpath(sweep_dir, f * "_info.csv"), ',') for (_, f) in sweep_cases]
    nc = size(sw_data[1], 1)
    # τ is ordered, so one blue ramp light -> dark; the undriven reference is neutral gray. Marker shape repeats identity.
    blue_ramp = [colorant"#86b6ef", colorant"#6da7ec", colorant"#5598e7", colorant"#3987e5", colorant"#2a78d6",
                 colorant"#256abf", colorant"#1c5cab", colorant"#184f95", colorant"#104281"]
    ramp_idx = length(τ_list) == 1 ? [5] : round.(Int, range(1, length(blue_ramp), length=length(τ_list)))
    sw_cols = [colorant"#8a8a85"; blue_ramp[ramp_idx]]
    sw_shapes = [:diamond, :circle, :utriangle, :rect, :pentagon, :hexagon, :star5][mod1.(1:length(sweep_cases), 7)]
    sw_offs = range(-0.25, 0.25, length=length(sweep_cases))
    floor_pop = 1e-12      # negative (noise) values are drawn here; their labels give the actual value

    # col: 2 = |1⟩, 3 = |2⟩. skip_undriven for |2⟩, which is exactly 0 without a drive (single excitation).
    function sweep_panel(col, title; skip_undriven=false)
        ks = skip_undriven ? (2:length(sweep_cases)) : (1:length(sweep_cases))
        ys = [max.(sw_data[k][:, col], floor_pop) for k in ks]
        p = plot(title=title, xlabel="cavity", ylabel="population", yscale=:log10, xticks=1:nc, grid=:y,
                 gridalpha=0.15, legend=:topright, xlims=(0.6, nc + 0.4),
                 ylims=(minimum(minimum.(ys)) / 3, maximum(maximum.(ys)) * 300))
        for (k, y) in zip(ks, ys)
            plot!(p, (1:nc) .+ sw_offs[k], y; color=sw_cols[k], lw=1, marker=sw_shapes[k], ms=6, msw=0,
                  label=sweep_cases[k][1])
            for i in 1:nc
                v = sw_data[k][i, col]
                lab = v >= 0.1 ? @sprintf("%.4f", v) : @sprintf("%.1e", v)
                annotate!(p, i + sw_offs[k], y[i] * 1.4, text(lab, 6, :left, colorant"#3d3d3a"; rotation=90))
            end
        end
        return p
    end
    p_sw1 = sweep_panel(2, "One-photon population ⟨1|ρᵢ|1⟩")
    p_sw2 = sweep_panel(3, "Two-photon population ⟨2|ρᵢ|2⟩ (undriven: exactly 0)"; skip_undriven=true)
    p_sweep = plot(p_sw1, p_sw2; layout=(2, 1), size=(250 + 150nc, 1250), left_margin=8Plots.mm,
                   bottom_margin=6Plots.mm, top_margin=4Plots.mm, plot_titlevspan=0.05,
                   plot_title="Cavity Fock populations, deph = $deph, $nc cavities, t_fin = $t_fin, cutoff = $cutoff, " *
                              "tol = $tol: Gaussian π-pulse width τ vs undriven")
    savefig(p_sweep, joinpath(repo_dir, "Plots", "driven_tau_cavity_pops_$(sweep_tag).png"))
    display(p_sweep)

    for (k, (name, _)) in enumerate(sweep_cases)
        Ω0_k, nsum, eigsum, χ_fin, χ_peak, nrej = sw_info[k]
        println("\n", name, "   Ω0 = ", round(Ω0_k, sigdigits=5), "   Σ⟨n⟩ = ", round(nsum, sigdigits=6),
                "   Σnᵢ (g2) = ", round(eigsum, sigdigits=6), "   χ final / peak = ", Int(χ_fin), " / ", Int(χ_peak))
        pretty_table(sw_data[k][:, 1:5]; header=["|0⟩", "|1⟩", "|2⟩", "⟨n⟩", "nᵢ (g2)"],
                     row_labels=["cavity $i" for i in 1:nc], formatters=ft_printf("%.3e"))
    end
end

