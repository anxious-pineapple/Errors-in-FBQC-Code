# Data for the Chapter 1 photon-generation figures (ch1_figs.jl makes the plots), cached in Data/Ch1_figs/*.jld2.
# Each stage only runs if its file is missing. Run from the repo root, one stage at a time for the heavy ones:
#   julia --project=. Code/Ch2_Code/ch1_figs_gen.jl sp_chi      # 10-cavity bond dimensions, spontaneous emission (hours)
#   julia --project=. Code/Ch2_Code/ch1_figs_gen.jl sp_pops     # populations + modes, spontaneous emission (minutes)
#   julia --project=. Code/Ch2_Code/ch1_figs_gen.jl drv_pops    # populations + modes + final Fock levels, driven (minutes)
#   julia --project=. Code/Ch2_Code/ch1_figs_gen.jl drv_chi     # 10-cavity bond dimensions, driven (hours)
using MPOFuncs, JLD2
using ITensorMPS: linkdims

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const DATA_DIR = joinpath(ROOT, "Data", "Ch1_figs")
mkpath(DATA_DIR)
gamma, dt = 1, 0.01
stages = ARGS
log(s) = (println(s); flush(stdout))

# ---------------- 1. bond dimension during capture, spontaneous emission (Ch1.ipynb cells 12-14 at 10 cavities) ----------------
# Evolve at cutoff 1e-16 and truncate once at 1e-12: the settings that reach the ideal χ (2 on cavity bonds, 1 on the
# emitter bond) at 5 cavities. t_capture = 30: the emitter holds bonds 1-2 above the ideal until t ≈ 27.
if "sp_chi" in stages
    no_cavs, depha, t_capture = 10, 0.02, 30.0
    file = joinpath(DATA_DIR, "sp_chi_ncav$(no_cavs)_dep$(round(Int, depha*10000))_tf$(Int(t_capture)).jld2")
    if isfile(file)
        log("exists: $file")
    else
        wall = @elapsed begin
            couplings = MPOFuncs.photon_couplings(no_cavs, depha, gamma, 2dt, t_capture)
            mpo, sites, e_vals, (t_hist, linkdims_hist) = MPOFuncs.capture_photon(no_cavs, depha, gamma, dt, t_capture;
                couplings=couplings, cutoff=1e-16, final_cutoff=1e-12, progress_every=60.0)
        end
        log("sp_chi: $(round(wall/60, digits=1)) min, final χ $(linkdims_hist[end]), cavity MPO $(linkdims(mpo))")
        jldsave(file; no_cavs, depha, t_capture, t_hist, linkdims_hist=collect.(linkdims_hist), e_vals, wall)
    end
end

# ---------------- populations over time from a dense ODE in the few-excitation subspace ----------------
# The same master equation as drho / driven_photon_fock (emitter + cascaded cavities with couplings gᵢ(t)), with ρ a dense
# matrix on the states holding ≤ nmax excitations in total (≤ 2 per cavity). Exact for spontaneous emission at nmax = 1
# (one excitation, never more); for the driven emitter nmax = 3 as in the notebook (check that P(3) stays negligible).
# Records at every t in t_save: emitter population, ⟨n|ρᵢ|n⟩ of each cavity (n = 0, 1, 2), the photon flux leaving
# the last cavity ⟨L₀†L₀⟩ (L₀ = √γ c + Σᵢ gᵢ aᵢ, the jump operator of the output channel), and P(N) photons in total.
# Ω: drive Ω(t) (H = Ω/2 (c + c†)), or nothing. Steps ≤ τ/10 up to t_pulse when driven, then ≤ 10dt.
using DifferentialEquations, SparseArrays, LinearAlgebra
function fock_evolve(gv_f, no_cavs, gamma, depha, t_save; excited, nmax, Ω=nothing, τ=nothing, t_pulse=0.0,
                     reltol=1e-10, abstol=1e-13)
    nlev = min(nmax, 2)
    states = Vector{Vector{Int}}()
    for e in 0:1, n in Iterators.product(ntuple(_ -> 0:nlev, no_cavs)...)
        e + sum(n) <= nmax && push!(states, [e; collect(n)])
    end
    D = length(states)
    idx = Dict(s => k for (k, s) in enumerate(states))
    function lower(q)
        I_, J_, V_ = Int[], Int[], ComplexF64[]
        for (k, s) in enumerate(states)
            s[q] == 0 && continue
            s2 = copy(s); s2[q] -= 1
            push!(I_, idx[s2]); push!(J_, k); push!(V_, sqrt(s[q]))
        end
        return sparse(I_, J_, V_, D, D)
    end
    c = lower(1)
    a = [lower(1 + i) for i in 1:no_cavs]
    cd, ad = sparse(c'), [sparse(x') for x in a]
    cdc = cd * c
    Z = spdiagm(0 => ComplexF64[s[1] == 1 ? 1 : -1 for s in states])
    Na = [ad[i] * a[i] for i in 1:no_cavs]
    adc = [ad[i] * c for i in 1:no_cavs]
    ada = Dict((i, j) => ad[i] * a[j] for i in 1:no_cavs for j in 1:i-1)
    rg, κ = sqrt(gamma), depha / 2
    Lof(t) = rg * c + sum(gv_f[i](t) * a[i] for i in 1:no_cavs)
    # dρ/dt = Kρ + ρK† + L₀ρL₀† + κσzρσz,
    # K = -½[2iH(t) + γ c†c + Σᵢ|gᵢ|²aᵢ†aᵢ + 2√γ Σᵢ gᵢ* aᵢ†c + 2 Σ_{i>j} gᵢ* gⱼ aᵢ†aⱼ + κ]   (as drho / driven_photon_fock)
    function f!(dρ, ρ, p, t)
        g = [gv_f[i](t) for i in 1:no_cavs]
        K = gamma * cdc
        isnothing(Ω) || (K += 2im * (Ω(t)/2 * (c + cd)))
        L = rg * c
        for i in 1:no_cavs
            K += abs2(g[i]) * Na[i] + 2rg * conj(g[i]) * adc[i]
            L += g[i] * a[i]
            for j in 1:i-1
                K += 2 * conj(g[i]) * g[j] * ada[(i, j)]
            end
        end
        K = -0.5 * K
        Kρ = K * ρ
        dρ .= Kρ .+ Kρ' .+ (L * ρ) * L' .- κ .* ρ .+ κ .* (Z * ρ * Z)
        return nothing
    end
    ρ = zeros(ComplexF64, D, D)
    s0 = zeros(Int, no_cavs + 1); s0[1] = excited ? 1 : 0
    ρ[idx[s0], idx[s0]] = 1.0

    nt = length(t_save)
    P_e, flux = zeros(nt), zeros(nt)
    cav_pops = zeros(nt, no_cavs, 3)
    P_N = zeros(nt, nmax + 1)
    function record!(k, ρ, t)
        d = real.(diag(ρ))
        for (m, s) in enumerate(states)
            P_e[k] += s[1] * d[m]
            P_N[k, sum(s[2:end]) + 1] += d[m]
            for i in 1:no_cavs
                cav_pops[k, i, s[i+1] + 1] += d[m]
            end
        end
        L = Lof(t)
        flux[k] = real(dot(L, L * ρ))      # Σ conj(L)∘(Lρ) = Tr(L ρ L†)
    end
    t_end = t_save[end]
    segments = isnothing(Ω) ? [(0.0, t_end, 0.1)] : [(0.0, t_pulse, τ/10), (t_pulse, t_end, 0.1)]
    k = 1
    for (ta, tb, dtmax) in segments
        integ = init(ODEProblem(f!, ρ, (ta, tb)), Tsit5(); reltol=reltol, abstol=abstol, dtmax=dtmax, dt=1e-10,
                     save_everystep=false)
        while k <= nt && t_save[k] <= tb
            t_save[k] > integ.t && step!(integ, t_save[k] - integ.t, true)
            record!(k, integ.u, t_save[k])
            k += 1
        end
        ρ = copy(integ.u)
        tb > integ.t && (step!(integ, tb - integ.t, true); ρ = copy(integ.u))
    end
    return (; P_e, cav_pops, flux, P_N)
end

# mode functions with the phase fixed: the largest-|v| point of each mode made real and positive
fix_phase(V) = reduce(hcat, [V[:, i] .* conj(V[argmax(abs.(V[:, i])), i]) ./ abs(V[argmax(abs.(V[:, i])), i]) for i in 1:size(V, 2)])
# save grid: log-spaced (the couplings and populations change fastest near t = 0, or through the pulse) plus linear
save_grid(t_end; t_fine_end=0.0, dt_fine=1.0) = sort(unique([0.0; exp.(range(log(1e-5), log(t_end), length=1500));
                                                             0:0.02:t_end; 0:dt_fine:t_fine_end; t_end]))

# ---------------- 2. spontaneous emission, dephasing 0.01: populations over time and temporal modes ----------------
if "sp_pops" in stages
    no_cavs, depha, t_end = 10, 0.01, 20.0
    file = joinpath(DATA_DIR, "sp_pops_ncav$(no_cavs)_dep$(round(Int, depha*10000))_tf$(Int(t_end)).jld2")
    if isfile(file)
        log("exists: $file")
    else
        wall = @elapsed begin
            # g2 grid 2dt/5 (the capture_photon couplings use dt/5; nᵢ change by ~1e-7, a quarter of the memory)
            gv_f, e_vals, (t_modes, V) = MPOFuncs.g2(gamma, depha, t_end, 2dt/5, no_cavs; n_eig=no_cavs, modes=true)
            t_save = save_grid(t_end)
            r = fock_evolve(gv_f, no_cavs, gamma, depha, t_save; excited=true, nmax=1)
        end
        log("sp_pops: $(round(wall, digits=1)) s, nᵢ = $(round.(e_vals, sigdigits=3)), final P_e = $(r.P_e[end])")
        jldsave(file; no_cavs, depha, t_end, t_save, r.P_e, r.cav_pops, r.flux, r.P_N, e_vals, t_modes,
                modes=fix_phase(V), wall)
    end
end

# ---------------- 3. driven emitter, τ = 0.01 (10 ps for a 1 ns lifetime), dephasing 0.01 ----------------
drv_ncav, drv_depha, drv_τ, drv_tend = 10, 0.01, 0.01, 20.0
# couplings on a 2dt/5 grid after the pulse (capture_photon_driven's default is dt/5): ~5000 points instead of ~10000,
# so the correlation matrix takes a quarter of the memory; the τ/10 grid through the pulse is the same
drv_couplings() = MPOFuncs.driven_couplings(drv_ncav, drv_depha, gamma, drv_τ, drv_tend, 2dt/5; modes=true)
drv_tag = "ncav$(drv_ncav)_dep$(round(Int, drv_depha*10000))_tau$(round(Int, drv_τ*1000))_tf$(Int(drv_tend))"
if "drv_pops" in stages
    file = joinpath(DATA_DIR, "drv_pops_$(drv_tag).jld2")
    if isfile(file)
        log("exists: $file")
    else
        wall = @elapsed begin
            gv_f, e_vals, Ω, t_pulse, Ω0, (t_modes, V) = drv_couplings()
            t_save = save_grid(drv_tend; t_fine_end=t_pulse, dt_fine=drv_τ/20)
            r = fock_evolve(gv_f, drv_ncav, gamma, drv_depha, t_save; excited=false, nmax=3, Ω=Ω, τ=drv_τ, t_pulse=t_pulse)
        end
        log("drv_pops: $(round(wall, digits=1)) s, Ω0 = $Ω0, final P(N) = $(r.P_N[end, :]), P_e = $(r.P_e[end])")
        jldsave(file; no_cavs=drv_ncav, depha=drv_depha, τ=drv_τ, t_end=drv_tend, t_save, r.P_e, r.cav_pops, r.flux,
                r.P_N, e_vals, t_modes, modes=fix_phase(V), Ω0, t_pulse, wall)
    end
end

# ---------------- 4. bond dimension during capture, driven emitter (MPO evolution) ----------------
# capture_photon_driven's own settings (cutoff 1e-12 after every step, Cash-Karp tol 1e-5): the 1e-16 evolution used for
# spontaneous emission is out of reach with 10 qutrit cavities. Several hours at 10 cavities.
if "drv_chi" in stages
    file = joinpath(DATA_DIR, "drv_chi_$(drv_tag).jld2")
    if isfile(file)
        log("exists: $file")
    else
        wall = @elapsed begin
            couplings = drv_couplings()[1:5]
            ph, s, e_vals, (t_hist, linkdims_hist, Ω0) = MPOFuncs.capture_photon_driven(drv_ncav, drv_depha, gamma, drv_τ, dt,
                drv_tend; couplings=couplings, progress_every=60.0)
        end
        log("drv_chi: $(round(wall/60, digits=1)) min, final χ $(linkdims_hist[end])")
        jldsave(file; no_cavs=drv_ncav, depha=drv_depha, τ=drv_τ, t_end=drv_tend, t_hist, linkdims_hist=collect.(linkdims_hist),
                e_vals, Ω0, t_pulse=couplings[4], wall)
    end
end
