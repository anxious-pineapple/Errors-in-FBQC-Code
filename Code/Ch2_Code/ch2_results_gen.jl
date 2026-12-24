# Regenerates the Chapter 2 result data (Bell from spontaneous emission, Bell from the driven emitter, 3-GHZ),
# with the same calls, parameters and cache paths as the corresponding cells of Ch1.ipynb, and saves the measured
# results to Data/Ch2_results/*.jld2 for ch2_result_figs.jl.
# Run from the repo root:  julia -t 8 --project=. Code/Ch2_Code/ch2_results_gen.jl [bell] [ghz] [driven]
using MPOFuncs, JLD2
MPOFuncs.ITensors.disable_warn_order()

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const RES_DIR = joinpath(ROOT, "Data", "Ch2_results")
mkpath(RES_DIR)
gamma, dt, t_final = 1, 0.01, 10.0
stages = isempty(ARGS) ? ["bell", "ghz", "driven"] : ARGS
log(s) = (println(s); flush(stdout))

# ---------------- Bell, spontaneous emission (Ch1.ipynb "Bell state generator on the PEPS grid") ----------------
if "bell" in stages
    grid_dir = joinpath(ROOT, "Data", "BellState_grid") * "/"
    mkpath(grid_dir)
    grid_ncavs = (10, 20)
    depha_grid = collect(0:0.001:0.02)
    grid_keys = ("prob", "II", "-XX", "YY", "ZZ", "p_II", "p_IX", "p_IZ", "p_IY", "leak", "F_mode1")
    grid_res = Dict(n => Dict(k => Float64[] for k in grid_keys) for n in grid_ncavs)
    for depha in depha_grid
        t0 = time()
        _, e_all = MPOFuncs.g2(gamma, depha, t_final, 2dt/5, 1)
        for n in grid_ncavs
            file = grid_dir * "peps_grid_dep" * string(round(Int, depha*10000)) * "_ncav$(n)_tf$(Int(t_final)).jld2"
            if isfile(file)
                peps, gsites = load(file, "peps", "gsites")
            else
                mpo, sites, _ = MPOFuncs.create_photon_direct(n, depha, gamma, dt, t_final; eigenvals=e_all)
                peps, gsites = MPOFuncs.bell_grid_init(mpo, sites)
                MPOFuncs.bell_grid_circuit!(peps, gsites)
                jldsave(file; peps, gsites)
            end
            r = MPOFuncs.bell_grid_results(MPOFuncs.bell_grid_herald(peps, gsites)..., gsites)
            for k in grid_keys
                push!(grid_res[n][k], r[k])
            end
        end
        log("bell dephasing $depha  $(round(time() - t0, digits=1)) s")
    end
    jldsave(joinpath(RES_DIR, "bell.jld2"); depha_grid, grid_res)
end

# ---------------- 3-GHZ, spontaneous emission (Ch1.ipynb "GHZ state generator on the cylindrical PEPS grid") -------
if "ghz" in stages
    ghz_n = 3
    ghz_dir = joinpath(ROOT, "Data", "GHZ_grid") * "/"
    mkpath(ghz_dir)
    ghz_ncavs = (10, 20)
    depha_ghz = collect(0:0.001:0.02)
    ghz_signs = MPOFuncs.ghz_ideal_signs(ghz_n)
    ghz_res = Dict(n => Dict{String, Vector{Float64}}() for n in ghz_ncavs)
    for depha in depha_ghz
        t0 = time()
        _, e_all = MPOFuncs.g2(gamma, depha, t_final, 2dt/5, 1; n_eig=maximum(ghz_ncavs))
        for n in ghz_ncavs
            file = ghz_dir * "peps_ghz$(ghz_n)_dep" * string(round(Int, depha*10000)) * "_ncav$(n)_tf$(Int(t_final)).jld2"
            if isfile(file)
                peps, gsites = load(file, "peps", "gsites")
            else
                mpo, sites, _ = MPOFuncs.create_photon_direct(n, depha, gamma, dt, t_final; eigenvals=e_all)
                peps, gsites = MPOFuncs.ghz_grid_init(mpo, sites, ghz_n)
                MPOFuncs.ghz_grid_circuit!(peps, gsites, ghz_n)
                jldsave(file; peps, gsites)
            end
            r = MPOFuncs.ghz_grid_results(MPOFuncs.ghz_grid_herald(peps, gsites, ghz_n)..., gsites, ghz_n; signs=ghz_signs)
            for (k, v) in r
                push!(get!(ghz_res[n], k, Float64[]), v)
            end
        end
        log("ghz dephasing $depha  $(round(time() - t0, digits=1)) s")
        jldsave(joinpath(RES_DIR, "ghz_partial.jld2"); depha_ghz, ghz_res)
    end
    for n in ghz_ncavs, group in (("ZZI", "IZZ", "ZIZ"), ("YYX", "YXY", "XYY"), ("p_IXX", "p_IXI", "p_IIX"), ("p_ZXX", "p_ZXI", "p_ZIX"))
        @assert all(maximum(abs.(ghz_res[n][k] .- ghz_res[n][group[1]])) < 1e-6 for k in group) "$group differ"
    end
    jldsave(joinpath(RES_DIR, "ghz.jld2"); depha_ghz, ghz_res)
end

# ---------------- 3-GHZ analytic model (thesis App. ap:ghz), on the numerics' Γ grid; run with  ... ghz_analytic ----
# V_k = Σ nᵢᵏ over every g2 mode, normalised (as the Bell analytic curve, ch2_fidelity_fig.jl). For the truncation
# check also the K-mode versions the PEPS sees (create_photon_direct with the same g2 call as the "ghz" stage):
# η_K = Σ_{i≤K} nᵢ (the rest of the photon is lost) and Ṽ_k from the renormalised ñᵢ = nᵢ / η_K.
if "ghz_analytic" in stages
    depha_ga = collect(0:0.001:0.02)
    Vk(m) = Dict(k => sum(m .^ k) for k in (2, 3, 5))
    full = map(depha_ga) do depha
        n = MPOFuncs.g2(gamma, depha, t_final, 0.01, 1)[2]
        Vk(n ./ sum(n))
    end
    trunc = Dict(K => Any[] for K in (10, 20))
    for depha in depha_ga
        e = MPOFuncs.g2(gamma, depha, t_final, 2dt/5, 1; n_eig=20)[2]     # as the "ghz" stage
        for K in (10, 20)
            η = sum(e[1:K])
            push!(trunc[K], (eta=η, V=Vk(e[1:K] ./ η)))
        end
    end
    jldsave(joinpath(RES_DIR, "ghz_analytic.jld2"); depha_ga, full, trunc)
    log("ghz_analytic done")
end

# ---------------- GHZ leakage vs n (not in the default stages: run with  ... ch2_results_gen.jl ghzn) ---------------
# Only P_herald and ⟨I⊗n⟩ (leak = 1 - ⟨I⊗n⟩), not the 2^n stabilisers. Exact column sweep (ghz_grid_measure) for
# n ≤ 4, boundary MPS (ghz_grid_measure_bmps, checked against exact to ~1e-13 in GHZ_tester.ipynb) above that; at
# n = 4 both are computed as a check. PEPS cached in Data/GHZ_grid with the same names as the 3-GHZ sweep.
if "ghzn" in stages
    ghz_dir = joinpath(ROOT, "Data", "GHZ_grid") * "/"
    mkpath(ghz_dir)
    ghzn_list = parse.(Int, split(get(ENV, "GHZN_LIST", "2,3,4,5,6"), ","))
    ghzn_ncav = parse(Int, get(ENV, "GHZN_NCAV", "20"))
    depha_ghzn = collect(0:0.0025:0.02)
    ghzn_res = Dict(nq => Dict("prob" => Float64[], "leak" => Float64[]) for nq in ghzn_list)
    ghzn_check = Dict{Tuple{Int, Float64}, Float64}()    # (n = 4, dephasing) => |leak_bmps - leak_exact|
    for depha in depha_ghzn
        _, e_all = MPOFuncs.g2(gamma, depha, t_final, 2dt/5, 1; n_eig=ghzn_ncav)
        mpo, sites = nothing, nothing
        for nq in ghzn_list
            t0 = time()
            file = ghz_dir * "peps_ghz$(nq)_dep" * string(round(Int, depha*10000)) * "_ncav$(ghzn_ncav)_tf$(Int(t_final)).jld2"
            if isfile(file)
                peps, gsites = load(file, "peps", "gsites")
            else
                isnothing(mpo) && ((mpo, sites, _) = MPOFuncs.create_photon_direct(ghzn_ncav, depha, gamma, dt, t_final; eigenvals=e_all))
                peps, gsites = MPOFuncs.ghz_grid_init(mpo, sites, nq)
                MPOFuncs.ghz_grid_circuit!(peps, gsites, nq)
                jldsave(file; peps, gsites)
            end
            tops, pairs = MPOFuncs.ghz_grid_herald(peps, gsites, nq)
            idop = MPOFuncs.bell_grid_op("I"^nq, gsites)
            leak_with(meas) = (p = real(meas(tops, pairs, gsites, nq)); (p, 1 - real(meas(tops, pairs, gsites, nq, idop)) / p))
            prob, leak = leak_with(nq <= 4 ? MPOFuncs.ghz_grid_measure : MPOFuncs.ghz_grid_measure_bmps)
            if nq == 4
                ghzn_check[(nq, depha)] = abs(leak_with(MPOFuncs.ghz_grid_measure_bmps)[2] - leak)
            end
            push!(ghzn_res[nq]["prob"], prob); push!(ghzn_res[nq]["leak"], leak)
            log("ghzn n=$nq dephasing $depha  leak $(round(leak, digits=6))  $(round(time() - t0, digits=1)) s")
        end
        jldsave(joinpath(RES_DIR, "ghzn_partial.jld2"); depha_ghzn, ghzn_res, ghzn_ncav, ghzn_check)
    end
    jldsave(joinpath(RES_DIR, "ghzn.jld2"); depha_ghzn, ghzn_res, ghzn_ncav, ghzn_check)
end

# ---------------- Bell, driven emitter (Ch1.ipynb "Bell state from a driven photon") ----------------
if "driven" in stages
    drv_dir = joinpath(ROOT, "Data", "BellState_driven") * "/"
    mkpath(drv_dir)
    τ_drv = 0.01
    drv_ncav = 10
    drv_cut = 1e-8
    depha_drv = collect(0:0.0025:0.02)
    drv_keys = ("prob", "II", "-XX", "YY", "ZZ", "p_II", "p_IX", "p_IZ", "p_IY", "leak", "F_mode1")
    drv_res = Dict(k => Float64[] for k in drv_keys)
    undrv_res = Dict(k => Float64[] for k in drv_keys)
    drv_P = Vector{Vector{Float64}}()
    for depha in depha_drv
        t0 = time()
        dtag = string(round(Int, depha*10000))
        tag = "tau$(round(Int, τ_drv*10000))_dep$(dtag)_ncav$(drv_ncav)_tf$(Int(t_final)).jld2"
        res_file = drv_dir * "res_" * tag
        if isfile(res_file)
            r, P = load(res_file, "r", "P")
        else
            peps_file, ph_file = drv_dir * "peps_" * tag, drv_dir * "photon_" * tag
            if isfile(peps_file)
                peps, gsites, P = load(peps_file, "peps", "gsites", "P")
            else
                if isfile(ph_file)
                    ph, s, P = load(ph_file, "photon", "sites", "P")
                else
                    ph, s, _, info = MPOFuncs.driven_photon_fock(drv_ncav, depha, gamma, τ_drv, dt, t_final; cutoff=drv_cut)
                    P = info[2]
                    jldsave(ph_file; photon=ph, sites=s, P)
                end
                peps, gsites = MPOFuncs.bell_grid_init(ph, s)
                MPOFuncs.bell_grid_circuit!(peps, gsites)
                jldsave(peps_file; peps, gsites, P)
            end
            r = MPOFuncs.bell_grid_results(MPOFuncs.bell_grid_herald(peps, gsites)..., gsites)
            r["max_imag"] < 1e-6 || error("dephasing $depha: complex stabilisers ($(r["max_imag"])); delete $peps_file and re-run")
            jldsave(res_file; r, P)
        end
        push!(drv_P, P)
        for k in drv_keys
            push!(drv_res[k], r[k])
        end
        file = joinpath(ROOT, "Data", "BellState_grid", "peps_grid_dep$(dtag)_ncav$(drv_ncav)_tf$(Int(t_final)).jld2")
        if isfile(file)
            peps, gsites = load(file, "peps", "gsites")
        else
            mpo, sites, _ = MPOFuncs.create_photon_direct(drv_ncav, depha, gamma, dt, t_final)
            peps, gsites = MPOFuncs.bell_grid_init(mpo, sites)
            MPOFuncs.bell_grid_circuit!(peps, gsites)
            jldsave(file; peps, gsites)
        end
        r = MPOFuncs.bell_grid_results(MPOFuncs.bell_grid_herald(peps, gsites)..., gsites)
        for k in drv_keys
            push!(undrv_res[k], r[k])
        end
        log("driven dephasing $depha  $(round(time() - t0, digits=1)) s")
        jldsave(joinpath(RES_DIR, "driven_partial.jld2"); depha_drv, drv_res, undrv_res, drv_P)
    end
    jldsave(joinpath(RES_DIR, "driven.jld2"); depha_drv, drv_res, undrv_res, drv_P)
end
