#
# Runs the Bell state PEPS pipeline of BellState_PEPS.jl as functions, so the expensive generation and the cheap
# analysis can be run separately and old/new data compared. Paths are relative to the repo root.
#
#   julia +1.10.4 --project=. Code/Ch2_Code/BellState_PEPS_run.jl analyse  <data_dir> <plot_dir> [dep ...]
#       plots from saved PEPS blocks (default: whole DEP_LIST); eigenvalues (visibility) come from <data_dir> if
#       saved, else from g2
#   julia +1.10.4 --project=. Code/Ch2_Code/BellState_PEPS_run.jl generate <data_dir> [dep ...]
#       regenerates the PEPS blocks with the current capture_photon (default: whole DEP_LIST)
#   julia +1.10.4 --project=. Code/Ch2_Code/BellState_PEPS_run.jl compare  <old_plot_dir> <new_plot_dir> <plot_dir>
#       overlays the results.jld2 of two analyse runs
#
# Files in <data_dir> use the BellState_PEPS.jl names: peps_sites_dep<tag>no_cavs<n>.jld2 and
# peps_dep<tag>no_cavs<n>part_<i>.jld2 ("peps_top", "bottom"), tag = trunc(Int, dep*10000).
# generate also writes eigenvals_dep<tag>no_cavs<n>.jld2 ("eigenvals", "t_capture", "t_peps").
#

ENV["GKSwstype"] = "100"   # headless GR, so plots save without a display

using ITensors, ITensorMPS, JLD2, TensorOperations
using MPOFuncs
using Plots

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const GAMMA = 1.0
const NO_CAVS = 7
const DT = 0.01
const T_FINAL = 10.0
const DEP_LIST = [0:0.0025:0.02;]
const ERRORS = ("IX", "XI", "IZ", "ZI", "XZ", "ZX")

deptag(dep) = string(trunc(Int, dep*10000))
sites_file(dir, dep) = joinpath(dir, "peps_sites_dep$(deptag(dep))no_cavs$(NO_CAVS).jld2")
part_file(dir, dep, i) = joinpath(dir, "peps_dep$(deptag(dep))no_cavs$(NO_CAVS)part_$(i).jld2")
eig_file(dir, dep) = joinpath(dir, "eigenvals_dep$(deptag(dep))no_cavs$(NO_CAVS).jld2")

# ---------------------------------------------------------------------------------------------------------------
# generation (loop 1 of BellState_PEPS.jl)
# ---------------------------------------------------------------------------------------------------------------
function generate(data_dir, dep)
    mkpath(data_dir)
    t0 = time()
    mpo_i, sites_i, eigenvals = MPOFuncs.capture_photon(NO_CAVS, dep, GAMMA, DT, T_FINAL; progress=false)
    t_capture = time() - t0

    t0 = time()
    peps, peps_sites = MPOFuncs.bell_peps_init(mpo_i, sites_i, NO_CAVS)
    detect_mpo = MPOFuncs.detect_1100_anymode(peps_sites[2,:])
    jldsave(sites_file(data_dir, dep); peps_sites)
    comb = 1
    for i=0:NO_CAVS-1
        top, block, comb = MPOFuncs.bell_peps_mode!(peps, peps_sites, detect_mpo, i, comb)
        save(part_file(data_dir, dep, i+1), "peps_top", top, "bottom", block)
    end
    t_peps = time() - t0

    jldsave(eig_file(data_dir, dep); eigenvals, t_capture, t_peps)
    println("dep $dep: capture_photon $(round(t_capture/60, digits=2)) min, peps $(round(t_peps/60, digits=2)) min")
    flush(stdout)
end

# ---------------------------------------------------------------------------------------------------------------
# analysis (loops 2-4 of BellState_PEPS.jl), all values normalised by the herald probability
# ---------------------------------------------------------------------------------------------------------------
function analyse(data_dir, dep)
    peps_sites = load(sites_file(data_dir, dep), "peps_sites")
    tops = [load(part_file(data_dir, dep, i), "peps_top") for i=1:NO_CAVS]
    bottoms = [load(part_file(data_dir, dep, i), "bottom") for i=1:NO_CAVS]
    measure(op) = real(MPOFuncs.peps_measure(tops, bottoms, peps_sites, op))
    signal = peps_sites[1,:]

    prob = real(MPOFuncs.peps_measure(tops, bottoms, peps_sites))
    fidel = measure(MPOFuncs.ideal_bell(signal)) / prob
    # stabalizer_gen gives -XX, -ZZ, (ZX)(ZX) = -YY; zz and yy flipped so all three are +1 for the ideal Φ⁻
    stabxx, stabzz, stabyy = MPOFuncs.stabalizer_gen(signal)
    xx, zz, yy = measure(stabxx)/prob, -measure(stabzz)/prob, -measure(stabyy)/prob
    errs = Dict(e => measure(MPOFuncs.error_bell(e, signal))/prob for e in ERRORS)

    eigenvals = isfile(eig_file(data_dir, dep)) ? load(eig_file(data_dir, dep), "eigenvals") :
                MPOFuncs.photon_couplings(NO_CAVS, dep, GAMMA, DT, T_FINAL)[2]
    λ = eigenvals ./ sum(eigenvals)
    return (; dep, prob, fidel, xx, zz, yy, errs, λ, V=sum(λ.^2))
end

# Analytic fidelity F = (1 + V + V² + Q)/(6 - 2V), with V = Σnᵢ², Q = Σnᵢ⁴. F increases with Q, so the bounds are
# the extreme values of Q at fixed V (derivation in the "Analytic fidelity and its bounds" cell of Ch1.ipynb):
#   F_up:   Q ≤ (Σnᵢ²)² = V². Reached only at V = 1; approached by one mode holding √V and the rest spread thinly.
#   F_down: two modes, n = (a, 1-a), Q = V² - (1-V)²/2. A lower bound because V² - Q = 2Σ_{i<j}nᵢ²nⱼ² ≤
#           2(Σ_{i<j}nᵢnⱼ)² = (1-V)²/2. Tight only for V ≥ 1/2; below V ≈ 0.41 Q ≥ 0 or Q ≥ V³ is stronger.
# The Q term looks like it counts all four photons sharing any one mode (a mode-agnostic fidelity), whereas fidel is the
# overlap with ideal_bell (the Bell state with both photons in mode 1) on a photon kept to the NO_CAVS captured modes,
# so the analytic - numeric gap also includes photon weight outside mode 1.
F_exact(r) = (1 + r.V + r.V^2 + sum(r.λ.^4)) / (6 - 2r.V)
F_up(V) = (1 + V + 2V^2) / (6 - 2V)
F_down(V) = (1 + 4V + 3V^2) / (12 - 4V)

function savefig2(p, plot_dir, name)
    savefig(p, joinpath(plot_dir, name * ".pdf"))
    savefig(p, joinpath(plot_dir, name * ".png"))
end

function plot_results(res, plot_dir)
    d = [r.dep for r in res] .* 100
    V = [r.V for r in res]
    xl = "Dephasing rate (%)"

    p = plot(d, [r.fidel for r in res], marker=:circle, legend=false, xlabel=xl, ylabel="Fidelity of Bell state")
    savefig2(p, plot_dir, "bellstate_fidel")

    p = plot(xlabel=xl, ylabel="Stabiliser expectation")
    plot!(p, d, [r.xx for r in res], marker=:circle, label="−⟨XX⟩")
    plot!(p, d, [r.zz for r in res], marker=:circle, label="⟨ZZ⟩")
    plot!(p, d, [r.yy for r in res], marker=:circle, label="⟨YY⟩")
    savefig2(p, plot_dir, "bellstate_stabmeasure")

    p = plot(xlabel=xl, ylabel="Pauli error weight")
    for e in ERRORS
        plot!(p, d, [r.errs[e] for r in res], marker=:circle, label=e)
    end
    savefig2(p, plot_dir, "bellstate_errors")

    p = plot(V, [r.fidel for r in res], seriestype=:scatter, label="Numeric fidelity", xlabel="Visibility",
             ylabel="Fidelity of Bell state")
    plot!(p, V, F_exact.(res), label="Analytic fidelity")
    plot!(p, V, F_up.(V), label="Upper bound", ls=:dash)
    plot!(p, V, F_down.(V), label="Lower bound", ls=:dash)
    savefig2(p, plot_dir, "bellstate_fidel_vs_visibility")

    p = plot(V, 100 .* (F_exact.(res) .- [r.fidel for r in res]) ./ F_exact.(res), seriestype=:scatter,
             legend=false, xlabel="Visibility", ylabel="Analytic − numeric fidelity (%)")
    savefig2(p, plot_dir, "bellstate_fidel_error_percent")

    p = plot(d, [r.prob for r in res], marker=:circle, label="Herald probability", xlabel=xl, ylabel="Probability")
    hline!(p, [1/32], label="Ideal 1/32", ls=:dash)
    savefig2(p, plot_dir, "bellstate_herald_prob")
end

function run_analyse(data_dir, plot_dir, deps=DEP_LIST)
    mkpath(plot_dir)
    res = []
    for dep in deps
        t0 = time()
        r = analyse(data_dir, dep)
        push!(res, r)
        # 4F = 1 - <XX> + <ZZ> + <YY> for Φ⁻, a check on the signs
        println("dep $dep: P = $(round(r.prob, sigdigits=5)), F = $(round(r.fidel, sigdigits=5)), V = $(round(r.V, sigdigits=5)), ",
                "4F - (1+stabs) = $(round(4r.fidel - (1 + r.xx + r.zz + r.yy), sigdigits=3)), $(round(time()-t0, digits=1)) s")
        flush(stdout)
    end
    jldsave(joinpath(plot_dir, "results.jld2"); res)
    plot_results(res, plot_dir)
    println("plots saved to $plot_dir")
end

function run_compare(old_dir, new_dir, plot_dir)
    mkpath(plot_dir)
    old, new = load(joinpath(old_dir, "results.jld2"), "res"), load(joinpath(new_dir, "results.jld2"), "res")
    xl = "Dephasing rate (%)"
    for (name, f, yl) in (("fidel", r -> r.fidel, "Fidelity of Bell state"), ("prob", r -> r.prob, "Herald probability"),
                          ("visibility", r -> r.V, "Visibility"))
        p = plot(xlabel=xl, ylabel=yl)
        plot!(p, [r.dep*100 for r in old], f.(old), marker=:circle, label="old data (Mar 2025)")
        plot!(p, [r.dep*100 for r in new], f.(new), marker=:diamond, label="new capture_photon")
        savefig2(p, plot_dir, "compare_" * name)
    end
    println("dep   ΔF (new-old)   ΔP (new-old)   ΔV (new-old)")
    # pair by dep, so a new run over a subset of DEP_LIST still lines up with the old one
    for b in new
        i = findfirst(a -> isapprox(a.dep, b.dep), old)
        isnothing(i) && continue
        a = old[i]
        println(a.dep, "   ", round(b.fidel - a.fidel, sigdigits=3), "   ", round(b.prob - a.prob, sigdigits=3), "   ",
                round(b.V - a.V, sigdigits=3))
    end
    println("plots saved to $plot_dir")
end

if abspath(PROGRAM_FILE) == @__FILE__
    mode = ARGS[1]
    path(p) = isabspath(p) ? p : joinpath(ROOT, p)
    if mode == "analyse"
        run_analyse(path(ARGS[2]), path(ARGS[3]), length(ARGS) > 3 ? parse.(Float64, ARGS[4:end]) : DEP_LIST)
    elseif mode == "generate"
        deps = length(ARGS) > 2 ? parse.(Float64, ARGS[3:end]) : DEP_LIST
        for dep in deps
            generate(path(ARGS[2]), dep)
        end
    elseif mode == "compare"
        run_compare(path(ARGS[2]), path(ARGS[3]), path(ARGS[4]))
    end
end
