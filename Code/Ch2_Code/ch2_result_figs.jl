# Chapter 2 result figures (three panels each, against the dephasing rate Γ) from the data that
# ch2_results_gen.jl saves in Data/Ch2_results/:
#   (a) stabilisers normalised by ⟨I⊗n⟩, (b) leakage, Pauli error rates conditioned on the qubit subspace and 1 - F,
#   (c) heralding probability, with the ideal value and P_herald·⟨I⊗n⟩ (herald inside the qubit subspace).
# Written over the thesis's Chapter2/FigCh2/*.png. Run from the repo root:  julia --project=. Code/Ch2_Code/ch2_result_figs.jl
ENV["JULIA_CONDAPKG_BACKEND"] = "Null"
haskey(ENV, "JULIA_PYTHONCALL_EXE") || (ENV["JULIA_PYTHONCALL_EXE"] = "/opt/miniconda3/bin/python3")
occursin("/Library/TeX/texbin", ENV["PATH"]) || (ENV["PATH"] = "/Library/TeX/texbin:" * ENV["PATH"])
import PythonPlot as plt
using JLD2, Printf

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const RES_DIR = joinpath(ROOT, "Data", "Ch2_results")
const FIG_DIR = normpath(joinpath(ROOT, "..", "69cbd25b7a0b6291efb51031", "Chapter2", "FigCh2"))
plt.matplotlib.style.use(joinpath(ROOT, "Code", "physrev.mplstyle"))
const FIGSIZE = (3.4, 2.4)
const XLAB = raw"Dephasing rate $\Gamma$ ($\gamma$)"
isdir(FIG_DIR) || error("figure folder not found: $FIG_DIR")

function save(fig, name)
    fig.savefig(joinpath(FIG_DIR, name * ".png"), dpi=200, bbox_inches="tight")
    plt.pyplot.close(fig)
    println("saved ", name, ".png")
end
# ⟨-XX⟩ and ⟨YY⟩ (Bell) nearly coincide: the first is drawn as larger open squares on top, so both show
open_sq = (marker="s", ms=4, mfc="none", mew=0.8, zorder=3)
dot = (marker="o", ms=2)

# ---------------------------------------------------------------- shared panels
# (a) stabilisers / ⟨I⊗n⟩. series: (key, label, marker style); runs: (results, line style, legend name)
function stab_panel(x, runs, series, id, title)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for (k, (s, lab, mk)) in enumerate(series), (j, (res, ls, _)) in enumerate(runs)
        y = res[s] ./ res[id]
        if j == 1
            ax.plot(x, y; color="C$(k-1)", ls=ls, lw=1.0, label=lab, mk...)
        else
            ax.plot(x, y, color="C$(k-1)", ls=ls, lw=0.8)
        end
    end
    for (j, (_, ls, name)) in enumerate(runs)
        ax.plot([], [], color="grey", ls=ls, lw=j == 1 ? 1.0 : 0.8, label=name)
    end
    idl = "\\langle $id\\rangle"
    ax.set_xlabel(XLAB)
    ax.set_ylabel("\$\\langle S\\rangle / $idl\$ (normalised)")
    ax.set_title(title)
    ax.legend(frameon=false, ncol=2, fontsize=7)
    return fig
end

# (b) error budget: the leakage p_leak = 1 - ⟨I⊗n⟩, the Pauli error rates conditioned on being in the qubit subspace
# (p_E / ⟨I⊗n⟩), and the infidelity 1 - F = 1 - p_I⊗n in black. The conditional rates do not add up to 1 - F directly:
# 1 - F = p_leak + (1 - p_leak)(p_x + p_y + p_z). runs: (rates, line style, legend name); the first is drawn solid with
# markers, any other dashed. sq: the rate drawn as open squares on top (it would hide under another curve).
# extra: further reference curves (y, label, colour, line style).
function err_panel(x, runs, title; sq, extra=())
    series = (("px", raw"$p_x$"), ("py", raw"$p_y$"), ("pz", raw"$p_z$"), ("leak", raw"$p_{leak}$"), ("infid", raw"$1-F$"))
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for (j, (q, ls, _)) in enumerate(runs), (k, (key, lab)) in enumerate(series)
        c = key == "infid" ? "k" : "C$(k-1)"
        sty = j > 1 ? (lw=0.8,) : key == sq ? (lw=1.0, open_sq...) : (lw=1.0, dot...)
        ax.plot(x, q[key]; color=c, ls=ls, label=j == 1 ? lab : nothing, sty...)
    end
    for (y, lab, c, ls) in extra
        ax.plot(x, y; color=c, ls=ls, lw=1.2, label=lab, zorder=4)   # on top: it can lie on a data curve
    end
    if length(runs) > 1
        for (j, (_, ls, name)) in enumerate(runs)
            ax.plot([], [], color="grey", ls=ls, lw=j == 1 ? 1.0 : 0.8, label=name)
        end
    end
    ax.set_xlabel(XLAB)
    ax.set_ylabel("Error probability")
    ax.set_title(title)
    ax.legend(frameon=false, ncol=2, fontsize=6)
    return fig
end

# (c) heralding probability. runs: (results, colour, line style, name)
function prob_panel(x, runs, id, ideal, ideal_lab, title)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.axhline(ideal, color="k", lw=0.8, ls="--", label="Ideal ($ideal_lab)")
    for (res, c, ls, name) in runs
        ax.plot(x, res["prob"]; color=c, ls=ls, lw=0.8, marker="o", ms=2.5, label="\$P_\\mathrm{herald}\$, $name")
        ax.plot(x, res["prob"] .* res[id]; color=c, ls=ls, lw=0.8, marker="s", ms=3, mfc="none", mew=0.7,
                label="\$P_\\mathrm{herald}\\langle $id\\rangle\$, $name")
    end
    ax.set_xlabel(XLAB)
    ax.set_ylabel("Probability")
    ax.set_title(title)
    ax.legend(frameon=false, fontsize=6)
    return fig
end

# Bell: ⟨-XX⟩ and ⟨YY⟩ agree to < 3e-4 (normalised), so they are drawn as one curve, their mean.
merge_xxyy!(r) = (r["-XX~YY"] = (r["-XX"] .+ r["YY"]) ./ 2; r)
bell_series = (("-XX~YY", raw"$\langle -XX\rangle \approx \langle YY\rangle$", dot), ("ZZ", raw"$\langle ZZ\rangle$", dot))
# Error rates for panel (b), conditioned on the qubit subspace. Bell: p_x = p_IX/⟨II⟩, p_y = p_IY/⟨II⟩, p_z = p_IZ/⟨II⟩.
function bell_rates(r)
    II = r["II"]
    return Dict("px" => r["p_IX"] ./ II, "py" => r["p_IY"] ./ II, "pz" => r["p_IZ"] ./ II, "leak" => r["leak"],
                "infid" => 1 .- r["p_II"])
end
# GHZ-basis errors: Z on any qubit gives the same state (one weight, p_ZII); X on qubit 1, 2, 3 are p_IXX, p_IXI, p_IIX
# and Y on qubit 1, 2, 3 are p_ZXX, p_ZXI, p_ZIX (X on a set ≡ X on its complement). p_x and p_y are the X and Y
# weights summed over the three qubits, so that with p_z and the leakage they make up the whole infidelity.
function ghz_rates(r)
    III = r["III"]
    return Dict("px" => (r["p_IXX"] .+ r["p_IXI"] .+ r["p_IIX"]) ./ III, "py" => (r["p_ZXX"] .+ r["p_ZXI"] .+ r["p_ZIX"]) ./ III,
                "pz" => r["p_ZII"] ./ III, "leak" => r["leak"], "infid" => 1 .- r["p_III"])
end
# largest |(1 - F) - (p_leak + (1 - p_leak)(p_x + p_y + p_z))| over the sweep
resid(q) = maximum(abs.(q["infid"] .- (q["leak"] .+ (1 .- q["leak"]) .* (q["px"] .+ q["py"] .+ q["pz"]))))
checks = Dict{String, Float64}()

# ---------------------------------------------------------------- Bell, spontaneous emission
if isfile(joinpath(RES_DIR, "bell.jld2"))
    depha_grid, grid_res = load(joinpath(RES_DIR, "bell.jld2"), "depha_grid", "grid_res")
    b, s = merge_xxyy!(grid_res[20]), merge_xxyy!(grid_res[10])
    save(stab_panel(depha_grid, ((b, "-", "20 cavities"), (s, "--", "10 cavities")), bell_series, "II",
                    "Bell state stabilisers (normalised)"), "BellStateStab")
    save(err_panel(depha_grid, ((bell_rates(b), "-", "20 cavities"),),
                   "Bell state errors (20 cavities)"; sq="px"), "BellStateErrors")
    save(prob_panel(depha_grid, ((b, "C0", "-", "20 cav"), (s, "C1", "--", "10 cav")), "II", 1/32, "1/32",
                    "Bell state heralding probability"), "BellStatePropb")
    for n in (20, 10)
        checks["Bell $n cav"] = resid(bell_rates(grid_res[n]))
    end
end

# ---------------------------------------------------------------- Bell, driven emitter
if isfile(joinpath(RES_DIR, "driven.jld2"))
    depha_drv, drv_res, undrv_res = load(joinpath(RES_DIR, "driven.jld2"), "depha_drv", "drv_res", "undrv_res")
    merge_xxyy!(drv_res); merge_xxyy!(undrv_res)
    save(stab_panel(depha_drv, ((drv_res, "-", "Driven"), (undrv_res, "--", "Undriven")), bell_series, "II",
                    "Bell state stabilisers, driven (normalised)"), "BellDrivStab")
    # driven only, with the spontaneous-emission (undriven, 10 cav) leakage for comparison: dephasing shifts both
    # leakages by the same amount. The undriven Pauli rates sit on the driven ones (within 2e-4), so they are left out.
    save(err_panel(depha_drv, ((bell_rates(drv_res), "-", "Driven"),), "Bell state errors, driven (10 cavities)";
                   sq="px", extra=((undrv_res["leak"], raw"$p_{leak}$ (spont.)", "grey", "--"),)), "BellDrivError")
    save(prob_panel(depha_drv, ((drv_res, "C0", "-", "driven"), (undrv_res, "C1", "--", "undriven")), "II",
                    1/32, "1/32", "Bell heralding probability, driven (10 cav.)"), "BellDrivProb")
    checks["Driven"] = resid(bell_rates(drv_res))
    checks["Undriven"] = resid(bell_rates(undrv_res))
end

# ---------------------------------------------------------------- 3-GHZ, spontaneous emission
if isfile(joinpath(RES_DIR, "ghz.jld2"))
    depha_ghz, ghz_res = load(joinpath(RES_DIR, "ghz.jld2"), "depha_ghz", "ghz_res")
    b, s = ghz_res[20], ghz_res[10]
    ghz_series = (("-XXX", raw"$\langle -XXX\rangle$", dot), ("ZZI", raw"$\langle ZZI\rangle$ (and perms.)", dot))
    save(stab_panel(depha_ghz, ((b, "-", "20 cavities"), (s, "--", "10 cavities")), ghz_series, "III",
                    "3-GHZ stabilisers (normalised)"), "GHZStab")
    # analytic 1 - F (thesis App. ap:ghz, F = (1 + 3V² + V₃ + 3V₅) / (4(5 - 3V)), V_k = Σnᵢᵏ over every mode),
    # from ch2_results_gen.jl ghz_analytic
    ghz_an = []
    if isfile(joinpath(RES_DIR, "ghz_analytic.jld2"))
        depha_ga, Vfull = load(joinpath(RES_DIR, "ghz_analytic.jld2"), "depha_ga", "full")
        depha_ga ≈ depha_ghz || error("ghz_analytic.jld2 is on a different Γ grid")
        push!(ghz_an, ([1 - (1 + 3V[2]^2 + V[3] + 3V[5]) / (4 * (5 - 3V[2])) for V in Vfull], "analytic", "0.65", ":"))
    end
    save(err_panel(depha_ghz, ((ghz_rates(b), "-", "20 cavities"),),
                   "3-GHZ errors (20 cavities)"; sq="pz", extra=ghz_an), "GHZErrors")
    save(prob_panel(depha_ghz, ((b, "C0", "-", "20 cav"), (s, "C1", "--", "10 cav")), "III", 2.0^-8, "\$2^{-8}\$",
                    "3-GHZ heralding probability"), "GHZProb")
    for n in (20, 10)
        checks["GHZ $n cav"] = resid(ghz_rates(ghz_res[n]))
    end
end

# ---------------------------------------------------------------- GHZ leakage vs n (ch2_results_gen.jl ghzn)
if isfile(joinpath(RES_DIR, "ghzn.jld2"))
    depha_ghzn, ghzn_res, ghzn_ncav = load(joinpath(RES_DIR, "ghzn.jld2"), "depha_ghzn", "ghzn_res", "ghzn_ncav")
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for (k, nq) in enumerate(sort(collect(keys(ghzn_res))))
        lab = nq == 2 ? raw"$n = 2$ (Bell)" : "\$n = $nq\$"
        ax.plot(depha_ghzn, ghzn_res[nq]["leak"]; color="C$(k-1)", lw=1.0, label=lab, dot...)
    end
    ax.set_xlabel(XLAB)
    ax.set_ylabel(raw"Leakage $1-\langle I^{\otimes n}\rangle$")
    ax.set_title("GHZ leakage ($ghzn_ncav cavities)")
    ax.legend(frameon=false, fontsize=7)
    save(fig, "GHZLeakage")
end

println("\nmax |(1 - F) - (p_leak + (1 - p_leak)(p_x + p_y + p_z))| over the sweep:")
for (k, v) in sort(collect(checks))
    @printf("  %-14s %.1e\n", k, v)
end
