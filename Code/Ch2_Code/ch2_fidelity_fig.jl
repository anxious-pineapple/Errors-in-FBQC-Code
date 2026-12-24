# FidelityBell.png: Bell state fidelity against dephasing, PEPS (numeric) vs analytic, from Ch1.ipynb cells 68-69.
#   numeric  F = p_II = (⟨II⟩ - ⟨XX⟩ + ⟨YY⟩ + ⟨ZZ⟩)/4, from Data/Ch2_results/{bell,driven}.jld2 (ch2_results_gen.jl)
#   analytic F = (1 + V + V² + V₄) / (2(3 - V)) (thesis App. Bell, Eq. ap:bell:eq:FL), V = Σmᵢ², V₄ = Σmᵢ⁴, where mᵢ are
#            the photon's temporal-mode populations normalised by the total photon number: g2 modes for spontaneous
#            emission, driven_couplings modes (Gaussian π-pulse, σ = 0.01/γ) for the driven emitter.
# The analytic values (≈ 1 min) are cached in Data/Ch2_results/fidelity_analytic.jld2;
# delete that file to recompute. Run from the repo root:  julia --project=. Code/Ch2_Code/ch2_fidelity_fig.jl
ENV["JULIA_CONDAPKG_BACKEND"] = "Null"
haskey(ENV, "JULIA_PYTHONCALL_EXE") || (ENV["JULIA_PYTHONCALL_EXE"] = "/opt/miniconda3/bin/python3")
occursin("/Library/TeX/texbin", ENV["PATH"]) || (ENV["PATH"] = "/Library/TeX/texbin:" * ENV["PATH"])
using JLD2, Printf

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const RES_DIR = joinpath(ROOT, "Data", "Ch2_results")
const FIG_DIR = normpath(joinpath(ROOT, "..", "69cbd25b7a0b6291efb51031", "Chapter2", "FigCh2"))
const AN_FILE = joinpath(RES_DIR, "fidelity_analytic.jld2")
const σ_DRV = 0.01           # driven pulse width (standard deviation of the Gaussian Ω(t)), in 1/γ

moments(n, ntot) = (m = n ./ ntot; (sum(m .^ 2), sum(m .^ 4)))
F_analytic(V, V4) = (1 + V + V^2 + V4) / (2 * (3 - V))

depha_se, se_res = load(joinpath(RES_DIR, "bell.jld2"), "depha_grid", "grid_res")
depha_drv, drv_res = load(joinpath(RES_DIR, "driven.jld2"), "depha_drv", "drv_res")

if !isfile(AN_FILE)
    include(joinpath(ROOT, "src", "MPOFuncs.jl")); using .MPOFuncs
    QO = MPOFuncs.QuantumOptics
    # photons emitted up to t_fin, γ∫⟨σ₊σ₋⟩dt = Σnᵢ over every mode: driven_couplings returns only the modes asked for,
    # and normalising by their sum alone would make V too large
    function driven_total_photons(Ω0, τ, depha; t_fin=10.0)
        b = QO.SpinBasis(1//2)
        a, at = QO.sigmam(b), QO.sigmap(b)
        H = QO.TimeDependentSum((t -> Ω0 * exp(-(t-5τ)^2 / (2τ^2)) / 2) => at + a)
        ts = [range(0, 10τ; length=1001); range(10τ, t_fin; length=4001)[2:end]]
        _, ρs = QO.timeevolution.master_dynamic(ts, QO.dm(QO.spindown(b)), H, [a, sqrt(depha/2)*QO.sigmaz(b)];
                                                dtmax=τ/10, abstol=1e-10, reltol=1e-10)
        p = real.(QO.expect(at*a, ρs))
        return sum((p[1:end-1] .+ p[2:end]) ./ 2 .* diff(ts))
    end
    se_at(ds) = map(ds) do depha                    # every g2 mode, so Σnᵢ is the total
        n = MPOFuncs.g2(1, depha, 10.0, 0.01, 1)[2]
        (moments(n, sum(n))..., sum(n), sum(n))
    end
    se, se_drvgrid = se_at(depha_se), se_at(depha_drv)   # the second only for the driven/spontaneous comparison
    drv = map(depha_drv) do depha
        t = @elapsed begin
            _, n, _, _, Ω0 = MPOFuncs.driven_couplings(10, depha, 1, σ_DRV, 10.0, 0.01)
            ntot = driven_total_photons(Ω0, σ_DRV, depha)
        end
        @printf("driven analytic, dephasing %.4f: %.0f s\n", depha, t)
        (moments(n, ntot)..., sum(n), ntot)
    end
    jldsave(AN_FILE; se, se_drvgrid, drv)
end
se, se_drvgrid, drv = load(AN_FILE, "se", "se_drvgrid", "drv")
an_se = [F_analytic(v[1], v[2]) for v in se]
an_drv = [F_analytic(v[1], v[2]) for v in drv]
num_se = Dict(nc => se_res[nc]["p_II"] for nc in (10, 20))
num_drv = drv_res["p_II"]

println("\n   Γ    | spont: V        F_an    | driven: V        V4       Σn(10 modes) n_tot    F_an    F_num   F_num-F_an | F_an drv/spont")
for (i, d) in enumerate(depha_drv)
    v = se_drvgrid[i]; a = F_analytic(v[1], v[2])
    @printf("%.4f | %.6f %.5f | %.6f %.6f %.6f %.6f %.5f %.5f %+.5f | %.5f\n", d, v[1], a, drv[i][1], drv[i][2],
            drv[i][3], drv[i][4], an_drv[i], num_drv[i], num_drv[i] - an_drv[i], an_drv[i] / a)
end

# ---------------------------------------------------------------- figure (as Ch1.ipynb cell 69)
import PythonPlot as plt
plt.matplotlib.style.use(joinpath(ROOT, "Code", "physrev.mplstyle"))
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=true)
fid_style = Dict(10 => ("#2a78d6", "o"), 20 => ("#eb6834", "x"))
fid_dots(ax, x, y, nc; lab="", ms=3.5) = ax.plot(x, y, color=fid_style[nc][1], ls="none", marker=fid_style[nc][2], ms=ms,
                                                 mew=0.8, label=lab)
# (title, x, analytic, inset y range, inset y ticks, sets = (numeric F, cavities, label)); the driven inset range is
# 10x the spontaneous one
fid_panels = (("Spontaneous emission", depha_se, an_se, (-1.4, 0.2), [-1, -0.5, 0],
               [(num_se[nc], nc, "PEPS, $nc cavities") for nc in (10, 20)]),
              (raw"Driven ($\sigma = 0.01/\gamma$)", depha_drv, an_drv, (-14, 2), [-10, -5, 0],
               [(num_drv, 10, "PEPS, 10 cavities")]))
for (k, (title, x, an, ylims, yticks, sets)) in enumerate(fid_panels)
    ax = axs[k-1]   # Python indexing
    ins = ax.inset_axes([0.15, 0.11, 0.36, 0.32])
    ax.plot(x, an, color="k", ls="-", lw=1.0, label="Analytic")
    ins.axhline(0, color="k", ls="-", lw=0.8)
    for (num, nc, lab) in sets
        fid_dots(ax, x, num, nc; lab=lab)
        fid_dots(ins, x, 1e3 .* (num .- an), nc; ms=2)
    end
    ax.set_title(title)
    ax.set_xlabel(raw"Dephasing rate ($\gamma$)")
    ax.legend(frameon=false, fontsize=7)
    ins.set_xlim(-0.001, 0.021); ins.set_ylim(ylims...); ins.set_yticks(yticks)
    ins.set_xticks([0, 0.01, 0.02]); ins.set_xticklabels(["0", "0.01", "0.02"])
    ins.tick_params(labelsize=6)
    ins.set_title(raw"$(F_\mathrm{num} - F_\mathrm{an})\times 10^3$", fontsize=6.5, pad=3)
end
axs[0].set_ylabel("Bell state fidelity")
axs[0].set_ylim(0.87, 1.005)       # shared, so the two sources can be compared; room below for the insets
fig.tight_layout()
fig.savefig(joinpath(FIG_DIR, "FidelityBell.png"), dpi=200, bbox_inches="tight")
println("saved FidelityBell.png")
