# Chapter 1 photon-generation figures, from the data ch1_figs_gen.jl caches in Data/Ch1_figs/. Saved as PDF in Plots/.
# A figure whose data file is missing is skipped with a message, so this can be re-run as the heavy stages finish.
# Run from the repo root:  julia --project=. Code/Ch2_Code/ch1_figs.jl [png_dir]   (png_dir: also save PNG previews there)
ENV["JULIA_CONDAPKG_BACKEND"] = "Null"
haskey(ENV, "JULIA_PYTHONCALL_EXE") || (ENV["JULIA_PYTHONCALL_EXE"] = "/opt/miniconda3/bin/python3")
for texbin in ("/Library/TeX/texbin", joinpath(homedir(), "Library", "TinyTeX", "bin", "universal-darwin"))
    isdir(texbin) && !occursin(texbin, ENV["PATH"]) && (ENV["PATH"] = texbin * ":" * ENV["PATH"])
end
import PythonPlot as plt
using JLD2

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const DATA_DIR = joinpath(ROOT, "Data", "Ch1_figs")
const FIG_DIR = joinpath(ROOT, "Plots")
const PNG_DIR = isempty(ARGS) ? nothing : ARGS[1]
plt.matplotlib.style.use(joinpath(ROOT, "Code", "physrev.mplstyle"))
mpl = plt.matplotlib
tick = mpl.ticker

function save(fig, name)
    fig.savefig(joinpath(FIG_DIR, name * ".pdf"), bbox_inches="tight")
    isnothing(PNG_DIR) || fig.savefig(joinpath(PNG_DIR, name * ".png"), dpi=200, bbox_inches="tight")
    plt.pyplot.close(fig)
    println("saved Plots/", name, ".pdf")
end
function load_or_skip(name)
    file = joinpath(DATA_DIR, name)
    isfile(file) && return load(file)
    println("skipped: no Data/Ch1_figs/", name)
    return nothing
end

# colours: emitter dark blue, cavity i on viridis from blue (cavity 1) to green (last cavity), the same ramp as the
# bond-dimension-vs-time plots; ⟨L₀†L₀⟩ grey dotted; drive red
const EMITTER = "#0b2a6f"
cav_colour(i, n) = mpl.colors.to_hex(mpl.colormaps["viridis"](0.3 + 0.55 * (i - 1) / max(n - 1, 1)))
# discrete colour bar for the cavity index, instead of n legend entries
function cavity_colourbar(fig, ax, n; label="Cavity")
    cmap = mpl.colors.ListedColormap([cav_colour(i, n) for i in 1:n])
    norm = mpl.colors.BoundaryNorm(collect(0.5:1:n+0.5), n)
    cb = fig.colorbar(mpl.cm.ScalarMappable(cmap=cmap, norm=norm), ax=ax, pad=0.02, aspect=25)
    cb.set_ticks(n <= 10 ? collect(1:n) : collect(1:2:n)); cb.minorticks_off()
    cb.set_label(label)
    return cb
end
# centred average over steps, the window shrinking at the two ends
moving_avg(y, half) = [sum(y[max(1, k-half):min(end, k+half)]) / length(max(1, k-half):min(length(y), k+half)) for k in eachindex(y)]
integer_y!(ax) = (ax.yaxis.set_major_locator(tick.MaxNLocator(integer=true)); ax.yaxis.set_minor_locator(tick.NullLocator()))

# ---------------------------------------------------------------- bond dimension figures
# Profile along the chain: a grey line per change of profile, shaded by log t; t = 0 light blue, final step blue.
function bonddim_profile(d, title)
    t_hist, ld = d["t_hist"], d["linkdims_hist"]
    snap = [i for i in 2:length(t_hist)-1 if ld[i] != ld[i+1]]
    bonds = 1:length(ld[end])
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    greys = mpl.colormaps["Greys"]
    t_lo, t_hi = t_hist[2], t_hist[end]
    shade(t) = 0.25 + 0.6 * clamp(log(t / t_lo) / log(t_hi / t_lo), 0, 1)
    for i in snap
        ax.plot(bonds, ld[i], color=greys(shade(t_hist[i])), ls="-", lw=1.0, marker="o", ms=2)
    end
    ax.plot(bonds, ld[1], color="#8EC9F0", ls="-", lw=1.5, marker="o", ms=3, zorder=3, label=raw"$t = 0$")
    ax.plot(bonds, ld[end], color="C0", ls="-", lw=1.5, marker="o", ms=3, zorder=3, label=raw"$t = t_\mathrm{final}$")
    cmap = mpl.colors.ListedColormap([mpl.colors.to_hex(greys(f)) for f in range(0.25, 0.85, length=256)])
    fig.colorbar(mpl.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.LogNorm(t_lo, t_hi)), ax=ax, label=raw"$t$ ($1/\gamma$)", pad=0.02)
    integer_y!(ax)
    ax.xaxis.set_minor_locator(tick.NullLocator())
    ax.set_xticks(collect(bonds))
    ax.set_xlabel("Bond along chain")
    ax.set_ylabel(raw"Bond dimension ($\chi$)")
    ax.set_title(title)
    ax.legend(frameon=false)
    return fig
end

# χ of each bond against time: raw values as faint points, centred average over 11 steps as lines. Two panels sharing
# the χ axis: log time up to t_split (fast early changes, tiny adaptive steps), linear after (emitter decay).
function bonddim_time(d, title; t_split=1.0, shade=nothing)
    t_hist, ld = d["t_hist"], reduce(hcat, d["linkdims_hist"])'
    nb = size(ld, 2)
    t_end = t_hist[end]
    fig, axs = plt.subplots(1, 2, figsize=(3.4, 2.4), sharey=true, gridspec_kw=Dict("width_ratios" => [3, 2], "wspace" => 0.06))
    ax_log, ax_lin = axs
    bond_colour(b) = mpl.colors.to_hex(mpl.colormaps["viridis"](0.9 * (b - 1) / max(nb - 1, 1)))
    for ax in (ax_log, ax_lin)
        isnothing(shade) || ax.axvspan(shade..., color="0.9", lw=0)
        for b in 1:nb
            ax.scatter(t_hist, ld[:, b], color=bond_colour(b), s=3, alpha=0.4, linewidths=0)
            ax.plot(t_hist, moving_avg(ld[:, b], 5), color=bond_colour(b), ls="-", lw=1.0, label="bond $b")
        end
    end
    ax_log.set_xscale("log")
    ax_log.set_xlim(t_hist[2], t_split)
    ax_log.xaxis.set_major_locator(tick.LogLocator(numticks=6))
    ax_log.xaxis.set_minor_locator(tick.LogLocator(numticks=20, subs=Float64[]))
    ax_log.xaxis.set_minor_formatter(tick.NullFormatter())
    ax_lin.set_xlim(t_split, t_end)
    ax_lin.xaxis.set_major_locator(tick.MaxNLocator(3, integer=true))
    ax_lin.xaxis.set_minor_locator(tick.NullLocator())
    integer_y!(ax_log)
    ax_log.spines["right"].set_visible(false); ax_lin.spines["left"].set_visible(false)
    ax_log.tick_params(which="both", right=false); ax_lin.tick_params(which="both", left=false, labelleft=false)
    for (ax, x) in ((ax_log, 1.0), (ax_lin, 0.0)), y in (0.0, 1.0)
        ax.plot([x - 0.015, x + 0.015], [y - 0.03, y + 0.03], transform=ax.transAxes, color="k", lw=0.6, ls="-", clip_on=false)
    end
    ax_log.set_ylabel(raw"Bond dimension ($\chi$)")
    fig.supxlabel(raw"Time ($1/\gamma$)", fontsize=mpl.rcParams["axes.labelsize"], y=0.0)
    fig.suptitle(title, fontsize=mpl.rcParams["axes.titlesize"], y=0.97, va="bottom")
    ax_lin.legend(frameon=false, fontsize=5, ncol=nb > 5 ? 2 : 1, loc="upper right", columnspacing=0.8, handlelength=1.2)
    return fig
end

# ---------------------------------------------------------------- populations and modes
# Emitter population, mean photon number of each cavity and the output flux ⟨L₀†L₀⟩, log-log.
function pops_time(d, title; t_lo=1e-4, y_lo=1e-8, pulse=nothing, legend_at=(loc="lower left",))
    t, n = d["t_save"], d["no_cavs"]
    k = findall(>=(t_lo), t)
    nbar = d["cav_pops"][:, :, 2] .+ 2 .* d["cav_pops"][:, :, 3]
    pos(y) = [v > 0 ? v : NaN for v in y]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    isnothing(pulse) || ax.axvspan(pulse..., color="0.9", lw=0)
    for i in n:-1:1
        ax.plot(t[k], pos(nbar[k, i]), color=cav_colour(i, n), ls="-", lw=1.0)
    end
    ax.plot(t[k], pos(d["P_e"][k]), color=EMITTER, ls="-", lw=1.5, label="Emitter")
    ax.plot(t[k], pos(d["flux"][k]), color="grey", ls=":", lw=1.2, label=raw"$\langle L_0^\dagger L_0\rangle$ ($\gamma$)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(t_lo, t[end]); ax.set_ylim(y_lo, 2)
    ax.set_xlabel(raw"Time ($1/\gamma$)")
    ax.set_ylabel(raw"Population, $\langle n_i\rangle$")
    ax.set_title(title)
    ax.legend(; frameon=false, fontsize=7, legend_at...)
    cavity_colourbar(fig, ax, n)
    return fig
end

# Mode functions vᵢ(t) (∫|vᵢ|² dt = 1), real part with the phase fixed so the largest point is real and positive.
function modes_plot(d, title; xscale="linear", t_lo=0.0, drive=nothing)
    t, V, n = d["t_modes"], d["modes"], d["no_cavs"]
    im_frac = maximum(abs.(imag.(V))) / maximum(abs.(V))
    println("  modes: max |Im v| / max |v| = ", round(im_frac, sigdigits=2))
    k = findall(>=(t_lo), t)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.axhline(0, color="0.8", lw=0.5, zorder=0)
    for i in n:-1:1
        ax.plot(t[k], real.(V[k, i]), color=cav_colour(i, n), ls="-", lw=i == 1 ? 1.5 : 1.0)
    end
    ax.set_xscale(xscale)
    ax.set_xlim(max(t_lo, t[k[1]]), t[end])
    ax.set_xlabel(raw"Time ($1/\gamma$)")
    ax.set_ylabel(raw"Mode function $v_i(t)$ ($\sqrt{\gamma}$)")
    ax.set_title(title)
    if !isnothing(drive)
        Ω0, τ = drive
        ax2 = ax.twinx()
        tt = exp.(range(log(max(t_lo, 1e-6)), log(t[end]), length=4000))
        ax2.plot(tt, Ω0 .* exp.(-(tt .- 5τ).^2 ./ (2τ^2)), color="#c0392b", ls="-", lw=1.0)
        ax2.set_ylim(0, 1.1Ω0)
        ax2.set_ylabel(raw"Drive $\Omega(t)$ ($\gamma$)", color="#c0392b")
        ax2.tick_params(axis="y", which="both", colors="#c0392b", left=false, right=true)
        ax2.spines["right"].set_color("#c0392b")
        ax.tick_params(axis="y", which="both", right=false)
        cb = cavity_colourbar(fig, [ax, ax2], n; label="Mode")
    else
        cavity_colourbar(fig, ax, n; label="Mode")
    end
    ax.text(0.97, 0.95, "mode 1: \$n_1 = $(round(d["e_vals"][1], digits=4))\$", transform=ax.transAxes, ha="right",
            va="top", fontsize=7)
    return fig
end

# Final Fock-level populations of each cavity, ⟨0|ρᵢ|0⟩ + ⟨1|ρᵢ|1⟩ + ⟨2|ρᵢ|2⟩ = 1, stacked (top). The 2-photon part is
# far too small to see there (≤ 1e-4), so it has its own log-scale panel underneath.
function fock_bars(d, title)
    P = d["cav_pops"][end, :, :]            # cavity × (0, 1, 2)
    n = size(P, 1)
    x = collect(1:n)
    fig, axs = plt.subplots(2, 1, figsize=(3.4, 3.0), sharex=true, gridspec_kw=Dict("height_ratios" => [2.2, 1], "hspace" => 0.08))
    ax, ax2 = axs
    cols = ("0.82", "C0", "#c0392b")
    labs = (raw"$|0\rangle$", raw"$|1\rangle$", raw"$|2\rangle$")
    bottom = zeros(n)
    for m in 1:3
        ax.bar(x, P[:, m], bottom=bottom, width=0.7, color=cols[m], edgecolor="white", linewidth=0.3, label=labs[m])
        bottom .+= P[:, m]
    end
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Population")
    ax.set_title(title)
    ax.legend(frameon=true, framealpha=0.9, edgecolor="none", fontsize=7, loc="center right")
    ax2.bar(x, [v > 0 ? v : NaN for v in P[:, 3]], width=0.7, color=cols[3], edgecolor="white", linewidth=0.3)
    ax2.set_yscale("log")
    ax2.yaxis.set_major_locator(tick.LogLocator(numticks=4))
    ax2.set_ylabel(raw"$\langle 2|\rho_i|2\rangle$")
    ax2.set_xticks(x); ax2.xaxis.set_minor_locator(tick.NullLocator())
    ax2.set_xlabel(raw"Cavity $i$")
    fig.align_ylabels([ax, ax2])
    return fig
end

# ---------------------------------------------------------------- make the figures
for f in sort(filter(f -> startswith(f, "sp_chi_"), readdir(DATA_DIR)))
    d = load(joinpath(DATA_DIR, f)); n = d["no_cavs"]
    save(bonddim_profile(d, "Bond dimension during photon capture ($n cavities)"), "Ch1_bonddim_profile_ncav$n")
    save(bonddim_time(d, "\$\\chi\$ during photon capture ($n cavities,  \$\\Gamma\$ = $(d["depha"]))"), "Ch1_bonddim_time_ncav$n")
end
isempty(filter(f -> startswith(f, "sp_chi_"), readdir(DATA_DIR))) && println("skipped: no Data/Ch1_figs/sp_chi_*.jld2")

d = load_or_skip("sp_pops_ncav10_dep100_tf20.jld2")
if !isnothing(d)
    save(pops_time(d, "Spontaneous emission (\$\\Gamma\$ = $(d["depha"]))"), "Ch1_sp_pops_time")
    save(modes_plot(d, "Temporal modes, spontaneous emission (\$\\Gamma\$ = $(d["depha"]))"), "Ch1_sp_modes")
end

d = load_or_skip("drv_pops_ncav10_dep100_tau10_tf20.jld2")
if !isnothing(d)
    τ = d["τ"]; τps = round(Int, τ*1000)
    println("  driven: final P(N) = ", d["P_N"][end, :], ", P_e = ", d["P_e"][end])
    save(pops_time(d, "Driven emission (\$\\tau\$ = $τps ps, \$\\Gamma\$ = $(d["depha"]))"; t_lo=1e-3, pulse=(3τ, 7τ),
                    legend_at=(loc="upper left",)), "Ch1_drv_pops_time")
    save(modes_plot(d, "Temporal modes, driven (\$\\tau\$ = $τps ps, \$\\Gamma\$ = $(d["depha"]))"; xscale="log", t_lo=1e-3,
                    drive=(d["Ω0"], τ)), "Ch1_drv_modes")
    save(fock_bars(d, "Final cavity state, driven (\$\\tau\$ = $τps ps, \$t\$ = $(Int(d["t_end"])))"), "Ch1_drv_fock_bars")
end

d = load_or_skip("drv_chi_ncav10_dep100_tau10_tf20.jld2")
if !isnothing(d)
    τ = d["τ"]
    save(bonddim_time(d, "\$\\chi\$, driven ($(d["no_cavs"]) cavities, \$\\tau\$ = $(round(Int, τ*1000)) ps, \$\\Gamma\$ = $(d["depha"]))";
                      shade=(3τ, 7τ)), "Ch1_drv_bonddim_time")
end
