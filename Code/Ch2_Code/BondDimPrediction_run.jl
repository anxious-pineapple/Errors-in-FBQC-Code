###
# Compares the g⁽¹⁾ prediction of BondDimPrediction.jl with the simulated MPO, for the 5-cavity run behind the
# "Bond dimension during photon capture (5 cavities)" figure. BondDimPrediction_independent.jl then repeats it with g from
# the emitter alone, reading the file written here.
# Spontaneous emission only. Writes a new file in Data/BondDimPrediction and refuses to overwrite one.
# Run from the repo root: julia --project=. Code/Ch2_Code/BondDimPrediction_run.jl
###

include("BondDimPrediction.jl")
using JLD2, Printf

no_cavs, depha, gamma, dt, t_final = 5, 0.02, 1, 0.01, 20.0     # as in Ch1.ipynb, with the "actual graph" t_final
cutoff = 1e-12                                                  # capture_photon's default

data_dir = joinpath(@__DIR__, "..", "..", "Data", "BondDimPrediction")
mkpath(data_dir)
out_file = joinpath(data_dir, "pred_deph$(depha)_cavs$(no_cavs)_tfin$(t_final)_cut$(cutoff).jld2")
isfile(out_file) && error("$out_file exists: not overwriting it")

fmt(x) = join((@sprintf("%.3e", v) for v in x), " ")

function report_checks(name, c)
    println("Assumption checks, $name:")
    for k in keys(c)
        @printf("  %-20s %.3e\n", k, c[k])
    end
end

# One row per bond. `actual` are the Schmidt values to compare with, `chi_actual` the real link dimension.
function report_bonds(g, p0, actual, chi_actual, cutoff)
    n = size(g, 1)
    rows = []
    for k in 1:n-1
        s_pop, s_coh = predicted_spectrum(g, p0, k)
        pred = full_spectrum(s_pop, s_coh)
        m = min(length(pred), length(actual[k]))
        P = pred .^ 2
        row = (bond=k, chi_actual=chi_actual[k], chi_exact=chi_exact(s_pop, s_coh), chi_trunc=chi_truncated(s_pop, s_coh, cutoff),
               thr=dropped_up_to(s_pop, s_coh, cutoff), s_pop=s_pop, s_coh=s_coh, weight_coh=(s_coh .^ 2) ./ sum(P),
               weight_pop=(s_pop .^ 2) ./ sum(P), actual=actual[k], max_diff=maximum(abs.(pred[1:m] .- actual[k][1:m])),
               rel_diff_kept=maximum(abs.(pred[1:chi_actual[k]] .- actual[k][1:chi_actual[k]]) ./ actual[k][1:chi_actual[k]]))
        push!(rows, row)
        println("bond $k: actual χ = $(row.chi_actual)   predicted χ exact = $(row.chi_exact), truncated = $(row.chi_trunc)   (drops s ≤ $(fmt(row.thr)))")
        println("   s_pop  = ", fmt(s_pop), "   weights s²/Σs² = ", fmt(row.weight_pop))
        println("   s_coh  = ", fmt(s_coh), "   weights s²/Σs² = ", fmt(row.weight_coh))
        println("   MPO s  = ", fmt(actual[k][1:min(end, chi_actual[k]+2)]))
        println("   max|pred - MPO| = ", fmt(row.max_diff), "   max relative over kept values = ", fmt(row.rel_diff_kept))
    end
    return rows
end

#-------------------------------------------------------------------------
# Simulation
couplings = MPOFuncs.photon_couplings(no_cavs, depha, gamma, dt, t_final)
sys, sites, n_i, (t_hist, ld_hist), sys_untr = capture_photon_full(no_cavs, depha, gamma, dt, t_final; couplings=couplings, cutoff=cutoff)
println("\nFinal bond dimensions: ", ld_hist[end], "   (figure showed [3, 4, 4, 4, 4])   steps: ", length(t_hist)-1)
println("Before the last truncate!: ", linkdims(sys_untr))

n_sites = no_cavs + 1
ρ, ρ_untr = dense_rho(sys, sites), dense_rho(sys_untr, sites)
c, c_untr = check_assumptions(ρ, n_sites), check_assumptions(ρ_untr, n_sites)
report_checks("final MPO", c)
report_checks("before the last truncate!", c_untr)
g, g_untr = g1_sites(ρ, n_sites), g1_sites(ρ_untr, n_sites)
p0, p0_untr = c.p0, c_untr.p0

println("\n--- g from the final MPO, against that MPO")
actual = [mpo_schmidt(sys, sites, k) for k in 1:n_sites-1]
rows = report_bonds(g, p0, actual, ld_hist[end], cutoff)

println("\n--- g from the state before the last truncate!: does the cumulative cutoff give the final χ?")
actual_untr = [mpo_schmidt(sys_untr, sites, k) for k in 1:n_sites-1]
rows_untr = report_bonds(g_untr, p0_untr, actual_untr, linkdims(sys_untr), cutoff)
println("predicted truncated χ: ", [r.chi_trunc for r in rows_untr], "   final link dimensions: ", ld_hist[end])

println("\n|g| from the final MPO, site basis (site 1 = emitter):")
foreach(r -> println("   ", fmt(abs.(g[r, :]))), 1:n_sites)

jldsave(out_file; no_cavs, depha, gamma, dt, t_final, cutoff, n_i, t_hist, ld_hist, g, g_untr, p0, p0_untr, ρ, ρ_untr,
        chi_exact_pred=[r.chi_exact for r in rows], chi_trunc_pred=[r.chi_trunc for r in rows],
        chi_trunc_untr=[r.chi_trunc for r in rows_untr], chi_exact_untr=[r.chi_exact for r in rows_untr],
        s_pop=[r.s_pop for r in rows], s_coh=[r.s_coh for r in rows], actual=actual, actual_untr=actual_untr)
println("\nSaved $out_file")
