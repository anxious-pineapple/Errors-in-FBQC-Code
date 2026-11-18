###
# Repeats the comparison of BondDimPrediction_run.jl with g built from the emitter's correlation matrix alone, so that
# truncation errors in the MPO can't enter it. Reads that script's saved run and adds nothing to the file.
# Grid: dt/2, not capture_photon's dt/5, since the correlation matrix takes 16 N² bytes twice over (dt/5, t_final = 20: ~3 GB)
# and only needs to resolve the modes. The nᵢ printed below show what that costs.
# Run from the repo root: julia --project=. Code/Ch2_Code/BondDimPrediction_independent.jl
###

include("BondDimPrediction.jl")
using JLD2, Printf

fmt(x) = join((@sprintf("%.3e", v) for v in x), " ")

file = joinpath(@__DIR__, "..", "..", "Data", "BondDimPrediction", "pred_deph0.02_cavs5_tfin20.0_cut1.0e-12.jld2")
d = load(file)
g, p0, n_i, actual, ld = d["g"], d["p0"], d["n_i"], d["actual"], d["ld_hist"][end]
no_cavs, depha, gamma, dt, t_final, cutoff = d["no_cavs"], d["depha"], d["gamma"], d["dt"], d["t_final"], d["cutoff"]
n_sites = no_cavs + 1

ec = emitter_correlations(gamma, depha, t_final, dt/2, no_cavs)
println("|nᵢ(dt/2) - nᵢ(g2, dt/5)|: ", fmt(abs.(ec.n_i .- n_i)))
println("emitter population at t_final: correlation matrix ", fmt(real(ec.C[end, end])), "   MPO ", fmt(real(g[1, 1])),
        "   e^(-γt) ", fmt(exp(-gamma * t_final)))

for (name, modes) in (("eigenmodes vᵢ", ec.v), ("recursion modes uⱼ", ec.u))
    g_ind = g1_independent(ec, gamma, modes)
    p0_ind = 1 - real(tr(g_ind))
    println("\n=== projected onto $name")
    println("|g|:")
    foreach(r -> println("   ", fmt(abs.(g_ind[r, :]))), 1:n_sites)
    println("|g_MPO| - |g_indep|, largest off-diagonal: ", fmt(maximum(abs.(abs.(g - Diagonal(diag(g))) .- abs.(g_ind - Diagonal(diag(g_ind)))))),
            "   diagonal: ", fmt(abs.(real.(diag(g)) .- real.(diag(g_ind)))))
    println("p0 = ", fmt(p0_ind), "   (MPO ", fmt(real(p0)), ")")
    for k in 1:n_sites-1
        s_pop, s_coh = predicted_spectrum(g_ind, p0_ind, k)
        pred = full_spectrum(s_pop, s_coh)
        m = min(length(pred), length(actual[k]))
        println("bond $k: MPO χ = $(ld[k])   predicted exact = $(chi_exact(s_pop, s_coh)), truncated = $(chi_truncated(s_pop, s_coh, cutoff))")
        println("   s_pop = ", fmt(s_pop), "   s_coh = ", fmt(s_coh))
        println("   MPO s = ", fmt(actual[k][1:ld[k]]), "   max|pred - MPO| = ", fmt(maximum(abs.(pred[1:m] .- actual[k][1:m]))))
    end
end
