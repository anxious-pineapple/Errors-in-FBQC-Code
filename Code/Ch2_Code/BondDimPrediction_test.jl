###
# Tests BondDimPrediction.jl. Everything except the last testset runs without the simulation: ρ is built as a dense matrix
# from a known g and p₀, and the prediction is compared with a direct SVD across each bond.
# Run from the repo root: julia --project=. Code/Ch2_Code/BondDimPrediction_test.jl
###

include("BondDimPrediction.jl")
using Test, Random

function rho_from_g(g, p0)
    n = size(g, 1)
    ρ = zeros(ComplexF64, 2^n, 2^n)
    idx = one_photon_idx(n)
    ρ[1, 1] = p0
    ρ[idx, idx] = g
    return ρ
end

# Hermitian positive semi-definite g of the given rank, with Tr(g) = 1 - p0
function random_g(n, p0; rank=n)
    A = randn(ComplexF64, n, rank)
    g = A * A'
    return (g + g') / 2 * (1 - p0) / real(tr(g))
end

# Pads the shorter list with zeros: a direct SVD returns many more (zero) values than the prediction
function spectrum_gap(pred, direct)
    m = max(length(pred), length(direct))
    pad(x) = vcat(x, zeros(m - length(x)))
    return maximum(abs.(pad(pred) .- pad(direct)))
end

function check_all_bonds(g, p0)
    n = size(g, 1)
    ρ = rho_from_g(g, p0)
    for k in 1:n-1
        s_pop, s_coh = predicted_spectrum(g, p0, k)
        direct = dense_schmidt(ρ, n, k)
        @test spectrum_gap(full_spectrum(s_pop, s_coh), direct) < 1e-12
        @test chi_exact(s_pop, s_coh) == count(>(1e-12 * direct[1]), direct)
    end
end

Random.seed!(1234)

@testset "dense ρ against the prediction" begin
    @testset "random g, $n sites, p0 = $p0" for n in 4:6, p0 in (0.0, 0.003, 0.3)
        check_all_bonds(random_g(n, p0), p0)
    end
    @testset "low-rank g, rank $r, $n sites" for n in 4:6, r in 1:2
        check_all_bonds(random_g(n, 0.1; rank=r), 0.1)
    end
end

@testset "known cases" begin
    @testset "diagonal g: χ = 2" begin
        n, p0 = 5, 0.1
        g = Matrix{ComplexF64}(Diagonal(normalize(rand(n), 1) .* (1 - p0)))
        for k in 1:n-1
            s_pop, s_coh = predicted_spectrum(g, p0, k)
            @test chi_exact(s_pop, s_coh) == 2
            @test count(>(1e-12), dense_schmidt(rho_from_g(g, p0), n, k)) == 2
        end
    end
    @testset "photon on one side of the bond: χ = 1, side $side" for side in (:left, :right)
        n, k, p0 = 5, 2, 0.1
        g = zeros(ComplexF64, n, n)
        r = side == :left ? (1:k) : (k+1:n)
        g[r, r] = random_g(length(r), p0)
        s_pop, s_coh = predicted_spectrum(g, p0, k)
        @test chi_exact(s_pop, s_coh) == 1
        @test count(>(1e-12), dense_schmidt(rho_from_g(g, p0), n, k)) == 1
    end
end

@testset "through an MPO" begin
    n, p0 = 5, 0.05
    g = random_g(n, p0)
    ρ_d = rho_from_g(g, p0)
    s = siteinds("Qudit", n, dim=2)
    m = MPO(ITensor(reshape(ρ_d, fill(2, 2n)...), prime.(s)..., s...), s)
    @test norm(dense_rho(m, s) - ρ_d) < 1e-11
    @test norm(g1_sites(dense_rho(m, s), n) - g) < 1e-11
    c = check_assumptions(dense_rho(m, s), n)
    @test c.pop_multi < 1e-11 && c.vacuum_coherence < 1e-11 && abs(c.p0 - p0) < 1e-11
    for k in 1:n-1
        s_pop, s_coh = predicted_spectrum(g, p0, k)
        @test spectrum_gap(full_spectrum(s_pop, s_coh), mpo_schmidt(m, s, k)) < 1e-11
    end
    # mpo_schmidt must not depend on the gauge the MPO arrives in
    @test mpo_schmidt(orthogonalize(m, 1), s, 3) ≈ mpo_schmidt(orthogonalize(m, n), s, 3)
end

@testset "cumulative cutoff against ITensors" begin
    # One truncated bond at a time, because truncate! sweeps and later bonds see the earlier cuts.
    # A photon shared by two sites puts the only coherence on bond 2, with s² controlled by θ.
    n, p0, θ = 4, 0.01, 1e-4
    g = zeros(ComplexF64, n, n)
    g[2, 2], g[3, 3] = 0.99 * (1 - θ^2), 0.99 * θ^2
    g[2, 3] = g[3, 2] = 0.99 * θ * sqrt(1 - θ^2)
    s = siteinds("Qudit", n, dim=2)
    ρ_d = rho_from_g(g, p0)
    m = MPO(ITensor(reshape(ρ_d, fill(2, 2n)...), prime.(s)..., s...), s)
    for ε in (1e-16, 1e-12, 1e-9, 1e-8, 1e-7, 1e-5)
        pred = [chi_truncated(predicted_spectrum(g, p0, k)..., ε) for k in 1:n-1]
        @test pred == linkdims(truncate(m; cutoff=ε))
    end
end

@testset "capture_photon_full reproduces capture_photon" begin
    no_cavs, depha, gamma, dt, t_final = 3, 0.02, 1, 0.01, 2.0
    couplings = MPOFuncs.photon_couplings(no_cavs, depha, gamma, dt, t_final)
    _, _, _, (t_ref, ld_ref) = capture_photon(no_cavs, depha, gamma, dt, t_final; couplings=couplings, hist_cutoff=nothing, progress=false)
    sys, sites, _, (t_new, ld_new), _ = capture_photon_full(no_cavs, depha, gamma, dt, t_final; couplings=couplings, progress=false)
    @test t_new == t_ref
    @test ld_new == ld_ref
    @test abs(trace(sys, sites) - 1) < 1e-8
end

@testset "t_min only caps the couplings" begin
    no_cavs, depha, gamma, dt, t_final = 3, 0.02, 1, 0.01, 2.0
    g_new, n_new = MPOFuncs.photon_couplings(no_cavs, depha, gamma, dt, t_final; t_min=1e-8)
    g_old, n_old = MPOFuncs.photon_couplings(no_cavs, depha, gamma, dt, t_final; t_min=1e-3)
    @test n_new == n_old
    for j in 1:no_cavs
        @test g_new[j](0.1) == g_old[j](0.1)                  # identical above both floors
        @test abs(g_new[j](0.0)) ≈ abs(g_old[j](0.0)) * sqrt(1e-3 / 1e-8)
    end
end

@testset "final_cutoff" begin
    no_cavs, depha, gamma, dt, t_final = 3, 0.02, 1, 0.01, 2.0
    c = MPOFuncs.photon_couplings(no_cavs, depha, gamma, dt, t_final)
    kw = (couplings=c, cutoff=1e-16, progress=false)
    cut, s_cut, _, (t_cut, ld_cut) = capture_photon(no_cavs, depha, gamma, dt, t_final; final_cutoff=1e-12, kw...)
    raw, s_raw, _, (t_raw, ld_raw) = capture_photon(no_cavs, depha, gamma, dt, t_final; kw...)    # default: no final truncation
    @test t_cut == t_raw                                # same evolution
    @test all(all(ld_cut[k] .<= ld_raw[k]) for k in eachindex(ld_raw))   # hist_cutoff follows final_cutoff
    @test maxlinkdim(cut) <= maxlinkdim(raw)
    # one truncation at 1e-12 moves ρ by about its square root
    @test sum(svdvals(dense_rho(cut, s_cut) - dense_rho(raw, s_raw))) / 2 < 1e-5
end

@testset "create_photon_direct" begin
    n = [0.6, 0.25, 0.1, 0.04]
    ρ, s, n_out = MPOFuncs.create_photon_direct(4, 0.02, 1, 0.01, 1.0; eigenvals=n)
    @test n_out == n
    @test linkdims(ρ) == [2, 2, 2]
    @test abs(trace(ρ, s) - 1) < 1e-14
    @test norm(dense_rho(ρ, s) - rho_from_g(Matrix{ComplexF64}(Diagonal(n)), 1 - sum(n))) < 1e-14
    ρ1, s1, _ = MPOFuncs.create_photon_direct(1, 0.02, 1, 0.01, 1.0; eigenvals=[0.9])
    @test dense_rho(ρ1, s1) ≈ Diagonal([0.1, 0.9])
    @test_throws ErrorException MPOFuncs.create_photon_direct(2, 0.02, 1, 0.01, 1.0; eigenvals=[0.7, 0.6])

    # Against the evolution, once the emitter has gone, at the settings that reach the ideal χ (capture_photon's
    # defaults stop at χ = 4 with ~5e-5 truncation error). Coarse coupling grid: it doesn't change the result.
    no_cavs, depha, gamma, dt, t_final = 3, 0.02, 1, 0.01, 30.0
    c = MPOFuncs.photon_couplings(no_cavs, depha, gamma, 0.1, t_final)
    secs = @elapsed (ev, s_ev, n_ev) = capture_photon(no_cavs, depha, gamma, dt, t_final; couplings=c, cutoff=1e-16,
                                                      final_cutoff=1e-12, progress=false)
    di, s_di, _ = MPOFuncs.create_photon_direct(no_cavs, depha, gamma, dt, t_final; eigenvals=n_ev)
    d = sum(svdvals(dense_rho(ev, s_ev) - dense_rho(di, s_di))) / 2
    println("create_photon_direct vs capture_photon, 3 cavities: trace distance $d, evolved χ $(linkdims(ev)), ",
            "evolution $(round(secs, digits=1)) s")
    @test linkdims(ev) == linkdims(di)
    @test d < 1e-5
end

@testset "hist_cutoff only changes what is recorded" begin
    no_cavs, depha, gamma, dt, t_final = 3, 0.02, 1, 0.01, 2.0
    c = MPOFuncs.photon_couplings(no_cavs, depha, gamma, dt, t_final)
    _, _, _, (t_a, ld_a) = capture_photon(no_cavs, depha, gamma, dt, t_final; couplings=c, cutoff=1e-14, hist_cutoff=nothing, progress=false)
    _, _, _, (t_b, ld_b) = capture_photon(no_cavs, depha, gamma, dt, t_final; couplings=c, cutoff=1e-14, hist_cutoff=1e-10, progress=false)
    @test t_a == t_b                                    # same steps, so the evolution didn't change
    @test all(all(ld_b[k] .<= ld_a[k]) for k in eachindex(ld_a))
end
