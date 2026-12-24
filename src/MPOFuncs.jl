module MPOFuncs
using ITensors: @OpName_str, @SiteType_str   # no longer exported by ITensors ≥ 0.8

using ITensors, ITensorMPS, Integrals, QuantumOptics, LinearAlgebra, Interpolations, DifferentialEquations, SparseArrays
using KrylovKit: eigsolve
using TensorOperations   # backend for ITensors.optimal_contraction_sequence (Bell state PEPS)
import Optim             # drive amplitude in driven_couplings
export beamsplitter!, swap_nextsite!, swap_ij!, trace, measure_corel, measure_a, g_34, g2, cash_karppe, capture_photon,
       photon_couplings, create_photon_direct, driven_couplings, capture_photon_driven, driven_photon_fock,
       bell_grid_init, bell_grid_circuit!, bell_grid_herald, bell_grid_measure, bell_grid_op, bell_grid_results,
       ghz_grid_init, ghz_grid_circuit!, ghz_grid_herald, ghz_grid_measure, ghz_grid_measure_bmps, ghz_grid_results, ghz_ideal_signs
# export ITensors, beamsplitter!, drho, trace, measure_corel, measure_a, g_34, g2, cash_karppe, cash_karppe_evolve

#= ===================================== EVOLUTION FUNCTIONS: OVERVIEW =====================================
Pipeline: g2 -> gᵢ(t) couplings  ->  drho gives dρ/dt  ->  cash_karppe takes one adaptive step
          ->  capture_photon loops to t_final and traces out the emitter.

1. Couplings to the virtual cavities
   g2                      Emitter correlation ⟨σ₊(t)σ₋(t')⟩ (QuantumOptics) -> eigenmodes vᵢ(t) -> closed-form
              quad_weig              cavity couplings gᵢ(t). Returns (gv_f, eigenvals).                       IN USE
   cumul_int,hts 4th-order running integral + matching quadrature weights (modes orthonormal
                           under the same integral). Helpers for g2.                                IN USE
   g2 (old, ODE-based)     Previous version incl. a_, vᵢⁱ⁻¹.                                         COMMENTED OUT

2. Right-hand side dρ/dt   (all: dephasing D[√κ σz] with κ = deph/2, same as g2)
   drho                    Non-Hermitian form Kρ + ρK† + L₀ρL₀† + κσzρσz, K written out by hand.     IN USE
     pre_term, post_term,  Build K, K†, L₀/L₀† as MPOs from an OpSum. Emitter term is c†c (was c c†, which
     Lo                    only worked at dim 3: at dim 2 it is I - c†c and flips the decay).       REFERENCE FORM
   operator_builder        Same K, K†, L₀, L₀† written directly as bond-dim 3 / 2 MPOs, built once per run and
                           called as ops(t) by drho (matches the OpSum versions to ~1e-16).          IN USE

3. Time stepping
   CK_a, CK_b, CK_c, CK_cꜛ, k_gen   Cash-Karp tableau and the six stages.
   cash_karppe             Accept/reject step: accept if error ≤ tol, else retry smaller (6 RHS calls per
                           accepted step), floored at min_dt (accepted regardless of error once dt ≤ min_dt).
                           Returns (ρ_new, dt_taken, dt_next).                                      IN USE

4. Full evolution (emitter excited -> photon state in the virtual cavities)
   capture_photon            drho, g2 on dt/5 grid. Returns (mpo, sites, eigenvals), eigenvals = the no_cavs
                             largest only (call g2 directly for the full spectrum).    IN USE BY EVERY SCRIPT
                             Steps with cash_karppe (tol 1e-4, max step 10·dt), ends exactly at t_final. kwargs:
                               progress=true, progress_every=1.0   progress bar
                               cutoff=1e-12        used for every truncation during the evolution: the sums inside
                                                   drho and cash_karppe (1e-12 there if nothing)
                               final_cutoff=nothing  truncate! ρ once after the last step (nothing = don't).
                                                   cutoff=1e-16, final_cutoff=1e-12 reaches the ideal χ = 2,
                                                   but is many times slower from 7 cavities up
                               t_min=1e-8          floor on t in the couplings gᵥ(t) ~ 1/√t; see g2 (ignored if couplings= is given)
                               dt_start=t_min/10   first step size tried (below t_min, so the capped region is resolved)
                               hist_cutoff=final_cutoff  record bond dims as if truncated at this cutoff (see capture_photon)
                               t_stop=t_final      evolve only to t_stop (g2 still uses t_final), for profiling
                               couplings=nothing   precomputed photon_couplings(...) to skip g2 (reuse across runs)
                               min_dt=1e-12        floor passed to cash_karppe; raise (e.g. 1e-4) to stop the
                                                   near-t=0 1/√t divergence from shrinking steps indefinitely,
                                                   trading accuracy there for speed. Does not affect g2.
                               tol=1e-4            cash_karppe's per-step error tolerance
   photon_couplings          the g2 call capture_photon makes; compute once per dephasing, pass as couplings=
   create_photon_direct      Same arguments and (mpo, sites, eigenvals) as capture_photon, but no evolution: ρ =
                             p₀|0⟩⟨0| + Σ nᵢ|1ᵢ⟩⟨1ᵢ| from g2's nᵢ, χ = 2 on every bond. The state capture_photon
                             converges to (spontaneous emission only); eigenvals= skips g2.            NEW
   Driven photon (emitter in the ground state, Gaussian π-pulse of width τ; from PhotonGenDriving.jl):
   driven_couplings          g2 for the driven emitter (fine grid through the pulse, optimised Ω0) -> couplings.
   capture_photon_driven     MPO evolution as capture_photon, qutrit cavities, drive in operator_builder(H_t=).
                             Slow: 2.8 h for 10 cavities (χ ~ 20).                                   REFERENCE
   driven_photon_fock        Same equation evolved exactly as a dense ρ in the ≤ nmax-excitation subspace (~1.5 min
                             for 10 cavities), then written as an MPO. Matches g2's nᵢ to 1e-7.       IN USE
                             Also returns each cavity's 0/1/2 populations; build_mpo=false skips the MPO.

5. Progress display
   print_progress          One-line bar redrawn in place: t/t_final, dt, χ, elapsed, ETA.
   fmt_secs                Seconds -> "42s" / "3m05s".

6. Bell state generator (2 layer PEPS: 4 photon copies + ancillas, processed one cavity mode at a time)
   bell_peps_init          4 copies of the photon, reordered by mode, zipped with a ground-state ancilla layer.
   bell_peps_mode!         Beamsplitters + 1100 detection on one mode -> (signal tensors, ancilla block, comb).
   peps_measure            Tr(meas ρ) from the per-mode pieces (meas = nothing: success probability).
   ideal_bell, error_bell, op_gen, stabalizer_gen   Ideal/Pauli-errored Bell state and stabilisers as MPOs.
   peps_zipper, beamsplitter_peps_tensor_linear!/nonlinear!, detect_1100_anymode   Helpers.

7. Bell state generator on a PEPS grid (rows = 4 signal photons + 4 ancillas, columns = cavity modes, no swaps)
   bell_grid_init          8 x n grid: 4 copies of the photon MPO (its own dim: 2, or 3 for a driven photon) along
                           rows 1-4, ground ancillas (dim 3).
   bell_grid_circuit!      Hadamard beamsplitters inside every column (columns run in parallel threads).
   bell_grid_herald        1100 detection over all modes -> (signal tensors, one ancilla block per column).
   bell_grid_measure       Tr(O P ρ) column by column (O = nothing: heralding probability).
   bell_grid_op, bell_grid_results   Mode-summed logical II/XX/YY/ZZ; probability, stabilisers, error weights.

8. GHZ state generator on a cylindrical PEPS grid (2n signal rails + 2n ancillas, all dim 3; periodic in rails)
   ghz_grid_init, ghz_grid_circuit!, ghz_grid_herald   As the Bell grid (herald: one tensor per ancilla link pair).
   ghz_grid_measure        Tr(O P ρ) going round each column's ring (op from bell_grid_op).
   ghz_group, ghz_ideal_signs, ghz_grid_results   Stabiliser group, its signs on the ideal state, error weights.
========================================================================================================== =#


##### Defining States Needed #####
#-------------------------------------------------------------------------

#note: using sparse matrices seems liek it might be faster 
#but most documentation says its not unless for super specefic cases that are probably not se relevant atm
#eg 0.05% dense or something

function ITensors.op(::OpName"Ground" , ::SiteType"Qudit" , d::Int)
    mat = zeros(d, d)
    mat[1,1] = 1
    return mat
end
function ITensors.op(::OpName"Ground" , ::SiteType"Qubit" )
    mat = zeros(2, 2)
    mat[1,1] = 1
    return mat
end
function ITensors.op(::OpName"Excite1" , ::SiteType"Qudit" , d::Int)
    mat = zeros(d, d)
    mat[2,2] = 1
    return mat
end
function ITensors.op(::OpName"Excite1" , ::SiteType"Qubit")
    mat = zeros(2, 2)
    mat[2,2] = 1
    return mat
end
function ITensors.op(::OpName"ExciteMax" , ::SiteType"Qudit" , d::Int)
    mat = zeros(d, d)
    mat[d,d] = 1
    return mat
end
function ITensors.op(::OpName"Sz" , ::SiteType"Qudit" , d::Int)
    mat = zeros(d, d)
    mat[1,1] = 1
    mat[2,2] = -1
    return mat
end

# The same MPO on Qudit sites of dimension d ≥ the current one: the extra levels are empty. (replaceind can't change
# an index's dimension, so each site is mapped through the isometry |k⟩ -> |k⟩, k < dim.)
function pad_sites(mpo_i, sites, d)
    d >= dim(sites[1]) || error("pad_sites: can't shrink sites of dim $(dim(sites[1])) to $d")
    new_sites = siteinds("Qudit", length(sites), dim=d)
    out = MPO(length(sites))
    for i in eachindex(sites)
        P = ITensor(Matrix{Float64}(I, dim(sites[i]), d), sites[i], new_sites[i])
        out[i] = mpo_i[i] * P * prime(P)
    end
    return out, new_sites
end

# site_dim: copies meet at beamsplitters, where two photons can bunch into one mode, so the sites need room for 2.
# capture_photon and create_photon_direct return dim-2 sites (one photon at most), and on those the HOM dip can't form:
# g_34_new gives ≈ 1 - the distinguishability (0.9895 vs 0.0105, 2 cavities, depha 0.02). Before commit 2c9a3b0
# capture_photon used dim 3, so the default pads to that.
function n_copy_mpo(mpo_i, sites, n; site_dim=max(dim(sites[1]), 3))
    #Assuming qudit
    dim(sites[1]) < site_dim && ((mpo_i, sites) = pad_sites(mpo_i, sites, site_dim))
    l = length(mpo_i)
    new_inds = siteinds("Qudit", n*l, dim=dim(sites[1]))
    I_mpo = MPO(l*n)
    I_op = OpSum()
    for i=1:l
        for j=1:n
            ind = i + (l*(j-1))
            I_mpo[ind] = deepcopy(mpo_i[i])
            replaceind!(I_mpo[ind], sites[i], new_inds[ind])
            replaceind!(I_mpo[ind], sites[i]', new_inds[ind]')
            I_op += "I",ind
        end
    end
    #applying I to change up link indices
    I_op = MPO(I_op, new_inds)
    I_mpo = apply(I_op, I_mpo)
    I_mpo /= tr(I_mpo)
    #normalize!(I_mpo)
    return I_mpo, new_inds
end

# code to join two MPOs
function join(mpo_1, sites1, mpo_2, sites2)
    #Assuming qudit
    #creates new mpo in order given in input
    l1 = length(mpo_1)
    l2 = length(mpo_2)
    # one site dimension for both, the larger (a dim-2 photon from capture_photon joined to a dim-3 ancilla, say)
    d = max(dim(sites1[1]), dim(sites2[1]))
    dim(sites1[1]) < d && ((mpo_1, sites1) = pad_sites(mpo_1, sites1, d))
    dim(sites2[1]) < d && ((mpo_2, sites2) = pad_sites(mpo_2, sites2, d))

    new_inds = siteinds("Qudit", l1+l2, dim=d)
    I_mpo = MPO(l1+l2)

    I_op = OpSum()
    I_op += "I",l1,"I",(l1+1)
    I_op = MPO(I_op, new_inds)

    for i=1:max(l1,l2)
        if (i > l1)
            I_mpo[l1+i] = deepcopy(mpo_2[i])
            replaceind!(I_mpo[l1+i], sites2[i], new_inds[l1+i])
            replaceind!(I_mpo[l1+i], sites2[i]', new_inds[l1+i]')
        elseif (i > l2)
            I_mpo[i] = deepcopy(mpo_1[i])
            replaceind!(I_mpo[i], sites1[i], new_inds[i])
            replaceind!(I_mpo[i], sites1[i]', new_inds[i]')
        else
            I_mpo[i] = deepcopy(mpo_1[i])
            I_mpo[l1+i] = deepcopy(mpo_2[i])
            replaceind!(I_mpo[i], sites1[i], new_inds[i])
            replaceind!(I_mpo[i], sites1[i]', new_inds[i]')
            replaceind!(I_mpo[l1+i], sites2[i], new_inds[l1+i])
            replaceind!(I_mpo[l1+i], sites2[i]', new_inds[l1+i]')
        end
    end

    #applying I to change up link indices
    I_mpo = apply(I_op, I_mpo)
    truncate!(I_mpo; cutoff= 1e-12)

    return I_mpo, new_inds
end

##### Defining operations on the MPO #####
#-------------------------------------------------------------------------

# notes for beamsplitter application 
# 1. Cannot exponentiate OpSum
# 2. Cannot apply unequal length MPOs to each other
# 3. making Itensor then multiplying to Identity MPO then applying works, 
#    but slower than just applying Itensor directly




function beamsplitter!(MPO_i, site_list, index_1, index_2)
    # symmetric 50:50 BS, U = exp(-iπ/4 (a†b + ab†)), a† -> (a† - i b†)/√2: unitary, not Hermitian. Not the Hadamard BS used by the PEPS functions
    # more relvant for sites not next to each other
    cutoff = 1E-12
    op_1 = ((op("A",site_list[index_1]) * op("Adag",site_list[index_2])) + (op("A",site_list[index_2]) * op("Adag",site_list[index_1])))
    H_ = exp((-im/4) * pi * op_1)
    # for i=1:length(site_list)
    #     (i==index_1 || i==index_2) ? nothing : H_*= op("I",site_list[i])
    # end
    # H_ = denseblocks(H_)
    # @show H_
    Iden = MPO(site_list, "I")
    H_ = apply(H_, Iden; cutoff=cutoff)
    @show typeof(H_)
    #above step is supposed to SVD the H_ to make it an MPO not itensor
    H2 = apply(H_, MPO_i; cutoff=cutoff)
    #easier to use apply since preserves MPO data type and doesnt change to iTensor type
    #requires iTensor be applied to an MPO in that order particularly hence double dagger
    H3 = apply(H2, swapprime(conj(H_), 1,0); cutoff=cutoff)

    MPO_i[:] = H3
    # MPO_i /= trace(MPO_i, site_list)
    # return nothing
end

function beamsplitter_nextsite!(MPO_i, site_list, index_1)
    # symmetric 50:50 BS, U = exp(-iπ/4 (a†b + ab†)), a† -> (a† - i b†)/√2: unitary, not Hermitian. Not the Hadamard BS used by the PEPS functions
    cutoff = 1E-12
    
    op_1 = ((op("A",site_list[index_1]) * op("Adag",site_list[index_1+1])) + (op("A",site_list[index_1+1]) * op("Adag",site_list[index_1])))
    H_ = exp((-im/4) * pi * op_1)
    H2 = apply(H_, MPO_i; cutoff=cutoff)
    #easier to use apply since preserves MPO data type and doesnt change to iTensor type
    #requires iTensor be applied to an MPO in that order particularly hence double dagger
    H3 = conj(swapprime( apply( H_, swapprime(conj(H2), 1,0); cutoff ), 1,0))

    MPO_i[:] = H3
    # MPO_i /= trace(MPO_i, site_list)
    # return nothing
end

function beamsplitter_peps_tensor(tens1, tens2, site1, site2)
    # Hadamard 50:50 BS, U = exp(-iπ/√8 H), a† -> (a† + b†)/√2, b† -> (a† - b†)/√2: unitary and Hermitian (U² = I) while the pair holds < dim photons
    # here applying itensor first, svd later
    #interlayer beamsplitter
    inds3 = uniqueinds(tens1, tens2)
    # @show inds(tens1)
    # @show inds(tens2)
    # @show inds3
    g = pi/((8)^0.5)
    bs_op = ((op("A",site1) * op("Adag",site2)) + (op("A",site2) * op("Adag",site1)))
    bs_op +=  ((op("I",site2)*op("N", site1)) - (op("N", site2)*op("I",site1)) )
    bs_op += -(2)^0.5 * (op("I",site2)*(op("N", site1)) + (op("N", site2))*op("I",site1))
    bs_op = exp((-im * g) * bs_op)

    # bs_op = exp((-im/4) * pi * bs_op)
    # bs_op2 = exp((im/4) * pi * bs_op)
    # bs_optop = replaceprime(bs_op, 1, 2)
    # @show inds(bs_op)
    # U ρ U†, renaming only the site indices so bonds to the rest of the network are untouched. The earlier
    # mult_term' * ... ; swapprime(conj(mult_term), 1, 0) gave (U ρ U†)† per bond value: wrong once SVDs make the bond basis complex
    mult_term = tens1 * tens2
    mult_term = replaceinds(bs_op' * mult_term, [site1'', site2''] => [site1', site2'])
    mult_term = replaceinds(mult_term, [site1', site2'] => [site1'', site2'']) * conj(bs_op)
    mult_term = replaceinds(mult_term, [site1', site2', site1'', site2''] => [site1, site2, site1', site2'])
    # @show inds(mult_term)
    u, s, v = svd(mult_term, inds3; cutoff=1E-12)
    tens1_new = u
    tens2_new = s*v
    # @show inds(tens1_new)
    # @show inds(tens2_new)
    inds4 = commoninds(tens1_new, tens2_new)
    if length(inds4) > 1
        comb_op = combiner(inds4)
        tens1_new = tens1_new * comb_op
        tens2_new = tens2_new * comb_op
        println("hi")
    end

    return tens1_new, tens2_new
end

function excite_site(tens1, site1)
    a_op = op("Adag",site1)
    mult_term = tens1 * a_op'
    @show mult_term
    mult_term = replaceprime(mult_term, 2=>1)

    mult_term = mult_term' * swapprime(conj(op("Adag", site1)), 1, 0)
    @show mult_term
    mult_term = replaceprime(mult_term, 2=>1)
    @show "Chak de"
    return mult_term
end


function beamsplitter_peps_svd(tens1, tens2, site1, site2)
    # symmetric 50:50 BS, U = exp(-iπ/4 (a†b + ab†)), a† -> (a† - i b†)/√2: unitary, not Hermitian. Not the Hadamard BS used by the PEPS functions
    # # here svd on beamsplitter first, then apply

    # inds3 = uniqueinds(tens1, tens2)
    bs_op = ((op("A",site1) * op("Adag",site2)) + (op("A",site2) * op("Adag",site1)))
    bs_op = exp((-im/4) * pi * bs_op)

    q, r = qr(bs_op, (site1, site1'))
    bs_op1 = q 
    bs_op2 = r
    @show q
    @show r


    tens1_new = bs_op1' * tens1
    tens1_new = replaceprime(tens1_new, 2=>1)
    tens1_new = tens1_new' * swapprime(conj(bs_op1), 1,0)
    tens1_new = replaceprime(tens1_new, 2=>1)
    tens2_new = bs_op2' * tens2
    tens2_new = replaceprime(tens2_new, 2=>1)
    tens2_new = tens2_new' * swapprime(conj(bs_op2), 1,0)
    tens2_new = replaceprime(tens2_new, 2=>1)

    @show tens1_new
    @show tens2_new

    inds4 = commoninds(tens1_new, tens2_new)
    comb_op = combiner(inds4)

    @show comb_op

    tens1_new = tens1_new * comb_op
    tens2_new = tens2_new * comb_op


    return tens1_new, tens2_new
end


function swap_nextsite!(mpo_i, sites, i)
    #Function swaps the i-th and i+1-th sites in the mpo

    #archived function
    # mpo_contrac = mpo_i[i] * mpo_i[i+1]
    # beg_ind = uniqueinds(mpo_i[i+1],mpo_i[i])
    # length(mpo_i) < i+2 ? nothing : deleteat!(beg_ind, findall(x->x==commonind(mpo_i[i+1], mpo_i[i+2]),beg_ind))
    # i == 1 ? nothing : push!(beg_ind, commonind(mpo_i[i], mpo_i[i-1]))
    # U,S,V = svd(mpo_contrac, beg_ind; cutoff=1E-12)
    # # U,S,V = svd(mpo_contrac, beg_ind)
    # mpo_i[i] = U
    # mpo_i[i+1] = S * V

    mpo_new = swapbondsites(mpo_i, i)

    place_holder = sites[i]
    sites[i] = sites[i+1]
    sites[i+1] = place_holder
    return mpo_new
end

function swap_ij!(mpo_i, sites, i, j)
    # Assuming j > i and both in length

    # for k=i:j-1
    #     swap_nextsite!(mpo_i, sites, k)
    # end
    mpo_new = truncate!(movesite(mpo_i, Pair(i,j)),site_range=i:j, cutoff=1E-12)
    place_holder = sites[i]
    deleteat!(sites, i)
    insert!(sites, j, place_holder)

    return mpo_new
end

function trace(MPO_i, sites_i)
    tr_ = 1.0
    for i in eachindex(sites_i)
        tr_ *= delta(sites_i[i], sites_i[i]') * MPO_i[i]
    end
    return tr_[1]
end

function expect(MPO_i, sites_i)
    list_exp = []
    for i in eachindex(sites_i)
        append!(list_exp, trace(apply( op("n", sites_i[i]), MPO_i), sites_i))
    end
    return list_exp
end

#measures <a1 a2 rho adag1 adag2> at sites 1 and 2
function measure_corel(mpo_i, sites, site1, site2)
    AA_op = OpSum()
    AA_op += "A",site1,"A",site2
    AA_op = MPO(AA_op, sites)
    AdAd_op = swapprime(conj(AA_op), 1,0)
    val = trace(apply(AA_op, apply(mpo_i, AdAd_op)), sites)
    return val
end 

#measures <a1 a2 rho adag1 adag2> at sites 1 and 2
function measure_a(mpo_i, sites, site1)
    A_op = OpSum()
    A_op += "A",site1
    A_op = MPO(A_op, sites)
    # println(A_op)
    Ad_op = swapprime(conj(A_op), 1,0)
    val = trace(apply(A_op, apply(mpo_i, Ad_op)), sites)
    return val
end 

function g_34(mpo_i, sites, no_cavs)
    # measuring G_34 t, tau integrated
    G_34 = 0.0
    denom1 = 0.0
    denom2 = 0.0
    for i=1:no_cavs
        for j=1:no_cavs
            #if v^2 integrates out to 1
            term = measure_corel(mpo_i, sites, i, no_cavs+j)
            #println(ITensors.expect(double, double_sites))
            #println(term)
            G_34 += 0.5 * term
        end
        denom1 += measure_a(mpo_i, sites, i)
        #println(ITensors.expect(mpo_i, sites))
        denom2 += measure_a(mpo_i, sites, no_cavs+i)
    end
    denom =0.5 * denom1 * denom2

    return G_34/denom
end

function g_34_new(mpo_i, sites, no_cavs)
    # measuring G_34 t, tau integrated
    G_34 = 0.0
    denom1 = 0.0
    denom2 = 0.0
    for i=1:no_cavs
        for j=1:no_cavs
            #if v^2 integrates out to 1
            # println(2*i-1, " ", 2*j)
            term = measure_corel(mpo_i, sites, 2*i-1, 2*j)
            G_34 += 0.5 * term
        end
        denom1 += measure_a(mpo_i, sites, 2*i-1)
        denom2 += measure_a(mpo_i, sites, 2*i)
    end
    denom =0.5 * denom1 * denom2
    return G_34/denom
end

#= Old implementation (ODE-based, Kiilerich & Mølmer supp. mat. Eqs. S10-S12), kept for reference.
   Replaced by the closed-form g2 below. Known issues: √deph σz dephasing convention, real modes only,
   regularised g(0), and poor convergence in dt for modes ≥ 2 caused by the 1/√t singularity in the ODEs.
function g2(gamma, deph, t_fin, dt, no_cavs; reverse=false)

    basis = SpinBasis(1//2)
    a = sigmam(basis)
    at = sigmap(basis)
    H =  identityoperator(basis)
    J = [sqrt(gamma)*a, sqrt(deph)*sigmaz(basis)]

    t_list = [0:dt:t_fin;]
    t_size = length(t_list)
    # corel_m = Array{ComplexF64}(undef, t_size, t_size)
    # corel_m *= 0
    corel_m = fill(0.0, (t_size,t_size))

    ρ₀ = spinup(basis) ⊗ dagger(spinup(basis))

    tout, ρt_master = timeevolution.master(t_list, ρ₀, H, J; dt=dt)
    for i=1:t_size-1
        rhot = ρt_master[i]
        corel_m[i,i:end] = timecorrelations.correlation(t_list[1:(t_size-i+1)], rhot, H, J, at, a)
    end
    corel_m[t_size,t_size] = 0.0
    corel_m = -diagm((diag(corel_m))) + corel_m + conj(corel_m)'
    corel_m = real(corel_m)
    # println(any(isnan.(corel_m)))
    eigenvals, eigens = eigen(corel_m; sortby=-)

    v_0 = [cubic_spline_interpolation(0:dt:t_fin, eigens[:,i]; extrapolation_bc=0) for i in 1:no_cavs]
    gv = Dict()
    alpha = Dict()
    gv_f = [;]

    function a_(a, p, t)
        i, j = deepcopy(p)
        da = -(v_0[i](t)*gv_f[j](t))-(a * 0.5 * gv_f[j](t)^2)
        for k=1:j-1
            da -= gv_f[j](t) * gv_f[k](t) * alpha[[i,k]](t)
        end
        return da
    end

    function vᵢⁱ⁻¹(i,t)
        v = v_0[i](t)
        for k=1:i-1
            v += gv_f[k](t) * alpha[[i,k]](t)
        end
        return v
    end

    # function cum_int(vᵢⁱ⁻¹, i, t)

    #     sol.u == 0 ? (return 10^-8) : (return sqrt(sol.u))
    #     return sol.u
    # end

    for i=1:Int(no_cavs)
        for j=1:Int(i-1)
            # a0 = 0
            # tspan = (0, t_fin)
            prob = ODEProblem(a_, 0, (0,t_fin), [i,j])
            sol = solve(prob, saveat=dt)
            alpha[[i,j]] = cubic_spline_interpolation(0:dt:t_fin, sol.u; extrapolation_bc=Line())
        end
        cum_int_list = [0.0,]
        for t=dt:dt:t_fin;
            f(u, p) =  conj(vᵢⁱ⁻¹(p, u)) * vᵢⁱ⁻¹(p, u)
            domain = (t-dt, t) # (lb, ub)
            
            prob = IntegralProblem(f, domain, i)
            sol = solve(prob, HCubatureJL(); reltol = 1e-3, abstol = 1e-3)
            push!(cum_int_list, cum_int_list[end]+sol.u)
        end
        cum_int_list = sqrt.(cum_int_list)
        cum_int_list[1] = cum_int_list[2]
        # println(vᵢⁱ⁻¹(1,0))
        cum_int_extrap = cubic_spline_interpolation(0:dt:t_fin, cum_int_list;extrapolation_bc=Line())
        gᵥ(t) = - conj(vᵢⁱ⁻¹(i,t))/cum_int_extrap(t)
        push!(gv_f, gᵥ)
    end
    # usual
    # return gv_f
    # only for test
    return gv_f, eigenvals
end
=#

# 4th-order cumulative integral on a uniform grid of step dt (exact for cubics, one-sided at the ends)
#For g2
function cumul_int(y, dt)
    n = length(y); I = zeros(eltype(y), n)
    for k in 1:n-1
        s = k == 1   ? 9y[1] + 19y[2] - 5y[3] + y[4] :
            k == n-1 ? 9y[n] + 19y[n-1] - 5y[n-2] + y[n-3] :
                       -y[k-1] + 13y[k] + 13y[k+1] - y[k+2]
        I[k+1] = I[k] + s * dt / 24
    end
    return I
end

# Weights w with Σₖ wₖ yₖ = cumul_int(y, dt)[end], i.e. the same quadrature rule applied to the whole interval
#For g2
function quad_weights(n, dt)
    w = zeros(n)
    for k in 1:n-1
        idx, c = k == 1   ? (1:4, (9, 19, -5, 1)) :
                 k == n-1 ? ((n:-1:n-3), (9, 19, -5, 1)) :
                            (k-1:k+2, (-1, 13, 13, -1))
        w[idx] .+= c .* dt ./ 24
    end
    return w
end

# Virtual-cavity couplings gᵥᵢ(t) for the output modes of a decaying, dephased emitter
# (Kiilerich & Mølmer, arXiv:1902.09833 and its supp. mat.). Returns gv_f (functions of t, complex)
# and eigenvals (photon number nᵢ in each mode, Σnᵢ ≈ 1).
#   deph: pure dephasing rate of the emitter coherence (jump operator √(deph/2) σz, matching drho).
#   Δ:    emitter detuning. Δ ≠ 0 also needs a Δ·c†c term in drho's Hamiltonian (not implemented there).
#   ε_res: mode j is only resolved once it has carried ε_res of its photon (see comments below).
#   n_eig: compute only the n_eig largest eigenvalues/modes (≥ no_cavs); nothing = all of them.
#   t_min: floor on t in gᵥ(t) ~ 1/√t, see below. The couplings are only built with it, so it doesn't change nᵢ.
#   modes: also return (t_list, V), V[:, i] the mode function vᵢ(t) on the grid (∫|vᵢ|² = 1, arbitrary phase), for the
#          no_cavs largest modes, as a third value.
function g2(gamma, deph, t_fin, dt, no_cavs; reverse=false, Δ=0.0, ε_res=1e-10, n_eig=nothing, t_min=1e-8, modes=false)

    basis = SpinBasis(1//2)
    a = sigmam(basis)
    at = sigmap(basis)
    H = Δ * at * a
    # D[√κ σz] damps the coherence at 2κ since σz² = I, so κ = deph/2 gives a dephasing rate of deph
    J = [sqrt(gamma)*a, sqrt(deph/2)*sigmaz(basis)]

    t_list = [0:dt:t_fin;]
    t_size = length(t_list)
    corel_m = zeros(ComplexF64, t_size, t_size)

    ρ₀ = spinup(basis) ⊗ dagger(spinup(basis))

    tout, ρt_master = timeevolution.master(t_list, ρ₀, H, J; dt=dt)
    for i=1:t_size-1
        rhot = ρt_master[i]
        corel_m[i,i:end] = timecorrelations.correlation(t_list[1:(t_size-i+1)], rhot, H, J, at, a)
    end
    # the loop never reaches the last diagonal entry: it is ⟨σ₊σ₋⟩(t_fin), the population left in the emitter
    # (setting it to 0 made the matrix non-positive, giving one spurious negative eigenvalue ~ -population·dt/3)
    corel_m[t_size,t_size] = real(QuantumOptics.expect(at*a, ρt_master[end]))   # MPOFuncs has its own expect
    # Row i holds ⟨σ₊(tⱼ)σ₋(tᵢ)⟩ for j ≥ i. Since ⟨σ₊(s)σ₋(t)⟩* = ⟨σ₊(t)σ₋(s)⟩ the lower triangle is the adjoint
    corel_m = corel_m + corel_m' - Diagonal(diag(corel_m))
    # The modes solve the integral eigenproblem ∫ C(t,t') v(t') dt' = n v(t) with ∫|v|²dt = 1.
    # Discretising with quadrature weights w gives Σₖ C(t,tₖ) wₖ v(tₖ) = n v(t); substituting x = √w·v makes it
    # Hermitian: (√w C √w) x = n x, with ∫|v|² = Σₖ wₖ|vₖ|² = |x|² = 1. Using cumul_int's own weights makes
    # the modes orthonormal under exactly the integral the recursion below uses. Plain eigen(C)·dt corresponds to
    # wₖ = dt everywhere, which over-weights the end points (the emitter is brightest at t = 0) by ~dt/2.
    sw = sqrt.(quad_weights(t_size, dt))
    # eigenvalues are the photon numbers nᵢ (Σnᵢ ≈ 1), columns of eigens the mode functions vᵢ(t) (arbitrary phase)
    # n_eig = k computes only the k largest, by Lanczos (KrylovKit): just matrix-vector products, no O(t_size³)
    # reduction of the whole matrix (~130 s → ~1 s at t_size ~ 10⁴). The spectrum decays fast, so this converges
    # in a few dozen products; eigenvalues agree with eigen to ~1e-15.
    Cw = Hermitian(sw .* corel_m .* sw')
    if isnothing(n_eig)
        eigenvals, eigens = eigen(Cw; sortby=-)
    else
        vals, vecs, info = eigsolve(Cw, ones(ComplexF64, t_size), n_eig, :LR;
                                    ishermitian=true, tol=1e-12, krylovdim=max(30, 2n_eig + 10))
        info.converged < n_eig && @warn "g2: only $(info.converged) of $n_eig modes converged"
        eigenvals = real.(vals[1:n_eig])
        eigens = reduce(hcat, vecs[1:n_eig])
    end
    eigens ./= sw
    # photon numbers are ≥ 0; any remaining negatives are solver noise (~1e-8), so set them to 0
    eigenvals = max.(eigenvals, 0.0)

    # Virtual-cavity chain, solved in closed form.
    # With uⱼ = vⱼ^(j-1) the mode reaching cavity j, Nⱼ(t) = ∫₀ᵗ |uⱼ|² and gⱼ = -uⱼ*/√Nⱼ (S11), the cavity obeys
    #   dαᵢⱼ/dt = -½|gⱼ|²αᵢⱼ - gⱼ vᵢ^(j-1),  αᵢⱼ(0) = 0,   output vᵢ^(j) = vᵢ^(j-1) + gⱼ* αᵢⱼ   (S10, S12)
    # which integrates exactly (the decay factor is √(Nⱼ(s)/Nⱼ(t))) to
    #   αᵢⱼ(t) = ∫₀ᵗ uⱼ* vᵢ^(j-1) / √Nⱼ(t),   vᵢ^(j) = vᵢ^(j-1) - uⱼ ∫₀ᵗ uⱼ* vᵢ^(j-1) / Nⱼ(t)
    # i.e. Gram-Schmidt done locally in time, with no 1/√t anywhere in the recursion.
    #
    # t = 0: uⱼ ~ t^(j-1), so gⱼ ~ ∓√(2j-1)/√t diverges. We store Gⱼ = √t·gⱼ, which is finite, and return
    # gv_f[j](t) = Gⱼ(t)/√max(t, t_min), so the MPO evolution (which starts at t = 0) sees a finite coupling.
    # Cavity 1 is therefore under-coupled for t < t_min and lets ~0.4·t_min of mode 1 past it (5 cavities, depha 0.02),
    # leaving a false coherence |g[cav 1, cav j]| ≈ 0.21·t_min that adds to the bond dimension. t_min used to be dt/2
    # (grid step, so capture_photon's dt/10), which gave 2e-4. It costs steps: 7 cavities to t = 3 takes 543 steps at 1e-8 against 203 at 1e-3, about twice the time.
    # The early-time t^(j-1) behaviour of higher modes is below what the discretised eigenvectors resolve,
    # so mode j is only resolved from t_res[j], where it has carried ε_res of its photon (Nⱼ > ε_res).
    # Before that, later modes are set to 0 and gⱼ continues as the c/√t form matched at t_res[j].
    V = copy(eigens[:, 1:no_cavs])           # V[:,i] holds vᵢ^(j), updated as each cavity j is added
    G = zeros(ComplexF64, t_size, no_cavs)   # Gⱼ = √t·gⱼ on the grid
    gv_f = [;]
    for j=1:no_cavs
        u = V[:, j]
        N = cumul_int(abs2.(u), dt)
        k0 = findfirst(N .> ε_res)
        k0 === nothing && error("g2: mode $j never exceeds ε_res = $ε_res (too many cavities for this data, or ε_res ≤ 0)")
        r = k0:t_size
        G[r, j] = -conj.(u[r]) ./ sqrt.(N[r]) .* sqrt.(t_list[r])
        G[1:k0-1, j] .= G[k0, j]
        for i=j+1:no_cavs
            overlap = cumul_int(conj.(u) .* V[:, i], dt)     # ∫₀ᵗ uⱼ* vᵢ^(j-1)
            V[r, i] .-= u[r] .* overlap[r] ./ N[r]
            V[1:k0-1, i] .= 0.0
        end
        G_spl = cubic_spline_interpolation(0:dt:t_fin, G[:, j]; extrapolation_bc=Line())
        push!(gv_f, t -> G_spl(t) / sqrt(max(t, t_min)))
    end
    modes && return gv_f, eigenvals, (t_list, eigens[:, 1:no_cavs])
    return gv_f, eigenvals
end

# pre = K = -iH - ½L₀†L₀ - ½κ and post = K†, so dρ/dt = Kρ + ρK† + L₀ρL₀† + κσzρσz. For the cascade
#   K = -½[γc†c + Σᵢ|gᵢ|²aᵢ†aᵢ + 2√γ Σᵢ gᵢ* aᵢ†c + 2 Σ_{i>j} gᵢ* gⱼ aᵢ†aⱼ + κ]
# (g is complex, so the coefficients of raising operators aᵢ† carry gᵢ*)
# drho uses operator_builder below instead; these OpSum versions are the readable definition it must match.
function pre_term(sites, g_f, rg, dep, t)
    no_cavs = length(sites) - 1
    pre = OpSum()
    pre += (rg^2),"Adag",1,"A",1
    pre += dep,"I",1
    for i=1:no_cavs
        pre += (2*rg*conj(g_f[i](t))),"A",1,"Adag",i+1
        pre += abs2(g_f[i](t)),"Adag",i+1,"A",i+1
        for j=1:i-1
            pre += (2*g_f[j](t)*conj(g_f[i](t))),"Adag",i+1,"A",j+1
        end
    end
    pre = -0.5 * MPO(pre, sites)
    return pre
end

function post_term(sites, g_f, rg, dep, t)
    no_cavs = length(sites) - 1
    post = OpSum()
    post += (rg^2),"Adag",1,"A",1
    post += dep,"I",1
    for i=1:no_cavs
        post += (2*rg*g_f[i](t)),"Adag",1,"A",i+1
        post += abs2(g_f[i](t)),"Adag",i+1,"A",i+1
        for j=i+1:no_cavs
            post += (2*g_f[j](t)*conj(g_f[i](t))),"Adag",i+1, "A",j+1
        end
    end
    post = -0.5 * MPO(post, sites)
    return post
end

function Lo(sites, g_f, rg, t)
    no_cavs = length(sites) - 1
    L_0 = OpSum()
    L_0 += rg,"A",1
    for i=2:no_cavs+1
        L_0 += g_f[i-1](t),"A",i
    end
    L_0 = MPO(L_0, sites)
    L_0d = swapprime(conj(deepcopy(L_0)), 1,0)
    return L_0, L_0d
end

# Same operators as pre_term, post_term and Lo, but written directly as MPOs with the couplings at t filled in,
# instead of converting an OpSum (which also SVD-compresses) on every drho call. Every two-site term of K has a
# coefficient that factorises into (left factor)·(right factor): √γ c or gⱼ aⱼ on the left, 2gᵢ* aᵢ† on the right.
# So K is exactly a bond-dimension-3 MPO, reading left to right: state 1 = nothing placed yet, 2 = annihilator
# placed, 3 = done (one-site terms go straight 1 -> 3). L₀ = √γ c + Σ gᵢaᵢ is the same with states 1, 2 only.
# post = K† since post_term is the adjoint of pre_term term by term.
# Returns ops(t) -> (pre, post, L_0, L_0d).
# H_t: optional emitter Hamiltonian, t -> matrix on site 1 (the drive in capture_photon_driven); nothing = none
function operator_builder(sites, g_f, rg, κ; H_t=nothing)
    n = length(sites)
    mat(name, s) = array(op(name, s), s', s)
    Id = [mat("I", s) for s in sites]
    A = [mat("A", s) for s in sites]
    Ad = [mat("Adag", s) for s in sites]
    AdA = Ad[1] * A[1]                      # c†c ("Adag",1,"A",1 in pre_term)
    lK = [Index(3, "Link,l=$k") for k in 1:n-1]
    lL = [Index(2, "Link,l=$k") for k in 1:n-1]

    # W[a, b, :, :] is the local operator for the transition a -> b; the end sites keep row 1 / column `last`
    function to_mpo(Ws, links, last)
        T = Vector{ITensor}(undef, n)
        T[1] = ITensor(Ws[1][1, :, :, :], links[1], sites[1]', sites[1])
        for k in 2:n-1
            T[k] = ITensor(Ws[k], links[k-1], links[k], sites[k]', sites[k])
        end
        T[n] = ITensor(Ws[n][:, last, :, :], links[n-1], sites[n]', sites[n])
        return MPO(T)
    end

    function ops(t)
        g = [g_f[i](t) for i in 1:n-1]
        WK = Vector{Array{ComplexF64,4}}(undef, n)
        WL = Vector{Array{ComplexF64,4}}(undef, n)
        for k in 1:n
            d = size(Id[k], 1)
            W = zeros(ComplexF64, 3, 3, d, d)
            V = zeros(ComplexF64, 2, 2, d, d)
            for a in 1:3
                W[a, a, :, :] = Id[k]
            end
            V[1, 1, :, :] = V[2, 2, :, :] = Id[k]
            if k == 1
                W[1, 2, :, :] = rg * A[1]
                W[1, 3, :, :] = rg^2 * AdA + κ * Id[1]
                isnothing(H_t) || (W[1, 3, :, :] += 2im * H_t(t))   # K = -½[2iH + …]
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
        pre = -0.5 * to_mpo(WK, lK, 3)
        L_0 = to_mpo(WL, lL, 2)
        return pre, swapprime(conj(pre), 1, 0), L_0, swapprime(conj(L_0), 1, 0)
    end
    return ops
end

#func calc drho/dt
function drho(rho, p, t)
    #drho(sites, rho, t)
    #(H_int * rho) + (rho * H_int) + sum(Ld rho L)
    # ops = operator_builder(sites, gv_f, rg, deph/2), made once in capture_photon
    sites, ops, _, deph, cut_off = p
    algo="naive"
    κ = deph / 2    # dephasing D[√κ σz]: the emitter coherence dephases at rate deph (same as g2)

    pre, post, L_0, L_0d = ops(t)

    pre_rho = apply(pre, rho; alg=algo, cutoff=cut_off)
    post_rho = apply(rho, post; alg=algo, cutoff=cut_off)

    # L₀ρL₀† as one exact product, truncated once at the end, so the result stays Hermitian
    terms = [pre_rho, post_rho, apply(apply(L_0 , rho; alg=algo, truncate=false), L_0d; alg=algo, cutoff=cut_off)]

    if deph!= 0
        L_1 = op("Sz",sites[1])
        push!(terms, κ*conj(swapprime( apply( L_1, swapprime(conj(apply(L_1, rho; cutoff=cut_off)), 1,0) ; cutoff=cut_off), 1,0)))
    end

    # the sum of the terms has ~2-3x the bond dimension of ρ, which would make every stage sum in cash_karppe as
    # expensive as a drho call. Plain `+` only compresses at 1e-15, so add all terms in one call truncated at cut_off
    # (this replaces the earlier pairwise `+` followed by truncate!, which halved it: 4 cavities 17 -> 9).
    return +(terms...; cutoff=cut_off)
end

# Cash-Karp tableau: nodes a, stage weights b, 5th-order weights c, embedded 4th-order weights cꜛ
const CK_a = [0, 0.2, 0.3, 0.6, 1, 7/8]
const CK_b = [[1,],[1/5,],[3/40, 9/40], [3/10, -9/10, 6/5], [-11/54, 5/2, -70/27, 35/27],
    [1631/55296, 175/512, 575/13824, 44275/110592, 253/4096]]
const CK_c = [37/378, 0, 250/621, 125/594, 0, 512/1771]
const CK_cꜛ = [2825/27648, 0, 18575/48384, 13525/55296, 277/14336, 1/4]

# the six Cash-Karp stages kᵢ = dt·dρ/dt(ρ + Σⱼ bᵢⱼkⱼ, t + aᵢdt)
# The stage state ρ + Σⱼ bᵢⱼkⱼ is added in one call truncated at drho's cutoff: plain `+`/`sum` compress only at
# 1e-15, so the next drho would act on an MPO with roughly the summed bond dimension of all the pieces.
# (Also truncating each kᵢ to ρ's precision, absolute cutoff cutoff·‖ρ‖², was tried: it shrank the k's but didn't
#  speed up tol 1e-6 / cutoff 1e-11, and with tol below √cutoff its dt-independent noise caused thousands of
#  rejected steps. Reverted.)
function k_gen(sys, d_rho, t, dt, a, b ; p=nothing)
    # p = (sites, gv_f, rg, deph, cutoff)
    cut_off = p[5]
    k_list = [ ; ]
    kₙ = dt *  d_rho(sys, p, t)
    push!( k_list, kₙ)
    for i=2:6
        sys⁻ = +(sys, (k_list .* b[i])...; cutoff=cut_off)
        t⁻ = t + a[i]*dt
        kₙ = dt *  d_rho(sys⁻, p, t⁻)
        push!( k_list, kₙ)
    end
    return k_list
end

# Adaptive Cash-Karp step with accept/reject: the step is accepted only if its error estimate ‖ρ₅ - ρ₄‖ (5th- minus
# embedded 4th-order result) is ≤ tol, otherwise it is retried with a smaller dt. 6 RHS calls per accepted step.
# The next step is proposed as dt·0.9·(tol/err)^(1/5), limited to 5x growth and max_dt.
# min_dt: once a retry would shrink dt to min_dt or below, the step is accepted at min_dt regardless of err
# instead of retrying further (and instead of erroring). Near t = 0 the couplings diverge as 1/√t, so without
# a floor the retry loop can keep shrinking dt to ~1e-5 or smaller chasing tol; raising min_dt trades some
# accuracy there for speed. Default 1e-12 reproduces the old behaviour (effectively no floor).
# Returns (ρ_new, dt_taken, dt_next).
# (Replaced the earlier version, which estimated the error at dt, then always recomputed the step at the new dt
#  without checking it: 12 RHS calls per step. ~2x slower for the same accuracy.)
# The weighted sums are added in one call each, truncated at drho's cutoff (p_[5]). The cutoff is relative to the
# sum's own norm, so it changes the error estimate ‖ρ₅ - ρ₄‖ only at that relative level.
function cash_karppe(sys, d_rho, t, dt; tol=1e-4, p_=nothing, max_dt=Inf, safety=0.9, min_dt=1e-12)
    cut_off = p_[5]
    weighted(w, ks) = [w[i] * ks[i] for i in eachindex(w) if w[i] != 0]
    dt = max(dt, min_dt)
    while true
        k_s = k_gen(sys, d_rho, t, dt, CK_a, CK_b, p=p_)
        err = norm(+(weighted(CK_cꜛ .- CK_c, k_s)...; cutoff=cut_off))
        if err <= tol || dt <= min_dt
            dt_next = min(dt * min(5.0, safety * (tol/max(err, eps(tol)))^0.2), max_dt)
            return +(sys, weighted(CK_c, k_s)...; cutoff=cut_off), dt, dt_next
        end
        dt = max(dt * max(0.1, safety * (tol/err)^0.25), min_dt)
    end
end

# cutoff: rho is compressed by the Cash-Karp sum in cash_karppe at every step, and only normalised after that: dividing by
# Tr ρ leaves the singular values' relative sizes alone, so there is nothing new to truncate. That sum compresses by
# density matrix, which leaves more than an SVD truncate! at 1e-16 (peak χ 51 vs 23 at 5 cavities to t = 2), but at no
# cost in run time (124 vs 132 s) and with the same χ after final_cutoff.
# Evolve tight, truncate once: truncation error builds up over the steps to ~10√cutoff, more than the same cutoff can
# later remove (~0.7√cutoff). So 1e-12 every step ends at χ = 4 on the cavity bonds, with spurious coherences ~1e-5,
# while 1e-16 every step followed by final_cutoff = 1e-12 ends at the ideal χ = 2 (5 cavities, t_final = 30). That isn't
# the default because of its cost: 7 cavities to t = 3 took 223 s at 1e-12 and hadn't finished after 19 min at 1e-16
# (measured with the earlier per-step truncate!). The state barely differs: 1e-12 is 5.4e-5 in trace distance from ideal.
# final_cutoff: one truncate! of ρ after the last step, before the emitter is traced out. Must stay below ~nₙ², the
# squared occupation of the last mode, or it removes real population.
# Steps with the accept/reject cash_karppe (tol 1e-4, max step 10·dt) and lands exactly on t_final.
# t_min: floor on t in the couplings, see g2. Ignored when couplings= is given: pass it to photon_couplings instead.
# min_dt must stay below t_min, or the solver can't resolve the capped region.
# dt_start: size of the first step tried. The couplings diverge as 1/√t near t = 0, so a first try of dt gets
# rejected a few times (2-3 retries of 6 RHS calls); a small start avoids that, and the step can grow 5x per step.
# t_stop: stop the evolution early (couplings are still built for the full t_final window), e.g. for profiling.
# couplings: output of photon_couplings with the same (no_cavs, depha, gamma, dt, t_final), to reuse it across
# runs that differ only in evolver settings (min_dt, cutoff, ...); nothing = compute it here.
# Also returns the bond-dimension history of the full emitter+cavities chain (after truncation): t_hist[k] and
# linkdims_hist[k] for every accepted step, starting with t = 0. Bond 1 is emitter-cavity 1, bond i is cavity i-1 - cavity i.
# Callers that unpack only three values (mpo, sites, eigenvals) are unaffected.
# hist_cutoff: record linkdims of a copy truncated at this cutoff instead of linkdims(ρ). Recording only: ρ itself is
# untouched. A very small cutoff limits truncation error but keeps tiny values, so linkdims(ρ) overstates the bond dimension
# the state needs. nothing = record linkdims(ρ) as it is; the last entry is then from before final_cutoff.

# The g2 call capture_photon uses: dt/5 grid, the no_cavs largest modes. Returns (g_f, eigenvals).
photon_couplings(no_cavs, depha, gamma, dt, t_final; t_min=1e-8) = g2(gamma, depha, t_final, dt/5, no_cavs; n_eig=no_cavs, t_min=t_min)

function capture_photon(no_cavs, depha, gamma, dt, t_final; progress=true, progress_every=1.0, cutoff=1e-12,
                        final_cutoff=nothing, t_min=1e-8, dt_start=t_min/10, min_dt=1e-12,
                        t_stop=t_final, couplings=nothing, tol=1e-4, hist_cutoff=final_cutoff)
    g_f, eigenvals = isnothing(couplings) ? photon_couplings(no_cavs, depha, gamma, dt, t_final; t_min=t_min) : couplings

    # dim 2: the dynamics conserve or lower the excitation number and start from one excitation, so no site
    # ever holds 2 photons
    sys_sites = siteinds("Qudit", no_cavs+1, dim=2)
    input_list = repeat(["Ground",],no_cavs+1)
    input_list[1] = "Excite1"
    sys = MPO(sys_sites, input_list)

    t = 0.0
    expect_list=[]
    t_hist = [t]
    linkdims_hist = [linkdims(sys)]
    t_start = time()
    last_print = -Inf
    # drho and cash_karppe need a numeric cutoff, so cutoff = nothing falls back to 1e-12 there
    ops = operator_builder(sys_sites, g_f, sqrt(gamma), depha/2)
    p_ = (sys_sites, ops, sqrt(gamma), depha, something(cutoff, 1e-12))
    h = dt_start      # proposed size of the next step

    while t<t_stop
        sys_, dt_, h = cash_karppe(sys, drho, t, min(h, t_stop - t); tol=tol, p_=p_, max_dt=dt*10, min_dt=min_dt)
        t += dt_
        sys = sys_/trace(sys_, sys_sites)
        push!(t_hist, t)
        push!(linkdims_hist, linkdims(isnothing(hist_cutoff) ? sys : truncate(sys; cutoff=hist_cutoff)))

        #progress bar
        if progress && (time() - last_print >= progress_every || t >= t_stop)
            print_progress(t, t_stop, dt_, maxlinkdim(sys), t_start)
            last_print = time()
        end
    end
    progress && println()
    isnothing(final_cutoff) || truncate!(sys; cutoff=final_cutoff)

    copy_sys = MPO(no_cavs)
    copy_sys[1] = sys[1] * delta(sys_sites[1], sys_sites[1]') * sys[2]
    for i=2:no_cavs
        copy_sys[i] = deepcopy(sys[i+1]) 
    end
    copy_sys /= trace(copy_sys, sys_sites[2:end])

    return copy_sys, sys_sites[2:end], eigenvals, (t_hist, linkdims_hist)
end

# The captured photon written down directly, with no time evolution: cavity i holds mode i with nᵢ photons, so
#   ρ = p₀ |0…0⟩⟨0…0| + Σᵢ nᵢ |1ᵢ⟩⟨1ᵢ|,   p₀ = 1 - Σᵢ nᵢ,
# which is the state capture_photon converges to once the emitter has decayed (spontaneous emission only: no
# coherences between cavities, and none between vacuum and one photon). p₀ is the photon left in the emitter at
# t_final plus the modes beyond no_cavs, which capture_photon passes out of the last cavity.
# The MPO has χ = 2 on every bond, built exactly: link state 1 = "no photon to the left yet", 2 = "photon already
# placed", so each site is |0⟩⟨0| (1 → 1 and 2 → 2) or nᵢ|1⟩⟨1| (1 → 2), and the right end weighs the all-vacuum
# path by p₀.
# Checked against capture_photon (t_min 1e-8, cutoff 1e-16, final_cutoff 1e-12, t_final 30, 5 cavities, depha 0.02):
# trace distance 5.5e-7. At the default capture_photon settings the two differ by ~5e-5, from truncation error there.
# Same arguments and returns as capture_photon's first three values (mpo, sites, eigenvals), with the same g2 call, so
# it can replace capture_photon in the circuits. eigenvals: pass nᵢ (e.g. from photon_couplings) to skip g2.
function create_photon_direct(no_cavs, depha, gamma, dt, t_final; eigenvals=nothing, t_min=1e-8)
    n_i = isnothing(eigenvals) ? photon_couplings(no_cavs, depha, gamma, dt, t_final; t_min=t_min)[2] : eigenvals
    length(n_i) >= no_cavs || error("create_photon_direct: $(length(n_i)) eigenvalues for $no_cavs cavities")
    n_i = collect(n_i[1:no_cavs])
    # g2's quadrature can put Σnᵢ just above 1 when nearly all the photon is in the modes kept (1 + 2e-7 at depha 0,
    # grid 0.004): rescale to trace 1 then, as capture_photon normalises its state. More than 1e-4 over is an error.
    sum(n_i) > 1 + 1e-4 && error("create_photon_direct: Σnᵢ = $(sum(n_i)) > 1")
    sum(n_i) > 1 && (n_i ./= sum(n_i))
    p0 = max(1 - sum(n_i), 0.0)

    sites = siteinds("Qudit", no_cavs, dim=2)
    l = [Index(2, "Link,l=$i") for i in 0:no_cavs]     # l[1] and l[end] are boundary indices, contracted below
    ρ = MPO(no_cavs)
    for i in 1:no_cavs
        W = zeros(ComplexF64, 2, 2, 2, 2)                # (left link, right link, s', s)
        W[1, 1, 1, 1] = 1.0                              # no photon yet:            |0⟩⟨0|
        W[2, 2, 1, 1] = 1.0                              # photon already placed:    |0⟩⟨0|
        W[1, 2, 2, 2] = n_i[i]                           # photon in this cavity: nᵢ |1⟩⟨1|
        ρ[i] = ITensor(W, l[i], l[i+1], sites[i]', sites[i])
    end
    ρ[1] *= onehot(l[1] => 1)
    ρ[no_cavs] *= ITensor(ComplexF64[p0, 1.0], l[no_cavs+1])

    return ρ, sites, n_i
end

##### Driven photon: emitter excited by a Gaussian π-pulse (from Code/Ch2_Code/PhotonGenDriving.jl) #####
#-------------------------------------------------------------------------
# Same pipeline as capture_photon, but the emitter starts in the ground state and is excited by
#   H(t) = Δ c†c + Ω(t)/2 (c + c†),   Ω(t) = Ω0 exp(-(t - t0)²/2τ²),   t0 = 5τ,
# both in the correlation function (g2 part) and in the MPO evolution. Ω0 is optimised for the largest population
# left once the pulse is over (slightly above a π-pulse, since the emitter decays during it). The photon then has a
# vacuum part (imperfect excitation) and a 2-photon part (re-excitation after an emission during the pulse), so the
# cavities are qutrits. τ = 0.01 is 10 ps for a 1 ns lifetime.

# Quadrature on a piecewise-uniform grid: 4th-order rule (exact for cubics) on each uniform piece, one-sided at the
# ends of each piece, stencils never crossing the junction (a cubic across a step-size jump gives negative weights,
# which break √w). rules[k] = (indices, weights) for interval k.
function piece_rule(n, h, k)
    k == 1   ? (1:4, [9, 19, -5, 1] .* h/24) :
    k == n-1 ? (n:-1:n-3, [9, 19, -5, 1] .* h/24) :
               (k-1:k+2, [-1, 13, 13, -1] .* h/24)
end
function cumul_int_rules(y, rules)
    I = zeros(eltype(y), length(y))
    for (k, (idx, c)) in enumerate(rules)
        I[k+1] = I[k] + sum(c .* y[idx])
    end
    return I
end
function quad_weights_rules(n, rules)
    w = zeros(n)
    for (idx, c) in rules
        w[idx] .+= c
    end
    return w
end

# Couplings for the driven emitter. Grid: step τ/10 through the pulse [0, t0 + 5τ], dt_g2 after it.
# Returns (gv_f, eigenvals, Ω, t_pulse, Ω0): the cavity couplings, mode photon numbers, the pulse Ω(t), the end of
# the pulse window, and the optimised amplitude. modes = true adds a sixth value (t_list, V), V[:, i] the mode function
# vᵢ(t) on the (piecewise-uniform) grid, ∫|vᵢ|² = 1, arbitrary phase.
function driven_couplings(no_cavs, deph, gamma, τ, t_fin, dt_g2; Δ=0.0, ε_res=1e-10, ode_tol=1e-10, Ω0=nothing, modes=false)
    basis = SpinBasis(1//2)
    a = sigmam(basis)
    at = sigmap(basis)
    # D[√κ σz] damps the coherence at 2κ since σz² = I, so κ = deph/2 gives a dephasing rate of deph
    J = [sqrt(gamma)*a, sqrt(deph/2)*sigmaz(basis)]
    t0 = 5τ
    t_pulse = t0 + 5τ
    dt_fine = τ / 10
    r_fine = range(0, t_pulse; length=round(Int, t_pulse/dt_fine) + 1)
    r_coarse = range(t_pulse, t_fin; length=round(Int, (t_fin - t_pulse)/dt_g2) + 1)
    n_fine = length(r_fine)
    t_list = [r_fine; r_coarse[2:end]]
    t_size = length(t_list)
    ρ₀ = dm(spindown(basis))     # emitter in the ground state (spinup is the excited state)

    Hof(Ω0_) = TimeDependentSum(Δ => at*a, (t -> Ω0_ * exp(-(t-t0)^2 / (2*τ^2)) / 2) => at + a)
    function excitation(Ω0_)
        _, ρs = timeevolution.master_dynamic([0.0, t_pulse], ρ₀, Hof(Ω0_), J; dtmax=τ/10, abstol=ode_tol, reltol=ode_tol)
        return real(QuantumOptics.expect(at*a, ρs[end]))
    end
    if isnothing(Ω0)
        Ωπ = π / (τ*sqrt(2π))     # π-pulse: ∫Ω dt = Ω0 τ √(2π) = π
        Ω0 = Optim.minimizer(Optim.optimize(x -> -excitation(x), 0.5Ωπ, 1.5Ωπ))
    end
    H = Hof(Ω0)

    # quantum regression: ⟨σ₊(tⱼ)σ₋(tᵢ)⟩ = Tr[σ₊ ρₐ(tⱼ)], ρₐ evolved from σ₋ρ(tᵢ) at tᵢ under the same (time-dependent) H
    corel_m = zeros(ComplexF64, t_size, t_size)
    _, ρt = timeevolution.master_dynamic(t_list, ρ₀, H, J; dtmax=τ, abstol=ode_tol, reltol=ode_tol)
    for i=1:t_size-1
        _, ρa = timeevolution.master_dynamic(t_list[i:end], a*ρt[i], H, J; dtmax=τ, abstol=ode_tol, reltol=ode_tol)
        corel_m[i, i:end] = QuantumOptics.expect(at, ρa)
    end
    corel_m[t_size, t_size] = real(QuantumOptics.expect(at*a, ρt[end]))
    corel_m = corel_m + corel_m' - Diagonal(diag(corel_m))

    rules = [[piece_rule(n_fine, step(r_fine), k) for k in 1:n_fine-1];
             [(idx .+ (n_fine-1), c) for (idx, c) in (piece_rule(length(r_coarse), step(r_coarse), k) for k in 1:length(r_coarse)-1)]]
    sw = sqrt.(quad_weights_rules(t_size, rules))
    Cw = Hermitian(sw .* corel_m .* sw')
    vals, vecs, info = eigsolve(Cw, ones(ComplexF64, t_size), no_cavs, :LR;
                                ishermitian=true, tol=1e-12, krylovdim=max(30, 2no_cavs + 10))
    info.converged < no_cavs && @warn "driven_couplings: only $(info.converged) of $no_cavs modes converged"
    eigenvals = max.(real.(vals[1:no_cavs]), 0.0)
    eigens = reduce(hcat, vecs[1:no_cavs]) ./ sw

    # virtual-cavity chain in closed form (as in g2). The modes start with the pulse, not at t = 0, so gⱼ is stored
    # directly (no √t factor); before mode j has carried ε_res of its photon, gⱼ = 0 and the later modes are 0.
    V = copy(eigens)
    gv_f = [;]
    for j=1:no_cavs
        u = V[:, j]
        N = cumul_int_rules(abs2.(u), rules)
        k0 = findfirst(N .> ε_res)
        k0 === nothing && error("driven_couplings: mode $j never exceeds ε_res = $ε_res")
        r = k0:t_size
        G = zeros(ComplexF64, t_size)
        G[r] = -conj.(u[r]) ./ sqrt.(N[r])
        for i=j+1:no_cavs
            overlap = cumul_int_rules(conj.(u) .* V[:, i], rules)
            V[r, i] .-= u[r] .* overlap[r] ./ N[r]
            V[1:k0-1, i] .= 0.0
        end
        # one spline per uniform piece; both pass through the grid point at t_pulse, so gⱼ is continuous there
        G_fine = cubic_spline_interpolation(r_fine, G[1:n_fine]; extrapolation_bc=Line())
        G_coarse = cubic_spline_interpolation(r_coarse, G[n_fine:end]; extrapolation_bc=Line())
        push!(gv_f, t -> t <= t_pulse ? G_fine(t) : G_coarse(t))
    end
    Ω(t) = Ω0 * exp(-(t-t0)^2 / (2*τ^2))
    modes && return gv_f, eigenvals, Ω, t_pulse, Ω0, (t_list, eigens)
    return gv_f, eigenvals, Ω, t_pulse, Ω0
end

# The driven photon in no_cavs qutrit cavities (MPO), the emitter traced out. Steps of at most τ/2 during the pulse so
# it can't be stepped over, then up to 10·dt; ρ is truncated at cutoff after each step (as PhotonGenDriving.jl).
# Defaults are the PhotonGenDriving.jl τ-sweep settings. couplings: a driven_couplings output to reuse.
# observe: called as observe(t, ρ, sites) at t = 0 and after every accepted step, ρ the full emitter + cavities MPO
# (site 1 = emitter), e.g. to record populations over time. Must not change ρ.
# Returns (photon, sites, eigenvals, (t_hist, linkdims_hist, Ω0)), like capture_photon.
function capture_photon_driven(no_cavs, depha, gamma, τ, dt, t_final; Δ=0.0, ε_res=1e-10, ode_tol=1e-10, cutoff=1e-12,
                               tol=1e-5, dt_start=1e-5, min_dt=1e-12, progress=true, progress_every=1.0,
                               couplings=nothing, observe=nothing)
    gv_f, eigenvals, Ω, t_pulse, Ω0 = isnothing(couplings) ?
        driven_couplings(no_cavs, depha, gamma, τ, t_final, dt/5; Δ=Δ, ε_res=ε_res, ode_tol=ode_tol) : couplings
    # emitter: 2 levels (the drive c + c† would otherwise excite a non-existent |2⟩); cavities: 0-2 photons
    sys_sites = [siteind("Qudit", 1; dim=2); [siteind("Qudit", i; dim=3) for i in 2:no_cavs+1]]
    c, cd = array(op("A", sys_sites[1]), sys_sites[1]', sys_sites[1]), array(op("Adag", sys_sites[1]), sys_sites[1]', sys_sites[1])
    H_t(t) = Δ * (cd * c) + Ω(t)/2 * (c + cd)
    ops = operator_builder(sys_sites, gv_f, sqrt(gamma), depha/2; H_t=H_t)
    p_ = (sys_sites, ops, sqrt(gamma), depha, cutoff)
    sys = MPO(sys_sites, repeat(["Ground",], no_cavs+1))

    t, h = 0.0, dt_start
    t_hist, linkdims_hist = [t], [linkdims(sys)]
    isnothing(observe) || observe(t, sys, sys_sites)
    t_start, last_print = time(), -Inf
    while t < t_final
        cap = t < t_pulse ? τ/2 : 10dt
        sys_, dt_, h = cash_karppe(sys, drho, t, min(h, cap, t_final - t); tol=tol, p_=p_, max_dt=10dt, min_dt=min_dt)
        t += dt_
        sys = sys_ / trace(sys_, sys_sites)
        truncate!(sys; cutoff=cutoff)
        push!(t_hist, t)
        push!(linkdims_hist, linkdims(sys))
        isnothing(observe) || observe(t, sys, sys_sites)
        if progress && (time() - last_print >= progress_every || t >= t_final)
            print_progress(t, t_final, dt_, maxlinkdim(sys), t_start)
            last_print = time()
        end
    end
    progress && println()

    photon = MPO(no_cavs)
    photon[1] = sys[1] * delta(sys_sites[1], sys_sites[1]') * sys[2]
    for i=2:no_cavs
        photon[i] = deepcopy(sys[i+1])
    end
    photon_sites = sys_sites[2:end]
    photon /= trace(photon, photon_sites)
    return photon, photon_sites, eigenvals, (t_hist, linkdims_hist, Ω0)
end

# The driven photon from an exact density-matrix evolution in the few-excitation subspace, instead of the MPO
# evolution of capture_photon_driven (same equation, same couplings). The dynamics only lose excitations, except for
# the drive, and a 10 ps pulse rarely creates more than two, so emitter + cavities are kept to states with
# ≤ nmax excitations in total (and ≤ 2 per cavity, the qutrit of the MPO): 286 states for 10 cavities at nmax = 3.
# ρ is then a dense ~300 x 300 matrix, evolved by an adaptive ODE solver with no truncation (seconds, against hours
# for the MPO evolution at χ ~ 20). The emitter is traced out and the cavity state written as an MPO from its
# eigendecomposition, ρ = Σₖ λₖ|ψₖ⟩⟨ψₖ| (each ψₖ an MPS on the qutrit sites).
# cutoff: truncation of the final MPO (relative, as truncate!). Returns (photon, sites, eigenvals, info) like
# capture_photon_driven, info = (Ω0, populations of total photon number 0, 1, 2, … in the cavities, cav_pops),
# cav_pops[i, n+1] = ⟨n|ρᵢ|n⟩ of cavity i. build_mpo=false skips the MPO (photon, sites = nothing): it is the slow,
# memory-heavy part for long pulses (many eigenvectors of ρ), and the populations don't need it.
function driven_photon_fock(no_cavs, depha, gamma, τ, dt, t_final; Δ=0.0, ε_res=1e-10, ode_tol=1e-10, nmax=3,
                            reltol=1e-10, abstol=1e-13, cutoff=1e-12, couplings=nothing, sites=nothing,
                            build_mpo=true)
    gv_f, eigenvals, Ω, t_pulse, Ω0 = isnothing(couplings) ?
        driven_couplings(no_cavs, depha, gamma, τ, t_final, dt/5; Δ=Δ, ε_res=ε_res, ode_tol=ode_tol) : couplings
    # basis: (emitter e ∈ 0:1, cavity occupations n ∈ 0:2), total ≤ nmax
    states = Vector{Vector{Int}}()
    for e in 0:1, n in Iterators.product(ntuple(_ -> 0:2, no_cavs)...)
        e + sum(n) <= nmax && push!(states, [e; collect(n)])
    end
    D = length(states)
    idx = Dict(s => k for (k, s) in enumerate(states))
    # lowering operator of mode q (1 = emitter, 1+i = cavity i) in this basis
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

    # dρ/dt = Kρ + ρK† + L₀ρL₀† + κσzρσz,  L₀ = √γ c + Σᵢ gᵢ aᵢ,
    # K = -½[2iH(t) + γ c†c + Σᵢ|gᵢ|²aᵢ†aᵢ + 2√γ Σᵢ gᵢ* aᵢ†c + 2 Σ_{i>j} gᵢ* gⱼ aᵢ†aⱼ + κ]   (as drho)
    function f!(dρ, ρ, p, t)
        g = [gv_f[i](t) for i in 1:no_cavs]
        K = (2im * (Δ * cdc + Ω(t)/2 * (c + cd))) + gamma * cdc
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
    ρ[idx[zeros(Int, no_cavs + 1)], idx[zeros(Int, no_cavs + 1)]] = 1.0
    # through the pulse with steps ≤ τ/10, then the rest
    ρ = solve(ODEProblem(f!, ρ, (0.0, t_pulse)), Tsit5(); reltol=reltol, abstol=abstol, dtmax=τ/10,
              save_everystep=false).u[end]
    ρ = solve(ODEProblem(f!, ρ, (t_pulse, t_final)), Tsit5(); reltol=reltol, abstol=abstol, dtmax=10dt,
              save_everystep=false).u[end]
    ρ ./= tr(ρ)

    # trace out the emitter
    cstates = unique([s[2:end] for s in states])
    cidx = Dict(s => k for (k, s) in enumerate(cstates))
    ρc = zeros(ComplexF64, length(cstates), length(cstates))
    for (k, s) in enumerate(states), (l, s2) in enumerate(states)
        s[1] == s2[1] && (ρc[cidx[s[2:end]], cidx[s2[2:end]]] += ρ[k, l])
    end
    ρc = Hermitian((ρc + ρc') / 2)
    pops = [real(sum(ρc[k, k] for (k, s) in enumerate(cstates) if sum(s) == N; init=0.0)) for N in 0:nmax]
    # Fock-level populations of each cavity, the others traced out: cav_pops[i, n+1] = ⟨n|ρᵢ|n⟩, n = 0, 1, 2
    cav_pops = zeros(no_cavs, 3)
    for (k, s) in enumerate(cstates), i in 1:no_cavs
        cav_pops[i, s[i] + 1] += real(ρc[k, k])
    end
    build_mpo || return nothing, nothing, eigenvals, (Ω0, pops, cav_pops)

    # MPO from ρ = Σₖ λₖ|ψₖ⟩⟨ψₖ|
    sites = isnothing(sites) ? siteinds("Qudit", no_cavs, dim=3) : sites
    λ, U = eigen(ρc)
    terms = MPO[]
    for k in eachindex(λ)
        λ[k] > 1e-16 || continue
        T = ITensor(ComplexF64, sites...)
        for (m, s) in enumerate(cstates)
            abs(U[m, k]) > 0 && (T[(sites[i] => s[i] + 1 for i in 1:no_cavs)...] = U[m, k])
        end
        ψ = MPS(T, sites; cutoff=1e-16)
        push!(terms, λ[k] * outer(ψ', ψ))
    end
    photon = +(terms...; cutoff=1e-16)
    truncate!(photon; cutoff=cutoff)
    photon /= trace(photon, sites)
    return photon, sites, eigenvals, (Ω0, pops, cav_pops)
end

##### Bell state generator as a 2 layer PEPS (moved from Code/BellState_PEPS.jl) #####
#-------------------------------------------------------------------------
# Layer 1 holds 4 copies of the photon (signal), layer 2 the ancilla modes. Sites are ordered by mode, so
# cavity mode i of copies 1-4 sit at 4i+1..4i+4 and a whole mode can be processed (and saved) at a time.

# 4 copies of the captured photon, reordered so the copies of each mode are neighbours, plus a ground-state
# ancilla layer (dim 5, up to 4 photons after the beamsplitters).
function bell_peps_init(mpo_i, sites_i, no_cavs)
    signal_mpo, signal_sites = n_copy_mpo(mpo_i, sites_i, 4)
    for i=4:-1:1
        for j=no_cavs:-1:1
            signal_mpo = swap_ij!(signal_mpo, signal_sites, (no_cavs*(i-1))+j, (no_cavs*(i-1))+j + ((4-i)*(j-1)))
        end
    end
    ancilla_sites = siteinds("Qudit", length(signal_mpo), dim=5)
    ancilla_mpo = MPO(ancilla_sites, repeat(["Ground",],length(signal_mpo)))
    return peps_zipper(signal_mpo, ancilla_mpo, signal_sites, ancilla_sites)
end

function peps_zipper(signal_mpo, ancilla_mpo, signal_sites, ancilla_sites)
    len = length(signal_sites)
    peps = Array{ITensor}(undef, 2, len)
    peps_sites = Array{Index{Int64}}(undef, 2, Int(len))
    for i=1:len
        peps[1, i] = signal_mpo[i]
        peps[2, i] = ancilla_mpo[i]
        peps_sites[1, i] = signal_sites[i]
        peps_sites[2, i] = ancilla_sites[i]
    end
    return peps, peps_sites
end

function beamsplitter_peps_tensor_linear!(peps, peps_sites, layer, site_i, site_j)
    # Hadamard 50:50 BS, U = exp(-iπ/√8 H), a† -> (a† + b†)/√2, b† -> (a† - b†)/√2: unitary and Hermitian (U² = I) while the pair holds < dim photons
    # within layer beamsplitter, gate is split by svd along the chain site_i..site_j (max 4 apart)
    # site_i and site_j are site numbers and not the site objects
    bs_list = [;]
    g = pi/((8)^0.5)
    bs_op = ((op("A",peps_sites[layer,site_i]) * op("Adag", peps_sites[layer, site_j])) + (op("A",peps_sites[layer,site_j]) * op("Adag",peps_sites[layer,site_i])))
    bs_op +=  (op("I",peps_sites[layer,site_j])*(op("N", peps_sites[layer, site_i])) - (op("N", peps_sites[layer, site_j]))*op("I",peps_sites[layer,site_i]))
    bs_op += -(2)^0.5 * (op("I",peps_sites[layer,site_j])*(op("N", peps_sites[layer, site_i])) + (op("N", peps_sites[layer, site_j]))*op("I",peps_sites[layer,site_i]))
    bs_op = exp((-im * g) * bs_op)

    for i=site_i+1:site_j-1
        bs_op = bs_op * op("I", peps_sites[layer,i])
    end

    for i=site_i:site_j-1
        inds3 = uniqueinds(peps[layer, i], peps[layer, i+1])
        i == site_i ? nothing : setdiff!(inds3, commoninds(peps[layer, i], peps[layer, i-1]))
        i == site_i ? nothing : append!(inds3 , commoninds(bs_list[end], bs_op))
        u,s,v = svd(bs_op, inds3 ; cutoff = 1e-5)
        push!(bs_list, u)
        bs_op = s*v
    end
    push!(bs_list, bs_op)
    for i=site_i:site_j
        temp_tens = bs_list[i-site_i+1]' * peps[layer, i]
        temp_tens = replaceprime(temp_tens, 2=>1)
        temp_tens = temp_tens' * swapprime(conj(bs_list[i-site_i+1]), 1, 0)
        temp_tens = replaceprime(temp_tens, 1=>0)
        peps[layer, i] = replaceprime(temp_tens, 2=>1)
    end

    comb = combiner(commoninds(peps[layer, site_i], peps[layer, site_j]))
    peps[layer,site_i] *= comb
    peps[layer,site_j] *= comb

    return nothing
end

function beamsplitter_peps_tensor_nonlinear!(peps, peps_sites, layer, site_i, site_j)
    # Hadamard 50:50 BS, U = exp(-iπ/√8 H), a† -> (a† + b†)/√2, b† -> (a† - b†)/√2: unitary and Hermitian (U² = I) while the pair holds < dim photons
    # within layer beamsplitter between two sites, gate split in two by svd and applied to site_i and site_j only
    # site_i and site_j are site numbers and not the site objects
    bs_list = [;]
    g = pi/((8)^0.5)
    bs_op = ((op("A",peps_sites[layer,site_i]) * op("Adag", peps_sites[layer, site_j])) + (op("A",peps_sites[layer,site_j]) * op("Adag",peps_sites[layer,site_i])))
    bs_op +=  (op("I",peps_sites[layer,site_j])*(op("N", peps_sites[layer, site_i])) - (op("N", peps_sites[layer, site_j]))*op("I",peps_sites[layer,site_i]))
    bs_op += -(2)^0.5 * (op("I",peps_sites[layer,site_j])*(op("N", peps_sites[layer, site_i])) + (op("N", peps_sites[layer, site_j]))*op("I",peps_sites[layer,site_i]))
    bs_op = exp((-im * g) * bs_op)

    inds3 = [peps_sites[layer, site_i], peps_sites[layer, site_i]']
    u,s,v = svd(bs_op, inds3 ; cutoff = 1e-5)
    push!(bs_list, u)
    push!(bs_list, s*v)

    #site_i
    temp_tens = bs_list[1]' * peps[layer, site_i]
    temp_tens = replaceprime(temp_tens, 2=>1)
    temp_tens = temp_tens' * swapprime(conj(bs_list[1]), 1, 0)
    temp_tens = replaceprime(temp_tens, 1=>0)
    peps[layer, site_i] = replaceprime(temp_tens, 2=>1)

    #site_j
    temp_tens = bs_list[2]' * peps[layer, site_j]
    temp_tens = replaceprime(temp_tens, 2=>1)
    temp_tens = temp_tens' * swapprime(conj(bs_list[2]), 1, 0)
    temp_tens = replaceprime(temp_tens, 1=>0)
    peps[layer, site_j] = replaceprime(temp_tens, 2=>1)

    comb = combiner(commoninds(peps[layer, site_i], peps[layer, site_j]))
    peps[layer,site_i] *= comb
    peps[layer,site_j] *= comb
    return nothing
end

function detect_1100_anymode( site_list )
    #returns an MPO that detects 1100 in any mode
    no_cavs = Int(length(site_list) / 4)
    mps_list = [;]
    loc_1 = 1
    loc_2 = 2
    proj_list = repeat(["Ground",],length(site_list))
    for i=0:no_cavs-1
        for j=0:no_cavs-1
            proj_list[4*i + loc_1] = "Excite1"
            proj_list[4*j + loc_2] = "Excite1"
            push!(mps_list, MPO(site_list, proj_list))
            proj_list[4*i + loc_1] = "Ground"
            proj_list[4*j + loc_2] = "Ground"
        end
    end
    all_mps = sum(mps_list)
    return all_mps
end

# Runs the Bell state circuit on cavity mode i (0-based, sites 4i+1..4i+4): signal-ancilla beamsplitters, the
# ancilla beamsplitter network, then projects the ancilla layer onto detect_mpo and contracts it into one block.
# comb carries the combined (ancilla link, detect_mpo link) index into the next mode, pass 1 for the first mode.
# Returns the 4 signal tensors (site inds still open), the ancilla block and comb for the next mode; the mode's
# tensors in peps are then set to ITensor(0) to free memory.
function bell_peps_mode!(peps, peps_sites, detect_mpo, i, comb)
    no_cavs = Int(length(peps_sites[1,:]) / 4)
    i1, i2, i3, i4 = 4i+1, 4i+2, 4i+3, 4i+4

    for k in (i1, i2, i3, i4)
        peps[1,k], peps[2,k] = beamsplitter_peps_tensor(peps[1,k], peps[2,k], peps_sites[1,k], peps_sites[2,k])
    end
    beamsplitter_peps_tensor_linear!(peps, peps_sites, 2, i1, i2)
    beamsplitter_peps_tensor_linear!(peps, peps_sites, 2, i3, i4)
    beamsplitter_peps_tensor_nonlinear!(peps, peps_sites, 2, i1, i3)
    beamsplitter_peps_tensor_nonlinear!(peps, peps_sites, 2, i2, i4)

    for ind in (i1, i2, i3, i4)
        a = peps[2,ind] * detect_mpo[ind]
        a *= comb
        if ind != (no_cavs*4)
            comb = combiner([commonind(a, peps[2,ind+1]), commonind(a, detect_mpo[ind+1])])
            a *= comb
        end
        peps[2,ind] = a
    end

    sequ = ITensors.optimal_contraction_sequence(peps[2,i1:i4])
    block = contract(peps[2,i1:i4]; sequence=sequ)
    top = peps[1,i1:i4]
    # the mode is done, free it in the peps
    peps[:,i1:i4] .= Ref(ITensor(0))
    return top, block, comb
end

# Tr(op ρ) of the heralded state, from the per-mode pieces of bell_peps_mode! (tops[i], bottoms[i] for mode i).
# meas is an MPO (or vector of tensors) on peps_sites[1,:]; nothing gives the trace, i.e. the success probability.
# The running contraction is absorbed into the next mode's first tensor, so it stays one block per mode.
function peps_measure(tops, bottoms, peps_sites, meas=nothing)
    val = 1.0
    for i in eachindex(tops)
        top = copy(tops[i])
        for j=1:4
            s = peps_sites[1, 4(i-1)+j]
            top[j] *= isnothing(meas) ? delta(s, s') : meas[4(i-1)+j]
        end
        top[1] *= val
        sequ = ITensors.optimal_contraction_sequence([top; bottoms[i]])
        val = contract([top; bottoms[i]]; sequence=sequ)
    end
    return scalar(val)
end

function ideal_bell(sites_array)
    # Making ideal bell state
    proj_list = repeat([1,],length(sites_array))
    proj_list[1] = 2
    proj_list[3] = 2
    term_1 = MPS(sites_array, proj_list)
    proj_list = repeat([1,],length(sites_array))
    proj_list[2] = 2
    proj_list[4] = 2
    term_2 = MPS(sites_array, proj_list)
    bell_mps = (term_1 - term_2) / sqrt(2)
    bell_mpo = [;]
    for i in bell_mps
        push!(bell_mpo, i * i')
    end
    for i =1:length(sites_array)-1
        comb_bell = combiner(commoninds(bell_mpo[i], bell_mpo[i+1]))
        bell_mpo[i] *= comb_bell
        bell_mpo[i+1] *= comb_bell
    end
    return bell_mpo
end

# ideal Bell state with a Pauli error (err_type e.g. "IX", "ZX") applied: E |Φ⟩⟨Φ| E
function error_bell( err_type, sites_array)
    bell_mpo = ideal_bell(sites_array)
    X12, X34, Z12, Z34 = op_gen(sites_array)
    if err_type[1] == 'X' && err_type[2] == 'X'
        err_mpo = apply(X12, X34)
    elseif err_type[1] == 'Z' && err_type[2] == 'Z'
        err_mpo = apply(Z12, Z34)
    elseif err_type[1] == 'X' && err_type[2] == 'Z'
        err_mpo = apply(X12, Z34)
    elseif err_type[1] == 'Z' && err_type[2] == 'X'
        err_mpo = apply(Z12, X34)
    elseif err_type[1] == 'I' && err_type[2] == 'X'
        err_mpo = X34
    elseif err_type[1] == 'X' && err_type[2] == 'I'
        err_mpo = X12
    elseif err_type[1] == 'I' && err_type[2] == 'Z'
        err_mpo = Z34
    elseif err_type[1] == 'Z' && err_type[2] == 'I'
        err_mpo = Z12
    end
    comm_ind = 1
    for i=1:length(sites_array)
        temp_term = err_mpo[i]' * bell_mpo[i]
        temp_term = replaceprime(temp_term, 2=>1)
        temp_term = temp_term' * err_mpo[i]
        temp_term = replaceprime(temp_term, 1=>0)
        temp_term = replaceprime(temp_term, 2=>1)
        temp_term *= comm_ind
        if i != length(sites_array)
            comm_ind1 = commonind(bell_mpo[i], bell_mpo[i+1])
            comm_ind2 = commonind(err_mpo[i], err_mpo[i+1])
            comm_ind = combiner([comm_ind1, comm_ind2, comm_ind2'])
            temp_term *= comm_ind
        end
        bell_mpo[i] = temp_term
    end
    return bell_mpo
end

# dual rail X and Z on qubit 1 (copies 1,2 of each mode) and qubit 2 (copies 3,4), summed over modes
function op_gen(site_array)

    no_cavs = Int(length(site_array)/4)

    X_op12 = OpSum()
    X_op34 = OpSum()
    Z_op12 = OpSum()
    Z_op34 = OpSum()

    for i=0:no_cavs-1
        X_op12 += "A",4i+1,"Adag",4i+2
        X_op12 += "Adag",4i+1,"A",4i+2
        X_op34 += "A",4i+3,"Adag",4i+4
        X_op34 += "Adag",4i+3,"A",4i+4
        Z_op12 += "Adag",4i+1,"A",4i+1
        Z_op12 -= "Adag",4i+2,"A",4i+2
        Z_op34 += "Adag",4i+3,"A",4i+3
        Z_op34 -= "Adag",4i+4,"A",4i+4
    end

    X_op12 = MPO(X_op12, site_array)
    X_op34 = MPO(X_op34, site_array)
    Z_op12 = MPO(Z_op12, site_array)
    Z_op34 = MPO(Z_op34, site_array)

    return X_op12, X_op34, Z_op12, Z_op34
end

# returns -XX, -ZZ and (ZX)(ZX)
function stabalizer_gen(site_array)

    X_op12, X_op34, Z_op12, Z_op34 = op_gen(site_array)
    Stab_3 = -1 * apply(X_op12 , X_op34)
    Stab_4 = -1 * apply(Z_op12 , Z_op34)
    Stab_5 = apply( apply(Z_op12, X_op12) , apply(Z_op34, X_op34) )

    return Stab_3, Stab_4, Stab_5
end

##### Bell state generator on a PEPS grid (no swaps) #####
#-------------------------------------------------------------------------
# peps[r, m]: row r = photon, column m = cavity mode. Rows 1-4 are the 4 signal photons, each a copy of the photon
# MPO (create_photon_direct or capture_photon, dim 2) with its bonds along the row. Rows 5-8 are the ancillas
# (dim 3, ground state, no bonds). Every gate acts within one column (one mode), so the beamsplitters only add
# bonds inside a column:
#   signal k - ancilla k  (rows k, 4+k),  then ancillas 1-2, 3-4, 1-3, 2-4  (rows 5-6, 7-8, 5-7, 6-8).
# Site dims: a signal only ever holds (part of) its own photon, so dim 2 is exact (dim 3 for a driven photon, which
# has a 2-photon part; the signal-ancilla pair then holds ≤ 2 photons, still exact at dims (3, 3)). An ancilla can receive up to 4
# photons, but the 1100 herald keeps ≤ 1 photon on each. A beamsplitter conserves the pair's photon number, so the
# kept outcomes only come from pair states with ≤ 2 photons, which dim 3 holds exactly (the N ≥ 3 blocks it
# truncates are projected out). Dim 3 is also exact for the first ancilla layer, whose pairs hold ≤ 2 photons.

# Hadamard 50:50 BS, the beamsplitter_peps_tensor one: a† -> (a† + b†)/√2, b† -> (a† - b†)/√2. The op(...) of each
# site uses that site's own dim, so it works for signal-ancilla (2, 3) and ancilla-ancilla (3, 3) pairs.
function hadamard_bs(site1, site2)
    H = op("A", site1) * op("Adag", site2) + op("Adag", site1) * op("A", site2)
    H += op("N", site1) * op("I", site2) - op("I", site1) * op("N", site2)
    H -= sqrt(2) * (op("N", site1) * op("I", site2) + op("I", site1) * op("N", site2))
    return exp((-im * pi / sqrt(8)) * H)
end

# U ρ U† with U = hadamard_bs on the sites of peps[r1, m] and peps[r2, m] (or the gate U given, indices
# (s1', s2', s1, s2)), then split back by an svd: the two tensors end up sharing one new bond, every other bond is
# untouched.
function bell_grid_bs!(peps, gsites, r1, r2, m; cutoff=1e-14, U=nothing)
    s1, s2 = gsites[r1, m], gsites[r2, m]
    U = isnothing(U) ? hadamard_bs(s1, s2) : U
    keep = uniqueinds(peps[r1, m], peps[r2, m])
    T = peps[r1, m] * peps[r2, m]
    T = replaceinds(U' * T, [s1'', s2''] => [s1', s2'])
    T = replaceinds(T, [s1', s2'] => [s1'', s2'']) * conj(U)
    T = replaceinds(T, [s1', s2', s1'', s2''] => [s1, s2, s1', s2'])
    u, s, v = svd(T, keep; cutoff=cutoff, lefttags="bs,r=$r1-$r2,m=$m")
    peps[r1, m] = u
    peps[r2, m] = s * v
    return nothing
end

# The 8 x n grid before any gate: rows 1-4 copies of the photon MPO (fresh site and link indices, same tensors),
# rows 5-8 ground-state ancillas. gsites[r, m] is the site index of peps[r, m].
function bell_grid_init(mpo, sites)
    n = length(sites)
    links = linkinds(mpo)
    peps = Matrix{ITensor}(undef, 8, n)
    gsites = Matrix{Index{Int64}}(undef, 8, n)
    for r in 1:4
        new_s = [addtags(sim(s), "r=$r") for s in sites]
        new_l = [addtags(sim(l), "r=$r") for l in links]
        for m in 1:n
            old, new = [sites[m], sites[m]'], [new_s[m], new_s[m]']
            m > 1 && (push!(old, links[m-1]); push!(new, new_l[m-1]))
            m < n && (push!(old, links[m]); push!(new, new_l[m]))
            peps[r, m] = replaceinds(mpo[m], old => new)
            gsites[r, m] = new_s[m]
        end
    end
    for r in 5:8
        a = siteinds("Qudit", n, dim=3; addtags="anc,r=$r")
        for m in 1:n
            peps[r, m] = op("Ground", a[m])
            gsites[r, m] = a[m]
        end
    end
    return peps, gsites
end

# The Bell state circuit on column m: signal-ancilla beamsplitters, then the ancilla network.
function bell_grid_column!(peps, gsites, m; cutoff=1e-14)
    for k in 1:4
        bell_grid_bs!(peps, gsites, k, 4 + k, m; cutoff=cutoff)
    end
    for (a, b) in ((5, 6), (7, 8), (5, 7), (6, 8))
        bell_grid_bs!(peps, gsites, a, b, m; cutoff=cutoff)
    end
    return nothing
end

# Run f(m) for every column in parallel threads, with BLAS single-threaded meanwhile. With BLAS threaded too, each
# large SVD (driven photon: ~6500 x 6500) starts its own OpenBLAS threads inside every Julia thread, and that nesting
# corrupted the PEPS now and then (2 of 9 driven Bell points: complex stabilisers, a negative error weight; the same
# point recomputed was fine). Single-threaded BLAS inside a threaded loop is the safe combination.
function threaded_columns(f, ncols)
    nb = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    try
        Threads.@threads for m in 1:ncols
            f(m)
        end
    finally
        BLAS.set_num_threads(nb)
    end
    return nothing
end

# Whole circuit: the columns are independent, so they run in parallel (threads).
function bell_grid_circuit!(peps, gsites; cutoff=1e-14)
    threaded_columns(m -> bell_grid_column!(peps, gsites, m; cutoff=cutoff), size(peps, 2))
    return peps
end

# 1100 herald over all modes: ancillas 1 and 2 (rows 5, 6) each see exactly one photon in total, ancillas 3 and 4
# (rows 7, 8) none. Rows 5, 6 carry a counter along the row (state 1 = no photon seen yet, 2 = one seen), so
# Tr_anc(P ρ) is one block per column. Returns the signal tensors (tops = peps[1:4, :], site indices open) and
# those blocks (bonds to the column's signal tensors, counter links to the neighbouring columns).
bell_grid_herald(peps, gsites) = grid_herald(peps, gsites, 1:4, (5, 6), (7, 8))

# Herald on any grid: rows one_rows each see exactly one photon over all modes, rows zero_rows none; the signal
# rows sig_rows are returned as tops. block = true: the heralded rows of each column contracted into one block
# (bottoms[m], see bell_grid_herald). block = false: each heralded row kept as its own tensor with the projector
# absorbed (anc[r, m] for the heralded rows r), for grids where one block per column would be too big (GHZ).
function grid_herald(peps, gsites, sig_rows, one_rows, zero_rows; block=true)
    n = size(peps, 2)
    c = [[Index(2, "herald,r=$r,c=$m") for m in 0:n] for r in one_rows]
    bottoms = Vector{ITensor}(undef, n)
    anc = Matrix{ITensor}(undef, size(peps)...)
    for m in 1:n
        ts = ITensor[]
        for (j, r) in enumerate(one_rows)
            a = gsites[r, m]
            D = zeros(dim(a), dim(a), 2, 2)        # (a', a, counter in, counter out), diagonal in a
            D[1, 1, 1, 1] = D[1, 1, 2, 2] = 1.0    # no photon here
            D[2, 2, 1, 2] = 1.0                    # the one photon is detected in this mode
            Dt = ITensor(D, a', a, c[j][m], c[j][m+1])
            m == 1 && (Dt *= onehot(c[j][1] => 1))
            m == n && (Dt *= onehot(c[j][n+1] => 2))
            anc[r, m] = peps[r, m] * Dt
            push!(ts, anc[r, m])
        end
        for r in zero_rows
            anc[r, m] = peps[r, m] * op("Ground", gsites[r, m])
            push!(ts, anc[r, m])
        end
        block && (bottoms[m] = contract(ts; sequence=ITensors.optimal_contraction_sequence(ts)))
    end
    return peps[collect(sig_rows), :], block ? bottoms : anc
end

# Mode-summed dual-rail Paulis on a rail pair (qubit q = rows 2q-1, 2q; |0⟩ = photon in the first rail),
# sandwiched by the logical projector: P S P, P = exactly one photon in the pair over all modes. Without P, a rail
# holding 2 photons (possible in the GHZ grid) would add non-logical terms (Z|2,0⟩ = 2|2,0⟩, X|2,0⟩ = √2|1,1⟩); on
# the Bell grid every rail holds ≤ 1 photon, so P changes nothing there.
# Each is a 2-state machine along the row (1 = photon not seen yet, 2 = seen): a mode tensor is A0 on 1->1 and
# 2->2 and A1 on 1->2, so the row gives Σ_m A1(m) ⊗ A0(other modes), with
#   A0 = |0,0⟩⟨0,0|                           the pair is empty at mode m
#   A1 = the Pauli on the one-photon block of the pair at mode m: 'I' |10⟩⟨10| + |01⟩⟨01|, 'Z' |10⟩⟨10| - |01⟩⟨01|,
#        'X' |10⟩⟨01| + |01⟩⟨10|, 'Y' -i|10⟩⟨01| + i|01⟩⟨10|
# This is exactly P S P, since each Pauli keeps the photon in its temporal mode. 'I' alone is P, the weight in the
# logical subspace.
function bell_grid_pair_ops(kind, s1, s2)
    k10, k01 = onehot(s1 => 2, s2 => 1), onehot(s1 => 1, s2 => 2)     # |1,0⟩, |0,1⟩ at this mode
    kb(a, b) = prime(a) * dag(b)                                       # |a⟩⟨b|, indices (s1', s2', s1, s2)
    A0 = op("Ground", s1) * op("Ground", s2)
    kind == 'I' && return A0, kb(k10, k10) + kb(k01, k01)
    kind == 'Z' && return A0, kb(k10, k10) - kb(k01, k01)
    kind == 'X' && return A0, kb(k10, k01) + kb(k01, k10)
    kind == 'Y' && return A0, -im * kb(k10, k01) + im * kb(k01, k10)
    error("bell_grid_pair_ops: unknown kind $kind")
end

# P₁ ⊗ P₂ ⊗ ... for a string with one letter per qubit like "XX", "II" or "ZZI" (qubit q = signal rows 2q-1, 2q):
# cols[m][q] is qubit q's operator tensor at column m (its two site indices, links to the neighbouring columns).
# For bell_grid_measure and ghz_grid_measure.
function bell_grid_op(paulis, gsites)
    n = size(gsites, 2)
    links = [[Index(2, "op,q=$q,l=$m") for m in 0:n] for q in eachindex(paulis)]
    cols = Vector{Vector{ITensor}}(undef, n)
    for m in 1:n
        W = ITensor[]
        for q in eachindex(paulis)
            A0, A1 = bell_grid_pair_ops(paulis[q], gsites[2q-1, m], gsites[2q, m])
            l, r = links[q][m], links[q][m+1]
            Wq = A0 * onehot(l => 1) * onehot(r => 1) + A0 * onehot(l => 2) * onehot(r => 2) +
                 A1 * onehot(l => 1) * onehot(r => 2)
            m == 1 && (Wq *= onehot(l => 1))
            m == n && (Wq *= onehot(r => 2))
            push!(W, Wq)
        end
        cols[m] = W
    end
    return cols
end

# |Φ⟩⟨Φ| for the ideal Bell state with both photons in one mode, as ideal_bell: (|1010⟩ - |0101⟩)/√2 on the signal
# rows of column `mode`, vacuum on every other column. A product over columns, so no links. For bell_grid_measure.
function bell_grid_ideal_op(gsites; mode=1)
    n = size(gsites, 2)
    cols = Vector{ITensor}(undef, n)
    for m in 1:n
        s = gsites[1:4, m]
        if m == mode
            Φ = (onehot(s[1] => 2, s[2] => 1, s[3] => 2, s[4] => 1) - onehot(s[1] => 1, s[2] => 2, s[3] => 1, s[4] => 2)) / sqrt(2)
            cols[m] = prime(Φ) * dag(Φ)
        else
            cols[m] = op("Ground", s[1]) * op("Ground", s[2]) * op("Ground", s[3]) * op("Ground", s[4])
        end
    end
    return cols
end

# Tr(O P ρ) column by column, P the herald. op_cols from bell_grid_op; nothing gives Tr(P ρ), the heralding
# probability. The running contraction only carries the bonds between neighbouring columns (4 signal links,
# 2 herald counters, the operator links), so it is exact and cheap.
function bell_grid_measure(tops, bottoms, gsites, op_cols=nothing)
    val = ITensor(1.0)
    for m in eachindex(bottoms)
        ts = ITensor[val, bottoms[m]]
        for k in 1:size(tops, 1)
            s = gsites[k, m]
            push!(ts, isnothing(op_cols) ? tops[k, m] * delta(s, s') : tops[k, m])
        end
        # Tr(Oρ) = Σ O[i,j] ρ[j,i]: transpose O's site indices (its links get primed too, the same in every column)
        isnothing(op_cols) || append!(ts, [swapprime(w, 0 => 1) for w in (op_cols[m] isa ITensor ? [op_cols[m]] : op_cols[m])])
        val = contract(ts; sequence=ITensors.optimal_contraction_sequence(ts))
    end
    return scalar(val)
end

# Everything measured on the heralded state: the heralding probability, then (divided by it) the stabilisers
# II (= weight in the logical subspace), -XX, YY, ZZ (each +1 on the ideal (|1010⟩ - |0101⟩)/√2), and the
# Bell-diagonal error weights p_E = ⟨Φ|E† ρ E|Φ⟩ with the temporal modes traced out. On a Bell state XI ≡ IX,
# ZI ≡ IZ and XZ ≡ ZX ≡ IY (same state up to a phase), so there are 3 distinct errors plus "no error" (p_II, the
# mode-agnostic fidelity), and 1 - II is the leakage out of the logical subspace.
function bell_grid_results(tops, bottoms, gsites)
    prob = real(bell_grid_measure(tops, bottoms, gsites))
    ev(p) = bell_grid_measure(tops, bottoms, gsites, bell_grid_op(p, gsites)) / prob
    vals = Dict(p => ev(p) for p in ("II", "XX", "YY", "ZZ"))
    # the expectation values of Hermitian operators are real: a sizeable imaginary part means a corrupted PEPS
    max_imag = maximum(abs(imag(v)) for v in values(vals))
    max_imag > 1e-8 && @warn "bell_grid_results: complex expectation values" vals
    II, Sx, Sy, Sz = real(vals["II"]), -real(vals["XX"]), real(vals["YY"]), real(vals["ZZ"])
    F_mode1 = real(bell_grid_measure(tops, bottoms, gsites, bell_grid_ideal_op(gsites))) / prob
    return Dict("prob" => prob, "II" => II, "-XX" => Sx, "YY" => Sy, "ZZ" => Sz, "F_mode1" => F_mode1,
                "p_II" => (II + Sx + Sy + Sz) / 4, "p_IX" => (II + Sx - Sy - Sz) / 4,
                "p_IZ" => (II - Sx - Sy + Sz) / 4, "p_IY" => (II - Sx + Sy - Sz) / 4, "leak" => 1 - II,
                "max_imag" => max_imag)
end

##### GHZ state generator on a cylindrical PEPS grid #####
#-------------------------------------------------------------------------
# n qubits from 2n photons. peps[r, m], column m = cavity mode:
#   rows 1..2n     signal rails (dim 3: two photons meet at the qubit beamsplitter), qubit i = rails (2i-1, 2i)
#   rows 2n+1..4n  ancillas, the ancilla of rail r at row 2n + r (dim 3)
# Circuit, in every column: BS(2i-1, 2i) for each qubit; every rail BS with its own ancilla; then for each link
# i = 1..n the ancillas of rail 2i (A_i2) and rail 2i+1 (A_(i+1)1) BS with each other, link n joining rail 2n to
# rail 1. Herald: the A_i2 output sees exactly one photon over all modes, the A_(i+1)1 output none.
# The links close the rails into a ring, so the two layers are concentric cylinders (periodic around the rails,
# open along the modes), the ancilla layer coupled to the signal layer site by site.
# Dims: hadamard_bs exponentiates on the sites themselves, which is exact on every block of total photon number
# the pair can hold whole. Qubit pair and rail-ancilla pair: ≤ 2 photons, held whole by dims (3, 3). Ancilla
# pair: up to 4 photons, but the 1, 0 herald keeps only its 1-photon block, which is exact (a beamsplitter
# doesn't mix photon numbers). A dim 2 ancilla would not do: the rail-ancilla 2-photon block would miss |0,2⟩,
# and |2,0⟩ -> ½|2,0⟩ + |1,1⟩/√2 + ½|0,2⟩ needs it.

# rows of the GHZ grid
ghz_anc(r, n) = 2n + r
ghz_links(n) = [(2i, mod1(2i + 1, 2n)) for i in 1:n]    # (rail of A_i2, rail of A_(i+1)1) for each link

# The 4n x (modes) grid before any gate: rows 1..2n copies of the photon MPO padded to dim 3, rows 2n+1..4n
# ground-state ancillas (dim 3).
function ghz_grid_init(mpo, sites, nq)
    mpo3, sites3 = pad_sites(mpo, sites, 3)
    nm = length(sites3)
    links = linkinds(mpo3)
    peps = Matrix{ITensor}(undef, 4nq, nm)
    gsites = Matrix{Index{Int64}}(undef, 4nq, nm)
    for r in 1:2nq
        new_s = [addtags(sim(s), "r=$r") for s in sites3]
        new_l = [addtags(sim(l), "r=$r") for l in links]
        for m in 1:nm
            old, new = [sites3[m], sites3[m]'], [new_s[m], new_s[m]']
            m > 1 && (push!(old, links[m-1]); push!(new, new_l[m-1]))
            m < nm && (push!(old, links[m]); push!(new, new_l[m]))
            peps[r, m] = replaceinds(mpo3[m], old => new)
            gsites[r, m] = new_s[m]
        end
    end
    for r in 2nq+1:4nq
        a = siteinds("Qudit", nm, dim=3; addtags="anc,r=$r")
        for m in 1:nm
            peps[r, m] = op("Ground", a[m])
            gsites[r, m] = a[m]
        end
    end
    return peps, gsites
end

function ghz_grid_column!(peps, gsites, nq, m; cutoff=1e-14)
    gate!(r1, r2) = bell_grid_bs!(peps, gsites, r1, r2, m; cutoff=cutoff)
    for i in 1:nq
        gate!(2i - 1, 2i)                              # the qubit's two rails
    end
    for r in 1:2nq
        gate!(r, ghz_anc(r, nq))                       # each rail with its ancilla
    end
    for (r1, r2) in ghz_links(nq)
        gate!(ghz_anc(r1, nq), ghz_anc(r2, nq))        # A_i2 with A_(i+1)1
    end
    return nothing
end

function ghz_grid_circuit!(peps, gsites, nq; cutoff=1e-14)
    threaded_columns(m -> ghz_grid_column!(peps, gsites, nq, m; cutoff=cutoff), size(peps, 2))
    return peps
end

# (tops, pairs): tops = signal rows 1..2n; pairs[i, m] = the two ancillas of link i (A_i2, A_(i+1)1) at column m with
# their herald projectors absorbed, contracted together. Not one block per column as for Bell: that has a leg to
# each of the 2n signals and is too big already at n = 3 with several modes. Merging each pair removes the
# ancilla-ancilla bond (up to dim 81), so going round a column only crosses signal-signal and signal-ancilla bonds.
function ghz_grid_herald(peps, gsites, nq)
    links = ghz_links(nq)
    tops, anc = grid_herald(peps, gsites, 1:2nq, [ghz_anc(r1, nq) for (r1, _) in links],
                            [ghz_anc(r2, nq) for (_, r2) in links]; block=false)
    pairs = [anc[ghz_anc(r1, nq), m] * anc[ghz_anc(r2, nq), m] for (r1, r2) in links, m in 1:size(peps, 2)]
    return tops, pairs
end

# Tr(O P ρ) on the GHZ grid (P = herald), column by column. op_cols from bell_grid_op; nothing gives the heralding
# probability. Each column is a ring S1 S2 [link 1] S3 S4 [link 2] ... S2n [link n] (link n closes back on S1),
# contracted in that order: only the bond S1-[link n] and the current one are open, plus the links between columns.
function ghz_grid_measure(tops, pairs, gsites, nq, op_cols=nothing)
    val = ITensor(1.0)
    for m in 1:size(tops, 2)
        sig(r) = isnothing(op_cols) ? tops[r, m] * delta(gsites[r, m], gsites[r, m]') : tops[r, m]
        for q in 1:nq
            val *= sig(2q - 1)
            isnothing(op_cols) || (val *= swapprime(op_cols[m][q], 0 => 1))   # transpose: Tr(Oρ) = Σ O[i,j] ρ[j,i]
            val *= sig(2q)
            val *= pairs[q, m]
        end
    end
    return scalar(val)
end

# ----- ghz_grid_measure with val truncated (boundary MPS) -----
# ghz_grid_measure's val holds every bond between mode m and m+1 (2n photon links, n herald counters, n operator
# links, all dim 2): 2^(4n) numbers, which is what makes n ≥ 5 impossible. But val is far from full rank around the
# ring. ghz_grid_measure_bmps keeps it as an open MPS around the ring, one site per ring block
# (Q_q = S(2q-1) [O_q] S(2q), then P_q = pairs[q, m]), and compresses it with truncate! after every mode.
# Bond dim found: 6 for n = 3..10 at dephasing 0.005-0.02. Matches ghz_grid_measure to ~1e-13 (n = 2..4) and an
# exact contraction at n = 5 to 1e-14 (Code/Ch2_Code/GHZ_tester.ipynb).
#
# Reweighting (λ, μ): truncate!'s cutoff is relative to the whole boundary, which is dominated by never-heralded
# configurations (by ~1/prob), so at large n the heralded part gets truncated away (e.g. every Y-containing
# stabiliser came out 0 at n = 8). Each herald counter (operator link) goes 1 -> 2 exactly once on every term that
# survives, so multiplying that transition by λ (μ) multiplies Tr(O P ρ) by exactly λ^n (μ^n), divided back out at
# the end. Nothing is approximated by it; it only makes the cutoff see the heralded part.
#
# maxbond: pass a Ref(0) to get the largest bond dimension used.

# One mode's ring blocks, in ring order Q1 P1 Q2 P2 ... Qn Pn (Pn closes back on Q1).
function ghz_mode_blocks(tops, pairs, gsites, nq, op_cols, m)
    sig(r) = isnothing(op_cols) ? tops[r, m] * delta(gsites[r, m], gsites[r, m]') : tops[r, m]
    blocks = ITensor[]
    for q in 1:nq
        Q = sig(2q - 1)
        isnothing(op_cols) || (Q *= swapprime(op_cols[m][q], 0 => 1))
        Q *= sig(2q)
        push!(blocks, Q, pairs[q, m])
    end
    return blocks
end

# T with its elements weighted by w[a, b] over its (left link, right link) states, w = [1 λ; 0 1]. A missing link has
# the state fixed by the end condition (1 on the left at the first mode, 2 on the right at the last).
function ghz_weight_transition(T, left, right, λ)
    w = [1.0 λ; 0.0 1.0]
    if left !== nothing && right !== nothing
        l2, r2 = sim(left), sim(right)
        W = ITensor(zeros(2, 2, 2, 2), left, right, l2, r2)
        for a in 1:2, b in 1:2; W[left => a, right => b, l2 => a, r2 => b] = w[a, b]; end
        return replaceinds(T * W, [l2, r2] => [left, right])
    elseif right !== nothing
        r2 = sim(right); W = ITensor(zeros(2, 2), right, r2)
        for b in 1:2; W[right => b, r2 => b] = w[1, b]; end
        return replaceinds(T * W, r2 => right)
    elseif left !== nothing
        l2 = sim(left); W = ITensor(zeros(2, 2), left, l2)
        for a in 1:2; W[left => a, l2 => a] = w[a, 2]; end
        return replaceinds(T * W, l2 => left)
    end
    return T
end

# pairs with each herald counter's 1 -> 2 transition weighted by λ (counter of the one-photon herald A_q2, see
# ghz_links / grid_herald), and op_cols with each operator link's 1 -> 2 transition weighted by μ (bell_grid_op).
function ghz_weight_pairs(pairs, nq, λ)
    out = copy(pairs)
    for q in 1:nq, m in 1:size(pairs, 2)
        ci = filter(i -> hastags(i, "herald") && hastags(i, "r=$(ghz_anc(2q, nq))"), collect(inds(pairs[q, m])))
        l = findfirst(i -> hastags(i, "c=$(m-1)"), ci); r = findfirst(i -> hastags(i, "c=$m"), ci)
        out[q, m] = ghz_weight_transition(pairs[q, m], isnothing(l) ? nothing : ci[l], isnothing(r) ? nothing : ci[r], λ)
    end
    return out
end
function ghz_weight_ops(op_cols, nq, μ)
    out = [copy(c) for c in op_cols]
    for m in eachindex(op_cols), q in 1:nq
        li = filter(i -> hastags(i, "op") && hastags(i, "q=$q"), collect(inds(op_cols[m][q])))
        l = findfirst(i -> hastags(i, "l=$(m-1)"), li); r = findfirst(i -> hastags(i, "l=$m"), li)
        out[m][q] = ghz_weight_transition(op_cols[m][q], isnothing(l) ? nothing : li[l], isnothing(r) ? nothing : li[r], μ)
    end
    return out
end

# Same arguments and result as ghz_grid_measure. Absorbing mode m: boundary site k is contracted with block k
# (summing the legs between modes); the ring bonds between neighbouring blocks become MPS bonds, and the
# ring-closing bond (Pn - Q1) is carried through every site with deltas so that the chain stays open. The bonds
# between neighbouring sites are combined and the MPS truncated to maxdim / cutoff.
function ghz_grid_measure_bmps(tops, pairs, gsites, nq, op_cols=nothing; maxdim=32, cutoff=1e-12, λ=4.0, μ=4.0,
                               maxbond=nothing, verbose=false)
    pw = λ == 1 ? pairs : ghz_weight_pairs(pairs, nq, λ)
    ow = (isnothing(op_cols) || μ == 1) ? op_cols : ghz_weight_ops(op_cols, nq, μ)
    scale = λ^nq * (isnothing(op_cols) ? 1.0 : μ^nq)
    M, L = size(tops, 2), 2nq
    B = nothing                                   # the boundary MPS tensors, B[k] = site k
    for m in 1:M
        blk = ghz_mode_blocks(tops, pw, gsites, nq, ow, m)
        T = isnothing(B) ? blk : [B[k] * blk[k] for k in 1:L]
        cl = collect(commoninds(blk[L], blk[1]))  # the ring-closing bond
        if !isempty(cl)
            copies = [sim.(cl) for _ in 1:L-1]    # copies[k] sits on the bond between site k and k+1
            T[1] = replaceinds(T[1], cl => copies[1])
            for k in 2:L-1, (a, b) in zip(copies[k-1], copies[k])
                T[k] *= delta(a, b)
            end
            T[L] = replaceinds(T[L], cl => copies[L-1])
        end
        for k in 1:L-1
            cb = commoninds(T[k], T[k+1])
            if length(cb) > 1
                C = combiner(cb...; tags="Link,l=$k")
                T[k] *= C; T[k+1] *= dag(C)
            end
        end
        m == M && return scalar(foldl(*, T)) / scale
        ψ = MPS(T)
        truncate!(ψ; maxdim=maxdim, cutoff=cutoff)
        B = [ψ[k] for k in 1:L]
        isnothing(maxbond) || (maxbond[] = max(maxbond[], maximum(linkdims(ψ))))
        verbose && println("mode $m: boundary MPS link dims ", linkdims(ψ))
    end
end

# The circuit is symmetric under q -> q+1 round the ring (links i -> i+1, identical photons), so a Pauli string and
# its cyclic shifts have the same value. ghz_canon(str) = the smallest rotation: measure once per orbit (sym = true
# in ghz_group_values / ghz_grid_results, ~n times fewer measurements).
ghz_canon(str) = minimum(Base.join(str[mod1(k + s, length(str))] for k in 1:length(str)) for s in 0:length(str)-1)

# The 2^n elements of the GHZ stabiliser group, up to their sign on the state: Z_S X^f with S an even-size set of
# qubits (z = its indicator) and f ∈ {0, 1}. Z_S X^f = phase * str as a Pauli string, since ZX = iY on a qubit of S.
function ghz_group(nq)
    els = []
    for zb in 0:2^nq-1
        z = digits(zb, base=2, pad=nq)
        iseven(sum(z)) || continue
        for f in 0:1
            str = Base.join(f == 0 ? (z[q] == 1 ? 'Z' : 'I') : (z[q] == 1 ? 'Y' : 'X') for q in 1:nq)
            push!(els, (str=str, phase=(f == 1 ? (-1)^(sum(z) ÷ 2) : 1), z=z, f=f))
        end
    end
    return els
end

# Heralding probability and ⟨Z_S X^f⟩ on the heralded state (divided by the probability) for every group element,
# each a logically projected operator (bell_grid_pair_ops). measure: ghz_grid_measure (exact) or
# ghz_grid_measure_bmps (truncated val; pass a closure to change its settings). sym = true measures one string per
# orbit of the ring shift (ghz_canon).
function ghz_group_values(tops, anc, gsites, nq; measure=ghz_grid_measure, sym=false)
    prob = real(measure(tops, anc, gsites, nq))
    els = ghz_group(nq)
    raw(str) = measure(tops, anc, gsites, nq, bell_grid_op(str, gsites)) / prob
    cache = Dict{String, Any}()
    vals = map(els) do el     # sequential: threads here were slower (BLAS already uses the cores) and multiply memory
        v = el.phase * (sym ? get!(() -> raw(ghz_canon(el.str)), cache, ghz_canon(el.str)) : raw(el.str))
        abs(imag(v)) > 1e-8 && @warn "ghz_group_values: complex expectation value" el.str v
        real(v)
    end
    return prob, els, vals
end

# The sign of each group element on the ideal GHZ state, which defines the ideal: the circuit's output for a
# perfect single-mode photon (with the Hadamard BS this is e.g. (|000⟩ - |111⟩)/√2 for n = 3).
function ghz_ideal_signs(nq)
    mpo, sites, _ = create_photon_direct(1, 0.0, 1.0, 0.01, 1.0; eigenvals=[1.0])
    peps, gsites = ghz_grid_init(mpo, sites, nq)
    ghz_grid_circuit!(peps, gsites, nq)
    _, _, vals = ghz_group_values(ghz_grid_herald(peps, gsites, nq)..., gsites, nq)
    maximum(abs.(abs.(vals) .- 1)) < 1e-8 || error("ghz_ideal_signs: perfect photon output is not a GHZ state: $vals")
    return round.(Int, vals)
end

# Everything measured on the heralded GHZ state: "prob"; the signed stabilisers ("-XXX", "ZZI", ...: +1 on the
# ideal state; the identity element "III" is the weight in the logical subspace, "leak" = 1 - III); and the
# GHZ-basis error weights "p_E" = ⟨GHZ|E† ρ E|GHZ⟩ (temporal modes traced out). E runs over Z^a on qubit 1 times
# X on a set of qubits not containing qubit 1: every other Pauli gives one of these states up to a phase
# (Z_i ≡ Z_1, X on a set ≡ X on its complement), so these are all the distinct errors and they sum to III.
# signs: ghz_ideal_signs(nq). measure, sym: see ghz_group_values. For n ≥ 5 use
# measure = ghz_grid_measure_bmps, sym = true.
function ghz_grid_results(tops, anc, gsites, nq; signs, measure=ghz_grid_measure, sym=false)
    prob, els, vals = ghz_group_values(tops, anc, gsites, nq; measure, sym)
    sv = signs .* vals
    res = Dict{String, Float64}("prob" => prob, "leak" => 1 - sv[findfirst(el -> el.str == "I"^nq, els)])
    for (el, s, v) in zip(els, signs, sv)
        res[(s * el.phase < 0 ? "-" : "") * el.str] = v
    end
    for a in 0:1, yb in 0:2^(nq-1)-1
        y = [0; digits(yb, base=2, pad=nq-1)]
        E = Base.join(q == 1 ? (a == 1 ? 'Z' : 'I') : (y[q] == 1 ? 'X' : 'I') for q in 1:nq)
        res["p_" * E] = sum(sv[k] * (-1)^(sum(els[k].z .* y) + a * els[k].f) for k in eachindex(els)) / 2^nq
    end
    return res
end

fmt_secs(s) = s < 60 ? "$(round(Int, s))s" : "$(div(round(Int, s), 60))m$(lpad(rem(round(Int, s), 60), 2, '0'))s"

# One-line progress bar for the time evolution, redrawn in place (\r), so it works in the terminal and in Jupyter.
# The ETA assumes the remaining simulated time runs at the average speed so far. It is optimistic, since steps
# get slower as the bond dimension of rho grows.
function print_progress(t, t_final, dt, chi, t_start; width=30)
    frac = clamp(t / t_final, 0, 1)
    n = round(Int, frac * width)
    elapsed = time() - t_start
    eta = frac > 0 ? fmt_secs(elapsed * (1 - frac) / frac) : "?"
    print("\r[", "="^n, " "^(width - n), "] t = ", round(min(t, t_final), digits=2), "/", t_final,
          "  dt = ", round(dt, sigdigits=2), "  χ = ", chi, "  elapsed ", fmt_secs(elapsed), "  ETA ~", eta, "    ")
    flush(stdout)
end

end