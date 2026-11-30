# ---------------------------------------------------------------------------
# Redraw res/cphase_n<N>/n<N>_T_vs_phase.png from the saved summary jld2 written by dev/run_n_qubit_cphase.jl.
# No search is run. Same plot as the end of run_n_qubit_cphase.jl.
#
# Run: julia --project=. dev/plot_n_qubit_cphase.jl
# ---------------------------------------------------------------------------

using Plots, LaTeXStrings, Printf, JLD2

nq   = 2
root = joinpath(@__DIR__, "..", "res", "cphase_n$nq")
d    = load(joinpath(root, "n$(nq)_T_vs_phase.jld2"))
success_tol, refine_tol, n_random = d["success_tol"], d["refine_tol"], 32

xs, Ts = d["phase_over_pi"], d["T"]
cold_hits, cold_runs = d["cold_hits"], d["cold_runs"]
cold_pts = findall(cold_runs .> 0)
warm_pts = findall(cold_runs .== 0)

p = scatter(xs[cold_pts], Ts[cold_pts];
            marker_z = [100cold_hits[i]/max(cold_runs[i], 1) for i in cold_pts], clims = (0, 100),
            color = :viridis, markersize = 6, markerstrokewidth = 0,
            label = "cold starts run", xlims = (0, 1.05),
            colorbar_title = "cold starts reaching\nφ < $(success_tol) (%)",
            xlabel = L"\Phi/\pi", ylabel = L"T^*\Omega",
            title = @sprintf("C-Φ, %d qubits: minimal pulse time vs phase", nq), titlefontsize = 10,
            framestyle = :box, grid = true, gridalpha = 0.35, size = (700, 460), legend = :topleft,
            right_margin = 10Plots.mm)
isempty(warm_pts) || scatter!(p, xs[warm_pts], Ts[warm_pts]; marker = :diamond, color = :gray,
                              markersize = 6, markerstrokewidth = 0,
                              label = "warm start accepted (no cold starts)")
savefig(p, joinpath(root, "n$(nq)_T_vs_phase.png"))
@printf("redrew %s\n", joinpath(root, "n$(nq)_T_vs_phase.png"))
