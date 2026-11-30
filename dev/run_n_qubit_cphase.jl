# ---------------------------------------------------------------------------
# Optimal control of the controlled-phase gate C-Φ on n_qubits qubits, for every phase from π down to 0.01π.
#
#   1. Φ = π: the random-start search of dev/run_ckphase.jl (cold starts, one hit needed), with stall_iters raised
#      so that a BFGS run is abandoned only once it has really stopped improving. Its full batch report is kept.
#   2. Φ < π, in descending order. The warm start (previous phase's m, T*) is run alone first:
#        - accepted (source = warm) if it reaches a gate AND its T* is below the previous phase's T*; no cold runs;
#        - otherwise n_random cold starts are run together with the warm start, and the shortest gate of all runs
#          is kept (source = cold; source = warm if no cold run beat the warm candidate).
#   Each phase: the minimal pulse is refined by descent (run_ckphase, step 2) and its control law is plotted.
#
# Output, per n_qubits N, in res/cphase_n<N>/ :
#   controls/phase_<Φ/π>pi/phase_<Φ/π>pi.png     optimal control α_opt(t) − α_opt(0)
#   controls/phase_<Φ/π>pi/phase_<Φ/π>pi.jld2    T, infidelity, minimizer m, α(t), gate, source, decision, warm and cold counts
#   controls/phase_1pi/phase_1pi_report.txt      every batch of the Φ = π search (as res/ckphase_scan/n4_anchor.log)
#   n<N>_T_vs_phase.txt / .png / .jld2           one line per phase: T*, source of the pulse, warm-start result,
#                                                cold starts that reached the gate out of the cold starts run, decision
#   run_log.txt                                  everything printed to the console during the run (tee'd by this script)
#
# Run: julia -t auto --project=. dev/run_n_qubit_cphase.jl
# ---------------------------------------------------------------------------

include(joinpath(@__DIR__, "ckphase.jl"))
using Plots, LaTeXStrings, Printf, JLD2

# ── console log: stdout is copied to both the terminal and a file, flushed on every chunk ──
function start_tee_log(path)
    logio = open(path, "w")
    orig  = stdout
    pipe  = Pipe()
    Base.link_pipe!(pipe; reader_supports_async = true, writer_supports_async = true)
    redirect_stdout(pipe.in)
    reader = @async while !eof(pipe.out)
        s = readavailable(pipe.out)
        write(orig, s); write(logio, s); flush(logio)
    end
    return (; logio, orig, pipe, reader)
end

function stop_tee_log(st)
    flush(stdout)
    redirect_stdout(st.orig)
    close(st.pipe.in)
    wait(st.reader)
    close(st.logio)
end

# ── inputs ──────────────────────────────────────────────────────────────────
n_qubits_list  = [3]                       # n_qubits values to run, one folder each
n_random       = 32                        # cold random starts per batch
max_runs       = 5*n_random                # cold random starts for the Φ = π search
target_hits    = 1                         # Φ = π: batches continue until this many runs reach φ < success_tol
success_tol    = 1e-4                      # a run counts as a hit below this infidelity
refine_tol     = 1e-8                      # threshold the descent has to hold
stall_iters    = 200                       # abandon a run after this many iterations without progress
stall_rel      = 1e-4                      # … where progress means J falling by more than this fraction
run_time_limit = 50.0                      # abandon a single run after this many seconds
seed           = 1
generator_fn   = construct_HJB_generators
# T window of the random starts and of the warm start (the window the Φ = π gate was found in)
t_win          = Dict(2 => (2.0, 10.0), 3 => (2.0, 13.0), 4 => (2.0, 13.0))

# phases in units of π, from π down to 0.01π: steps of 0.025 down to 0.10, then steps of 0.01 down to 0.01
phases_over_pi = [round.(collect(1.0:-0.025:0.10), digits = 4); round.(collect(0.09:-0.01:0.01), digits = 4)]

# ── helpers ─────────────────────────────────────────────────────────────────
lbl(x) = @sprintf("%gpi", x)               # 1pi, 0.95pi, 0.01pi
fmt_or_dash(v) = isnan(v) ? "-" : @sprintf("%.4f", v)
gate_or_dash(v) = v === nothing ? "-" : (v ? "true" : "false")

for nq in n_qubits_list
    k      = nq - 1
    tmin, tmax = t_win[nq]
    root   = joinpath(@__DIR__, "..", "res", "cphase_n$nq")
    mkpath(root)
    tee = start_tee_log(joinpath(root, "run_log.txt"))
    summary = joinpath(root, "n$(nq)_T_vs_phase.txt")
    open(summary, "w") do io
        println(io, "# C-Φ, n_qubits = $nq (k = $k control qubits), T window [$tmin, $tmax], " *
                    "stall_iters = $stall_iters, success_tol = $success_tol, refine_tol = $refine_tol, n_random = $n_random")
        println(io, "# Φ < π rule: the warm start is run alone and accepted (source = warm) if it reaches a gate with T* " *
                    "below the previous phase's T*; otherwise cold starts are run with it (source = cold, or warm if no " *
                    "cold run beat it)")
        println(io, "# Φ/π  T*Ω  infidelity  gate  source  warm T*  warm gate  cold hits  cold runs  decision")
    end

    rows = NamedTuple[]
    prev = nothing                         # (m, T) of the previous phase, the warm start of the next
    for x in phases_over_pi
        Φ = x*π
        println("\n══ n_qubits = $nq, Φ = $(lbl(x)) ══")

        if prev === nothing
            # Φ = π: cold search only, as in run_ckphase.jl
            res = run_ckphase(; phase = Φ, n_qubits = nq, n_random, max_runs, target_hits, success_tol, refine_tol,
                                tstar_min = tmin, tstar_max = tmax, generator_fn, save_results = false,
                                run_time_limit, stall_iters, stall_rel, seed, warm_starts = ())
            source, decision = "cold", "anchor: cold search"
            warm_T, warm_gate = NaN, nothing
        else
            # 1. the warm start alone (no random starts)
            warm_start = ((m = prev.m, T = prev.T),)
            wres = run_ckphase(; phase = Φ, n_qubits = nq, n_random = 0, max_runs = 1, target_hits = 1, success_tol,
                                 refine_tol, tstar_min = tmin, tstar_max = tmax, generator_fn, save_results = false,
                                 run_time_limit, stall_iters, stall_rel, seed, warm_starts = warm_start)
            warm_T, warm_gate = wres.T, wres.φ < refine_tol

            if warm_gate && wres.T < prev.T
                res = wres
                source, decision = "warm", "warm accepted: gate with T* below the previous phase"
            else
                # 2. the warm start plus one batch of cold random starts; the shortest gate of all runs wins
                decision = warm_gate ? "warm rejected (T* not below the previous phase): cold starts run" :
                                       "warm no gate: cold starts run"
                res = run_ckphase(; phase = Φ, n_qubits = nq, n_random, max_runs = n_random + 1,
                                    target_hits = n_random + 2, success_tol, refine_tol, tstar_min = tmin,
                                    tstar_max = tmax, generator_fn, save_results = false, run_time_limit,
                                    stall_iters, stall_rel, seed, warm_starts = warm_start)
                # the shortest pulse is the warm candidate itself if no cold run beat it (same start, same result)
                source = abs(res.T - wres.T) < 1e-9 ? "warm" : "cold"
            end
        end

        gate      = res.φ < refine_tol
        cold_hits = count(p -> !p.warm && p.φ < success_tol, res.polished)
        cold_runs = count(p -> !p.warm, res.polished)

        # per phase: png + jld2 in its own subfolder
        dir  = joinpath(root, "controls", "phase_$(lbl(x))")
        mkpath(dir)
        base = joinpath(dir, "phase_$(lbl(x))")
        jldsave(base * ".jld2"; phase = Φ, phase_over_pi = x, n_qubits = nq, k, T = res.T, infidelity = res.φ,
                gate, source, decision, warm_T, warm_gate = warm_gate === nothing ? false : warm_gate,
                cold_hits, cold_runs, n_success = res.n_success, n_runs = res.n_runs,
                m = res.m, t = res.t, alpha = res.α, n_random, max_runs, success_tol, refine_tol, stall_iters,
                stall_rel, tstar_min = tmin, tstar_max = tmax)
        res.plot === nothing || savefig(res.plot, base * ".png")
        x == 1.0 && write(joinpath(dir, "phase_1pi_report.txt"), join(res.report, "\n") * "\n")

        open(summary, "a") do io
            @printf(io, "%.4f  %.4f  %.2e  %-5s  %-6s  %s  %-5s  %d  %d  %s\n", x, res.T, res.φ,
                    gate ? "true" : "false", source, fmt_or_dash(warm_T), gate_or_dash(warm_gate),
                    cold_hits, cold_runs, decision)
        end
        push!(rows, (x = x, T = res.T, φ = res.φ, gate = gate, source = source, cold_hits = cold_hits,
                     cold_runs = cold_runs))
        @printf("[n=%d] Φ = %s  T* = %.4f  φ = %.2e  gate = %s  source = %s  cold hits %d/%d  (%s)\n",
                nq, lbl(x), res.T, res.φ, gate, source, cold_hits, cold_runs, decision)
        flush(stdout)

        prev = (m = res.m, T = res.T)
    end

    # ── T* against Φ/π: dots only; colour = % of the cold starts that reached the gate; grey = no cold runs ──
    xs = [r.x for r in rows]; Ts = [r.T for r in rows]
    cold_pts = [r for r in rows if r.cold_runs > 0]
    warm_pts = [r for r in rows if r.cold_runs == 0]
    p = scatter([r.x for r in cold_pts], [r.T for r in cold_pts];
                marker_z = [100r.cold_hits/max(r.cold_runs, 1) for r in cold_pts], clims = (0, 100),
                color = :viridis, markersize = 6, markerstrokewidth = 0,
                label = "cold starts run", xlims = (0, 1.05),
                colorbar_title = "cold starts reaching\nφ < $(success_tol) (%)",
                xlabel = L"\Phi/\pi", ylabel = L"T^*\Omega",
                title = @sprintf("C-Φ, %d qubits: minimal pulse time vs phase", nq), titlefontsize = 10,
                framestyle = :box, grid = true, gridalpha = 0.35, size = (700, 460), legend = :topleft,
                right_margin = 10Plots.mm)
    isempty(warm_pts) || scatter!(p, [r.x for r in warm_pts], [r.T for r in warm_pts]; marker = :diamond,
                                  color = :gray, markersize = 6, markerstrokewidth = 0,
                                  label = "warm start accepted (no cold starts)")
    savefig(p, joinpath(root, "n$(nq)_T_vs_phase.png"))
    jldsave(joinpath(root, "n$(nq)_T_vs_phase.jld2"); n_qubits = nq, k, phase_over_pi = xs, T = Ts,
            infidelity = [r.φ for r in rows], gate = [r.gate for r in rows], source = [r.source for r in rows],
            cold_hits = [r.cold_hits for r in rows], cold_runs = [r.cold_runs for r in rows],
            success_tol, refine_tol)
    @printf("[n=%d] %d/%d phases reached φ < %.0e; %d warm-accepted; saved in %s\n", nq,
            count(r -> r.gate, rows), length(rows), refine_tol, length(warm_pts), root)
    stop_tee_log(tee)
end
