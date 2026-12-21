@isdefined(RayTracing) || include("ray_tracing.jl")
using .RayTracing
using StaticArrays
using DifferentialEquations
using LinearAlgebra
include("analytical_solutions.jl")
using Statistics
using Plots

# LaTeX A4 11pt article figure styling (\documentclass[a4paper,11pt,twoside,pdftex]{article})
const A4_FIG_SIZE     = (480, 315)
const A4_HEATMAP_SIZE = (480, 295)
const A4_STYLE = (;
    fontfamily     = "Computer Modern",
    titlefontsize  = 10,
    guidefontsize  = 10,
    tickfontsize   = 9,
    legendfontsize = 8,
    framestyle     = :box,
    margin         = 4Plots.mm,
)
const PAL_BLUE  = colorant"#1B4F72"
const PAL_AMBER = colorant"#E67E22"
const PAL_TEAL  = colorant"#16A085"
const PAL_CORAL = colorant"#D94F3D"
const PAL_GRAY  = colorant"#5D6D7E"
function make_grid(
    dims::Tuple{Int, Int},
    spacing::Tuple{Real, Real};
    r0::Real = spacing[1],
    z0::Real = spacing[2],
)
    nr, nz = dims
    dr, dz = Float64.(spacing)
    r = range(Float64(r0); step = dr, length = nr)
    z = range(Float64(z0); step = dz, length = nz)
    return r, z
end

function eigenray_field_u(
    r::AbstractVector{<:Real},
    z::AbstractVector{<:Real},
    z_s::Float64,
    omega::Float64,
    env::Environment;
    n_theta::Int = 501,
    r_tol::Float64 = 1e-3,
    z_tol::Float64 = 1e-4,
    theta_tol::Float64 = 1e-10,
    max_iter::Int = 100,
    reltol::Float64 = 1e-10,
    abstol::Float64 = 1e-12,
    S0::Float64 = 1.0 / (4.0 * Float64(pi)),
)
    nr, nz = length(r), length(z)
    u = fill(complex(NaN, NaN), nz, nr)

    x0   = SVector(0.0, 0.0, z_s)
    phi  = 0.0
    freq = omega / (2.0 * Float64(pi))
    c0   = sound_speed(env.ssp, x0)

    z_min, z_max = Float64(minimum(z)), Float64(maximum(z))

    # Parallelize over range columns; keep inner fan serial to avoid nested threading
    Threads.@threads for i in 1:nr
        r1 = Float64(r[i])
        r1 <= 0.0 && continue

        lo_raw = min(atan(z_min - z_s, r1), -atan(abs(z_max) + abs(z_s), r1))
        hi_raw = atan(z_max - z_s, r1)
        pad    = min(0.05, 0.1 * abs(hi_raw - lo_raw) + 1e-3)

        theta_lo = max(lo_raw - pad, -0.5 * Float64(pi) + 1e-3)
        theta_hi = min(hi_raw + pad,  0.5 * Float64(pi) - 1e-3)
        thetas   = range(theta_lo, theta_hi, length = n_theta)

        max_path = hypot(r1, abs(z_max) + abs(z_s))
        t_max    = 1.25 * max_path / c0 + 0.05

        cb = CallbackSet(
            flat_reflection_callback(save_positions = (false, false)),
            caustic_callback(),
            range_stop_callback(x0, r1),
        )
        prob_base = ODEProblem(ray_rhs, RayTracing.launch(env, x0, 0.0, phi), (0.0, t_max), env)

        u_cached = trace_fan_ensemble(
            prob_base, x0, r1, thetas, phi, cb;
            r_tol = r_tol,
            reltol = reltol,
            abstol = abstol,
            ensemble_alg = EnsembleSerial(),
        )

        for j in 1:nz
            z1 = Float64(z[j])
            eigs = find_eigenrays(
                u_cached, thetas, z1, r1, x0, phi, prob_base, cb;
                r_tol = r_tol,
                z_tol = z_tol,
                theta_tol = theta_tol,
                max_iter = max_iter,
                reltol = reltol,
                abstol = abstol,
            )
            u[j, i] = coherent_pressure(eigs, env, x0, freq; S0 = S0)
        end
    end

    return u
end

function compare_field(
    name::AbstractString,
    r::AbstractVector,
    z::AbstractVector,
    u_exact::AbstractMatrix{ComplexF64},
    u_ray::AbstractMatrix{ComplexF64};
    z_s::Union{Nothing, Real} = nothing,
    clims::Tuple{Real, Real} = (30, 90),
    err_clims::Union{Nothing, Tuple{Real, Real}} = nothing,
    err_floor::Real = -160.0,
    prefix::Union{Nothing, AbstractString} = nothing,
)
    TL_exact = -20.0 .* log10.(4π .* abs.(u_exact))
    TL_ray   = -20.0 .* log10.(4π .* abs.(u_ray))

    # Relative error on linear magnitudes, then converted to dB
    mag_exact = abs.(u_exact)
    mag_ray   = abs.(u_ray)
    rel_lin   = abs.(mag_ray .- mag_exact) ./ mag_exact
    rel_dB    = 20.0 .* log10.(max.(rel_lin, eps(Float64)))   # floor exact zeros

    valid_u = isfinite.(u_exact) .& isfinite.(u_ray)
    if any(valid_u)
        diff_u    = u_ray[valid_u] .- u_exact[valid_u]
        max_u_err = maximum(abs, diff_u)
        rel_l2    = norm(diff_u) / norm(u_exact[valid_u])
    else
        max_u_err, rel_l2 = NaN, NaN
    end

    valid_rel = isfinite.(rel_lin)
    if any(valid_rel)
        med_rel = median(rel_lin[valid_rel])
        max_rel = maximum(rel_lin[valid_rel])
    else
        med_rel, max_rel = NaN, NaN
    end
    to_dB(x) = isfinite(x) ? 20.0 * log10(max(x, eps(Float64))) : NaN

    println("=== $name ===")
    println("  Complex pressure rel L2 error   : ", rel_l2)
    println("  Complex pressure max |Δu|       : ", max_u_err)
    println("  Median rel. |p| error [lin, dB] : ", med_rel, ", ", to_dB(med_rel))
    println("  Max    rel. |p| error [lin, dB] : ", max_rel, ", ", to_dB(max_rel))

    # Colorbar runs from err_floor to the largest error; lower values get the bottom color
    error_clims = if isnothing(err_clims)
        vals = rel_dB[isfinite.(rel_dB)]
        hi   = isempty(vals) ? err_floor + 20 : max(ceil(maximum(vals)), err_floor + 20)
        (Float64(err_floor), Float64(hi))
    else
        Float64.(err_clims)
    end
    rel_dB_plot = clamp.(rel_dB, error_clims[1], error_clims[2])

    span      = error_clims[2] - error_clims[1]
    tick_step = span <= 50 ? 10.0 : 20.0
    tick_vals = collect(error_clims[1]:tick_step:error_clims[2])
    tick_labs = string.(round.(Int, tick_vals))
    tick_labs[1] = "≤ " * tick_labs[1]

    p_ex = plot_tl(r, z, TL_exact; clims = clims, z_s = z_s, title = "$name — Analytical TL")
    p_ray = plot_tl(r, z, TL_ray; clims = clims, z_s = z_s, title = "$name — Eigenray TL")

    p_err = heatmap(
        r, z, rel_dB_plot;
        yflip = true,
        widen = false,
        clims = error_clims,
        colorbar_ticks = (tick_vals, tick_labs),
        color = :inferno,
        xlabel = raw"Range $r$ [m]",
        ylabel = raw"Depth $z$ [m]",
        colorbar_title = "\nRelative error [dB]",
        colorbar_titlefontsize = 9,
        colorbar_tickfontsize = 8,
        title = "$name — relative |p| error",
        size = A4_HEATMAP_SIZE,
        A4_STYLE...,
        right_margin = 13Plots.mm,
    )

    if !isnothing(prefix)
        savefig(p_ex,  "$(prefix)_analytical.pdf")
        savefig(p_ray, "$(prefix)_eigenray.pdf")
        savefig(p_err, "$(prefix)_error.pdf")
    end

    stats = (
        rel_l2      = rel_l2,
        max_u_err   = max_u_err,
        med_rel_err = med_rel,
        max_rel_err = max_rel,
        u_exact     = u_exact,
        u_ray       = u_ray,
        rel_err     = rel_lin,
        rel_err_dB  = rel_dB,
    )
    return (p_ex, p_ray, p_err), stats
end

function compare_free_and_semibounded(
    r::AbstractVector,
    z::AbstractVector,
    z_s::Float64,
    omega::Float64,
    c_0::Float64;
    n_theta::Int = 501,
    clims::Tuple{Real, Real} = (30, 90),
    show_plots::Bool = true,
)
    ssp = LinearSoundSpeed(c_0, 0.0)

    env_free = Environment(
        ssp,
        Domain(
            Boundary(x -> x[3] + 1e5, PressureRelease()),
            Boundary(x -> 1e5 - x[3], Rigid()),
        ),
    )
    u_free_exact = free_point_source_u(r, z, z_s, omega, c_0)
    u_free_ray   = eigenray_field_u(r, z, z_s, omega, env_free; n_theta = n_theta)
    ps_free, stats_free = compare_field(
        "Free-Space", r, z, u_free_exact, u_free_ray;
        z_s = z_s, clims = clims,
        prefix = show_plots ? "point_source_free" : nothing,
    )

    env_semi = Environment(
        ssp,
        Domain(
            Boundary(x -> x[3],       PressureRelease()),
            Boundary(x -> 1e5 - x[3], Rigid()),
        ),
    )
    u_semi_exact = sembounded_point_source_u(r, z, z_s, omega, c_0)
    u_semi_ray   = eigenray_field_u(r, z, z_s, omega, env_semi; n_theta = n_theta)
    ps_semi, stats_semi = compare_field(
        "Lloyd's Mirror", r, z, u_semi_exact, u_semi_ray;
        z_s = z_s, clims = clims,
        prefix = show_plots ? "point_source_Lloyd" : nothing,
    )

    if show_plots
        for p in (ps_free..., ps_semi...)
            display(p)
        end
    end

    return (
        free = (plots = ps_free, stats = stats_free),
        semibounded = (plots = ps_semi, stats = stats_semi),
    )
end

function plot_dt_vs_x(prob; reltol = 1e-10, abstol = 1e-12,
                      logscale = true, savepath = nothing)
    # No saveat: sol.t contains the steps the adaptive solver actually took
    s = solve(prob, Tsit5(); reltol = reltol, abstol = abstol)

    x  = s[1, 2:end]       # x at the end of each step
    dt = diff(s.t)         # step sizes (length N-1)

    p = plot(x, dt;
             marker = :circle, ms = 2.8, lw = 1.6, color = PAL_BLUE,
             xlabel = raw"Range $x$ [m]", ylabel = raw"Time step $\Delta t$ [s]",
             yscale = logscale ? :log10 : :identity,
             legend = false, title = raw"Adaptive Time Step vs. Range $x$",
             size = A4_FIG_SIZE, A4_STYLE...)

    isnothing(savepath) || savefig(p, savepath)
    return p
end

function plot_err_vs_time(prob; reltol = 1e-10, abstol = 1e-12,
                          logscale = true, savepath = nothing)

    s = solve(prob, Tsit5(); reltol = reltol, abstol = abstol)

    model = prob.p.ssp
    x0    = SVector(prob.u0[1], prob.u0[2], prob.u0[3])
    theta, phi = launch_angles(prob.u0, sound_speed(model, x0))

    ts  = s.t[2:end]
    err = [norm(SVector(s.u[k][1], s.u[k][2], s.u[k][3]) -
                analytic_position(model, x0, theta, phi, s.t[k]))
           for k in 2:length(s.t)]

    p = plot(ts, max.(err, eps());
             marker = :circle, ms = 2.8, lw = 1.6, color = PAL_BLUE,
             xlabel = raw"Travel time $t$ [s]", ylabel = "Position error [m]",
             yscale = logscale ? :log10 : :identity, legend = false,
             title = "Position Error vs. Time\n($(nameof(typeof(model))), reltol = $reltol)",
             size = A4_FIG_SIZE, A4_STYLE..., top_margin = 5Plots.mm)

    isnothing(savepath) || savefig(p, savepath)
    return p
end

function plot_err_vs_range(prob; reltol = 1e-10, abstol = 1e-12,
                           logscale = true, savepath = nothing)

    s = solve(prob, Tsit5(); reltol = reltol, abstol = abstol)

    model = prob.p.ssp
    x0    = SVector(prob.u0[1], prob.u0[2], prob.u0[3])
    theta, phi = launch_angles(prob.u0, sound_speed(model, x0))

    ks  = 2:length(s.t)
    rs  = [hypot(s.u[k][1] - x0[1], s.u[k][2] - x0[2]) for k in ks]
    err = [norm(SVector(s.u[k][1], s.u[k][2], s.u[k][3]) -
                analytic_position(model, x0, theta, phi, s.t[k]))
           for k in ks]

    p = plot(rs, max.(err, eps());
             marker = :circle, ms = 2.8, lw = 1.6, color = PAL_BLUE,
             xlabel = raw"range x (m)", ylabel = "position error (m)",
             yscale = logscale ? :log10 : :identity, legend = false,
             title = "Position Error vs. Range\n($(nameof(typeof(model))), reltol = $reltol)",
             size = A4_FIG_SIZE, A4_STYLE..., top_margin = 5Plots.mm)

    isnothing(savepath) || savefig(p, savepath)
    return p
end


function plot_eigenrays(
    env::Environment,
    z_s::Float64,
    r1::Float64,
    z1::Float64;
    z_top::Union{Nothing, Real} = 0.0,    # surface depth line (nothing to skip)
    z_bot::Union{Nothing, Real} = nothing, # bottom depth line (e.g. H)
    n_theta::Int = 2001,
    n_save::Int = 600,
    theta_lim::Tuple{Real, Real} = (-0.6, 0.6),#(-1.57, 1.57), # tighter limits for nicer looking graph, wider for more eigeinrays
    r_tol::Float64 = 1e-3,
    z_tol::Float64 = 1e-4,
    theta_tol::Float64 = 1e-10,
    max_iter::Int = 100,
    reltol::Float64 = 1e-10,
    abstol::Float64 = 1e-12,
    savepath::Union{Nothing, AbstractString} = nothing,
    n_plot::Union{Nothing, Int} = nothing,   # how many eigenrays to draw (nothing = all)
    select::Symbol = :earliest,              # :earliest, :strongest, or :spread
)
    x0  = SVector(0.0, 0.0, z_s)
    phi = 0.0
    c0  = sound_speed(env.ssp, x0)

    thetas = range(Float64(theta_lim[1]), Float64(theta_lim[2]), length = n_theta)

    # Generous time limit: enough for several bounces
    z_extent = isnothing(z_bot) ? 2 * abs(z_s) + abs(z1) + 1.0 : Float64(z_bot)
    t_max    = 1.25 * hypot(r1, 4 * z_extent) / c0 * 3 + 0.05

    cb = CallbackSet(
        flat_reflection_callback(save_positions = (false, false)),
        caustic_callback(),
        range_stop_callback(x0, r1),
    )
    prob_base = ODEProblem(ray_rhs, launch(env, x0, 0.0, phi), (0.0, t_max), env)

    # 1. Find the eigenrays
    u_cached = trace_fan_ensemble(
        prob_base, x0, r1, thetas, phi, cb;
        r_tol = r_tol, reltol = reltol, abstol = abstol,
        ensemble_alg = EnsembleSerial(),
    )
    eigs = find_eigenrays(
        u_cached, thetas, z1, r1, x0, phi, prob_base, cb;
        r_tol = r_tol, z_tol = z_tol, theta_tol = theta_tol,
        max_iter = max_iter, reltol = reltol, abstol = abstol,
    )

    # 2. Re-trace each eigenray with saved points (and save at each bounce so corners are sharp)
    cb_path = CallbackSet(
        flat_reflection_callback(save_positions = (true, true)),
        caustic_callback(),
        range_stop_callback(x0, r1),
    )

    # 3. Choose which eigenrays to draw
    n_found = length(eigs)
    sel = if isnothing(n_plot) || n_plot >= n_found
        collect(1:n_found)
    elseif select === :earliest        # shortest travel times
        sortperm([e[2] for e in eigs])[1:n_plot]
    elseif select === :strongest       # largest amplitude
        amps = [(a = ray_amplitude(env, x0, e[1], e[3]); isfinite(a) ? a : 0.0) for e in eigs]
        sortperm(amps; rev = true)[1:n_plot]
    elseif select === :spread          # direct ray first, then evenly spaced up to the most-bounced
        order = sortperm([e[2] for e in eigs])                    # arrival-time order (direct path first)
        pick  = unique(round.(Int, range(1, n_found, length = n_plot)))
        order[pick]
    else
        error("select must be :earliest, :strongest, or :spread")
    end
    sort!(sel; by = i -> eigs[i][2])   # draw/color in order of arrival time

    ray_colors = [PAL_BLUE, PAL_AMBER, PAL_TEAL, PAL_CORAL, PAL_GRAY]
    p = plot(; xlabel = raw"Range $r$ [m]", ylabel = raw"Depth $z$ [m]", yflip = true,
             title = "Eigenrays (showing $(length(sel)) of $n_found)",
             legend = :outerright,
             size = (500, 315), A4_STYLE...,
             right_margin = 5Plots.mm)

    for (k, i) in enumerate(sel)
        theta, t_arr, _ = eigs[i]
        prob = ODEProblem(ray_rhs, launch(env, x0, theta, phi), (0.0, t_max), env)
        sol  = solve(prob, Tsit5();
                     callback = cb_path,
                     saveat = range(0.0, t_arr, length = n_save),
                     reltol = reltol, abstol = abstol)

        plot!(p, sol[1, :], sol[3, :];
              lw = 2, color = ray_colors[mod1(k, length(ray_colors))], label = "Ray $k")
    end

    isnothing(z_top) || hline!(p, [z_top]; color = :black, lw = 1.8, label = false)
    isnothing(z_bot) || hline!(p, [z_bot]; color = :black, lw = 1.8, label = false)

    scatter!(p, [0.0], [z_s]; marker = :star5, ms = 9, color = :red,
             markerstrokecolor = :black, label = "Source")
    scatter!(p, [r1], [z1]; marker = :diamond, ms = 7, color = :black,
             label = "Receiver")

    isnothing(savepath) || savefig(p, savepath)
    return p, eigs
end


if abspath(PROGRAM_FILE) == @__FILE__() || isinteractive()
    r, z = make_grid((200, 100), (10.0, 1.0))
    res = compare_free_and_semibounded(r, z, 50.0, 2pi * 100.0, 1500.0)

    H      = 200.0
    top    = Boundary(x -> x[3],     PressureRelease())
    bottom = Boundary(x -> H - x[3], Rigid())
    domain = Domain(top, bottom)

    x0         = SVector(0.0, 0.0, 150.0)
    theta, phi = 0.05, 0.0

    use_n2 = false
    model  = use_n2 ? N2LinearSoundSpeed(1480.0, 1.0) : LinearSoundSpeed(1480.0, 1.0)
    env_A  = Environment(model, domain)

    c_src = sound_speed(env_A.ssp, x0)

    cb_func = make_callbacks()                       # reflections + caustics (default)

    u0      = RayTracing.launch(env_A, x0, theta, phi)
    tspan   = (0.0, 0.7)
    dt_save = 1e-3

    prob_A  = build_ray_problem(env_A, x0, theta, phi, tspan; cb = cb_func)

    sol    = solve(prob_A, Tsit5(); saveat = dt_save, reltol = 1e-10, abstol = 1e-12)

    thetas = range(0.0, 0.6, length = 20)
    phis   = [0.0]

    angle_pairs = vec(collect(Iterators.product(thetas, phis)))
    n_rays      = length(angle_pairs)

    u0_base   = RayTracing.launch(env_A, x0, angle_pairs[1][1], angle_pairs[1][2])
    prob_base = ODEProblem(ray_rhs, u0_base, tspan, env_A; callback = cb_func)

    ens_prob = build_ensemble(prob_base, x0, angle_pairs)

    ens_sol = solve(
        ens_prob,
        Tsit5(),
        EnsembleThreads();
        trajectories = n_rays,
        saveat = dt_save,
        reltol = 1e-10,
        abstol = 1e-12
    )

    # ------  Single-Ray Solution Verifications ------
    t_check = 0.35   # must be before the first bottom reflection

    function position_err(tol, t)
        prob  = remake(prob_A; tspan = (0.0, t))
        s     = solve(prob, Tsit5(); reltol = tol, abstol = tol * 1e-2, save_everystep = false)
        x_num = SVector(s.u[end][1], s.u[end][2], s.u[end][3])
        return norm(x_num - analytic_position(model, x0, theta, phi, t))
    end

    println("1. position error at t = $t_check s (m) for $(nameof(typeof(model))): ",
            position_err(1e-10, t_check))
    

    eik = [norm(u[4:6]) * sound_speed(model, SVector(u[1], u[2], u[3])) - 1 for u in sol.u]
    println("2. max | |p|c - 1 |: ", maximum(abs, eik))


    # ------ 4. Plot Single Ray (p1) and Ensemble Ray Fan (p2) ------
    # Intensity relative to free-space spreading, in dB (floored so caustics/zeros stay finite)
    to_dB(ratio) = 10 .* log10.(max.(ratio, 1e-6))

    A      = [dot(u[4:6], cross(u[7:9], u[10:12])) for u in sol.u]
    A_free = @. c_src * sol.t^2 * cos(theta)
    ratio  = abs.(A[2:end]) ./ A_free[2:end]
    dB_1   = to_dB(ratio)

    # Precompute ensemble intensities so all rays (and p1) share one color scale
    ens_x  = Vector{Vector{Float64}}()
    ens_z  = Vector{Vector{Float64}}()
    ens_dB = Vector{Vector{Float64}}()
    for (idx, sol_i) in enumerate(ens_sol.u)
        th, _    = angle_pairs[idx]
        A_i      = [dot(u[4:6], cross(u[7:9], u[10:12])) for u in sol_i.u]
        A_free_i = @. c_src * sol_i.t^2 * cos(th)
        min_len  = min(length(A_i) - 1, length(A_free_i) - 1)
        ratio_i  = abs.(A_i[2:end]) ./ A_free_i[2:end]

        push!(ens_x,  collect(sol_i[1, 2:min_len+1]))
        push!(ens_z,  collect(sol_i[3, 2:min_len+1]))
        push!(ens_dB, to_dB(ratio_i[1:min_len]))
    end

    all_dB = vcat(dB_1, reduce(vcat, ens_dB))
    clims_dB = (minimum(all_dB), maximum(all_dB))

    cb_label = "Intensity [dB rel. free space]"

    p1 = plot(sol[1, 2:end], sol[3, 2:end];
            line_z = dB_1, lw = 2.6, yflip = true,
            clims = clims_dB, color = :viridis,
            colorbar = true,
            colorbar_title = "\n" * cb_label,
            colorbar_titlefontsize = 9,
            colorbar_tickfontsize = 8,
            xlabel = raw"Range $x$ [m]", ylabel = raw"Depth $z$ [m]",
            title = "Single Ray", legend = false,
            size = (480, 305), A4_STYLE...,
            right_margin = 13Plots.mm)
    hline!(p1, [H], color = :black, lw = 1.8)
    savefig(p1, "ray.pdf")
    display(p1)

    p1b = plot_dt_vs_x(prob_A; savepath = "dt_vs_x.pdf")
    display(p1b)

    p2 = plot(; xlabel = raw"Range $x$ [m]", ylabel = raw"Depth $z$ [m]", yflip = true,
            legend = false, title = "Ensemble Ray Fan ($n_rays rays)",
            clims = clims_dB, colorbar = true,
            colorbar_title = "\n" * cb_label,
            colorbar_titlefontsize = 9,
            colorbar_tickfontsize = 8,
            size = (480, 305), A4_STYLE...,
            right_margin = 13Plots.mm)

    for i in eachindex(ens_x)
        plot!(p2, ens_x[i], ens_z[i];
            line_z = ens_dB[i], lw = 1.5,
            clims = clims_dB, color = :viridis)
    end
    
    hline!(p2, [H], color = :black, lw = 1.8)
    ylims!(p2, (0.0, H))   # same depth range as the SSP panel

    # ------ Thin sound speed profile panel (depth on y, speed on x) ------
    z_ssp = range(0.0, H, length = 200)
    c_ssp = [sound_speed(model, SVector(0.0, 0.0, zz)) for zz in z_ssp]
    c_lo, c_hi = extrema(c_ssp)

    p_ssp = plot(c_ssp, z_ssp;
            yflip = true, ylims = (0.0, H), legend = false,
            lw = 1.8, color = PAL_BLUE,
            xlabel = raw"$c$ [m/s]", title = "SSP",
            xticks = round.(Int, range(c_lo, c_hi, length = 3)),
            A4_STYLE...,
            xrotation = 45, tickfontsize = 7)

    p_fan = plot(p_ssp, p2;
            layout = grid(1, 2, widths = [0.18, 0.82]),
            size = (600, 315))
    savefig(p_fan, "rays.pdf")
    display(p_fan)

    println("3. tolerance sweep (t = $t_check s)")
    tols      = [1e-2, 1e-4, 1e-6, 1e-8]
    circ_errs = Float64[]
    for tol in tols
        err = position_err(tol, t_check)
        push!(circ_errs, err)
        println("tol = $tol  position error (m) = ", err)
    end

    p3 = plot(tols, max.(circ_errs, eps());
            xscale = :log10, yscale = :log10,
            marker = :circle, lw = 2, color = PAL_BLUE, label = "Position error",
            xlabel = "Relative tolerance (reltol)",
            ylabel = "Position error at \$t = $(t_check)\$ s [m]",
            title  = "Position Error vs. Solver Tolerance",
            xflip  = true,
            legend = :topright,
            size = A4_FIG_SIZE, A4_STYLE...)

    plot!(p3, tols, circ_errs[1] .* (tols ./ tols[1]);
        ls = :dash, lw = 1.6, color = PAL_GRAY, label = "Proportional to tol")
    savefig(p3, "tol_sweep.pdf")
    display(p3)

    # ------ Eikonal residual vs. ray parameter (time) ------
    n_of(u)     = 1 / sound_speed(model, SVector(u[1], u[2], u[3]))   # n(x) = 1/c
    eik_abs(u)  = abs(norm(SVector(u[4], u[5], u[6])) - n_of(u))             # | |grad phi| - n |
    eik_rel(u)  = eik_abs(u) / n_of(u)                                       # = ||p|c - 1|

    res_abs = eik_abs.(sol.u)
    res_rel = eik_rel.(sol.u)

    p4 = plot(sol.t, max.(res_rel, eps());      # floor so zeros don't break the log axis
            yscale = :log10, lw = 2, color = PAL_BLUE, label = raw"Relative: $||p|c - 1|$",
            xlabel = raw"Ray parameter $t$ [s]",
            ylabel = "Eikonal residual",
            title  = raw"Eikonal Residual: $||\nabla\phi| - n(x)|$",
            legend = :bottomright,
            size = A4_FIG_SIZE, A4_STYLE...)
    plot!(p4, sol.t, max.(res_abs, eps());
        lw = 2, ls = :dash, color = PAL_AMBER, label = raw"Absolute: $||p| - n|$")
    savefig(p4, "eikonal_residual.pdf")
    display(p4)


    prob_err = build_ray_problem(env_A, x0, theta, phi, tspan; reflections = false)
    p5 = plot_err_vs_time(prob_err; savepath = "err_vs_time.pdf")
    display(p5)

    p5b = plot_err_vs_range(prob_err; savepath = "err_vs_range.pdf")
    display(p5b)

    p6, eigs = plot_eigenrays(env_A, 150.0, 1500.0, 50.0;
                          z_top = 0.0, z_bot = H,
                          n_plot = 3, select = :spread,
                          savepath = "eigenrays.pdf")
    display(p6)
end