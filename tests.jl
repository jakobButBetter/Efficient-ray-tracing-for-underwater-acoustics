@isdefined(RayTracing) || include("ray_tracing.jl")
using .RayTracing
using StaticArrays
using DifferentialEquations
using LinearAlgebra
include("analytical_solutions.jl")
using Statistics
using Plots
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
    savepath::Union{Nothing, AbstractString} = nothing,
)
    TL_exact = -20.0 .* log10.(4π .* abs.(u_exact))
    TL_ray   = -20.0 .* log10.(4π .* abs.(u_ray))
    TL_err   = abs.(TL_ray .- TL_exact)

    valid_u = isfinite.(u_exact) .& isfinite.(u_ray)
    if any(valid_u)
        diff_u    = u_ray[valid_u] .- u_exact[valid_u]
        max_u_err = maximum(abs, diff_u)
        rel_l2    = norm(diff_u) / norm(u_exact[valid_u])
    else
        max_u_err, rel_l2 = NaN, NaN
    end

    valid_tl = isfinite.(TL_err)
    if any(valid_tl)
        med_tl_err = median(TL_err[valid_tl])
        max_tl_err = maximum(TL_err[valid_tl])
    else
        med_tl_err, max_tl_err = NaN, NaN
    end

# Autoscale to the measured error so sub-dB differences are visible.
    error_clims = isnothing(err_clims) ?
        (0.0, isfinite(max_tl_err) && max_tl_err > 0 ? max_tl_err : eps(Float64)) :
        err_clims

    # Rescale to O(1) so colorbar ticks stay short and don't overlap the title
    err_hi = error_clims[2]
    exp10  = (isfinite(err_hi) && err_hi > 0) ? floor(Int, log10(err_hi)) : 0
    if exp10 <= -2 || exp10 >= 3
        scale       = 10.0^(-exp10)
        tl_err_plot = TL_err .* scale
        clims_plot  = (error_clims[1] * scale, error_clims[2] * scale)
        cb_title    = "|ΔTL| [1e$exp10 dB]"
    else
        tl_err_plot = TL_err
        clims_plot  = error_clims
        cb_title    = "|ΔTL| [dB]"
    end
    println("=== $name ===")
    println("  Complex pressure rel L2 error : ", rel_l2)
    println("  Complex pressure max |Δu|     : ", max_u_err)
    println("  TL median |ΔTL| [dB]          : ", med_tl_err)
    println("  TL max    |ΔTL| [dB]          : ", max_tl_err)

    p_ex = plot_tl(r, z, TL_exact; clims = clims, z_s = z_s)
    title!(p_ex, "$name — Analytical")

    p_ray = plot_tl(r, z, TL_ray; clims = clims, z_s = z_s)
    title!(p_ray, "$name — Eigenray")

p_err = heatmap(
        r, z, tl_err_plot;
        yflip = true,
        clims = clims_plot,
        color = :inferno,
        xlabel = "Range [m]",
        ylabel = "Depth [m]",
        colorbar_title = cb_title,
        title = "$name — |TL_ray - TL_exact|",
        framestyle = :box,
        tickfontsize = 10,
        guidefontsize = 11,
        margin = 4Plots.mm,
        right_margin = 8Plots.mm,
    )

    p_all = plot(p_ex, p_ray, p_err; layout = (3, 1), size = (700, 950))
    if !isnothing(savepath)
        savefig(p_all, savepath)
    end

    stats = (
        rel_l2 = rel_l2,
        max_u_err = max_u_err,
        med_tl_err = med_tl_err,
        max_tl_err = max_tl_err,
        u_exact = u_exact,
        u_ray = u_ray,
        TL_err = TL_err,
    )
    return p_all, stats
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
    p_free, stats_free = compare_field(
        "Free Point Source", r, z, u_free_exact, u_free_ray;
        z_s = z_s, clims = clims,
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
    p_semi, stats_semi = compare_field(
        "Semibounded (Lloyd's Mirror)", r, z, u_semi_exact, u_semi_ray;
        z_s = z_s, clims = clims,
    )

    if show_plots
        display(p_free)
        savefig(p_free, "point_source_free.pdf")
        display(p_semi)
        savefig(p_semi, "point_source_Lloyd.pdf")
    end

    return (
        free = (plot = p_free, stats = stats_free),
        semibounded = (plot = p_semi, stats = stats_semi),
    )
end

function plot_dt_vs_x(prob; reltol = 1e-10, abstol = 1e-12,
                      logscale = true, savepath = nothing)
    # No saveat: sol.t contains the steps the adaptive solver actually took
    s = solve(prob, Tsit5(); reltol = reltol, abstol = abstol)

    x  = s[1, 2:end]       # x at the end of each step
    dt = diff(s.t)         # step sizes (length N-1)

    p = plot(x, dt;
             marker = :circle, ms = 3, lw = 1.5,
             xlabel = "x (m)", ylabel = "time step dt (s)",
             yscale = logscale ? :log10 : :identity,
             legend = false, title = "Adaptive time step vs. x", dpi = 600)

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
             marker = :circle, ms = 3, lw = 1.5,
             xlabel = "travel time t (s)", ylabel = "position error (m)",
             yscale = logscale ? :log10 : :identity, legend = false,
             title = "Position error vs. time ($(nameof(typeof(model))), reltol = $reltol)",
             dpi = 600)

    isnothing(savepath) || savefig(p, savepath)
    return p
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

    use_n2 = true
    model  = use_n2 ? N2LinearSoundSpeed(1480.0, 1.0) : LinearSoundSpeed(1480.0, 1.0)
    env_A  = Environment(model, domain)

    c_src = sound_speed(env_A.ssp, x0)

    cb_func = make_callbacks()                       # reflections + caustics (default)

    u0      = RayTracing.launch(env_A, x0, theta, phi)
    tspan   = (0.0, 0.7)
    dt_save = 1e-2

    prob_A  = build_ray_problem(env_A, x0, theta, phi, tspan; cb = cb_func)

    sol    = solve(prob_A, Tsit5(); saveat = dt_save, reltol = 1e-10, abstol = 1e-12)

    thetas = range(0.0, 0.1, length = 500)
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
    A = [dot(u[4:6], cross(u[7:9], u[10:12])) for u in sol.u]
    A_free = @. c_src * sol.t^2 * cos(theta)
    ratio  = abs.(A[2:end]) ./ A_free[2:end]

    p1 = plot(sol[1, 2:end], sol[3, 2:end];
            line_z = 10 .* log10.(ratio), lw = 3, yflip = true,
            xlabel = "x (m)", ylabel = "depth (m)",
            colorbar_title = "dB re free space", title = "Single Ray", legend = false, dpi=600)
    hline!(p1, [H], color = :black, lw = 2)
    savefig("ray.png")

    p1b = plot_dt_vs_x(prob_A; savepath = "dt_vs_x.png")
    display(p1b)

    p2 = plot(xlabel = "x (m)", ylabel = "depth (m)",
            colorbar_title = "dB re free space", yflip = true,
            legend = false, title = "Ensemble Ray Fan ($n_rays rays)", dpi=600)

    for (idx, sol_i) in enumerate(ens_sol.u)
        th, _ = angle_pairs[idx]
        A_i = [dot(u[4:6], cross(u[7:9], u[10:12])) for u in sol_i.u]
        A_free_i = @. c_src * sol_i.t^2 * cos(th)

        # Ensure lengths match before plotting
        min_len = min(length(A_i) - 1, length(A_free_i) - 1)

        ratio_i = abs.(A_i[2:end]) ./ A_free_i[2:end]

        plot!(p2, sol_i[1, 2:min_len+1], sol_i[3, 2:min_len+1];
            line_z = 10 .* log10.(ratio_i[1:min_len]), lw = 1.5)
    end
    hline!(p2, [H], color = :black, lw = 2)
    savefig("rays.png")
    display(plot(p1, p2, layout = (2, 1), size = (800, 700)))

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
            marker = :circle, lw = 2, label = "position error",
            xlabel = "reltol",
            ylabel = "position error at t = $t_check s (m)",
            title  = "Position error vs. solver tolerance",
            xflip  = true,
            legend = :topright)

    plot!(p3, tols, circ_errs[1] .* (tols ./ tols[1]);
        ls = :dash, color = :gray, label = "proportional to tol")
    display(p3)

    # ------ Eikonal residual vs. ray parameter (time) ------
    n_of(u)     = 1 / sound_speed(model, SVector(u[1], u[2], u[3]))   # n(x) = 1/c
    eik_abs(u)  = abs(norm(SVector(u[4], u[5], u[6])) - n_of(u))             # | |grad phi| - n |
    eik_rel(u)  = eik_abs(u) / n_of(u)                                       # = ||p|c - 1|

    res_abs = eik_abs.(sol.u)
    res_rel = eik_rel.(sol.u)

    p4 = plot(sol.t, max.(res_rel, eps());      # floor so zeros don't break the log axis
            yscale = :log10, lw = 2, label = "relative: ||p|c - 1|",
            xlabel = "ray parameter t (s)",
            ylabel = "eikonal residual",
            title  = "Eikonal residual: ||grad phi| - n(x)|",
            legend = :bottomright)
    plot!(p4, sol.t, max.(res_abs, eps());
        lw = 2, ls = :dash, label = "absolute: ||p| - n|")
    display(p4)


    prob_err = build_ray_problem(env_A, x0, theta, phi, tspan; reflections = false)
    p5 = plot_err_vs_time(prob_err; savepath = "err_vs_time.png")
    display(p5)
end