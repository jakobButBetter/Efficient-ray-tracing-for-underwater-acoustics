include("ray_tracing_gpu.jl")
using .RayTracingGPU
include("analytical_solutions.jl")
using CUDA
using Plots
using Printf
using Statistics: mean, median

const RTG = RayTracingGPU

# -------------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------------
function field_to_tl(u::AbstractMatrix{<:Number}; S0::Real = 1.0 / (4.0 * Float64(pi)))
    return map(u) do p
        m = abs(p) / S0
        m > 0 ? -20.0 * log10(m) : NaN
    end
end

function compute_tl_diff(
    u_exact::AbstractMatrix{<:Complex},
    res_gpu;
    expected_rays::Int,
    S0::Real = 1.0 / (4.0 * Float64(pi)),
)
    TL_exact = field_to_tl(u_exact; S0 = S0)
    TL_gpu   = Float64.(res_gpu.TL_coh)
    dTL      = TL_gpu .- TL_exact
    abs_dTL  = abs.(dTL)
    log_dTL  = map(e -> isfinite(e) ? log10(max(e, 1e-16)) : NaN, abs_dTL)

    valid = isfinite.(dTL) .& (res_gpu.counts .== expected_rays)
    stats = (
        n_valid   = count(valid),
        n_total   = length(valid),
        rmse_db   = any(valid) ? sqrt(mean(abs2, dTL[valid])) : NaN,
        median_db = any(valid) ? median(abs_dTL[valid]) : NaN,
        max_db    = any(valid) ? maximum(abs_dTL[valid]) : NaN,
    )
    return (; TL_exact, TL_gpu, dTL, abs_dTL, log_dTL, valid, stats)
end

function _sub_heatmap(
    r, z, Z;
    z_s::Real,
    title::AbstractString,
    colorbar_title::AbstractString,
    clims::Tuple{Real, Real},
    cmap,
    show_xlabel::Bool = true,
    show_ylabel::Bool = true,
    show_surface::Bool = false,
)
    p = heatmap(
        r, z, Z;
        yflip = true,
        widen = false,
        clims = clims,
        color = cmap,
        xlabel = show_xlabel ? "Range [m]" : "",
        ylabel = show_ylabel ? "Depth [m]" : "",
        colorbar_title = colorbar_title,
        title = title,
        titlefontsize = 10,
        tickfontsize = 9,
        guidefontsize = 10,
        framestyle = :box,
        xlims = (first(r), last(r)),
        ylims = (0.0, maximum(z)),
        margin = 3Plots.mm,
        right_margin = 6Plots.mm,
    )
    if show_surface
        hline!(p, [0.0]; color = :dodgerblue, lw = 1.5, ls = :dash, label = false)
    end
    scatter!(
        p, [first(r)], [z_s];
        marker = :star5, markersize = 7,
        color = :red, markerstrokecolor = :black, label = false,
    )
    return p
end

"""
2×2 TL comparison and difference figure:
  (a) Analytical TL [dB]           (b) GPU Eigenray TL [dB]
  (c) Signed ΔTL = GPU − Exact     (d) log₁₀(|ΔTL|) [dB]
"""
function plot_tl_comparison_2d(
    r, z, diff;
    z_s::Real,
    label::AbstractString,
    show_surface::Bool = false,
    clims_tl::Tuple{Real, Real} = (30, 90),
    diff_lim::Real = 1e-3,
    log_clims::Tuple{Real, Real} = (-12, 0),
    savepath::Union{Nothing, AbstractString} = nothing,
)
    s = diff.stats
    tl_cmap = cgrad(:viridis, rev = true)

    p1 = _sub_heatmap(
        r, z, diff.TL_exact;
        z_s = z_s, clims = clims_tl, cmap = tl_cmap,
        colorbar_title = "TL [dB]", show_xlabel = false, show_ylabel = true,
        show_surface = show_surface, title = "(a) $label — Analytical TL",
    )
    p2 = _sub_heatmap(
        r, z, diff.TL_gpu;
        z_s = z_s, clims = clims_tl, cmap = tl_cmap,
        colorbar_title = "TL [dB]", show_xlabel = false, show_ylabel = false,
        show_surface = show_surface, title = "(b) $label — GPU Eigenray TL",
    )
    p3 = _sub_heatmap(
        r, z, diff.dTL;
        z_s = z_s, clims = (-diff_lim, diff_lim), cmap = :RdBu,
        colorbar_title = "ΔTL [dB]", show_xlabel = true, show_ylabel = true,
        show_surface = show_surface,
        title = "(c) ΔTL = GPU − Analytical (RMSE = $(@sprintf("%.2e", s.rmse_db)) dB)",
    )
    p4 = _sub_heatmap(
        r, z, diff.log_dTL;
        z_s = z_s, clims = log_clims, cmap = :magma,
        colorbar_title = "log₁₀|ΔTL|", show_xlabel = true, show_ylabel = false,
        show_surface = show_surface,
        title = "(d) log₁₀(|ΔTL|) (Med = $(@sprintf("%.2e", s.median_db)) dB)",
    )

    p = plot(p1, p2, p3, p4; layout = (2, 2), size = (1140, 580))
    !isnothing(savepath) && savefig(p, savepath)
    return p
end

"""
2×2 1D slice comparison:
  (a) Range slice TL overlay (Free & Semi-Bounded)
  (b) Depth profile TL overlay (Free & Semi-Bounded)
  (c) |ΔTL| vs. Range (log scale)
  (d) |ΔTL| vs. Depth (log scale)
"""
function plot_tl_diff_slices(
    r, z, df, ds;
    z_slice::Real = 30.0,
    r_slice::Real = 1000.0,
    ylims_tl::Tuple{Real, Real} = (30, 95),
    savepath::Union{Nothing, AbstractString} = nothing,
)
    iz = argmin(abs.(z .- z_slice))
    ir = argmin(abs.(r .- r_slice))
    pos(v) = map(x -> isfinite(x) ? max(x, 1e-16) : NaN, v)

    p1 = plot(
        r, df.TL_exact[iz, :];
        lw = 2.0, color = :black, ls = :dash, label = "Free (Analytical)",
        xlabel = "Range [m]", ylabel = "TL [dB]",
        title = "(a) TL Range Slice (z = $(round(z[iz]; digits=1)) m)",
        titlefontsize = 10, tickfontsize = 9, guidefontsize = 10,
        yflip = true, ylims = ylims_tl, framestyle = :box,
        legend = :topright, margin = 3Plots.mm,
    )
    plot!(p1, r, df.TL_gpu[iz, :];    lw = 1.4, color = :steelblue, label = "Free (GPU)")
    plot!(p1, r, ds.TL_exact[iz, :];  lw = 2.0, color = :gray40, ls = :dot, label = "Semi (Analytical)")
    plot!(p1, r, ds.TL_gpu[iz, :];    lw = 1.4, color = :crimson, alpha = 0.85, label = "Semi (GPU)")

    p2 = plot(
        df.TL_exact[:, ir], z;
        lw = 2.0, color = :black, ls = :dash, label = "Free (Analytical)",
        xlabel = "TL [dB]", ylabel = "Depth [m]",
        title = "(b) TL Depth Profile (r = $(round(r[ir]; digits=0)) m)",
        titlefontsize = 10, tickfontsize = 9, guidefontsize = 10,
        yflip = true, xflip = true, xlims = ylims_tl, ylims = (0, maximum(z)),
        framestyle = :box, legend = :bottomleft, margin = 3Plots.mm,
    )
    plot!(p2, df.TL_gpu[:, ir],   z; lw = 1.4, color = :steelblue, label = "Free (GPU)")
    plot!(p2, ds.TL_exact[:, ir], z; lw = 2.0, color = :gray40, ls = :dot, label = "Semi (Analytical)")
    plot!(p2, ds.TL_gpu[:, ir],   z; lw = 1.4, color = :crimson, alpha = 0.85, label = "Semi (GPU)")

    p3 = plot(
        r, pos(df.abs_dTL[iz, :]);
        yscale = :log10, lw = 1.6, color = :steelblue, label = "Free-Space",
        xlabel = "Range [m]", ylabel = "|ΔTL| [dB]",
        title = "(c) |ΔTL| vs. Range (z = $(round(z[iz]; digits=1)) m)",
        titlefontsize = 10, tickfontsize = 9, guidefontsize = 10,
        framestyle = :box, legend = :topright, margin = 3Plots.mm,
    )
    plot!(p3, r, pos(ds.abs_dTL[iz, :]); lw = 1.6, color = :crimson, label = "Semi-Bounded")

    p4 = plot(
        z, pos(df.abs_dTL[:, ir]);
        yscale = :log10, lw = 1.6, color = :steelblue, label = "Free-Space",
        xlabel = "Depth [m]", ylabel = "|ΔTL| [dB]",
        title = "(d) |ΔTL| vs. Depth (r = $(round(r[ir]; digits=0)) m)",
        titlefontsize = 10, tickfontsize = 9, guidefontsize = 10,
        framestyle = :box, legend = :topright, margin = 3Plots.mm,
    )
    plot!(p4, z, pos(ds.abs_dTL[:, ir]); lw = 1.6, color = :crimson, label = "Semi-Bounded")

    p = plot(p1, p2, p3, p4; layout = (2, 2), size = (1100, 660))
    !isnothing(savepath) && savefig(p, savepath)
    return p
end

# -------------------------------------------------------------------------
# Run Comparison
# -------------------------------------------------------------------------
function main()
    @assert CUDA.functional() "CUDA is not functional on this machine."
    println("GPU: ", CUDA.name(CUDA.device()))

    c_0   = 1500.0
    z_s   = 50.0
    freq  = 100.0
    omega = 2.0 * Float64(pi) * freq

    r = range(50.0, 2000.0; length = 400)
    z = range(2.0,  100.0;  length = 200)

    ssp      = RTG.LinearSoundSpeed{Float64}(c_0, 0.0)
    env_free = RTG.Environment(ssp, RTG.FreeSpace())
    env_semi = RTG.Environment(ssp, RTG.SemiBounded(RTG.PRESSURE_RELEASE; T = Float64, L_scale = 50.0))
    theta_max = min(atan(maximum(z) + z_s, first(r)) + deg2rad(2.0), deg2rad(88.5))
    n_theta   = 3001

    # Warmup JIT
    r_w = range(50.0, 200.0; length = 4)
    z_w = range(20.0, 80.0;  length = 4)
    CUDA.@sync RTG.eigenray_tl_gpu(r_w, z_w, z_s, omega, env_free; theta_max = theta_max, n_theta = 51)
    CUDA.@sync RTG.eigenray_tl_gpu(r_w, z_w, z_s, omega, env_semi; theta_max = theta_max, n_theta = 51)

    # Analytical fields from `analytical solutions.jl`
    u_free = free_point_source_u(r, z, z_s, omega, c_0)
    u_semi = sembounded_point_source_u(r, z, z_s, omega, c_0)

    # GPU eigenray runs
    t0 = time_ns()
    res_free = CUDA.@sync RTG.eigenray_tl_gpu(r, z, z_s, omega, env_free; theta_max = theta_max, n_theta = n_theta)
    t_free = (time_ns() - t0) * 1e-9

    t0 = time_ns()
    res_semi = CUDA.@sync RTG.eigenray_tl_gpu(r, z, z_s, omega, env_semi; theta_max = theta_max, n_theta = n_theta)
    t_semi = (time_ns() - t0) * 1e-9

    df = compute_tl_diff(u_free, res_free; expected_rays = 1)
    ds = compute_tl_diff(u_semi, res_semi; expected_rays = 2)

    @printf("\nFree-Space    | %.3fs | rays ok=%d/%d | RMSE=%.2e dB | Med=%.2e dB | Max=%.2e dB\n",
        t_free, df.stats.n_valid, df.stats.n_total, df.stats.rmse_db, df.stats.median_db, df.stats.max_db)
    @printf("Semi-Bounded  | %.3fs | rays ok=%d/%d | RMSE=%.2e dB | Med=%.2e dB | Max=%.2e dB\n\n",
        t_semi, ds.stats.n_valid, ds.stats.n_total, ds.stats.rmse_db, ds.stats.median_db, ds.stats.max_db)

    p_free = plot_tl_comparison_2d(
        r, z, df;
        z_s = z_s, label = "Free-Space", show_surface = false,
        diff_lim = 1e-4, savepath = "tl_diff_free.pdf",
    )
    p_semi = plot_tl_comparison_2d(
        r, z, ds;
        z_s = z_s, label = "Semi-Bounded", show_surface = true,
        diff_lim = 1e-2, savepath = "tl_diff_semibounded.pdf",
    )
    p_slices = plot_tl_diff_slices(
        r, z, df, ds;
        z_slice = 30.0, r_slice = 1000.0, savepath = "tl_diff_slices.pdf",
    )

    display(p_free)
    display(p_semi)
    display(p_slices)
end

if abspath(PROGRAM_FILE) == @__FILE__()
    main()
end