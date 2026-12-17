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
    z_bottom::Union{Nothing, Real} = nothing,
)
    y_hi = isnothing(z_bottom) ? maximum(z) : Float64(z_bottom)
    p = heatmap(
        r, z, Z;
        yflip = true,
        widen = false,
        clims = clims,
        color = cmap,
        xlabel = show_xlabel ? raw"Range $r$ [m]" : "",
        ylabel = show_ylabel ? raw"Depth $z$ [m]" : "",
        colorbar_title = "\n" * colorbar_title,
        colorbar_titlefontsize = 9,
        colorbar_tickfontsize = 8,
        title = title,
        xlims = (first(r), last(r)),
        ylims = (0.0, y_hi),
        size = A4_HEATMAP_SIZE,
        A4_STYLE...,
        right_margin = 12Plots.mm,
    )
    if show_surface
        hline!(p, [0.0]; color = :dodgerblue, lw = 1.5, ls = :dash, label = false)
    end
    if !isnothing(z_bottom)
        hline!(p, [Float64(z_bottom)]; color = :black, lw = 1.8, label = false)
    end
    scatter!(
        p, [first(r)], [z_s];
        marker = :star5, markersize = 7,
        color = :red, markerstrokecolor = :black, label = false,
    )
    return p
end

"""
Standalone A4 TL comparison and difference figures (split from 2×2):
  1. `<prefix>_analytical.pdf`   — Analytical TL [dB]
  2. `<prefix>_gpu.pdf`          — GPU Eigenray TL [dB]
  3. `<prefix>_signed_diff.pdf`  — Signed ΔTL = GPU − Exact [dB]
  4. `<prefix>_log_abs_diff.pdf` — log₁₀(|ΔTL|) [dB]
"""
function plot_tl_comparison_2d(
    r, z, diff;
    z_s::Real,
    label::AbstractString,
    show_surface::Bool = false,
    clims_tl::Tuple{Real, Real} = (30, 90),
    diff_lim::Real = 1e-3,
    log_clims::Tuple{Real, Real} = (-12, 0),
    prefix::Union{Nothing, AbstractString} = nothing,
)
    s = diff.stats
    tl_cmap = cgrad(:viridis, rev = true)

    p1 = _sub_heatmap(
        r, z, diff.TL_exact;
        z_s = z_s, clims = clims_tl, cmap = tl_cmap,
        colorbar_title = "TL [dB]",
        show_surface = show_surface,
        title = "$label — Analytical TL",
    )
    p2 = _sub_heatmap(
        r, z, diff.TL_gpu;
        z_s = z_s, clims = clims_tl, cmap = tl_cmap,
        colorbar_title = "TL [dB]",
        show_surface = show_surface,
        title = "$label — GPU Eigenray TL",
    )
    # Rescale signed ΔTL to O(1) so colorbar ticks stay compact and never overlap the colorbar title
    exp10 = (isfinite(diff_lim) && diff_lim > 0) ? floor(Int, log10(diff_lim)) : 0
    if exp10 <= -2 || exp10 >= 3
        scale    = 10.0^(-exp10)
        dTL_plot = diff.dTL .* scale
        d_clims  = (-diff_lim * scale, diff_lim * scale)
        d_cb     = "\n\$\\Delta\$TL [\$10^{$(exp10)}\$ dB]"
    else
        dTL_plot = diff.dTL
        d_clims  = (-diff_lim, diff_lim)
        d_cb     = "\n" * raw"$\Delta$TL [dB]"
    end
    p3 = _sub_heatmap(
        r, z, dTL_plot;
        z_s = z_s, clims = d_clims, cmap = :RdBu,
        colorbar_title = d_cb,
        show_surface = show_surface,
        title = "$label — \$\\Delta\$TL (RMSE = $(@sprintf("%.2e", s.rmse_db)) dB)",
    )
    p4 = _sub_heatmap(
        r, z, diff.log_dTL;
        z_s = z_s, clims = log_clims, cmap = :magma,
        colorbar_title = raw"$\log_{10}|\Delta\mathrm{TL}|$",
        show_surface = show_surface,
        title = "$label — \$\\log_{10}|\\Delta\\mathrm{TL}|\$ (Med = $(@sprintf("%.2e", s.median_db)) dB)",
    )

    if !isnothing(prefix)
        savefig(p1, "$(prefix)_analytical.pdf")
        savefig(p2, "$(prefix)_gpu.pdf")
        savefig(p3, "$(prefix)_signed_diff.pdf")
        savefig(p4, "$(prefix)_log_abs_diff.pdf")
    end
    return (p1, p2, p3, p4)
end

"""
Standalone A4 1D slice comparison figures (split from 2×2):
  1. `<prefix>_range_tl.pdf`  — Range slice TL overlay (Free & Semi-Bounded)
  2. `<prefix>_depth_tl.pdf`  — Depth profile TL overlay (Free & Semi-Bounded)
  3. `<prefix>_range_err.pdf` — |ΔTL| vs. Range (log scale)
  4. `<prefix>_depth_err.pdf` — |ΔTL| vs. Depth (log scale)
"""
function plot_tl_diff_slices(
    r, z, df, ds;
    z_slice::Real = 30.0,
    r_slice::Real = 1000.0,
    ylims_tl::Tuple{Real, Real} = (30, 95),
    prefix::Union{Nothing, AbstractString} = nothing,
)
    iz = argmin(abs.(z .- z_slice))
    ir = argmin(abs.(r .- r_slice))
    pos(v) = map(x -> isfinite(x) ? max(x, 1e-16) : NaN, v)

    z_str = @sprintf("%.1f", z[iz])
    r_str = @sprintf("%.0f", r[ir])

    p1 = plot(
        r, df.TL_exact[iz, :];
        lw = 2.0, color = :black, ls = :dash, label = "Free (Analytical)",
        xlabel = raw"Range $r$ [m]", ylabel = "TL [dB]",
        title = "TL Range Slice (\$z = $(z_str)\$ m)",
        yflip = true, ylims = ylims_tl,
        legend = :topright,
        size = A4_FIG_SIZE, A4_STYLE...,
    )
    plot!(p1, r, df.TL_gpu[iz, :];    lw = 1.4, color = colorant"#1B4F72", label = "Free (GPU)")
    plot!(p1, r, ds.TL_exact[iz, :];  lw = 2.0, color = :gray40, ls = :dot, label = "Semi (Analytical)")
    plot!(p1, r, ds.TL_gpu[iz, :];    lw = 1.4, color = colorant"#D94F3D", alpha = 0.85, label = "Semi (GPU)")

    p2 = plot(
        df.TL_exact[:, ir], z;
        lw = 2.0, color = :black, ls = :dash, label = "Free (Analytical)",
        xlabel = "TL [dB]", ylabel = raw"Depth $z$ [m]",
        title = "TL Depth Profile (\$r = $(r_str)\$ m)",
        yflip = true, xflip = true, xlims = ylims_tl, ylims = (0, maximum(z)),
        legend = :bottomleft,
        size = A4_FIG_SIZE, A4_STYLE...,
    )
    plot!(p2, df.TL_gpu[:, ir],   z; lw = 1.4, color = colorant"#1B4F72", label = "Free (GPU)")
    plot!(p2, ds.TL_exact[:, ir], z; lw = 2.0, color = :gray40, ls = :dot, label = "Semi (Analytical)")
    plot!(p2, ds.TL_gpu[:, ir],   z; lw = 1.4, color = colorant"#D94F3D", alpha = 0.85, label = "Semi (GPU)")

    p3 = plot(
        r, pos(df.abs_dTL[iz, :]);
        yscale = :log10, lw = 1.6, color = colorant"#1B4F72", label = "Free-Space",
        xlabel = raw"Range $r$ [m]", ylabel = raw"$|\Delta\mathrm{TL}|$ [dB]",
        title = raw"$|\Delta\mathrm{TL}|$ vs. Range ($z = " * z_str * raw"$ m)",
        legend = :topright,
        size = A4_FIG_SIZE, A4_STYLE...,
    )
    plot!(p3, r, pos(ds.abs_dTL[iz, :]); lw = 1.6, color = colorant"#D94F3D", label = "Semi-Bounded")

    p4 = plot(
        z, pos(df.abs_dTL[:, ir]);
        yscale = :log10, lw = 1.6, color = colorant"#1B4F72", label = "Free-Space",
        xlabel = raw"Depth $z$ [m]", ylabel = raw"$|\Delta\mathrm{TL}|$ [dB]",
        title = raw"$|\Delta\mathrm{TL}|$ vs. Depth ($r = " * r_str * raw"$ m)",
        legend = :topright,
        size = A4_FIG_SIZE, A4_STYLE...,
    )
    plot!(p4, z, pos(ds.abs_dTL[:, ir]); lw = 1.6, color = colorant"#D94F3D", label = "Semi-Bounded")

    if !isnothing(prefix)
        savefig(p1, "$(prefix)_range_tl.pdf")
        savefig(p2, "$(prefix)_depth_tl.pdf")
        savefig(p3, "$(prefix)_range_err.pdf")
        savefig(p4, "$(prefix)_depth_err.pdf")
    end
    return (p1, p2, p3, p4)
end

"""
Standalone A4 Waveguide Transmission Loss figures computed with `RayTracingGPU`:
  1. `<prefix>.pdf`            — Coherent TL [dB]
  2. `<prefix>_incoherent.pdf` — Incoherent TL [dB]
"""
function plot_waveguide_tl_gpu(
    r, z, res_wg;
    z_s::Real,
    H::Real = 100.0,
    clims_tl::Tuple{Real, Real} = (30, 90),
    prefix::Union{Nothing, AbstractString} = "tl_waveguide_gpu",
)
    tl_cmap = cgrad(:viridis, rev = true)

    p_coh = _sub_heatmap(
        r, z, Float64.(res_wg.TL_coh);
        z_s = z_s, clims = clims_tl, cmap = tl_cmap,
        colorbar_title = "TL [dB]",
        show_surface = true,
        z_bottom = H,
        title = "Waveguide (\$H = $(round(Int, H))\$ m) — GPU Coherent TL",
    )
    p_inc = _sub_heatmap(
        r, z, Float64.(res_wg.TL_inc);
        z_s = z_s, clims = clims_tl, cmap = tl_cmap,
        colorbar_title = "TL [dB]",
        show_surface = true,
        z_bottom = H,
        title = "Waveguide (\$H = $(round(Int, H))\$ m) — GPU Incoherent TL",
    )

    if !isnothing(prefix)
        savefig(p_coh, "$(prefix).pdf")
        savefig(p_inc, "$(prefix)_incoherent.pdf")
    end
    return (p_coh, p_inc)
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

    ps_free = plot_tl_comparison_2d(
        r, z, df;
        z_s = z_s, label = "Free-Space", show_surface = false,
        diff_lim = 1e-4, prefix = "tl_diff_free",
    )
    ps_semi = plot_tl_comparison_2d(
        r, z, ds;
        z_s = z_s, label = "Semi-Bounded", show_surface = true,
        diff_lim = 1e-2, prefix = "tl_diff_semibounded",
    )
    ps_slices = plot_tl_diff_slices(
        r, z, df, ds;
        z_slice = 30.0, r_slice = 1000.0, prefix = "tl_diff_slices",
    )

    # Waveguide TL (flat waveguide: pressure-release surface at z = 0, rigid seabed at z = H)
    H_wg      = 100.0
    z_wg      = range(2.0, H_wg - 2.0; length = 200)
    env_wg    = RTG.Environment(ssp, RTG.FlatWaveguide(H_wg, RTG.PRESSURE_RELEASE, RTG.RIGID; T = Float64))
    theta_wg  = deg2rad(60.0)
    n_th_wg   = 1501
    CUDA.@sync RTG.eigenray_tl_gpu(r_w, z_w, z_s, omega, env_wg; theta_max = theta_wg, n_theta = 51, max_eigs_per_pt = 30)

    t0 = time_ns()
    res_wg = CUDA.@sync RTG.eigenray_tl_gpu(
        r, z_wg, z_s, omega, env_wg;
        theta_max = theta_wg, n_theta = n_th_wg, max_eigs_per_pt = 30,
    )
    t_wg = (time_ns() - t0) * 1e-9
    @printf("Waveguide     | %.3fs | eigs/pt min=%d med=%.0f max=%d | total=%d\n\n",
        t_wg, minimum(res_wg.counts), median(res_wg.counts), maximum(res_wg.counts), sum(res_wg.counts))

    ps_wg = plot_waveguide_tl_gpu(
        r, z_wg, res_wg;
        z_s = z_s, H = H_wg, clims_tl = (30, 90), prefix = "tl_waveguide_gpu",
    )

    for p in (ps_free..., ps_semi..., ps_slices..., ps_wg...)
        display(p)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__()
    main()
end