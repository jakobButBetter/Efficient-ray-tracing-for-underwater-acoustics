using Plots

function free_point_source_u(r::AbstractVector, z::AbstractVector, z_s::Float64, omega::Float64, c_0::Float64)
    ni, nj = length(r), length(z)
    u = zeros(ComplexF64, nj, ni)
    k_0 = omega / c_0
    for i in 1:ni
        for j in 1:nj
            R = sqrt(r[i]^2 + (z[j] - z_s)^2)
            u[j, i] = exp(im * k_0 * R) / (4π * R)
        end
    end
    return u
end

function sembounded_point_source_u(r::AbstractVector, z::AbstractVector, z_s::Float64, omega::Float64, c_0::Float64)
    ni, nj = length(r), length(z)
    u = zeros(ComplexF64, nj, ni)
    k_0 = omega / c_0
    for i in 1:ni
        for j in 1:nj
            R_1 = sqrt(r[i]^2 + (z[j] - z_s)^2)
            R_2 = sqrt(r[i]^2 + (z[j] + z_s)^2)
            u[j, i] = exp(im * k_0 * R_1) / (4π * R_1) - exp(im * k_0 * R_2) / (4π * R_2)
        end
    end
    return u
end

function plot_tl(
    r::AbstractVector,
    z::AbstractVector,
    TL::AbstractMatrix;
    clims::Tuple{Real, Real} = (30, 90),
    z_s::Union{Nothing, Real} = nothing,
    cmap = cgrad(:viridis, rev = true),
    title::AbstractString = "",
    savepath::Union{Nothing, AbstractString} = nothing,
)
    p = heatmap(
        r,
        z,
        TL;
        yflip = true,
        widen = false,
        clims = clims,
        color = cmap,
        xlabel = raw"Range $r$ [m]",
        ylabel = raw"Depth $z$ [m]",
        colorbar_title = "\nTL [dB]",
        title = title,
        fontfamily = "Computer Modern",
        titlefontsize = 10,
        guidefontsize = 10,
        tickfontsize = 9,
        colorbar_titlefontsize = 9,
        colorbar_tickfontsize = 8,
        framestyle = :box,
        size = (480, 295),
        margin = 4Plots.mm,
        right_margin = 10Plots.mm,
    )

    if !isnothing(z_s)
        scatter!(p, [r[1]], [z_s]; color = :red, marker = :star5, markersize = 7,
                 markerstrokecolor = :black, label = false)
    end

    if !isnothing(savepath)
        savefig(p, savepath)
    end

    return p
end

# ------ Analytical single-ray solutions 

# Recover launch angles from the initial state
function launch_angles(u0, c_src)
    theta = asin(clamp(u0[6] * c_src, -1.0, 1.0))
    phi   = atan(u0[5], u0[4])
    return theta, phi
end

# c(z) = c0 + g z  
function analytic_position(model::LinearSoundSpeed, x0, theta, phi, t)
    g     = model.g
    c_src = sound_speed(model, x0)
    R     = c_src / (g * cos(theta))
    rc    = R * sin(theta)
    zc    = x0[3] - R * cos(theta)
    alpha = 2 * atan(tanh((g * t / 2) - atanh(tan(theta / 2))))
    r_pos = rc + R * sin(alpha)
    return SVector(r_pos * cos(phi), r_pos * sin(phi), zc + R * cos(alpha))
end

# 1/c^2 linear 
function analytic_position(model::N2LinearSoundSpeed, x0, theta, phi, t)
    c0, g = model.c0, model.g
    c_src = sound_speed(model, x0)
    b   = 2g / c0^3
    ph  = cos(theta) / c_src
    pz0 = sin(theta) / c_src

    Q   = 1.5 * b * t - 3 * ph^2 * pz0 - pz0^3
    w   = -2 * ph * sinh(asinh(Q / (2 * ph^3)) / 3)
    tau = (pz0 - w) / b

    r = 2 * ph * tau
    z = x0[3] + 2 * pz0 * tau - b * tau^2
    return SVector(r * cos(phi), r * sin(phi), z)
end