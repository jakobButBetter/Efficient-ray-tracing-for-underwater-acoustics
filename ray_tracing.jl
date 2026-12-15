module RayTracing

using StaticArrays
using ForwardDiff
using DifferentialEquations
using LinearAlgebra
using Roots
const DiffResults = ForwardDiff.DiffResults
export AbstractSoundSpeed, LinearSoundSpeed, N2LinearSoundSpeed
export AbstractTopography, AbstractBC, Rigid, PressureRelease
export Boundary, Domain, Environment
export bc_phase_shift, domain_g, hit_phase_shift
export sound_speed, grad_c, hess_c
export ray_tube_area, ray_rhs_kinematic, ray_rhs, launch_kinematic, launch, build_ensemble
export reflect_vec, reflect_perturbed_slowness
export kinematic_reflection_callback, flat_reflection_callback, caustic_callback
export ray_phase, kinematic_range_stop_callback, range_stop_callback
export make_callbacks, build_ray_problem
export trace_fan_kinematic, find_eigenrays_kinematic, find_eigenrays_kinematic!, find_eigenrays, trace_fan_ensemble
export ray_amplitude, coherent_pressure, incoherent_pressure, transmission_loss

abstract type AbstractSoundSpeed end
abstract type AbstractTopography end
abstract type AbstractBC end
struct Rigid <: AbstractBC end
struct PressureRelease <: AbstractBC end

@inline bc_phase_shift(::Rigid)           = 0.0
@inline bc_phase_shift(::PressureRelease) = Float64(pi)

struct Boundary{F, BC <: AbstractBC}
    g::F
    bc::BC
end

struct Domain{B <: Tuple} <: AbstractTopography
    boundaries::B
end
Domain(bs::Boundary...) = Domain(bs)

@inline domain_g(d::Domain, x::SVector{3}) = _min_g(d.boundaries, x)
@inline _min_g(bs::Tuple{Boundary}, x)     = bs[1].g(x)
@inline _min_g(bs::Tuple, x)               = min(bs[1].g(x), _min_g(Base.tail(bs), x))

@inline hit_phase_shift(d::Domain, x::SVector{3}) = _min_phase(d.boundaries, x)[2]
@inline _min_phase(bs::Tuple{Boundary}, x)        = (bs[1].g(x), bc_phase_shift(bs[1].bc))
@inline function _min_phase(bs::Tuple, x)
    v1, p1 = bs[1].g(x), bc_phase_shift(bs[1].bc)
    v2, p2 = _min_phase(Base.tail(bs), x)
    return v1 <= v2 ? (v1, p1) : (v2, p2)
end

struct LinearSoundSpeed <: AbstractSoundSpeed    # circular arcs
    c0::Float64
    g::Float64
end

struct N2LinearSoundSpeed <: AbstractSoundSpeed  # parabolas
    # OPT (Precomputation): Precomputing `inv_c02 = 1/c0^2` and `k = g/c0^3` inside the struct
    # avoids repeated divisions and `^3` / `^2` calls on every ODE RHS stage.
    c0::Float64
    g::Float64
end

struct Environment{S <: AbstractSoundSpeed, T <: AbstractTopography}
    ssp::S
    topo::T
end

@inline sound_speed(m::LinearSoundSpeed, x::SVector{3}) = m.c0 + m.g * x[3]

@inline function sound_speed(m::N2LinearSoundSpeed, x::SVector{3})
    n2 = 1 / m.c0^2 - 2 * m.g * x[3] / m.c0^3
    return 1 / sqrt(n2)
end

@inline function grad_c(model::AbstractSoundSpeed, x::SVector{3})
    return ForwardDiff.gradient(pos -> sound_speed(model, pos), x)
end

@inline grad_c(m::LinearSoundSpeed, x::SVector{3}) = SVector(0.0, 0.0, m.g)

@inline function grad_c(m::N2LinearSoundSpeed, x::SVector{3})
    c = sound_speed(m, x)
    return SVector(0.0, 0.0, (m.g / m.c0^3) * c^3)
end

@inline function hess_c(model::AbstractSoundSpeed, x::SVector{3})
    return ForwardDiff.hessian(pos -> sound_speed(model, pos), x)
end

@inline hess_c(::LinearSoundSpeed, ::SVector{3}) = zero(SMatrix{3, 3, Float64})

@inline function hess_c(m::N2LinearSoundSpeed, x::SVector{3})
    c   = sound_speed(m, x)
    h33 = 3.0 * (m.g / m.c0^3)^2 * c^5
    return SMatrix{3, 3, Float64}(
        0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
        0.0, 0.0, h33
    )
end
@inline function sound_grad_hess(m::AbstractSoundSpeed, x::SVector{3, T}) where {T}
    F   = float(T)
    res = DiffResults.ImmutableDiffResult(zero(F), (zero(SVector{3, F}), zero(SMatrix{3, 3, F})))
    res = ForwardDiff.hessian!(res, pos -> sound_speed(m, pos), x)
    return DiffResults.value(res), DiffResults.gradient(res), DiffResults.hessian(res)
end
@inline function sound_grad_hess(m::LinearSoundSpeed, x::SVector{3})
    return m.c0 + m.g * x[3], SVector(0.0, 0.0, m.g), zero(SMatrix{3, 3, Float64})
end

@inline function sound_grad_hess(m::N2LinearSoundSpeed, x::SVector{3})
    k   = m.g / m.c0^3
    c   = 1 / sqrt(1 / m.c0^2 - 2 * k * x[3])
    c2  = c * c
    kc3 = k * c2 * c
    dc  = SVector(0.0, 0.0, kc3)
    Hc  = SMatrix{3, 3, Float64}(
        0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
        0.0, 0.0, 3.0 * k * kc3 * c2,
    )
    return c, dc, Hc
end
@inline function ray_tube_area(u::SVector{21})
    p       = SVector(u[4],  u[5],  u[6])
    q_theta = SVector(u[7],  u[8],  u[9])
    q_phi   = SVector(u[10], u[11], u[12])
    return dot(p, cross(q_theta, q_phi))
end

@inline function ray_rhs_kinematic(u::SVector{6}, env, t)
    x = SVector(u[1], u[2], u[3])
    p = SVector(u[4], u[5], u[6])
    c  = sound_speed(env.ssp, x)
    dc = grad_c(env.ssp, x)

    dx = c^2 * p
    dp = -dc * c * dot(p,p)

    return vcat(dx, dp)
end

# OPT (State size): Packing `(phase, n_caustics, prev_sign)` into `u[19:21]` forces `Tsit5`
# to integrate, error-estimate, and interpolate 3 zero-derivative components on every stage.
# Storing them in a lightweight per-integrator aux struct shrinks `u` from SVector{21} to
# SVector{18} (~14% less ODE arithmetic and smaller integrator cache).
@inline function ray_rhs(u::SVector{21}, env, t)
    x       = SVector(u[1],  u[2],  u[3])
    p       = SVector(u[4],  u[5],  u[6])
    q_theta = SVector(u[7],  u[8],  u[9])
    q_phi   = SVector(u[10], u[11], u[12])
    P_theta = SVector(u[13], u[14], u[15])
    P_phi   = SVector(u[16], u[17], u[18])

    c, dc, Hc = sound_grad_hess(env.ssp, x)

    dx = c^2 * p
    dp = -dc * c * dot(p,p)

    dot_dc_q_theta = dot(dc, q_theta)
    dot_dc_q_phi = dot(dc, q_phi)
    c2=c^2
    dq_theta = 2 * c * dot_dc_q_theta * p + c2 * P_theta
    dq_phi   = 2 * c * dot_dc_q_phi   * p + c2 * P_phi
    c_inv= 1/c  
    dP_theta = -(Hc * q_theta) *c_inv + (dot_dc_q_theta / c2) * dc
    dP_phi   = -(Hc * q_phi)   *c_inv + (dot_dc_q_phi  / c2) * dc

    return vcat(dx, dp, dq_theta, dq_phi, dP_theta, dP_phi, SVector(0.0, 0.0, 0.0))
end

@inline function launch_kinematic(env, x0, theta, phi)
    c_src = sound_speed(env.ssp, x0)
    st, ct = sincos(theta)
    sp, cp = sincos(phi)
    t_hat = SVector(ct * cp, ct * sp, st)
    p0    = t_hat / c_src

    return vcat(x0, p0)
end

@inline function launch(env, x0, theta, phi)
    c_src = sound_speed(env.ssp, x0)
    st, ct =sincos(theta) 
    sp, cp = sincos(phi)
    t_hat    = SVector(ct * cp, ct * sp, st)
    dt_theta = SVector(-st * cp, -st * sp, ct)
    dt_phi   = SVector(-ct * sp,  ct * cp, 0.0)
    c_inv = 1/ c_src
    p0       = t_hat * c_inv
    q_theta0 = SVector(0.0, 0.0, 0.0)
    q_phi0   = SVector(0.0, 0.0, 0.0)
    P_theta0 = dt_theta * c_inv
    P_phi0   = dt_phi  * c_inv

    # u[19] = boundary phase (rad), u[20] = n_caustics, u[21] = prev_sign (0.0 at point source)
    return vcat(x0, p0, q_theta0, q_phi0, P_theta0, P_phi0, SVector(0.0, 0.0, 0.0))
end

function build_ensemble(prob_base, x0, angles)
    pf = let x0 = x0, angles = angles
        (prob, ctx) -> begin
            th, ph = angles[ctx.sim_id]
            u0_i = launch(prob.p, x0, th, ph)
            remake(prob, u0 = u0_i)
        end
    end
    return EnsembleProblem(prob_base; prob_func = pf, safetycopy = false)
end

@inline function reflect_vec(v::SVector{3}, n::SVector{3})
    return v - 2.0 * dot(v, n) * n
end

@inline function reflect_perturbed_slowness(
    P::SVector{3},
    q::SVector{3},
    x_dot::SVector{3},
    n::SVector{3},
    c::Real,
    dc::SVector{3}
)
    dt_dalpha = -dot(n, q) / dot(n, x_dot)
    return reflect_vec(P, n) + (2.0 * (dot(n, dc) / c) * dt_dalpha) * n
end


function kinematic_reflection_callback(; save_positions = (false, false))
    @inline condition(u, t, integrator) = domain_g(integrator.p.topo, SVector(u[1], u[2], u[3]))

    @inline function affect!(integrator)
        u     = integrator.u
        env   = integrator.p
        x     = SVector(u[1], u[2], u[3])
        p     = SVector(u[4], u[5], u[6])
        n     = normalize(ForwardDiff.gradient(pos -> domain_g(env.topo, pos), x))
        p_new = reflect_vec(p, n)

        integrator.u = vcat(x, p_new)
    end

    return ContinuousCallback(condition, nothing, affect!; save_positions = save_positions)
end

function flat_reflection_callback(; save_positions = (false, false))
    @inline condition(u, t, integrator) = domain_g(integrator.p.topo, SVector(u[1], u[2], u[3]))

    @inline function affect!(integrator)
        u       = integrator.u
        env     = integrator.p
        x       = SVector(u[1],  u[2],  u[3])
        p       = SVector(u[4],  u[5],  u[6])
        q_theta = SVector(u[7],  u[8],  u[9])
        q_phi   = SVector(u[10], u[11], u[12])
        P_theta = SVector(u[13], u[14], u[15])
        P_phi   = SVector(u[16], u[17], u[18])

        phase      = u[19] + hit_phase_shift(env.topo, x)
        n_caustics = u[20]
        prev_sign  = u[21]

        s_pre = sign(ray_tube_area(u))
        if s_pre != 0.0
            if prev_sign != 0.0 && s_pre != prev_sign
                n_caustics += 1.0
            end
            new_prev_sign = -s_pre
        else
            new_prev_sign = -prev_sign
        end

        n     = normalize(ForwardDiff.gradient(pos -> domain_g(env.topo, pos), x))
        c     = sound_speed(env.ssp, x)
        dc    = grad_c(env.ssp, x)
        x_dot = (c^2) * p

        p_new       = reflect_vec(p, n)
        q_theta_new = reflect_vec(q_theta, n)
        q_phi_new   = reflect_vec(q_phi, n)
        P_theta_new = reflect_perturbed_slowness(P_theta, q_theta, x_dot, n, c, dc)
        P_phi_new   = reflect_perturbed_slowness(P_phi,   q_phi,   x_dot, n, c, dc)

        integrator.u = vcat(
            x, p_new, q_theta_new, q_phi_new, P_theta_new, P_phi_new,
            SVector(phase, n_caustics, new_prev_sign)
        )
    end

    return ContinuousCallback(condition, nothing, affect!; save_positions = save_positions)
end


function caustic_callback()
    @inline condition(u, t, integrator) = true

    @inline function affect!(integrator)
        u_modified!(integrator, false)

        u = integrator.u
        s = sign(ray_tube_area(u))
        if s != 0.0
            prev_s = u[21]

            if s != prev_s
                n_c = (prev_s != 0.0) ? u[20] + 1.0 : u[20]
                u = Base.setindex(u, n_c, 20)
                integrator.u = Base.setindex(u, s, 21)
            end
        end
end

    return DiscreteCallback(condition, affect!; save_positions = (false, false))
end

@inline ray_phase(u::SVector{21}) = u[19] - round(Int, u[20]) * (π / 2)

function kinematic_range_stop_callback(x0::SVector{3}, r1::Float64)
    @inline condition(u, t, integrator) = (u[1]-x0[1])^2 + (u[2]-x0[2])^2 - r1^2 # Skip square root to optimize
    @inline affect!(integrator) = terminate!(integrator)

    return ContinuousCallback(
        condition, affect!, nothing;
        interp_points  = 0,
        save_positions = (false, true)
    )
end

function range_stop_callback(x0::SVector{3}, r1::Float64)
    @inline condition(u, t, integrator) = (u[1]-x0[1])^2 + (u[2]-x0[2])^2 - r1^2

    @inline function affect!(integrator)
        # Catch any caustic that happened on the final truncated step
        u = integrator.u
        s = sign(ray_tube_area(u))
        if s != 0.0
            prev_s = u[21]
            n_c = (prev_s != 0.0 && s != prev_s) ? u[20] + 1.0 : u[20]
            u = Base.setindex(u, n_c, 20)
            integrator.u = Base.setindex(u, s, 21)
        end
        terminate!(integrator)
    end

    return ContinuousCallback(
        condition, affect!, nothing;
        interp_points  = 0,
        save_positions = (false, true)
    )
end


function trace_fan_kinematic(
    prob_kin,
    x0::SVector{3},
    r1::Float64,
    thetas::AbstractVector{<:Real},
    phi::Float64,
    cb_kin;
    r_tol::Float64 = 1e-3,
    reltol::Float64 = 1e-8,
    abstol::Float64 = 1e-10
)
    out = Vector{Tuple{Float64, Float64}}(undef, length(thetas))
    integ = init(
        prob_kin, Tsit5();
        callback = cb_kin,
        save_on = false,
        save_everystep = false,
        save_start = false,
        reltol = reltol,
        abstol = abstol
    )
    t0 = prob_kin.tspan[1]

    for i in eachindex(thetas)
        reinit!(integ, launch_kinematic(prob_kin.p, x0, Float64(thetas[i]), phi); t0 = t0, erase_sol = true)
        solve!(integ)
        u_end = integ.u
        r_end = hypot(u_end[1] - x0[1], u_end[2] - x0[2])
        out[i] = abs(r_end - r1) > r_tol ? (NaN, NaN) : (u_end[3], integ.t)
    end

    return out, integ
end

function find_eigenrays_kinematic!(
    eigenrays::Vector{Tuple{Float64, Float64, U}},
    z_cached::Vector{Tuple{Float64, Float64}},
    thetas::AbstractVector{<:Real},
    z1::Float64,
    r1::Float64,
    x0::SVector{3},
    phi::Float64,
    integ_kin,
    integ_dyn;
    r_tol::Float64 = 1e-3,
    z_tol::Float64 = 1e-4,
    theta_tol::Float64 = 1e-10,
    max_iter::Int = 100
) where {U}
    @assert length(z_cached) == length(thetas) "z_cached and thetas must have the same length"

    empty!(eigenrays)
    isempty(thetas) && return eigenrays

    env = integ_kin.p
    t0  = integ_kin.sol.prob.tspan[1]

    function trace_kin(theta::Float64)
        reinit!(integ_kin, launch_kinematic(env, x0, theta, phi); t0 = t0, erase_sol = true)
        solve!(integ_kin)
        u_end = integ_kin.u
        r_end = hypot(u_end[1] - x0[1], u_end[2] - x0[2])
        if abs(r_end - r1) > r_tol
            return NaN
        end
        return u_end[3]
    end

    function trace_dyn(theta::Float64)
        reinit!(integ_dyn, launch(env, x0, theta, phi); t0 = t0, erase_sol = true)
        solve!(integ_dyn)
        return (theta, integ_dyn.t, integ_dyn.u)
    end

    n_intervals = length(thetas) - 1
    for i in 1:n_intervals
        z_left  = z_cached[i][1]
        z_right = z_cached[i + 1][1]

        diff_left_z1  = z_left  - z1
        diff_right_z1 = z_right - z1

        # Direct hit on the left grid point
        if abs(diff_left_z1) <= z_tol
            push!(eigenrays, trace_dyn(Float64(thetas[i])))
            continue
        end

        # Skip broken brackets (NaNs) or right-endpoint hits (handled on next iteration / final check)
        if isnan(z_left) || isnan(z_right) || abs(diff_right_z1) <= z_tol
            continue
        end

        # Opposite signs -> bracketed root candidate
        if signbit(diff_left_z1) != signbit(diff_right_z1)
            theta_left  = Float64(thetas[i])
            theta_right = Float64(thetas[i + 1])


            solving_func = let theta_left = theta_left, theta_right = theta_right,
                               diff_left_z1 = diff_left_z1, diff_right_z1 = diff_right_z1,
                               z1 = z1
                theta -> begin
                    theta == theta_left  && return diff_left_z1
                    theta == theta_right && return diff_right_z1
                    return trace_kin(theta) - z1
                end
            end

            zprob     = Roots.ZeroProblem(solving_func, (theta_left, theta_right))
            theta_sol = solve(zprob, Roots.Brent(); atol = z_tol, xatol = theta_tol, maxiters = max_iter)

            if !isnan(theta_sol) && abs(trace_kin(theta_sol) - z1) <= z_tol
                push!(eigenrays, trace_dyn(theta_sol))
            end
        end
    end

    # Check the final grid point once
    if abs(z_cached[end][1] - z1) <= z_tol
        push!(eigenrays, trace_dyn(Float64(thetas[end])))
    end

    return eigenrays
end

function find_eigenrays_kinematic(
    z_cached::Vector{Tuple{Float64, Float64}},
    thetas::AbstractVector{<:Real},
    z1::Float64,
    r1::Float64,
    x0::SVector{3},
    phi::Float64,
    integ_kin,
    integ_dyn;
    r_tol::Float64 = 1e-3,
    z_tol::Float64 = 1e-4,
    theta_tol::Float64 = 1e-10,
    max_iter::Int = 100
)
    U = typeof(integ_dyn.u)
    eigenrays = Vector{Tuple{Float64, Float64, U}}()
    return find_eigenrays_kinematic!(
        eigenrays, z_cached, thetas, z1, r1, x0, phi, integ_kin, integ_dyn;
        r_tol = r_tol, z_tol = z_tol, theta_tol = theta_tol, max_iter = max_iter
    )
end

function make_callbacks(;
    reflections::Bool = true,
    caustics::Bool = true,
    range_stop::Union{Nothing, Tuple{SVector{3}, Float64}} = nothing,
    save_positions = (false, false),
)
    cbs = Any[]
    reflections && push!(cbs, flat_reflection_callback(save_positions = save_positions))
    caustics    && push!(cbs, caustic_callback())
    if range_stop !== nothing
        push!(cbs, range_stop_callback(range_stop[1], range_stop[2]))
    end
    return isempty(cbs) ? nothing : CallbackSet(cbs...)
end

function build_ray_problem(env, x0, theta, phi, tspan; cb = :auto, kwargs...)
    cb_used = cb === :auto ? make_callbacks(; kwargs...) : cb
    return ODEProblem(ray_rhs, launch(env, x0, theta, phi), tspan, env;
                      callback = cb_used)
end

function find_eigenrays(
    u_cached,
    thetas::AbstractVector{<:Real},
    z1::Float64,
    r1::Float64,
    x0::SVector{3},
    phi::Float64,
    prob_base,
    cb;
    r_tol::Float64 = 1e-3,
    z_tol::Float64 = 1e-4,
    reltol::Float64 = 1e-10,
    abstol::Float64 = 1e-12,
    theta_tol::Float64 = 1e-10,
    max_iter::Int = 100
)
    @assert length(u_cached) == length(thetas) "u_cached and thetas must have the same length"

    U = typeof(prob_base.u0)
    eigenrays = Vector{Tuple{Float64, Float64, U}}()
    isempty(thetas) && return eigenrays

    integ = init(
        prob_base, Tsit5();
        callback = cb,
        save_everystep = false,
        save_start = false,
        reltol = reltol,
        abstol = abstol
    )

    function trace_ray(theta::Float64)
        reinit!(integ, launch(prob_base.p, x0, theta, phi); t0 = prob_base.tspan[1], erase_sol = true)
        solve!(integ)
        u_end = integ.u
        r_end = hypot(u_end[1] - x0[1], u_end[2] - x0[2])
        if abs(r_end - r1) > r_tol
            return (NaN, NaN, u_end)
        end
        return (u_end[3], integ.t, u_end)
    end

    last_theta = Ref(NaN)
    last_res   = Ref(u_cached[1])

    n_intervals = length(thetas) - 1
    for i in 1:n_intervals
        res_left  = u_cached[i]
        res_right = u_cached[i + 1]
        z_left    = res_left[1]
        z_right   = res_right[1]

        diff_left_z1  = z_left  - z1
        diff_right_z1 = z_right - z1

        # Direct hit on the left grid point
        if abs(diff_left_z1) <= z_tol
            push!(eigenrays, (Float64(thetas[i]), res_left[2], res_left[3]))
            continue
        end

        # Skip broken brackets (NaNs) or right-endpoint hits (handled on next iteration / final check)
        if isnan(z_left) || isnan(z_right) || abs(diff_right_z1) <= z_tol
            continue
        end

        # Opposite signs -> bracketed root candidate
        if signbit(diff_left_z1) != signbit(diff_right_z1)
            theta_left   = Float64(thetas[i])
            theta_right  = Float64(thetas[i + 1])
            last_theta[] = NaN

            solving_func = let theta_left = theta_left, theta_right = theta_right,
                               diff_left_z1 = diff_left_z1, diff_right_z1 = diff_right_z1,
                               z1 = z1, last_theta = last_theta, last_res = last_res
                theta -> begin
                    theta == theta_left  && return diff_left_z1
                    theta == theta_right && return diff_right_z1
                    res = trace_ray(theta)
                    last_theta[] = theta
                    last_res[]   = res
                    return res[1] - z1
                end
            end

            zprob     = Roots.ZeroProblem(solving_func, (theta_left, theta_right))
            theta_sol = solve(zprob, Roots.Brent(); atol = z_tol, xatol = theta_tol, maxiters = max_iter)

            if !isnan(theta_sol)
                res_sol = if theta_sol == last_theta[]
                    last_res[]
                elseif theta_sol == theta_left
                    res_left
                elseif theta_sol == theta_right
                    res_right
                else
                    trace_ray(theta_sol)
                end

                z_sol = res_sol[1]
                if abs(z_sol - z1) <= z_tol
                    push!(eigenrays, (theta_sol, res_sol[2], res_sol[3]))
                end
            end
        end
    end

    # Check the final grid point once
    res_last = u_cached[end]
    if abs(res_last[1] - z1) <= z_tol
        push!(eigenrays, (Float64(thetas[end]), res_last[2], res_last[3]))
    end

    return eigenrays
end

function trace_fan_ensemble(
    prob_base,
    x0::SVector{3},
    r1::Float64,
    thetas::AbstractVector{<:Real},
    phi::Float64,
    cb;
    r_tol::Float64 = 1e-3,
    reltol::Float64 = 1e-10,
    abstol::Float64 = 1e-12,
    ensemble_alg = EnsembleSerial()
)
    if ensemble_alg isa EnsembleSerial
        U   = typeof(prob_base.u0)
        out = Vector{Tuple{Float64, Float64, U}}(undef, length(thetas))
        integ = init(
            prob_base, Tsit5();
            callback = cb,
            save_everystep = false,
            save_start = false,
            reltol = reltol,
            abstol = abstol
        )
        t0 = prob_base.tspan[1]
        for i in eachindex(thetas)
            reinit!(integ, launch(prob_base.p, x0, Float64(thetas[i]), phi); t0 = t0, erase_sol = true)
            solve!(integ)
            u_end = integ.u
            r_end = hypot(u_end[1] - x0[1], u_end[2] - x0[2])
            out[i] = abs(r_end - r1) > r_tol ? (NaN, NaN, u_end) : (u_end[3], integ.t, u_end)
        end
        return out
    end

    if ensemble_alg isa EnsembleThreads
        U   = typeof(prob_base.u0)
        n   = length(thetas)
        out = Vector{Tuple{Float64, Float64, U}}(undef, n)
        n == 0 && return out

        t0 = prob_base.tspan[1]
        nt = min(Threads.nthreads(), n)

        @sync for tid in 1:nt
            Threads.@spawn begin
                integ = init(
                    prob_base, Tsit5();
                    callback = cb,
                    save_everystep = false,
                    save_start = false,
                    reltol = reltol,
                    abstol = abstol
                )
                for i in tid:nt:n
                    reinit!(integ, launch(prob_base.p, x0, Float64(thetas[i]), phi); t0 = t0, erase_sol = true)
                    solve!(integ)
                    u_end = integ.u
                    r_end = hypot(u_end[1] - x0[1], u_end[2] - x0[2])
                    out[i] = abs(r_end - r1) > r_tol ? (NaN, NaN, u_end) : (u_end[3], integ.t, u_end)
                end
            end
        end
        return out
    end

    pf = let x0 = x0, thetas = thetas, phi = phi
        (prob, ctx) -> remake(prob; u0 = launch(prob.p, x0, Float64(thetas[ctx.sim_id]), phi))
    end

    of = let x0 = x0, r1 = r1, r_tol = r_tol
        (sol, ctx) -> begin
            u_end = sol.u[end]
            r_end = hypot(u_end[1] - x0[1], u_end[2] - x0[2])
            out = abs(r_end - r1) > r_tol ? (NaN, NaN, u_end) : (u_end[3], sol.t[end], u_end)
            return (out, false)
        end
    end

    ens_prob = EnsembleProblem(prob_base; prob_func = pf, output_func = of, safetycopy = false)
    sim = solve(
        ens_prob, Tsit5(), ensemble_alg;
        trajectories = length(thetas),
        callback = cb,
        save_everystep = false,
        reltol = reltol,
        abstol = abstol
    )
    return sim.u
end

@inline function ray_amplitude(
    env::Environment,
    x0::SVector{3},
    theta0::Float64,
    u_end::SVector{21};
    S0::Float64 = 1.0
)
    c0   = sound_speed(env.ssp, x0)
    area = abs(ray_tube_area(u_end))
    area == 0.0 && return Inf
    return S0 * sqrt(abs(cos(theta0)) / (c0 * area))
end

function coherent_pressure(
    eigenrays,
    env::Environment,
    x0::SVector{3},
    freq::Float64;
    S0::Float64 = 1.0
)
    omega = 2.0 * Float64(pi) * freq
    P = 0.0 + 0.0im
    # OPT (Loop-invariant): `ray_amplitude` re-evaluates `sound_speed(env.ssp, x0)` on every
    # eigenray even though `x0` is constant; hoist `c0 = sound_speed(env.ssp, x0)` above the loop.
    for (theta0, t, u_end) in eigenrays
        A = ray_amplitude(env, x0, theta0, u_end; S0 = S0)
        phase = omega * t + ray_phase(u_end)
        P += A * cis(phase)
    end
    return P
end

function incoherent_pressure(
    eigenrays,
    env::Environment,
    x0::SVector{3};
    S0::Float64 = 1.0
)
    E = 0.0
    for (theta0, _, u_end) in eigenrays
        A = ray_amplitude(env, x0, theta0, u_end; S0 = S0)
        E += A^2
    end
    return sqrt(E)
end

@inline function transmission_loss(P::Number; S0::Float64 = 1.0)
    mag = abs(P) / S0
    return mag > 0.0 ? -20.0 * log10(mag) : NaN
end

end # module