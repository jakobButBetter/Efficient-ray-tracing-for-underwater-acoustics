using StaticArrays
using ForwardDiff
using Interpolations
using DifferentialEquations
using Plots
using LinearAlgebra
using Roots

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

@inline function hess_c(model::AbstractSoundSpeed, x::SVector{3})
    return ForwardDiff.hessian(pos -> sound_speed(model, pos), x)
end

@inline function ray_tube_area(u::SVector{21})
    p       = SVector(u[4],  u[5],  u[6])
    q_theta = SVector(u[7],  u[8],  u[9])
    q_phi   = SVector(u[10], u[11], u[12])
    return dot(p, cross(q_theta, q_phi))
end

@inline function ray_rhs(u::SVector{21}, env, t)
    x       = SVector(u[1],  u[2],  u[3])
    p       = SVector(u[4],  u[5],  u[6])
    q_theta = SVector(u[7],  u[8],  u[9])
    q_phi   = SVector(u[10], u[11], u[12])
    P_theta = SVector(u[13], u[14], u[15])
    P_phi   = SVector(u[16], u[17], u[18])

    c  = sound_speed(env.ssp, x)
    dc = grad_c(env.ssp, x)
    Hc = hess_c(env.ssp, x)

    dx = c^2 * p
    dp = -dc * c * norm(p)^2

    dq_theta = 2 * c * dot(dc, q_theta) * p + c^2 * P_theta
    dq_phi   = 2 * c * dot(dc, q_phi)   * p + c^2 * P_phi

    dP_theta = -(Hc * q_theta) / c + (dot(dc, q_theta) / c^2) * dc
    dP_phi   = -(Hc * q_phi)   / c + (dot(dc, q_phi)   / c^2) * dc

    return vcat(dx, dp, dq_theta, dq_phi, dP_theta, dP_phi, SVector(0.0, 0.0, 0.0))
end

function launch(env, x0, theta, phi)
    c_src = sound_speed(env.ssp, x0)

    t_hat    = SVector(cos(theta) * cos(phi), cos(theta) * sin(phi), sin(theta))
    dt_theta = SVector(-sin(theta) * cos(phi), -sin(theta) * sin(phi), cos(theta))
    dt_phi   = SVector(-cos(theta) * sin(phi),  cos(theta) * cos(phi), 0.0)

    p0       = t_hat / c_src
    q_theta0 = SVector(0.0, 0.0, 0.0)
    q_phi0   = SVector(0.0, 0.0, 0.0)
    P_theta0 = dt_theta / c_src
    P_phi0   = dt_phi / c_src

    # u[19] = n_surface, u[20] = n_caustics, u[21] = prev_sign (0.0 at point source)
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

function flat_reflection_callback(; save_positions = (true, true))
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
        u = integrator.u
        s = sign(ray_tube_area(u))
        if s != 0.0
            prev_s = u[21]
            n_c = (prev_s != 0.0 && s != prev_s) ? u[20] + 1.0 : u[20]
            u = Base.setindex(u, n_c, 20)
            integrator.u = Base.setindex(u, s, 21)
        end
    end

    return DiscreteCallback(condition, affect!; save_positions = (false, false))
end

@inline ray_phase(u::SVector{21}) = u[19] - round(Int, u[20]) * (π / 2)#u[19] is already in radians, so we don't need to multiply by π


function range_stop_callback(x0::SVector{3}, r1::Float64)
    @inline condition(u, t, integrator) = hypot(u[1] - x0[1], u[2] - x0[2]) - r1
    @inline function affect!(integrator) 
        u = integrator.u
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
        terminate!(integrator)
    end
    return ContinuousCallback(
        condition, affect!, nothing;
        interp_points  = 0,
        save_positions = (false, true)
    )
end


function range_stop_callback(x0::SVector{3}, r1::Float64)
    @inline condition(u, t, integrator) = hypot(u[1] - x0[1], u[2] - x0[2]) - r1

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
function trace_fan_ensemble(
    prob_base,
    x0::SVector{3},
    r1::Float64,
    thetas::AbstractVector{Float64},
    phi::Float64,
    cb;
    r_tol::Float64 = 1e-3,
    reltol::Float64 = 1e-10,
    abstol::Float64 = 1e-12,
    ensemble_alg = EnsembleProblem()
)
    angles = [(Float64(th), phi) for th in thetas]

    pf = let x0 = x0, angles = angles
        (prob, ctx) -> begin
            th, ph = angles[ctx.sim_id]
            remake(prob; u0 = launch(prob.p, x0, th, ph))
        end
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
        trajectories = length(angles),
        callback = cb,
        save_everystep = false,
        reltol = reltol,
        abstol = abstol
    )
    return sim.u
end