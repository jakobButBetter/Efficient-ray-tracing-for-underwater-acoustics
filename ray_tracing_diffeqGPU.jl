module RayTracingDiffEqGPU

using CUDA
using DiffEqGPU
using StaticArrays
using LinearAlgebra

const _SB = DiffEqGPU.SciMLBase

export AbstractSoundSpeed, LinearSoundSpeed, N2LinearSoundSpeed
export sound_speed, grad_c, c_and_grad, hess_c_mul
export ray_rhs_dynamic, launch_dynamic, trace_free_space_rays_diffeqgpu

# -------------------------------------------------------------------------
# Sound Speed Models (100% isbits for DiffEqGPU)
# -------------------------------------------------------------------------
abstract type AbstractSoundSpeed end

struct LinearSoundSpeed{T <: AbstractFloat} <: AbstractSoundSpeed
    c0::T
    g::T
end

struct N2LinearSoundSpeed{T <: AbstractFloat} <: AbstractSoundSpeed
    c0::T
    g::T
end

@inline sound_speed(m::LinearSoundSpeed{T}, x::SVector{3, T}) where {T} = m.c0 + m.g * x[3]

@inline function sound_speed(m::N2LinearSoundSpeed{T}, x::SVector{3, T}) where {T}
    ic0  = inv(m.c0)
    ic02 = ic0 * ic0
    n2   = ic02 - (T(2) * m.g * ic02 * ic0) * x[3]
    return inv(sqrt(n2))
end

@inline grad_c(m::LinearSoundSpeed{T}, ::SVector{3, T}) where {T} = SVector{3, T}(zero(T), zero(T), m.g)
@inline grad_c(m::N2LinearSoundSpeed{T}, x::SVector{3, T}) where {T} = last(c_and_grad(m, x))

@inline c_and_grad(m::AbstractSoundSpeed, x::SVector{3, T}) where {T} = (sound_speed(m, x), grad_c(m, x))

@inline function c_and_grad(m::N2LinearSoundSpeed{T}, x::SVector{3, T}) where {T}
    c   = sound_speed(m, x)
    ic0 = inv(m.c0)
    k   = m.g * (ic0 * ic0 * ic0)
    return c, SVector{3, T}(zero(T), zero(T), k * c * c * c)
end

@inline hess_c_mul(::LinearSoundSpeed{T}, ::SVector{3, T}, ::T, ::SVector{3, T}, ::SVector{3, T}) where {T} =
    (zero(SVector{3, T}), zero(SVector{3, T}))

@inline function hess_c_mul(m::N2LinearSoundSpeed{T}, ::SVector{3, T}, c::T, a::SVector{3, T}, b::SVector{3, T}) where {T}
    ic0 = inv(m.c0)
    k   = m.g * (ic0 * ic0 * ic0)
    c2  = c * c
    h33 = T(3) * k * k * (c2 * c2 * c)
    z   = zero(T)
    return SVector{3, T}(z, z, h33 * a[3]), SVector{3, T}(z, z, h33 * b[3])
end

# -------------------------------------------------------------------------
# 3D Free-Space Dynamic Ray Equations (18-State, No Callbacks)
#   u = (x, p, q_theta, q_phi, P_theta, P_phi)
# -------------------------------------------------------------------------
@inline function ray_rhs_dynamic(u::SVector{18, T}, ssp::LinearSoundSpeed{T}, ::T) where {T}
    pv      = SVector{3, T}(u[4],  u[5],  u[6])
    P_theta = SVector{3, T}(u[13], u[14], u[15])
    P_phi   = SVector{3, T}(u[16], u[17], u[18])
    z3      = zero(SVector{3, T})

    if ssp.g == zero(T)
        c2 = ssp.c0 * ssp.c0
        return vcat(c2 * pv, z3, c2 * P_theta, c2 * P_phi, z3, z3)
    end

    c     = ssp.c0 + ssp.g * u[3]
    c2    = c * c
    ic2   = inv(c2)
    dc_qt = ssp.g * u[9]
    dc_qp = ssp.g * u[12]

    dx       = c2 * pv
    dp       = SVector{3, T}(zero(T), zero(T), -ssp.g * (c * dot(pv, pv)))
    dq_theta = (T(2) * c * dc_qt) * pv + c2 * P_theta
    dq_phi   = (T(2) * c * dc_qp) * pv + c2 * P_phi
    dP_theta = SVector{3, T}(zero(T), zero(T), (dc_qt * ic2) * ssp.g)
    dP_phi   = SVector{3, T}(zero(T), zero(T), (dc_qp * ic2) * ssp.g)
    return vcat(dx, dp, dq_theta, dq_phi, dP_theta, dP_phi)
end

@inline function ray_rhs_dynamic(u::SVector{18, T}, ssp::AbstractSoundSpeed, ::T) where {T}
    x       = SVector{3, T}(u[1],  u[2],  u[3])
    pv      = SVector{3, T}(u[4],  u[5],  u[6])
    q_theta = SVector{3, T}(u[7],  u[8],  u[9])
    q_phi   = SVector{3, T}(u[10], u[11], u[12])
    P_theta = SVector{3, T}(u[13], u[14], u[15])
    P_phi   = SVector{3, T}(u[16], u[17], u[18])

    c, dc = c_and_grad(ssp, x)
    Hq_theta, Hq_phi = hess_c_mul(ssp, x, c, q_theta, q_phi)
    c2    = c * c
    ic    = inv(c)
    ic2   = ic * ic
    dc_qt = dot(dc, q_theta)
    dc_qp = dot(dc, q_phi)

    dx       = c2 * pv
    dp       = -dc * (c * dot(pv, pv))
    dq_theta = (T(2) * c * dc_qt) * pv + c2 * P_theta
    dq_phi   = (T(2) * c * dc_qp) * pv + c2 * P_phi
    dP_theta = (dc_qt * ic2) * dc - ic * Hq_theta
    dP_phi   = (dc_qp * ic2) * dc - ic * Hq_phi
    return vcat(dx, dp, dq_theta, dq_phi, dP_theta, dP_phi)
end

@inline function launch_dynamic(ssp::AbstractSoundSpeed, x0::SVector{3, T}, theta::T, phi::T) where {T}
    c_src    = sound_speed(ssp, x0)
    st, ct   = sincos(theta)
    sp, cp   = sincos(phi)
    t_hat    = SVector{3, T}(ct * cp, ct * sp, st)
    dt_theta = SVector{3, T}(-st * cp, -st * sp, ct)
    dt_phi   = SVector{3, T}(-ct * sp,  ct * cp, zero(T))
    z3       = zero(SVector{3, T})
    return vcat(x0, t_hat / c_src, z3, z3, dt_theta / c_src, dt_phi / c_src)
end

# -------------------------------------------------------------------------
# GPU Problem-Packing Kernel & Free-Space Ray-Fan Entry Point
# -------------------------------------------------------------------------
function _pack_free_rays_kernel!(
    probs::CuDeviceVector{P},
    iprob::P,
    ssp::S,
    x0::SVector{3, T},
    theta0::T, dtheta::T, phi::T,
    t_max::T, n_rays::Int32,
) where {P, S <: AbstractSoundSpeed, T <: AbstractFloat}
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if idx <= n_rays
        th = theta0 + T(idx - Int32(1)) * dtheta
        u0 = launch_dynamic(ssp, x0, th, phi)
        @inbounds probs[idx] = _SB.ImmutableODEProblem{false}(iprob.f, u0, (zero(T), t_max), ssp)
    end
    return nothing
end

"""
    trace_free_space_rays_diffeqgpu(n_rays, ssp; T=Float64, z_s=50.0, phi=0.0,
        theta_max=deg2rad(50.0), t_max=1.5, reltol=..., abstol=..., dt=0.01,
        alg=GPUTsit5(), batch_size=262_144)

Trace `n_rays` 3D dynamic (18-state) rays in free space from `(0, 0, z_s)` over
`θ ∈ [-theta_max, +theta_max]` up to travel time `t_max` using unmodified
`DiffEqGPU.vectorized_asolve` with no callbacks. Returns `Vector{SVector{18, T}}`
of final ray states.
"""
function trace_free_space_rays_diffeqgpu(
    n_rays::Int,
    ssp::S;
    T::Type{<:AbstractFloat} = Float64,
    z_s::Real = 50.0,
    phi::Real = 0.0,
    theta_max::Real = deg2rad(50.0),
    t_max::Real = 1.5,
    reltol::Real = T === Float32 ? 1e-6 : 1e-10,
    abstol::Real = T === Float32 ? 1e-7 : 1e-12,
    dt::Real = 0.01,
    alg = GPUTsit5(),
    batch_size::Int = 262_144,
) where {S <: AbstractSoundSpeed}
    x0     = SVector{3, T}(zero(T), zero(T), T(z_s))
    phi_T  = T(phi)
    th_max = T(theta_max)
    theta0 = -th_max
    dtheta = n_rays > 1 ? (T(2) * th_max) / T(n_rays - 1) : zero(T)
    t_mx   = T(t_max)

    u0_ex = launch_dynamic(ssp, x0, zero(T), phi_T)
    prob  = _SB.ODEProblem{false}(ray_rhs_dynamic, u0_ex, (zero(T), t_mx), ssp)
    iprob = CUDA.cudaconvert(convert(_SB.ImmutableODEProblem, prob))

    bcap    = min(n_rays, batch_size)
    probs_d = CuVector{typeof(iprob)}(undef, bcap)
    out     = Vector{SVector{18, T}}(undef, n_rays)
    tb      = 128

    offset = 0
    while offset < n_rays
        blen    = min(bcap, n_rays - offset)
        th_base = theta0 + T(offset) * dtheta
        @cuda threads=tb blocks=cld(blen, tb) _pack_free_rays_kernel!(
            probs_d, iprob, ssp, x0, th_base, dtheta, phi_T, t_mx, Int32(blen),
        )

        ts_d, us_d = DiffEqGPU.vectorized_asolve(
            @view(probs_d[1:blen]), prob, alg;
            dt = min(T(dt), t_mx),
            abstol = T(abstol),
            reltol = T(reltol),
            save_everystep = false,
        )
        out[offset + 1 : offset + blen] .= Array(@view us_d[2, :])
        CUDA.unsafe_free!(ts_d)
        CUDA.unsafe_free!(us_d)
        offset += blen
    end
    CUDA.unsafe_free!(probs_d)

    return out
end

end # module
