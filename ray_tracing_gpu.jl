module RayTracingGPU

using CUDA
using StaticArrays
using LinearAlgebra

export AbstractSoundSpeed, LinearSoundSpeed, N2LinearSoundSpeed
export AbstractBoundary, BoundaryType, RIGID, PRESSURE_RELEASE
export FreeSpace, GeneralBoundary, CombinedBoundary, SemiBounded, FlatWaveguide
export combine_boundaries, Environment, Bracket
export eigenray_tl_gpu

# -------------------------------------------------------------------------
# Minimal Forward-Mode 3D Dual Numbers for GPU Surface Gradients ∇g(x)
# -------------------------------------------------------------------------
struct Dual3{T <: AbstractFloat} <: Real
    val::T
    dx::T
    dy::T
    dz::T
end

@inline Dual3{T}(x::Real) where {T <: AbstractFloat} =
    Dual3{T}(T(x), zero(T), zero(T), zero(T))
@inline Dual3{T}(d::Dual3) where {T <: AbstractFloat} =
    Dual3{T}(T(d.val), T(d.dx), T(d.dy), T(d.dz))

Base.promote_rule(::Type{Dual3{T}}, ::Type{S}) where {T <: AbstractFloat, S <: Real} =
    Dual3{promote_type(T, S)}
Base.promote_rule(::Type{Dual3{T}}, ::Type{Dual3{S}}) where {T <: AbstractFloat, S <: AbstractFloat} =
    Dual3{promote_type(T, S)}

@inline Base.zero(::Type{Dual3{T}}) where {T} = Dual3{T}(zero(T), zero(T), zero(T), zero(T))
@inline Base.one(::Type{Dual3{T}})  where {T} = Dual3{T}(one(T),  zero(T), zero(T), zero(T))
@inline Base.float(d::Dual3)                  = d

@inline Base.:<(a::Dual3{T}, b::Dual3{T})      where {T} = a.val < b.val
@inline Base.:(==)(a::Dual3{T}, b::Dual3{T})   where {T} = a.val == b.val
@inline Base.isless(a::Dual3{T}, b::Dual3{T})  where {T} = isless(a.val, b.val)

@inline Base.:-(a::Dual3{T}) where {T} = Dual3{T}(-a.val, -a.dx, -a.dy, -a.dz)
@inline Base.abs(a::Dual3{T}) where {T} = a.val >= zero(T) ? a : -a

@inline Base.:+(a::Dual3{T}, b::Dual3{T}) where {T} =
    Dual3{T}(a.val + b.val, a.dx + b.dx, a.dy + b.dy, a.dz + b.dz)
@inline Base.:-(a::Dual3{T}, b::Dual3{T}) where {T} =
    Dual3{T}(a.val - b.val, a.dx - b.dx, a.dy - b.dy, a.dz - b.dz)
@inline Base.:*(a::Dual3{T}, b::Dual3{T}) where {T} =
    Dual3{T}(
        a.val * b.val,
        a.dx * b.val + a.val * b.dx,
        a.dy * b.val + a.val * b.dy,
        a.dz * b.val + a.val * b.dz,
    )

@inline function Base.:/(a::Dual3{T}, b::Dual3{T}) where {T}
    inv_b  = inv(b.val)
    inv_b2 = inv_b * inv_b
    return Dual3{T}(
        a.val * inv_b,
        (a.dx * b.val - a.val * b.dx) * inv_b2,
        (a.dy * b.val - a.val * b.dy) * inv_b2,
        (a.dz * b.val - a.val * b.dz) * inv_b2,
    )
end
@inline function Base.inv(a::Dual3{T}) where {T}
    v  = inv(a.val)
    v2 = -v * v
    return Dual3{T}(v, v2 * a.dx, v2 * a.dy, v2 * a.dz)
end
@inline function Base.:^(a::Dual3{T}, p::AbstractFloat) where {T}
    pt = T(p)
    d  = pt * a.val^(pt - one(T))
    return Dual3{T}(a.val^pt, d * a.dx, d * a.dy, d * a.dz)
end
@inline function Base.sqrt(a::Dual3{T}) where {T}
    s = sqrt(a.val)
    d = s > zero(T) ? inv(T(2) * s) : zero(T)
    return Dual3{T}(s, d * a.dx, d * a.dy, d * a.dz)
end
@inline function Base.hypot(a::Dual3{T}, b::Dual3{T}) where {T}
    h = hypot(a.val, b.val)
    h == zero(T) && return zero(Dual3{T})
    inv_h = inv(h)
    return Dual3{T}(
        h,
        (a.val * a.dx + b.val * b.dx) * inv_h,
        (a.val * a.dy + b.val * b.dy) * inv_h,
        (a.val * a.dz + b.val * b.dz) * inv_h,
    )
end
@inline function Base.sin(a::Dual3{T}) where {T}
    s, c = sincos(a.val)
    return Dual3{T}(s, c * a.dx, c * a.dy, c * a.dz)
end
@inline function Base.cos(a::Dual3{T}) where {T}
    s, c = sincos(a.val)
    return Dual3{T}(c, -s * a.dx, -s * a.dy, -s * a.dz)
end
@inline function Base.tan(a::Dual3{T}) where {T}
    t = tan(a.val)
    d = one(T) + t * t
    return Dual3{T}(t, d * a.dx, d * a.dy, d * a.dz)
end
@inline function Base.exp(a::Dual3{T}) where {T}
    e = exp(a.val)
    return Dual3{T}(e, e * a.dx, e * a.dy, e * a.dz)
end
@inline function Base.log(a::Dual3{T}) where {T}
    d = inv(a.val)
    return Dual3{T}(log(a.val), d * a.dx, d * a.dy, d * a.dz)
end
@inline function Base.atan(y::Dual3{T}, x::Dual3{T}) where {T}
    inv_d = inv(x.val * x.val + y.val * y.val)
    return Dual3{T}(
        atan(y.val, x.val),
        (x.val * y.dx - y.val * x.dx) * inv_d,
        (x.val * y.dy - y.val * x.dy) * inv_d,
        (x.val * y.dz - y.val * x.dz) * inv_d,
    )
end

@inline _extract_val_grad(r::Dual3, ::Type{T}) where {T <: AbstractFloat} =
    (T(r.val), SVector{3, T}(T(r.dx), T(r.dy), T(r.dz)))
@inline _extract_val_grad(r::Real, ::Type{T}) where {T <: AbstractFloat} =
    (T(r), SVector{3, T}(zero(T), zero(T), zero(T)))

@inline function val_and_grad(g::G, x::SVector{3, T}) where {G, T <: AbstractFloat}
    z, o = zero(T), one(T)
    xd = SVector{3, Dual3{T}}(
        Dual3{T}(x[1], o, z, z),
        Dual3{T}(x[2], z, o, z),
        Dual3{T}(x[3], z, z, o),
    )
    return _extract_val_grad(g(xd), T)
end

# -------------------------------------------------------------------------
# Sound Speed Models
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
    # Written so the x-independent factors are loop-invariant (hoisted by LLVM),
    # leaving one sqrt and one division per evaluation.
    ic0  = inv(m.c0)
    ic02 = ic0 * ic0
    n2   = ic02 - (T(2) * m.g * ic02 * ic0) * x[3]
    return inv(sqrt(n2))
end

@inline grad_c(m::LinearSoundSpeed{T}, ::SVector{3, T}) where {T} = SVector{3, T}(zero(T), zero(T), m.g)

@inline function grad_c(m::N2LinearSoundSpeed{T}, x::SVector{3, T}) where {T}
    return last(c_and_grad(m, x))
end

# Sound speed and its gradient in one evaluation (avoids recomputing c inside grad_c).
@inline c_and_grad(m::AbstractSoundSpeed, x::SVector{3, T}) where {T} = (sound_speed(m, x), grad_c(m, x))

@inline function c_and_grad(m::N2LinearSoundSpeed{T}, x::SVector{3, T}) where {T}
    c   = sound_speed(m, x)
    ic0 = inv(m.c0)
    k   = m.g * (ic0 * ic0 * ic0)
    return c, SVector{3, T}(zero(T), zero(T), k * c * c * c)
end

@inline hess_c(::LinearSoundSpeed{T}, ::SVector{3, T}) where {T} = zero(SMatrix{3, 3, T})

@inline function hess_c(m::N2LinearSoundSpeed{T}, x::SVector{3, T}) where {T}
    c   = sound_speed(m, x)
    k   = m.g / (m.c0 * m.c0 * m.c0)
    h33 = T(3) * k * k * (c * c * c * c * c)
    z   = zero(T)
    return SMatrix{3, 3, T}(z, z, z, z, z, z, z, z, h33)
end

# Hessian-vector products (H*a, H*b), given c = sound_speed(m, x). Specialised so the
# (mostly zero) Hessians of the depth-only models never materialise a 3x3 mat-vec.
@inline function hess_c_mul(m::AbstractSoundSpeed, x::SVector{3, T}, ::T, a::SVector{3, T}, b::SVector{3, T}) where {T}
    H = hess_c(m, x)
    return H * a, H * b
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
# Boundaries (g > 0 inside, g = 0 wall, g < 0 outside; locally flat)
# -------------------------------------------------------------------------
@enum BoundaryType::UInt8 begin
    RIGID            = 0
    PRESSURE_RELEASE = 1
end

@inline _bc_val(v::BoundaryType, ::Type{T}) where {T <: AbstractFloat} =
    v == PRESSURE_RELEASE ? T(pi) : zero(T)
@inline _bc_val(v::Real, ::Type{T}) where {T <: AbstractFloat} = T(v)

@inline _bc_phase(bc::T, ::SVector{3, T}) where {T <: AbstractFloat} = bc
@inline _bc_phase(bc, x::SVector{3, T})   where {T <: AbstractFloat} = _bc_val(bc(x), T)

abstract type AbstractBoundary end

struct FreeSpace <: AbstractBoundary end

struct CombinedBoundary{T <: AbstractFloat, GS <: Tuple, BCS <: Tuple} <: AbstractBoundary
    gs::GS
    bcs::BCS
    L_scale::T
end

function combine_boundaries(
    parts::Vararg{Tuple{Any, Any}, N};
    T::Type{<:AbstractFloat} = Float64,
    L_scale::Real = 25.0,
) where {N}
    gs  = map(first, parts)
    bcs = map(p -> p[2] isa Function ? p[2] : _bc_val(p[2], T), parts)
    return CombinedBoundary{T, typeof(gs), typeof(bcs)}(gs, bcs, T(L_scale))
end

GeneralBoundary(g, bc = PRESSURE_RELEASE; T::Type{<:AbstractFloat} = Float64, L_scale::Real = 25.0) =
    combine_boundaries((g, bc); T, L_scale)

SemiBounded(bc = PRESSURE_RELEASE; T::Type{<:AbstractFloat} = Float64, L_scale::Real = 50.0) =
    GeneralBoundary(x -> x[3], bc; T, L_scale)

function FlatWaveguide(
    H::Real, top_bc = PRESSURE_RELEASE, bottom_bc = RIGID;
    T::Type{<:AbstractFloat} = Float64,
)
    H_T = T(H)
    return combine_boundaries((x -> x[3], top_bc), (x -> H_T - x[3], bottom_bc); T, L_scale = H_T)
end

struct Environment{S <: AbstractSoundSpeed, B <: AbstractBoundary}
    ssp::S
    topo::B
end

struct Bracket{T <: AbstractFloat}
    ir::Int32
    iz::Int32
    tl::T
    tr::T
    dl::T
    dr::T
end

struct DynAux{T <: AbstractFloat}
    phase::T
    n_caustics::Int32
    prev_sign::Int8
end

@inline has_boundary(::FreeSpace)        = false
@inline has_boundary(::AbstractBoundary) = true

@inline _min_g(x::SVector{3, T}, gs::Tuple{G1}) where {G1, T} = T(gs[1](x))
@inline function _min_g(x::SVector{3, T}, gs::Tuple{G1, G2, Vararg}) where {G1, G2, T}
    v1 = T(gs[1](x))
    v2 = _min_g(x, Base.tail(gs))
    return v1 <= v2 ? v1 : v2
end

@inline domain_g(w::CombinedBoundary, x::SVector{3, T}) where {T} = _min_g(x, w.gs)

@inline max_dt(::FreeSpace, ::T, t_max::T) where {T} = min(t_max, T(0.1))
@inline max_dt(w::CombinedBoundary{T}, c0::T, t_max::T) where {T} =
    min(t_max, T(0.25) * w.L_scale / c0)

@inline function _eval_walls(
    x::SVector{3, T}, gs::Tuple{G1}, bcs::Tuple{BC1}
) where {G1, BC1, T <: AbstractFloat}
    gv, gr = val_and_grad(gs[1], x)
    return gv, gr, _bc_phase(bcs[1], x)
end

@inline function _eval_walls(
    x::SVector{3, T}, gs::Tuple{G1, G2, Vararg}, bcs::Tuple{BC1, BC2, Vararg}
) where {G1, G2, BC1, BC2, T <: AbstractFloat}
    gv1, gr1 = val_and_grad(gs[1], x)
    ph1 = _bc_phase(bcs[1], x)
    gv2, gr2, ph2 = _eval_walls(x, Base.tail(gs), Base.tail(bcs))
    return gv1 <= gv2 ? (gv1, gr1, ph1) : (gv2, gr2, ph2)
end

@inline function _nudge_inside(w::CombinedBoundary, x::SVector{3, T}, n::SVector{3, T}) where {T}
    if domain_g(w, x) < zero(T)
        scale = max(one(T), abs(x[1]) + abs(x[2]) + abs(x[3]))
        x += (T(8) * eps(T) * scale) * n
    end
    return x
end

@inline function project_normal_and_phase(w::CombinedBoundary, x::SVector{3, T}) where {T}
    g_val, grad_g, phase = _eval_walls(x, w.gs, w.bcs)
    n2 = dot(grad_g, grad_g)
    if n2 > eps(T) * eps(T)
        x_proj = x - (g_val / n2) * grad_g
        _, grad_proj, phase_proj = _eval_walls(x_proj, w.gs, w.bcs)
        n2_proj = dot(grad_proj, grad_proj)
        if n2_proj > eps(T) * eps(T)
            n = grad_proj / sqrt(n2_proj)
            return _nudge_inside(w, x_proj, n), n, phase_proj
        end
        n = grad_g / sqrt(n2)
        return _nudge_inside(w, x_proj, n), n, phase
    end
    return x, SVector{3, T}(zero(T), zero(T), one(T)), phase
end

# -------------------------------------------------------------------------
# Ray Equations & Locally-Flat Reflection
# -------------------------------------------------------------------------
@inline reflect_vec(v::SVector{3, T}, n::SVector{3, T}) where {T} = v - T(2) * dot(v, n) * n

@inline function reflect_perturbed_slowness(
    P::SVector{3, T}, q::SVector{3, T}, x_dot::SVector{3, T},
    n::SVector{3, T}, c::T, dc::SVector{3, T},
) where {T}
    ndc = dot(n, dc)
    ndc == zero(T) && return reflect_vec(P, n)
    denom = dot(n, x_dot)
    abs(denom) <= eps(T) && return reflect_vec(P, n)
    dt_dalpha = -dot(n, q) / denom
    return reflect_vec(P, n) + (T(2) * (ndc / c) * dt_dalpha) * n
end

@inline function ray_tube_area(u::SVector{18, T}) where {T}
    p       = SVector{3, T}(u[4],  u[5],  u[6])
    q_theta = SVector{3, T}(u[7],  u[8],  u[9])
    q_phi   = SVector{3, T}(u[10], u[11], u[12])
    return dot(p, cross(q_theta, q_phi))
end

@inline function ray_rhs(u::SVector{6, T}, env::Environment) where {T}
    x  = SVector{3, T}(u[1], u[2], u[3])
    p  = SVector{3, T}(u[4], u[5], u[6])
    c, dc = c_and_grad(env.ssp, x)
    return vcat((c * c) * p, -dc * (c * dot(p, p)))
end

@inline function ray_rhs(u::SVector{18, T}, env::Environment) where {T}
    x       = SVector{3, T}(u[1],  u[2],  u[3])
    p       = SVector{3, T}(u[4],  u[5],  u[6])
    q_theta = SVector{3, T}(u[7],  u[8],  u[9])
    q_phi   = SVector{3, T}(u[10], u[11], u[12])
    P_theta = SVector{3, T}(u[13], u[14], u[15])
    P_phi   = SVector{3, T}(u[16], u[17], u[18])

    c, dc = c_and_grad(env.ssp, x)
    Hq_theta, Hq_phi = hess_c_mul(env.ssp, x, c, q_theta, q_phi)
    c2  = c * c
    ic  = inv(c)
    ic2 = ic * ic

    dc_qt = dot(dc, q_theta)
    dc_qp = dot(dc, q_phi)

    dx = c2 * p
    dp = -dc * (c * dot(p, p))

    dq_theta = (T(2) * c * dc_qt) * p + c2 * P_theta
    dq_phi   = (T(2) * c * dc_qp) * p + c2 * P_phi

    dP_theta = (dc_qt * ic2) * dc - ic * Hq_theta
    dP_phi   = (dc_qp * ic2) * dc - ic * Hq_phi

    return vcat(dx, dp, dq_theta, dq_phi, dP_theta, dP_phi)
end

@inline function launch_kinematic(env::Environment, x0::SVector{3, T}, theta::T, phi::T) where {T}
    c_src  = sound_speed(env.ssp, x0)
    st, ct = sincos(theta)
    sp, cp = sincos(phi)
    return vcat(x0, SVector{3, T}(ct * cp, ct * sp, st) / c_src)
end

@inline function launch_dynamic(env::Environment, x0::SVector{3, T}, theta::T, phi::T) where {T}
    c_src  = sound_speed(env.ssp, x0)
    st, ct = sincos(theta)
    sp, cp = sincos(phi)
    t_hat    = SVector{3, T}(ct * cp, ct * sp, st)
    dt_theta = SVector{3, T}(-st * cp, -st * sp, ct)
    dt_phi   = SVector{3, T}(-ct * sp,  ct * cp, zero(T))
    z3       = zero(SVector{3, T})
    return vcat(x0, t_hat / c_src, z3, z3, dt_theta / c_src, dt_phi / c_src)
end

# -------------------------------------------------------------------------
# Dormand-Prince 5(4) Adaptive Integrator & Event Handling
# -------------------------------------------------------------------------
# k1 = ray_rhs(u) is passed in so it can be reused (FSAL: the k7 of an accepted step is
# the k1 of the next one, and every bisection probe in `locate_crossing` shares it).
@inline function _dp5_stages(u::SVector{N, T}, k1::SVector{N, T}, env::Environment, h::T) where {N, T}
    k2 = ray_rhs(u + h * (T(1/5) * k1), env)
    k3 = ray_rhs(u + h * (T(3/40) * k1 + T(9/40) * k2), env)
    k4 = ray_rhs(u + h * (T(44/45) * k1 - T(56/15) * k2 + T(32/9) * k3), env)
    k5 = ray_rhs(u + h * (T(19372/6561) * k1 - T(25360/2187) * k2 + T(64448/6561) * k3 - T(212/729) * k4), env)
    k6 = ray_rhs(u + h * (T(9017/3168) * k1 - T(355/33) * k2 + T(46732/5247) * k3 + T(49/176) * k4 - T(5103/18656) * k5), env)
    u_next = u + h * (T(35/384) * k1 + T(500/1113) * k3 + T(125/192) * k4 - T(2187/6784) * k5 + T(11/84) * k6)
    return u_next, k3, k4, k5, k6
end

@inline dp5_eval(u::SVector{N, T}, k1::SVector{N, T}, env::Environment, h::T) where {N, T} =
    _dp5_stages(u, k1, env, h)[1]

@inline function dp5_step(u::SVector{N, T}, k1::SVector{N, T}, env::Environment, h::T) where {N, T}
    u_next, k3, k4, k5, k6 = _dp5_stages(u, k1, env, h)
    k7 = ray_rhs(u_next, env)
    err_vec = h * (T(71/57600) * k1 - T(71/16695) * k3 + T(71/1920) * k4 - T(17253/339200) * k5 + T(22/525) * k6 - T(1/40) * k7)
    return u_next, err_vec, k7
end

@inline function scaled_err(u::SVector{N, T}, u_next::SVector{N, T}, err_vec::SVector{N, T}, reltol::T, abstol::T) where {N, T}
    # max_k |e_k| / sc_k tracked as a (num, den) pair via cross-multiplication, so only
    # one (expensive on GPU, especially FP64) division is done per step instead of N.
    num = zero(T)
    den = one(T)
    @inbounds for k in 1:N
        sc = abstol + reltol * max(abs(u[k]), abs(u_next[k]))
        ek = abs(err_vec[k])
        if ek * den > num * sc
            num, den = ek, sc
        end
    end
    return num / den
end

# Step-size factor err^(-1/5). Only a heuristic, so it is evaluated in Float32 to avoid
# a full-precision FP64 pow (log + exp) on every step.
@inline _step_fac(err::T) where {T} = T(Float32(err)^(-0.2f0))

@inline function range_dist(u::SVector{N, T}, x0::SVector{3, T}) where {N, T}
    dx = u[1] - x0[1]
    dy = u[2] - x0[2]
    return sqrt(dx * dx + dy * dy)
end

@inline function locate_crossing(
    u::SVector{N, T}, k1::SVector{N, T}, env::Environment, h::T,
    flo::T, fhi::T, eval_fn::EF, eps_f::T,
) where {N, T, EF}
    lo, hi = zero(T), h
    inc    = fhi > flo
    u_mid  = u
    dt_mid = h
    eps_t  = T === Float32 ? T(1e-6) : T(1e-12)
    tol    = eps_t * max(one(T), h)
    for _ in 1:25
        dt_sec = (fhi != flo) ? lo - flo * (hi - lo) / (fhi - flo) : T(0.5) * (lo + hi)
        dt_mid = (dt_sec > lo + T(0.05) * (hi - lo) && dt_sec < hi - T(0.05) * (hi - lo)) ? dt_sec : T(0.5) * (lo + hi)
        u_mid  = dp5_eval(u, k1, env, dt_mid)
        fm     = eval_fn(u_mid)
        if abs(fm) <= eps_f || (hi - lo) <= tol
            break
        end
        if (inc ? fm <= zero(T) : fm >= zero(T))
            lo, flo = dt_mid, fm
        else
            hi, fhi = dt_mid, fm
        end
    end
    return dt_mid, u_mid
end

@inline _area_sign(area::T) where {T} = area > zero(T) ? Int8(1) : (area < zero(T) ? Int8(-1) : Int8(0))

@inline update_caustics(::SVector{6, T}, ::Nothing) where {T} = nothing

@inline function update_caustics(u::SVector{18, T}, aux::DynAux{T}) where {T}
    s = _area_sign(ray_tube_area(u))
    if s != Int8(0)
        n_c = (aux.prev_sign != Int8(0) && s != aux.prev_sign) ? aux.n_caustics + Int32(1) : aux.n_caustics
        return DynAux{T}(aux.phase, n_c, s)
    end
    return aux
end

@inline function reflect_state(u::SVector{6, T}, ::Nothing, env::Environment) where {T}
    x_raw = SVector{3, T}(u[1], u[2], u[3])
    p     = SVector{3, T}(u[4], u[5], u[6])
    x, n, _ = project_normal_and_phase(env.topo, x_raw)
    p_new = dot(p, n) < zero(T) ? reflect_vec(p, n) : p
    return vcat(x, p_new), nothing
end

@inline function reflect_state(u::SVector{18, T}, aux::DynAux{T}, env::Environment) where {T}
    x_raw   = SVector{3, T}(u[1],  u[2],  u[3])
    p       = SVector{3, T}(u[4],  u[5],  u[6])
    q_theta = SVector{3, T}(u[7],  u[8],  u[9])
    q_phi   = SVector{3, T}(u[10], u[11], u[12])
    P_theta = SVector{3, T}(u[13], u[14], u[15])
    P_phi   = SVector{3, T}(u[16], u[17], u[18])

    x, n, dphase = project_normal_and_phase(env.topo, x_raw)
    if dot(p, n) >= zero(T)
        return vcat(x, p, q_theta, q_phi, P_theta, P_phi), aux
    end

    s_pre = _area_sign(ray_tube_area(u))
    n_c   = aux.n_caustics
    if s_pre != Int8(0)
        if aux.prev_sign != Int8(0) && s_pre != aux.prev_sign
            n_c += Int32(1)
        end
        new_sign = -s_pre
    else
        new_sign = -aux.prev_sign
    end

    c     = sound_speed(env.ssp, x)
    dc    = grad_c(env.ssp, x)
    x_dot = (c * c) * p

    u_new = vcat(
        x,
        reflect_vec(p, n),
        reflect_vec(q_theta, n),
        reflect_vec(q_phi, n),
        reflect_perturbed_slowness(P_theta, q_theta, x_dot, n, c, dc),
        reflect_perturbed_slowness(P_phi,   q_phi,   x_dot, n, c, dc),
    )
    return u_new, DynAux{T}(aux.phase + dphase, n_c, new_sign)
end

@inline _wall_g(::FreeSpace, ::SVector{N, T}) where {N, T} = zero(T)
@inline _wall_g(w::CombinedBoundary, u::SVector{N, T}) where {N, T} =
    domain_g(w, SVector{3, T}(u[1], u[2], u[3]))

@inline _t_max(r1::T, c_min::T, cos_tmax::T) where {T} = T(1.25) * (r1 / (c_min * cos_tmax)) + T(0.05)

# Crossing callback used when only the final state is needed.
struct NoRecord end
@inline (::NoRecord)(k, t, u, aux) = nothing

# Integrate a ray and report the first crossing of every range rs[k_lo] <= ... <= rs[k_hi]
# (sorted ascending) through `rec(k, t, u, aux)`. Returns the state at the last crossing,
# or the state where integration stopped if not all ranges were reached.
#
# A single integration can thus serve many receiver ranges (used by the fan kernel), and
# the k7 stage of each accepted step is reused as the next k1 (FSAL), as are the range
# and wall-function values at the start of the step.
@inline function trace_ray(
    u::SVector{N, T}, aux, env::Environment, x0::SVector{3, T},
    rs, k_lo::Int32, k_hi::Int32, t_max::T, reltol::T, abstol::T,
    rec::R = NoRecord(),
) where {N, T, R}
    c0     = sound_speed(env.ssp, x0)
    dt_max = max_dt(env.topo, c0, t_max)
    h_min  = T(1e-9)
    h      = min(dt_max, T(0.01))
    t      = zero(T)
    eps_w  = T === Float32 ? T(1e-6) : T(1e-12)
    eps_r  = T === Float32 ? T(1e-5) : T(1e-10)

    k  = k_lo
    r1 = @inbounds T(rs[k])
    k1 = ray_rhs(u, env)
    r0 = range_dist(u, x0)
    g0 = _wall_g(env.topo, u)

    for _ in 1:100000
        t >= t_max && break
        h = min(h, t_max - t, dt_max)

        u_next, err_vec, k7 = dp5_step(u, k1, env, h)
        err = scaled_err(u, u_next, err_vec, reltol, abstol)
        if err > one(T) && h > h_min
            h = max(h_min, h * max(T(0.2), T(0.9) * _step_fac(err)))
            continue
        end

        rn = range_dist(u_next, x0)
        g1 = _wall_g(env.topo, u_next)

        if has_boundary(env.topo) && g0 >= zero(T) && g1 < zero(T)
            dt_w, u_w = locate_crossing(
                u, k1, env, h, g0, g1,
                v -> _wall_g(env.topo, v),
                eps_w,
            )
            r_w = range_dist(u_w, x0)
            while r_w >= r1
                dt_r, u_r = let r1 = r1
                    locate_crossing(
                        u, k1, env, dt_w, r0 - r1, r_w - r1,
                        v -> range_dist(v, x0) - r1,
                        eps_r,
                    )
                end
                aux_r = update_caustics(u_r, aux)
                rec(k, t + dt_r, u_r, aux_r)
                k == k_hi && return t + dt_r, u_r, aux_r
                k += Int32(1)
                r1 = @inbounds T(rs[k])
            end
            t += dt_w
            u, aux = reflect_state(u_w, aux, env)
            k1 = ray_rhs(u, env)
            r0 = range_dist(u, x0)
            g0 = _wall_g(env.topo, u)
            continue
        end

        while rn >= r1
            dt_r, u_r = let r1 = r1
                locate_crossing(
                    u, k1, env, h, r0 - r1, rn - r1,
                    v -> range_dist(v, x0) - r1,
                    eps_r,
                )
            end
            aux_r = update_caustics(u_r, aux)
            rec(k, t + dt_r, u_r, aux_r)
            k == k_hi && return t + dt_r, u_r, aux_r
            k += Int32(1)
            r1 = @inbounds T(rs[k])
        end

        t  += h
        u   = u_next
        k1  = k7
        r0  = rn
        g0  = g1
        aux = update_caustics(u, aux)
        fac = err == zero(T) ? T(2.0) : clamp(T(0.9) * _step_fac(err), T(0.2), T(2.5))
        h   = clamp(h * fac, h_min, dt_max)
    end

    return t, u, aux
end

@inline function trace_kinematic(
    env::Environment, x0::SVector{3, T}, theta::T, phi::T,
    r1::T, t_max::T, r_tol::T, reltol::T, abstol::T,
) where {T}
    u0 = launch_kinematic(env, x0, theta, phi)
    _, u, _ = trace_ray(u0, nothing, env, x0, (r1,), Int32(1), Int32(1), t_max, reltol, abstol)
    return abs(range_dist(u, x0) - r1) > r_tol ? T(NaN) : u[3]
end

@inline function trace_dynamic(
    env::Environment, x0::SVector{3, T}, theta::T, phi::T,
    r1::T, t_max::T, reltol::T, abstol::T,
) where {T}
    u0 = launch_dynamic(env, x0, theta, phi)
    return trace_ray(
        u0, DynAux{T}(zero(T), Int32(0), Int8(0)), env, x0,
        (r1,), Int32(1), Int32(1), t_max, reltol, abstol,
    )
end

# Writes the depth of the fan ray at each receiver range it crosses (NaN if invalid).
struct FanRecorder{M, V, P, T}
    z::M
    rs::V
    perm::P
    it::Int32
    x0::SVector{3, T}
    r_tol::T
    c_min::T
    cos_tmax::T
end

@inline function (f::FanRecorder{M, V, P, T})(k, t::T, u, aux) where {M, V, P, T}
    @inbounds begin
        r1 = f.rs[k]
        ok = abs(range_dist(u, f.x0) - r1) <= f.r_tol && t <= _t_max(r1, f.c_min, f.cos_tmax)
        f.z[f.it, f.perm[k]] = ok ? u[3] : T(NaN)
    end
    return nothing
end

@inline function brent_kinematic(
    env::Environment, x0::SVector{3, T}, phi::T, r1::T, z1::T, t_max::T,
    a::T, b::T, fa::T, fb::T,
    r_tol::T, z_tol::T, theta_tol::T, reltol::T, abstol::T, max_iter::Int,
) where {T}
    c, fc = a, fa
    d = e = b - a
    eps_t = eps(T)

    for _ in 1:max_iter
        if (fb > zero(T) && fc > zero(T)) || (fb < zero(T) && fc < zero(T))
            c, fc = a, fa
            d = e = b - a
        end
        if abs(fc) < abs(fb)
            a, b, c    = b, c, b
            fa, fb, fc = fb, fc, fb
        end

        tol1 = T(2) * eps_t * abs(b) + T(0.5) * theta_tol
        xm   = T(0.5) * (c - b)
        if abs(xm) <= tol1 || abs(fb) <= z_tol
            return b, fb
        end

        if abs(e) >= tol1 && abs(fa) > abs(fb)
            s = fb / fa
            if a == c
                p = T(2) * xm * s
                q = one(T) - s
            else
                q = fa / fc
                r = fb / fc
                p = s * (T(2) * xm * q * (q - r) - (b - a) * (r - one(T)))
                q = (q - one(T)) * (r - one(T)) * (s - one(T))
            end
            p > zero(T) && (q = -q)
            p = abs(p)
            if T(2) * p < min(T(3) * xm * q - abs(tol1 * q), abs(e * q))
                e = d
                d = p / q
            else
                d = e = xm
            end
        else
            d = e = xm
        end

        a, fa = b, fb
        b += abs(d) > tol1 ? d : (xm >= zero(T) ? tol1 : -tol1)

        z_val = trace_kinematic(env, x0, b, phi, r1, t_max, r_tol, reltol, abstol)
        isnan(z_val) && return T(NaN), T(NaN)
        fb = z_val - z1
    end

    return b, fb
end

# -------------------------------------------------------------------------
# CUDA Kernels
# -------------------------------------------------------------------------
# One thread per (launch angle, chunk of sorted ranges): a single integration records the
# ray depth at every range in its chunk, instead of re-tracing from the source per range.
# z_cached must be pre-filled with NaN (unreached ranges / r <= 0 stay NaN).
function fan_kernel!(
    z_cached::CuDeviceMatrix{T},
    r_sorted::CuDeviceVector{T},
    perm::CuDeviceVector{Int32},
    chunk_len::Int32, n_pos::Int32,
    theta0::T, dtheta::T, n_theta::Int32,
    env::Environment{S, B}, x0::SVector{3, T}, phi::T,
    c_min::T, cos_tmax::T, r_tol::T, reltol::T, abstol::T,
) where {S, B, T}
    it   = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    ic   = blockIdx().y
    k_lo = (ic - Int32(1)) * chunk_len + Int32(1)
    if it <= n_theta && k_lo <= n_pos
        k_hi  = min(k_lo + chunk_len - Int32(1), n_pos)
        theta = theta0 + T(it - Int32(1)) * dtheta
        t_max = _t_max(@inbounds(r_sorted[k_hi]), c_min, cos_tmax)
        u0    = launch_kinematic(env, x0, theta, phi)
        rec   = FanRecorder(z_cached, r_sorted, perm, it, x0, r_tol, c_min, cos_tmax)
        trace_ray(u0, nothing, env, x0, r_sorted, k_lo, k_hi, t_max, reltol, abstol, rec)
    end
    return nothing
end

function bracket_kernel!(
    brackets::CuDeviceVector{Bracket{T}},
    n_brackets::CuDeviceVector{Int32},
    max_brackets::Int32,
    z_cached::CuDeviceMatrix{T},
    z_vec::CuDeviceVector{T},
    theta0::T, dtheta::T, n_theta::Int32, nz::Int32, nr::Int32, direct_tol::T,
) where {T}
    iz = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    ir = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    if iz <= nz && ir <= nr
        z1    = @inbounds z_vec[iz]
        n_int = n_theta - Int32(1)
        @inbounds for it in Int32(1):n_int
            zl = z_cached[it, ir]
            zr = z_cached[it + Int32(1), ir]
            dl = zl - z1
            dr = zr - z1

            if abs(dl) <= direct_tol
                slot = CUDA.atomic_add!(pointer(n_brackets, 1), Int32(1)) + Int32(1)
                if slot <= max_brackets
                    tl = theta0 + T(it - Int32(1)) * dtheta
                    brackets[slot] = Bracket{T}(ir, iz, tl, tl, dl, dl)
                end
                continue
            end

            (isnan(zl) || isnan(zr) || abs(dr) <= direct_tol) && continue

            if signbit(dl) != signbit(dr)
                slot = CUDA.atomic_add!(pointer(n_brackets, 1), Int32(1)) + Int32(1)
                if slot <= max_brackets
                    tl = theta0 + T(it - Int32(1)) * dtheta
                    brackets[slot] = Bracket{T}(ir, iz, tl, tl + dtheta, dl, dr)
                end
            end
        end

        @inbounds begin
            d_last = z_cached[n_theta, ir] - z1
            if abs(d_last) <= direct_tol
                slot = CUDA.atomic_add!(pointer(n_brackets, 1), Int32(1)) + Int32(1)
                if slot <= max_brackets
                    t_last = theta0 + T(n_theta - Int32(1)) * dtheta
                    brackets[slot] = Bracket{T}(ir, iz, t_last, t_last, d_last, d_last)
                end
            end
        end
    end
    return nothing
end

# Split in two kernels: the Brent search only needs the 6-component kinematic state, so it
# runs with far fewer registers (higher occupancy) than the 18-component dynamic trace.
function brent_kernel!(
    theta_sol::CuDeviceVector{T},
    brackets::CuDeviceVector{Bracket{T}}, n_brackets::Int32,
    r_vec::CuDeviceVector{T}, z_vec::CuDeviceVector{T},
    env::Environment{S, B}, x0::SVector{3, T}, phi::T,
    c_min::T, cos_tmax::T,
    r_tol::T, z_tol::T, theta_tol::T,
    reltol_kin::T, abstol_kin::T,
    max_iter::Int32,
) where {S, B, T}
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if idx <= n_brackets
        b     = @inbounds brackets[idx]
        r1    = @inbounds r_vec[b.ir]
        z1    = @inbounds z_vec[b.iz]
        t_max = _t_max(r1, c_min, cos_tmax)

        th, f_err = brent_kinematic(
            env, x0, phi, r1, z1, t_max,
            b.tl, b.tr, b.dl, b.dr,
            r_tol, z_tol, theta_tol, reltol_kin, abstol_kin, Int(max_iter),
        )
        @inbounds theta_sol[idx] = (!isnan(th) && abs(f_err) <= z_tol) ? th : T(NaN)
    end
    return nothing
end

function eigenray_pressure_kernel!(
    P_re::CuDeviceMatrix{T}, P_im::CuDeviceMatrix{T},
    E_inc::CuDeviceMatrix{T}, counts::CuDeviceMatrix{Int32},
    theta_sol::CuDeviceVector{T},
    brackets::CuDeviceVector{Bracket{T}}, n_brackets::Int32,
    r_vec::CuDeviceVector{T},
    env::Environment{S, B}, x0::SVector{3, T}, phi::T,
    omega::T, S0::T, c_src::T, c_min::T, cos_tmax::T,
    reltol_dyn::T, abstol_dyn::T,
) where {S, B, T}
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if idx <= n_brackets
        th = @inbounds theta_sol[idx]
        if !isnan(th)
            b     = @inbounds brackets[idx]
            r1    = @inbounds r_vec[b.ir]
            t_max = _t_max(r1, c_min, cos_tmax)

            t_end, u_end, aux = trace_dynamic(env, x0, th, phi, r1, t_max, reltol_dyn, abstol_dyn)
            area = abs(ray_tube_area(u_end))
            if area > T(1e-12) && isfinite(area)
                A     = S0 * sqrt(abs(cos(th)) / (c_src * area))
                phase = omega * t_end + aux.phase - T(aux.n_caustics) * T(pi / 2)
                s_ph, c_ph = sincos(phase)

                lin_idx = (b.ir - Int32(1)) * size(counts, 1) + b.iz
                CUDA.atomic_add!(pointer(P_re,   lin_idx), A * c_ph)
                CUDA.atomic_add!(pointer(P_im,   lin_idx), A * s_ph)
                CUDA.atomic_add!(pointer(E_inc,  lin_idx), A * A)
                CUDA.atomic_add!(pointer(counts, lin_idx), Int32(1))
            end
        end
    end
    return nothing
end

# Block size from the occupancy API, shrunk for small grids so work spreads over all SMs.
function _threads_for(kernel, n::Integer)
    cfg = launch_configuration(kernel.fun)
    nsm = attribute(device(), CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    return clamp(32 * cld(cld(n, nsm), 32), 32, max(32, cfg.threads))
end

# -------------------------------------------------------------------------
# Host Entry Point
# -------------------------------------------------------------------------
function eigenray_tl_gpu(
    r::AbstractVector{<:Real},
    z::AbstractVector{<:Real},
    z_s::Real,
    omega::Real,
    env::Environment;
    T::Type{<:AbstractFloat} = Float64,
    phi::Real = 0.0,
    theta_max::Real = deg2rad(75.0),
    n_theta::Int = 3001,
    r_tol::Real = 1e-3,
    z_tol::Real = T === Float32 ? 1e-4 : 1e-8,
    theta_tol::Real = T === Float32 ? 1e-6 : 1e-11,
    max_iter::Int = 100,
    reltol_kin::Real = T === Float32 ? 1e-5 : 1e-9,
    abstol_kin::Real = T === Float32 ? 1e-6 : 1e-11,
    reltol_dyn::Real = T === Float32 ? 1e-6 : 1e-10,
    abstol_dyn::Real = T === Float32 ? 1e-7 : 1e-12,
    S0::Real = 1.0 / (4.0 * Float64(pi)),
    max_eigs_per_pt::Int = 20,
    fan_chunks::Int = 0,
)
    nr, nz = length(r), length(z)

    r_T      = T.(r)
    r_d      = CuArray(r_T)
    z_d      = CuArray(T.(z))
    z_cached = CUDA.fill(T(NaN), n_theta, nr)
    P_re_d   = CUDA.zeros(T, nz, nr)
    P_im_d   = CUDA.zeros(T, nz, nr)
    E_inc_d  = CUDA.zeros(T, nz, nr)
    counts_d = CUDA.zeros(Int32, nz, nr)

    x0    = SVector{3, T}(zero(T), zero(T), T(z_s))
    phi_T = T(phi)

    c_src = sound_speed(env.ssp, x0)
    c_min = min(
        c_src,
        sound_speed(env.ssp, SVector{3, T}(zero(T), zero(T), zero(T))),
        sound_speed(env.ssp, SVector{3, T}(zero(T), zero(T), T(minimum(z)))),
        sound_speed(env.ssp, SVector{3, T}(zero(T), zero(T), T(maximum(z)))),
    )

    th_max     = T(theta_max)
    theta0     = -th_max
    dtheta     = (T(2) * th_max) / T(n_theta - 1)
    cos_tmax   = cos(th_max)
    direct_tol = min(T(z_tol), T === Float32 ? T(1e-5) : T(1e-10))

    # Fan: positive ranges sorted ascending, split into `n_chunks` contiguous chunks; each
    # (theta, chunk) thread integrates one ray through all ranges of its chunk.
    pos_idx = findall(>(zero(T)), r_T)
    perm    = pos_idx[sortperm(r_T[pos_idx])]
    n_pos   = length(perm)
    if n_pos > 0
        r_sorted_d = CuArray(r_T[perm])
        perm_d     = CuArray(Int32.(perm))
        if fan_chunks <= 0
            nsm      = attribute(device(), CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            n_chunks = clamp(cld(64 * nsm, n_theta), 1, n_pos)
        else
            n_chunks = clamp(fan_chunks, 1, n_pos)
        end
        chunk_len = cld(n_pos, n_chunks)
        n_chunks  = cld(n_pos, chunk_len)

        fan_args = (
            z_cached, r_sorted_d, perm_d, Int32(chunk_len), Int32(n_pos),
            theta0, dtheta, Int32(n_theta),
            env, x0, phi_T, c_min, cos_tmax, T(r_tol), T(reltol_kin), T(abstol_kin),
        )
        fk  = @cuda launch=false fan_kernel!(fan_args...)
        tb1 = min(_threads_for(fk, n_theta * n_chunks), 32 * cld(n_theta, 32))
        fk(fan_args...; threads = tb1, blocks = (cld(n_theta, tb1), n_chunks))
    end

    max_brackets = Int32(nr * nz * max_eigs_per_pt)
    brackets_d   = CuVector{Bracket{T}}(undef, max_brackets)
    n_brackets_d = CUDA.zeros(Int32, 1)

    tb2 = (64, 1)
    gb2 = (cld(nz, tb2[1]), nr)
    @cuda threads=tb2 blocks=gb2 bracket_kernel!(
        brackets_d, n_brackets_d, max_brackets,
        z_cached, z_d, theta0, dtheta, Int32(n_theta), Int32(nz), Int32(nr), direct_tol,
    )

    n_found = Int(Array(n_brackets_d)[1])
    if n_found > max_brackets
        max_brackets = Int32(n_found)
        brackets_d   = CuVector{Bracket{T}}(undef, max_brackets)
        CUDA.fill!(n_brackets_d, Int32(0))
        @cuda threads=tb2 blocks=gb2 bracket_kernel!(
            brackets_d, n_brackets_d, max_brackets,
            z_cached, z_d, theta0, dtheta, Int32(n_theta), Int32(nz), Int32(nr), direct_tol,
        )
    end

    if n_found > 0
        theta_sol_d = CuVector{T}(undef, n_found)

        brent_args = (
            theta_sol_d, brackets_d, Int32(n_found),
            r_d, z_d, env, x0, phi_T, c_min, cos_tmax,
            T(r_tol), T(z_tol), T(theta_tol), T(reltol_kin), T(abstol_kin),
            Int32(max_iter),
        )
        bk  = @cuda launch=false brent_kernel!(brent_args...)
        tb3 = _threads_for(bk, n_found)
        bk(brent_args...; threads = tb3, blocks = cld(n_found, tb3))

        dyn_args = (
            P_re_d, P_im_d, E_inc_d, counts_d, theta_sol_d, brackets_d, Int32(n_found),
            r_d, env, x0, phi_T, T(omega), T(S0), c_src, c_min, cos_tmax,
            T(reltol_dyn), T(abstol_dyn),
        )
        dk  = @cuda launch=false eigenray_pressure_kernel!(dyn_args...)
        tb4 = _threads_for(dk, n_found)
        dk(dyn_args...; threads = tb4, blocks = cld(n_found, tb4))
    end

    P_coh  = Complex{T}.(Array(P_re_d), Array(P_im_d))
    P_inc  = sqrt.(Array(E_inc_d))
    counts = Array(counts_d)

    S0_T   = T(S0)
    TL_coh = map(p -> (m = abs(p) / S0_T; m > zero(T) ? -T(20) * log10(m) : T(NaN)), P_coh)
    TL_inc = map(p -> (m = p / S0_T;      m > zero(T) ? -T(20) * log10(m) : T(NaN)), P_inc)

    return (; P_coh, P_inc, TL_coh, TL_inc, counts, n_brackets = n_found)
end

end # module