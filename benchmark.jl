@isdefined(RayTracing) || include("ray_tracing.jl")
using .RayTracing
using StaticArrays
using LinearAlgebra
using DifferentialEquations
using Roots
using Profile
using Printf
using Statistics
using Serialization

const CACHE_FILE = "waveguide_bench_cache.jls"

function waveguide_eigenray_only(
    r::AbstractVector{<:Real},
    z::AbstractVector{<:Real},
    z_s::Float64,
    env::Environment;
    theta_max::Float64 = deg2rad(50.0),
    n_theta::Int = 801,
    r_tol::Float64 = 1e-3,
    z_tol::Float64 = 1e-4,
    theta_tol::Float64 = 1e-10,
    max_iter::Int = 100,
    reltol::Float64 = 1e-10,
    abstol::Float64 = 1e-12,
    reltol_kin::Float64 = 1e-8,
    abstol_kin::Float64 = 1e-10,
    reflections::Bool = true,
)
    nr, nz = length(r), length(z)
    counts = zeros(Int, nz, nr)

    x0     = SVector(0.0, 0.0, z_s)
    phi    = 0.0
    c0     = sound_speed(env.ssp, x0)
    thetas = range(-theta_max, theta_max, length = n_theta)

    Threads.@threads :dynamic for i in 1:nr
        r1 = Float64(r[i])
        r1 <= 0.0 && continue

        t_max = 1.25 * (r1 / (c0 * cos(theta_max))) + 0.05

        cb_kin = reflections ?
            CallbackSet(
                kinematic_reflection_callback(save_positions = (false, false)),
                kinematic_range_stop_callback(x0, r1),
            ) :
            CallbackSet(kinematic_range_stop_callback(x0, r1))
        prob_kin = ODEProblem(ray_rhs_kinematic, launch_kinematic(env, x0, 0.0, phi), (0.0, t_max), env)
        z_cached, integ_kin = trace_fan_kinematic(
            prob_kin, x0, r1, thetas, phi, cb_kin;
            r_tol = r_tol,
            reltol = reltol_kin,
            abstol = abstol_kin,
        )

        cb_dyn = reflections ?
            CallbackSet(
                flat_reflection_callback(save_positions = (false, false)),
                caustic_callback(),
                range_stop_callback(x0, r1),
            ) :
            CallbackSet(
                caustic_callback(),
                range_stop_callback(x0, r1),
            )
        prob_dyn = ODEProblem(ray_rhs, RayTracing.launch(env, x0, 0.0, phi), (0.0, t_max), env)
        integ_dyn = init(
            prob_dyn, Tsit5();
            callback = cb_dyn,
            save_everystep = false,
            save_start = false,
            reltol = reltol,
            abstol = abstol,
        )

        U = typeof(integ_dyn.u)
        eigs = sizehint!(Vector{Tuple{Float64, Float64, U}}(), 64)

        for j in 1:nz
            z1 = Float64(z[j])
            find_eigenrays_kinematic!(
                eigs, z_cached, thetas, z1, r1, x0, phi, integ_kin, integ_dyn;
                r_tol = r_tol,
                z_tol = z_tol,
                theta_tol = theta_tol,
                max_iter = max_iter,
            )
            counts[j, i] = length(eigs)
        end
    end

    return counts
end

function make_waveguide_env(H::Float64 = 100.0)
    ssp = LinearSoundSpeed(1500.0, 0.0)
    return Environment(
        ssp,
        Domain(
            Boundary(x -> x[3],     PressureRelease()),
            Boundary(x -> H - x[3], Rigid()),
        ),
    )
end

function make_lloyds_mirror_env()
    ssp = LinearSoundSpeed(1500.0, 0.0)
    return Environment(
        ssp,
        Domain(
            Boundary(x -> x[3], PressureRelease()),
        ),
    )
end

function make_free_space_env()
    ssp = LinearSoundSpeed(1500.0, 0.0)
    return Environment(
        ssp,
        Domain(
            Boundary(x -> x[3] + 1e5, PressureRelease()),
            Boundary(x -> 1e5 - x[3], Rigid()),
        ),
    )
end

function make_domain_grid(nr::Int, nz::Int; r_max::Float64 = 2000.0, H::Float64 = 100.0)
    r = range(r_max / nr, r_max; length = nr)
    z = range(H / (nz + 1), H - H / (nz + 1); length = nz)
    return r, z
end

function make_lloyds_grid(nr::Int, nz::Int; r_max::Float64 = 2000.0, z_max::Float64 = 200.0)
    r = range(r_max / nr, r_max; length = nr)
    z = range(z_max / (nz + 1), z_max; length = nz)
    return r, z
end

function time_eigenrays(nr::Int, nz::Int; n_theta::Int = 801, reps::Int = 3)
    env = make_waveguide_env(100.0)
    z_s = 50.0

    r_w, z_w = make_domain_grid(4, 4)
    waveguide_eigenray_only(r_w, z_w, z_s, env; n_theta = 51)

    r, z = make_domain_grid(nr, nz)
    times = Vector{Float64}(undef, reps)
    total_eigs = 0
    for k in 1:reps
        GC.gc()
        t0 = time_ns()
        counts = waveguide_eigenray_only(r, z, z_s, env; n_theta = n_theta)
        times[k] = (time_ns() - t0) * 1e-9
        total_eigs = sum(counts)
    end
    return minimum(times), median(times), total_eigs
end

function time_lloyds_eigenrays(nr::Int, nz::Int; n_theta::Int = 401, reps::Int = 3)
    env = make_lloyds_mirror_env()
    z_s = 25.0

    r_w, z_w = make_lloyds_grid(4, 4)
    waveguide_eigenray_only(r_w, z_w, z_s, env; theta_max = deg2rad(70.0), n_theta = 51)

    r, z = make_lloyds_grid(nr, nz)
    times = Vector{Float64}(undef, reps)
    total_eigs = 0
    for k in 1:reps
        GC.gc()
        t0 = time_ns()
        counts = waveguide_eigenray_only(r, z, z_s, env; theta_max = deg2rad(70.0), n_theta = n_theta)
        times[k] = (time_ns() - t0) * 1e-9
        total_eigs = sum(counts)
    end
    return minimum(times), median(times), total_eigs
end

function time_free_space_eigenrays(nr::Int, nz::Int; n_theta::Int = 801, reps::Int = 3)
    env = make_free_space_env()
    z_s = 50.0

    r_w, z_w = make_domain_grid(4, 4)
    waveguide_eigenray_only(r_w, z_w, z_s, env; n_theta = 51, reflections = false)

    r, z = make_domain_grid(nr, nz)
    times = Vector{Float64}(undef, reps)
    total_eigs = 0
    for k in 1:reps
        GC.gc()
        t0 = time_ns()
        counts = waveguide_eigenray_only(r, z, z_s, env; n_theta = n_theta, reflections = false)
        times[k] = (time_ns() - t0) * 1e-9
        total_eigs = sum(counts)
    end
    return minimum(times), median(times), total_eigs
end

function trace_massive_fan(
    n_rays::Int,
    env::Environment;
    z_s::Float64 = 50.0,
    theta_max::Float64 = deg2rad(50.0),
    t_max::Float64 = 1.5,
    reltol::Float64 = 1e-10,
    abstol::Float64 = 1e-12,
)
    x0     = SVector(0.0, 0.0, z_s)
    phi    = 0.0
    thetas = range(-theta_max, theta_max; length = n_rays)
    out    = Vector{SVector{21, Float64}}(undef, n_rays)
    nt     = Threads.nthreads()

    @sync for tid in 1:nt
        Threads.@spawn begin
            cb = CallbackSet(
                flat_reflection_callback(save_positions = (false, false)),
                caustic_callback(),
            )
            prob  = ODEProblem(ray_rhs, RayTracing.launch(env, x0, 0.0, phi), (0.0, t_max), env)
            integ = init(
                prob, Tsit5();
                callback = cb,
                save_everystep = false,
                save_start = false,
                save_end = false,
                reltol = reltol,
                abstol = abstol,
            )
            for i in tid:nt:n_rays
                reinit!(integ, RayTracing.launch(env, x0, Float64(thetas[i]), phi); t0 = 0.0, erase_sol = false)
                solve!(integ)
                @inbounds out[i] = integ.u
            end
        end
    end
    return out
end

function time_massive_fan(n_rays::Int; t_max::Float64 = 1.5, reps::Int = 3)
    env = make_waveguide_env(100.0)
    trace_massive_fan(min(n_rays, 128), env; t_max = t_max)

    times = Vector{Float64}(undef, reps)
    for k in 1:reps
        GC.gc()
        t0 = time_ns()
        trace_massive_fan(n_rays, env; t_max = t_max)
        times[k] = (time_ns() - t0) * 1e-9
    end
    return minimum(times), median(times), n_rays
end

function measure_cpu_gc_stats(nr::Int, nz::Int; n_theta::Int = 801, reps::Int = 2)
    env = make_waveguide_env(100.0)
    r_w, z_w = make_domain_grid(4, 4)
    waveguide_eigenray_only(r_w, z_w, 50.0, env; n_theta = 51)

    r, z = make_domain_grid(nr, nz)
    best_t, best_gc, best_b = Inf, 0.0, 0
    for _ in 1:reps
        GC.gc()
        st = @timed waveguide_eigenray_only(r, z, 50.0, env; n_theta = n_theta)
        if st.time < best_t
            best_t, best_gc, best_b = st.time, st.gctime, st.bytes
        end
    end
    return best_t, best_gc, best_b
end

# -------------------------------------------------------------------------
# Worker mode (exits before loading CUDA)
# -------------------------------------------------------------------------
if "--worker" in ARGS
    problem = ARGS[2]
    nr      = parse(Int, ARGS[3])
    nz      = parse(Int, ARGS[4])
    n_theta = parse(Int, ARGS[5])
    reps    = parse(Int, ARGS[6])
    outfile = ARGS[7]

    if problem == "gc_stats"
        t_tot, t_gc, n_bytes = measure_cpu_gc_stats(nr, nz; n_theta = n_theta)
        open(outfile, "w") do io
            println(io, "$(Threads.nthreads()) $t_tot $t_gc $n_bytes")
        end
        exit(0)
    end

    t_min, t_med, total_eigs = if problem == "lloyd"
        time_lloyds_eigenrays(nr, nz; n_theta = n_theta, reps = reps)
    elseif problem == "free"
        time_free_space_eigenrays(nr, nz; n_theta = n_theta, reps = reps)
    elseif problem == "fan"
        time_massive_fan(n_theta; reps = reps)
    else
        time_eigenrays(nr, nz; n_theta = n_theta, reps = reps)
    end

    open(outfile, "w") do io
        println(io, "$(Threads.nthreads()) $t_min $t_med $total_eigs")
    end
    exit(0)
end

using Plots
using CUDA
@isdefined(RayTracingGPU)       || include("ray_tracing_gpu.jl")
@isdefined(RayTracingDiffEqGPU) || include("ray_tracing_diffeqGPU.jl")

function make_waveguide_env_gpu(H::Real = 100.0; T::Type{<:AbstractFloat} = Float64)
    ssp  = RayTracingGPU.LinearSoundSpeed(T(1500.0), zero(T))
    topo = RayTracingGPU.FlatWaveguide(
        H, RayTracingGPU.PRESSURE_RELEASE, RayTracingGPU.RIGID; T = T,
    )
    return RayTracingGPU.Environment(ssp, topo)
end

function make_free_space_env_gpu(; T::Type{<:AbstractFloat} = Float64)
    ssp = RayTracingGPU.LinearSoundSpeed(T(1500.0), zero(T))
    return RayTracingGPU.Environment(ssp, RayTracingGPU.FreeSpace())
end

# -------------------------------------------------------------------------
# Compute functions
# -------------------------------------------------------------------------
function compute_strong_scaling(;
    problem::String = "waveguide",
    thread_counts = [1, 2, 4, 8, 12, 16],
    nr::Int = problem in ("lloyd", "free") ? 600 : 100,
    nz::Int = problem in ("lloyd", "free") ? 300 : 50,
    n_theta::Int = problem in ("lloyd", "free") ? 401 : 801,
    reps::Int = 3,
)
    label = problem == "lloyd" ? "Lloyd's Mirror" : (problem == "free" ? "Free Space" : "Waveguide")
    println("=== $label CPU Strong Scaling (nr=$nr, nz=$nz, n_theta=$n_theta) ===")
    julia_exe = Base.julia_cmd()
    script    = @__FILE__

    t_mins = Float64[]
    t_meds = Float64[]
    for nt in thread_counts
        outfile = tempname()
        cmd = `$julia_exe -t $nt $script --worker $problem $nr $nz $n_theta $reps $outfile`
        run(cmd)

        parts = split(strip(read(outfile, String)))
        rm(outfile; force = true)

        t_min = parse(Float64, parts[2])
        t_med = parse(Float64, parts[3])
        push!(t_mins, t_min)
        push!(t_meds, t_med)
        println("  threads = $(lpad(nt, 2)) | median = $(round(t_med; digits=3)) s | min = $(round(t_min; digits=3)) s")
    end

    speedup    = t_meds[1] ./ t_meds
    efficiency = speedup ./ thread_counts
    return (; problem, thread_counts, nr, nz, n_theta, t_mins, t_meds, speedup, efficiency)
end

function compute_weak_scaling(;
    problem::String = "waveguide",
    thread_counts = [1, 2, 4, 8, 12, 16],
    nr_per_thread::Int = problem == "free" ? 300 : (problem == "lloyd" ? 100 : 15),
    nz::Int = problem in ("lloyd", "free") ? 300 : 50,
    n_theta::Int = problem in ("lloyd", "free") ? 401 : 801,
    reps::Int = 3,
)
    label = problem == "lloyd" ? "Lloyd's Mirror" : (problem == "free" ? "Free Space" : "Waveguide")
    println("=== $label CPU Weak Scaling (nr_per_thread=$nr_per_thread, nz=$nz, n_theta=$n_theta) ===")
    julia_exe = Base.julia_cmd()
    script    = @__FILE__

    nrs        = Int[]
    t_mins     = Float64[]
    t_meds     = Float64[]
    total_eigs = Int[]
    for nt in thread_counts
        nr      = nr_per_thread * nt
        outfile = tempname()
        cmd     = `$julia_exe -t $nt $script --worker $problem $nr $nz $n_theta $reps $outfile`
        run(cmd)

        parts = split(strip(read(outfile, String)))
        rm(outfile; force = true)

        t_min  = parse(Float64, parts[2])
        t_med  = parse(Float64, parts[3])
        n_eigs = parse(Int, parts[4])
        push!(nrs, nr)
        push!(t_mins, t_min)
        push!(t_meds, t_med)
        push!(total_eigs, n_eigs)
        println("  threads = $(lpad(nt, 2)) | nr = $(lpad(nr, 4)) | median = $(round(t_med; digits=3)) s | min = $(round(t_min; digits=3)) s | eigs = $n_eigs")
    end

    efficiency     = t_meds[1] ./ t_meds
    scaled_speedup = thread_counts .* efficiency
    return (; problem, thread_counts, nr_per_thread, nrs, nz, n_theta, t_mins, t_meds, total_eigs, efficiency, scaled_speedup)
end

function compute_fan_strong_scaling(;
    thread_counts = [1, 2, 4, 8, 12, 16],
    n_rays::Int = 200_000,
    reps::Int = 3,
)
    println("=== Single-Source Massive Ray-Fan CPU Strong Scaling (n_rays=$n_rays) ===")
    julia_exe = Base.julia_cmd()
    script    = @__FILE__

    t_mins = Float64[]
    t_meds = Float64[]
    for nt in thread_counts
        outfile = tempname()
        cmd = `$julia_exe -t $nt $script --worker fan 1 1 $n_rays $reps $outfile`
        run(cmd)

        parts = split(strip(read(outfile, String)))
        rm(outfile; force = true)

        t_min = parse(Float64, parts[2])
        t_med = parse(Float64, parts[3])
        push!(t_mins, t_min)
        push!(t_meds, t_med)
        println("  threads = $(lpad(nt, 2)) | median = $(round(t_med; digits=3)) s | min = $(round(t_min; digits=3)) s")
    end

    speedup    = t_meds[1] ./ t_meds
    efficiency = speedup ./ thread_counts
    return (; problem = "fan", thread_counts, n_rays, t_mins, t_meds, speedup, efficiency)
end

function compute_fan_weak_scaling(;
    thread_counts = [1, 2, 4, 8, 12, 16],
    n_rays_per_thread::Int = 50_000,
    reps::Int = 3,
)
    println("=== Single-Source Massive Ray-Fan CPU Weak Scaling (n_rays_per_thread=$n_rays_per_thread) ===")
    julia_exe = Base.julia_cmd()
    script    = @__FILE__

    n_rays_vec = Int[]
    t_mins     = Float64[]
    t_meds     = Float64[]
    for nt in thread_counts
        n_rays  = n_rays_per_thread * nt
        outfile = tempname()
        cmd     = `$julia_exe -t $nt $script --worker fan 1 1 $n_rays $reps $outfile`
        run(cmd)

        parts = split(strip(read(outfile, String)))
        rm(outfile; force = true)

        t_min = parse(Float64, parts[2])
        t_med = parse(Float64, parts[3])
        push!(n_rays_vec, n_rays)
        push!(t_mins, t_min)
        push!(t_meds, t_med)
        println("  threads = $(lpad(nt, 2)) | n_rays = $(lpad(n_rays, 7)) | median = $(round(t_med; digits=3)) s | min = $(round(t_min; digits=3)) s")
    end

    efficiency     = t_meds[1] ./ t_meds
    scaled_speedup = thread_counts .* efficiency
    return (; problem = "fan", thread_counts, n_rays_per_thread, n_rays = n_rays_vec, t_mins, t_meds, efficiency, scaled_speedup)
end

function compute_grid_scaling(;
    problem::String = "waveguide",
    grids = [(50, 25), (100, 50), (200, 100), (300, 150), (400, 200)],
    n_theta::Int = 801,
    reps::Int = 2,
)
    nthreads = Threads.nthreads()
    label = problem == "free" ? "Free Space" : "Waveguide"
    println("\n=== $label CPU Grid Scaling (constant $nthreads threads, n_theta=$n_theta) ===")
    Ns         = Int[]
    t_mins     = Float64[]
    t_meds     = Float64[]
    total_eigs = Int[]

    for (nr, nz) in grids
        N = nr * nz
        t_min, t_med, n_eigs = if problem == "free"
            time_free_space_eigenrays(nr, nz; n_theta = n_theta, reps = reps)
        else
            time_eigenrays(nr, nz; n_theta = n_theta, reps = reps)
        end
        push!(Ns, N)
        push!(t_mins, t_min)
        push!(t_meds, t_med)
        push!(total_eigs, n_eigs)
        println("  grid = $(nr)x$(nz) (N=$(lpad(N, 6))) | median = $(round(t_med; digits=3)) s | eigs = $n_eigs")
    end

    lx    = log.(Float64.(Ns))
    ly    = log.(t_meds)
    alpha = cov(lx, ly) / var(lx)
    a     = mean(ly) - alpha * mean(lx)

    return (; problem, grids, Ns, n_theta, nthreads, t_mins, t_meds, total_eigs, alpha, a)
end

function time_eigenrays_gpu(
    nr::Int, nz::Int;
    problem::String = "waveguide",
    T::Type{<:AbstractFloat} = Float64,
    theta_max::Float64 = deg2rad(50.0),
    n_theta::Int = 801,
    omega::Float64 = 2.0 * pi * 500.0,
    reps::Int = 3,
)
    is_free = problem == "free"
    env = is_free ? make_free_space_env_gpu(; T = T) : make_waveguide_env_gpu(100.0; T = T)
    z_s = 50.0
    max_eigs = is_free ? 4 : 30

    kw = T === Float64 ? (;
        theta_max = theta_max,
        r_tol = 1e-3,
        z_tol = 1e-4,
        theta_tol = 1e-10,
        reltol_kin = 1e-8,
        abstol_kin = 1e-10,
        reltol_dyn = 1e-10,
        abstol_dyn = 1e-12,
        max_eigs_per_pt = max_eigs,
    ) : (;
        theta_max = theta_max,
        r_tol = 1e-3,
        z_tol = 1e-4,
        max_eigs_per_pt = max_eigs,
    )

    r_w, z_w = make_domain_grid(4, 4)
    CUDA.@sync RayTracingGPU.eigenray_tl_gpu(r_w, z_w, z_s, omega, env; T = T, n_theta = 51, kw...)

    r, z = make_domain_grid(nr, nz)
    times = Vector{Float64}(undef, reps)
    total_eigs = 0
    for k in 1:reps
        CUDA.reclaim()
        t0 = time_ns()
        res = CUDA.@sync RayTracingGPU.eigenray_tl_gpu(r, z, z_s, omega, env; T = T, n_theta = n_theta, kw...)
        times[k] = (time_ns() - t0) * 1e-9
        total_eigs = sum(res.counts)
    end
    return minimum(times), median(times), total_eigs
end

function compute_gpu_scaling(;
    problem::String = "waveguide",
    grids = [(50, 25), (100, 50), (200, 100), (300, 150), (1600, 800)],
    T::Type{<:AbstractFloat} = Float64,
    n_theta::Int = 801,
    reps::Int = 3,
)
    dev_name = CUDA.name(CUDA.device())
    label = problem == "free" ? "Free Space" : "Waveguide"
    println("\n=== $label GPU Grid Scaling ($dev_name, $T, n_theta=$n_theta) ===")
    Ns         = Int[]
    t_mins     = Float64[]
    t_meds     = Float64[]
    total_eigs = Int[]

    for (nr, nz) in grids
        N = nr * nz
        t_min, t_med, n_eigs = time_eigenrays_gpu(nr, nz; problem = problem, T = T, n_theta = n_theta, reps = reps)
        push!(Ns, N)
        push!(t_mins, t_min)
        push!(t_meds, t_med)
        push!(total_eigs, n_eigs)
        println("  grid = $(nr)x$(nz) (N=$(lpad(N, 6))) | median = $(round(t_med; digits=3)) s | eigs = $n_eigs")
    end

    lx    = log.(Float64.(Ns))
    ly    = log.(t_meds)
    alpha = cov(lx, ly) / var(lx)
    a     = mean(ly) - alpha * mean(lx)

    return (; problem, dev_name, T = string(T), grids, Ns, n_theta, t_mins, t_meds, total_eigs, alpha, a)
end

# -------------------------------------------------------------------------
# CPU & GPU Profiling Functions
# -------------------------------------------------------------------------
function _profile_cpu_stages(
    nr::Int, nz::Int;
    problem::String = "waveguide",
    n_theta::Int = 801,
    theta_max::Float64 = deg2rad(50.0),
    r_tol::Float64 = 1e-3,
    z_tol::Float64 = 1e-4,
    theta_tol::Float64 = 1e-10,
    max_iter::Int = 100,
    reltol::Float64 = 1e-10,
    abstol::Float64 = 1e-12,
    reltol_kin::Float64 = 1e-8,
    abstol_kin::Float64 = 1e-10,
    _warmup::Bool = true,
)
    if _warmup
        _profile_cpu_stages(4, 4; problem = problem, n_theta = 51, _warmup = false)
    end
    is_free     = problem == "free"
    env         = is_free ? make_free_space_env() : make_waveguide_env(100.0)
    reflections = !is_free
    z_s         = 50.0
    x0          = SVector(0.0, 0.0, z_s)
    phi         = 0.0
    c0          = sound_speed(env.ssp, x0)
    thetas      = range(-theta_max, theta_max; length = n_theta)

    r, z      = make_domain_grid(nr, nz)
    r_vals    = collect(Float64.(r))
    col_times = zeros(Float64, nr)
    t_setup   = 0.0
    t_fan     = 0.0
    t_brent   = 0.0
    t_dyn     = 0.0
    n_eigs    = 0

    for i in 1:nr
        tc0 = time_ns()
        r1  = Float64(r[i])
        r1 <= 0.0 && continue

        t_max = 1.25 * (r1 / (c0 * cos(theta_max))) + 0.05

        ts0 = time_ns()
        cb_kin = reflections ?
            CallbackSet(
                kinematic_reflection_callback(save_positions = (false, false)),
                kinematic_range_stop_callback(x0, r1),
            ) :
            CallbackSet(kinematic_range_stop_callback(x0, r1))
        prob_kin = ODEProblem(ray_rhs_kinematic, launch_kinematic(env, x0, 0.0, phi), (0.0, t_max), env)
        cb_dyn = reflections ?
            CallbackSet(
                flat_reflection_callback(save_positions = (false, false)),
                caustic_callback(),
                range_stop_callback(x0, r1),
            ) :
            CallbackSet(
                caustic_callback(),
                range_stop_callback(x0, r1),
            )
        prob_dyn  = ODEProblem(ray_rhs, RayTracing.launch(env, x0, 0.0, phi), (0.0, t_max), env)
        integ_dyn = init(
            prob_dyn, Tsit5();
            callback = cb_dyn,
            save_everystep = false,
            save_start = false,
            reltol = reltol,
            abstol = abstol,
        )
        t_setup += (time_ns() - ts0) * 1e-9

        tf0 = time_ns()
        z_cached, integ_kin = trace_fan_kinematic(
            prob_kin, x0, r1, thetas, phi, cb_kin;
            r_tol = r_tol,
            reltol = reltol_kin,
            abstol = abstol_kin,
        )
        t_fan += (time_ns() - tf0) * 1e-9

        t0_ode = integ_kin.sol.prob.tspan[1]
        trace_kin = theta -> begin
            reinit!(integ_kin, launch_kinematic(env, x0, theta, phi); t0 = t0_ode, erase_sol = true)
            solve!(integ_kin)
            u_end = integ_kin.u
            r_end = hypot(u_end[1] - x0[1], u_end[2] - x0[2])
            return abs(r_end - r1) > r_tol ? NaN : u_end[3]
        end

        n_int = length(thetas) - 1
        for j in 1:nz
            z1 = Float64(z[j])
            tb0 = time_ns()
            sol_thetas = Float64[]
            for k in 1:n_int
                zl = z_cached[k][1]
                zr = z_cached[k + 1][1]
                dl = zl - z1
                dr = zr - z1
                if abs(dl) <= z_tol
                    push!(sol_thetas, Float64(thetas[k]))
                    continue
                end
                if isnan(zl) || isnan(zr) || abs(dr) <= z_tol
                    continue
                end
                if signbit(dl) != signbit(dr)
                    tl = Float64(thetas[k])
                    tr = Float64(thetas[k + 1])
                    f = let tl = tl, tr = tr, dl = dl, dr = dr, z1 = z1
                        th -> (th == tl ? dl : (th == tr ? dr : trace_kin(th) - z1))
                    end
                    th_sol = solve(Roots.ZeroProblem(f, (tl, tr)), Roots.Brent();
                                   atol = z_tol, xatol = theta_tol, maxiters = max_iter)
                    if !isnan(th_sol) && abs(trace_kin(th_sol) - z1) <= z_tol
                        push!(sol_thetas, th_sol)
                    end
                end
            end
            if abs(z_cached[end][1] - z1) <= z_tol
                push!(sol_thetas, Float64(thetas[end]))
            end
            t_brent += (time_ns() - tb0) * 1e-9

            td0 = time_ns()
            for th in sol_thetas
                reinit!(integ_dyn, RayTracing.launch(env, x0, th, phi); t0 = t0_ode, erase_sol = true)
                solve!(integ_dyn)
                n_eigs += 1
            end
            t_dyn += (time_ns() - td0) * 1e-9
        end
        col_times[i] = (time_ns() - tc0) * 1e-9
    end

    return (; problem, nr, nz, n_theta, t_setup, t_fan, t_brent, t_dyn, n_eigs, r_vals, col_times)
end

function _is_idle_frame(sf)
    fn   = lowercase(string(sf.func))
    file = lowercase(string(sf.file))
    return sf.from_c && (
        occursin("waitfor", fn) || occursin("ntdll", file) || occursin("pthread_cond_wait", fn) ||
        occursin("epoll_wait", fn) || occursin("kevent", fn) || occursin("sleep", fn) ||
        occursin("task_get_next", fn)
    )
end

function _classify_cpu_frame(sf)
    fn   = lowercase(string(sf.func))
    file = lowercase(string(sf.file))
    if sf.from_c && (occursin("gc", fn) || occursin("alloc", fn) || occursin("malloc", fn) || occursin("sweep", fn) || occursin("mark", fn))
        return "GC & Allocator"
    end
    if occursin("ray_rhs", fn) || occursin("sound_speed", fn) || occursin("grad_c", fn) ||
       occursin("hess_c", fn) || occursin("ray_tube_area", fn) || fn == "launch" || fn == "launch_kinematic"
        return "Ray Physics RHS"
    end
    if occursin("forwarddiff", file) || occursin("reflection", fn) || occursin("reflect_", fn) ||
       occursin("domain_g", fn) || occursin("_min_g", fn) || occursin("hit_phase_shift", fn)
        return "Reflections & AD"
    end
    if occursin("roots", file) || occursin("brent", fn) || occursin("find_eigenrays", fn)
        return "Root Finding (Brent)"
    end
    if occursin("ordinarydiffeq", file) || occursin("diffeqbase", file) || occursin("scimlbase", file) ||
       occursin("tsit5", fn) || occursin("callback", fn) || occursin("perform_step", fn) ||
       occursin("solve", fn) || occursin("reinit", fn)
        return "ODE Solver & Callbacks"
    end
    return nothing
end

function _sample_cpu_functions(nr::Int, nz::Int; n_theta::Int = 801)
    env = make_waveguide_env(100.0)
    r_w, z_w = make_domain_grid(4, 4)
    waveguide_eigenray_only(r_w, z_w, 50.0, env; n_theta = 51)

    r, z = make_domain_grid(nr, nz)
    Profile.clear()
    Profile.init(; delay = 0.001)
    GC.gc()
    Profile.@profile waveguide_eigenray_only(r, z, 50.0, env; n_theta = n_theta)

    data = Profile.fetch()
    cats = [
        "ODE Solver & Callbacks",
        "Reflections & AD",
        "Ray Physics RHS",
        "Root Finding (Brent)",
        "GC & Allocator",
        "Other / Runtime",
    ]
    counts = Dict(c => 0 for c in cats)
    cache  = Dict{UInt, Symbol}()
    catmap = Dict{UInt, String}()
    total_samples = 0

    i = 1
    n = length(data)
    while i <= n
        j = i
        while j <= n && data[j] != UInt(0)
            j += 1
        end
        if j > i
            # Skip idle/sleeping worker threads (e.g., ZwWaitForAlertByThreadId on Windows)
            leaf_ip = data[i]
            leaf_status = get!(cache, leaf_ip) do
                frames = Profile.lookup(leaf_ip)
                for sf in frames
                    _is_idle_frame(sf) && return :idle
                end
                for sf in frames
                    c = _classify_cpu_frame(sf)
                    if c !== nothing
                        catmap[leaf_ip] = c
                        return :matched
                    end
                end
                return :none
            end
            if leaf_status == :idle
                i = j + 1
                continue
            end

            matched = leaf_status == :matched ? catmap[leaf_ip] : "Other / Runtime"
            if leaf_status != :matched
                for k in (i + 1):(j - 1)
                    ip = data[k]
                    st = get!(cache, ip) do
                        frames = Profile.lookup(ip)
                        for sf in frames
                            c = _classify_cpu_frame(sf)
                            if c !== nothing
                                catmap[ip] = c
                                return :matched
                            end
                        end
                        return :none
                    end
                    if st == :matched
                        matched = catmap[ip]
                        break
                    end
                end
            end
            counts[matched] += 1
            total_samples += 1
        end
        i = j + 1
    end

    pcts = [total_samples > 0 ? 100.0 * counts[c] / total_samples : 0.0 for c in cats]
    return (; categories = cats, pcts, total_samples)
end

function compute_cpu_profile(;
    nr_stage::Int = 60,
    nz_stage::Int = 30,
    n_theta::Int = 801,
    gc_threads = [1, 2, 4, 8, 16],
    nr_gc::Int = 50,
    nz_gc::Int = 25,
)
    println("\n=== CPU Profiling (stages, sampling, load skew, GC vs threads) ===")
    wg_stages   = _profile_cpu_stages(nr_stage, nz_stage; problem = "waveguide", n_theta = n_theta)
    free_stages = _profile_cpu_stages(nr_stage, nz_stage; problem = "free",      n_theta = n_theta)
    @printf("  Waveguide stages: setup=%.2fs fan=%.2fs brent=%.2fs dyn=%.2fs\n",
            wg_stages.t_setup, wg_stages.t_fan, wg_stages.t_brent, wg_stages.t_dyn)
    @printf("  FreeSpace stages: setup=%.2fs fan=%.2fs brent=%.2fs dyn=%.2fs\n",
            free_stages.t_setup, free_stages.t_fan, free_stages.t_brent, free_stages.t_dyn)

    sampling = _sample_cpu_functions(nr_stage, nz_stage; n_theta = n_theta)
    println("  Sampling profile ($(sampling.total_samples) samples):")
    for (c, p) in zip(sampling.categories, sampling.pcts)
        @printf("    %-24s %5.1f%%\n", c, p)
    end

    julia_exe = Base.julia_cmd()
    script    = @__FILE__
    gc_times  = Float64[]
    gc_pcts   = Float64[]
    alloc_gbs = Float64[]
    alloc_gb  = Float64[]
    for nt in gc_threads
        outfile = tempname()
        run(`$julia_exe -t $nt $script --worker gc_stats $nr_gc $nz_gc $n_theta 1 $outfile`)
        parts = split(strip(read(outfile, String)))
        rm(outfile; force = true)
        t_tot   = parse(Float64, parts[2])
        t_gc    = parse(Float64, parts[3])
        n_bytes = parse(Float64, parts[4])
        gb      = n_bytes / 1e9
        push!(gc_times, t_tot)
        push!(gc_pcts, 100.0 * t_gc / t_tot)
        push!(alloc_gb, gb)
        push!(alloc_gbs, gb / t_tot)
        @printf("  GC/alloc threads=%2d | time=%.3fs | gc=%.1f%% | alloc=%.2f GB (%.2f GB/s)\n",
                nt, t_tot, 100.0 * t_gc / t_tot, gb, gb / t_tot)
    end

    return (;
        wg_stages,
        free_stages,
        sampling,
        gc_threads = collect(gc_threads),
        gc_times,
        gc_pcts,
        alloc_gb,
        alloc_gbs,
    )
end

function _gpu_hw_specs()
    dev            = CUDA.device()
    dev_name       = CUDA.name(dev)
    nsm            = attribute(dev, CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    clock_ghz      = attribute(dev, CUDA.DEVICE_ATTRIBUTE_CLOCK_RATE) / 1e6
    mem_clock_hz   = Float64(attribute(dev, CUDA.DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE)) * 1e3
    bus_bits       = attribute(dev, CUDA.DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH)
    max_threads_sm = attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)
    max_regs_sm    = attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR)
    cc             = capability(dev)

    # Cores per SM by compute capability (FP32, FP64)
    fp32_per_sm, fp64_per_sm = if cc.major == 8 && cc.minor == 0
        (64, 32)   # A100
    elseif cc.major == 8 && cc.minor >= 6
        (128, 2)   # Ampere / Ada consumer (e.g., RTX 30xx/40xx: 1:64 FP64)
    elseif cc.major == 7 && cc.minor == 0
        (64, 32)   # V100
    elseif cc.major == 7 && cc.minor == 5
        (64, 2)    # Turing (RTX 20xx)
    elseif cc.major == 9
        (128, 64)  # Hopper
    else
        (64, 2)
    end

    peak_bw_gbs     = 2.0 * mem_clock_hz * (bus_bits / 8.0) / 1e9
    peak_fp32_gflops = nsm * fp32_per_sm * 2.0 * clock_ghz
    peak_fp64_gflops = nsm * fp64_per_sm * 2.0 * clock_ghz
    return (; dev_name, nsm, clock_ghz, peak_bw_gbs, peak_fp32_gflops, peak_fp64_gflops, max_threads_sm, max_regs_sm, cc = "$(cc.major).$(cc.minor)")
end

const _NCU_ROOFLINE_METRICS = join((
    "dram__bytes.sum",
    "gpu__time_duration.sum",
    "smsp__sass_thread_inst_executed_op_dadd_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_dmul_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_dfma_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
), ",")

function _split_csv_line(line::AbstractString)
    fields, buf, in_q = String[], IOBuffer(), false
    for c in line
        if c == '"'
            in_q = !in_q
        elseif c == ',' && !in_q
            push!(fields, String(take!(buf)))
        else
            write(buf, c)
        end
    end
    push!(fields, String(take!(buf)))
    return fields
end

function _ncu_stage_name(nm::AbstractString)
    for k in ("fan_kernel", "bracket_kernel", "brent_kernel", "eigenray_pressure_kernel")
        occursin(k, nm) && return k * "!"
    end
    return nothing
end

function _parse_ncu_number(s::AbstractString)
    # Strip whitespace and non-ASCII bytes (e.g. Windows CP1252 0xA0 NBSP thousands separator)
    raw = strip(s)
    had_sep = any(b -> b == 0x20 || b >= 0x80, codeunits(raw))
    t = String(filter(b -> b < 0x80 && !isspace(Char(b)), collect(codeunits(raw))))
    if occursin(',', t) && occursin('.', t)
        t = findlast(',', t) > findlast('.', t) ?
            replace(replace(t, '.' => ""), ',' => '.') :
            replace(t, ',' => "")
    elseif occursin(',', t)
        if had_sep || (count(==(','), t) == 1 && length(t) - findfirst(',', t) != 3)
            t = replace(t, ',' => '.')
        else
            t = replace(t, ',' => "")
        end
    elseif count(==('.'), t) > 1
        t = replace(t, '.' => "")
    end
    return tryparse(Float64, t)
end

function _parse_ncu_csv(csv_text::AbstractString, stage_fn = _ncu_stage_name)
    totals = Dict{Tuple{String, String}, Float64}()
    ik = im = iv = 0
    for raw in eachline(IOBuffer(csv_text))
        line = strip(raw)
        (isempty(line) || startswith(line, "==")) && continue
        cols = strip.(_split_csv_line(line))
        if ik == 0
            if "Kernel Name" in cols && "Metric Name" in cols && "Metric Value" in cols
                ik = findfirst(==("Kernel Name"), cols)
                im = findfirst(==("Metric Name"), cols)
                iv = findfirst(==("Metric Value"), cols)
            end
            continue
        end
        length(cols) < max(ik, im, iv) && continue
        st = stage_fn(cols[ik])
        isnothing(st) && continue
        val = _parse_ncu_number(cols[iv])
        isnothing(val) && continue
        key = (st, cols[im])
        totals[key] = get(totals, key, 0.0) + val
    end
    return totals
end

function _collect_ncu_roofline(
    nr::Int, nz::Int;
    problem::String,
    T::Type{<:AbstractFloat},
    theta_max::Float64,
    n_theta::Int,
    omega::Float64,
)
    ncu = Sys.which("ncu")
    isnothing(ncu) && error("`ncu` (NVIDIA Nsight Compute) not found on PATH.")

    gpu_file = abspath(joinpath(@__DIR__, "ray_tracing_gpu.jl"))
    is_free  = problem == "free"
    max_eigs = is_free ? 4 : 30
    T_name   = string(T)

    return mktempdir() do tmpdir
        worker_path = joinpath(tmpdir, "ncu_worker.jl")
        csv_path    = joinpath(tmpdir, "ncu_metrics.csv")

        write(worker_path, """
        using CUDA
        include($(repr(gpu_file)))
        using .RayTracingGPU

        const T = $T_name
        ssp = RayTracingGPU.LinearSoundSpeed(T(1500.0), zero(T))
        env = $(is_free) ?
            RayTracingGPU.Environment(ssp, RayTracingGPU.FreeSpace()) :
            RayTracingGPU.Environment(ssp, RayTracingGPU.FlatWaveguide(100.0, RayTracingGPU.PRESSURE_RELEASE, RayTracingGPU.RIGID; T = T))
        kw = T === Float64 ?
            (; theta_max = $(theta_max), r_tol = 1e-3, z_tol = 1e-4, theta_tol = 1e-10,
               reltol_kin = 1e-8, abstol_kin = 1e-10, reltol_dyn = 1e-10, abstol_dyn = 1e-12,
               max_eigs_per_pt = $(max_eigs)) :
            (; theta_max = $(theta_max), r_tol = 1e-3, z_tol = 1e-4, max_eigs_per_pt = $(max_eigs))

        CUDA.@sync RayTracingGPU.eigenray_tl_gpu(range(500.0, 2000.0; length = 4), range(20.0, 80.0; length = 4), 50.0, $(omega), env; T = T, n_theta = 51, kw...)

        r = range(2000.0 / $(nr), 2000.0; length = $(nr))
        z = range(100.0 / ($(nz) + 1), 100.0 - 100.0 / ($(nz) + 1); length = $(nz))
        CUDA.reclaim()
        CUDA.@profile external = true begin
            CUDA.@sync RayTracingGPU.eigenray_tl_gpu(r, z, 50.0, $(omega), env; T = T, n_theta = $(n_theta), kw...)
        end
        """)

        argv = String[
            ncu, "--profile-from-start", "off", "--csv", "--print-units", "base",
            "--clock-control", "none", "--metrics", _NCU_ROOFLINE_METRICS, "--log-file", csv_path,
        ]
        if !endswith(lowercase(ncu), ".bat")
            append!(argv, ("-k", "regex:fan_kernel|bracket_kernel|brent_kernel|eigenray_pressure_kernel"))
        end
        append!(argv, Base.julia_cmd().exec)
        proj = Base.active_project()
        !isnothing(proj) && push!(argv, "--project=$proj")
        push!(argv, worker_path)

        println("  [ncu] Collecting Roofline counters ($problem, $T_name)...")
        proc     = run(ignorestatus(Cmd(argv)))
        csv_text = isfile(csv_path) ? read(csv_path, String) : ""
        !success(proc) && error("`ncu` failed (exit $(proc.exitcode)):\n$csv_text")

        totals = _parse_ncu_csv(csv_text)
        isempty(totals) && error("`ncu` produced no kernel metrics (check GPU counter permissions / ERR_NVGPUCTRPERM).")

        knames = ("fan_kernel!", "bracket_kernel!", "brent_kernel!", "eigenray_pressure_kernel!")
        g(k, m) = get(totals, (k, m), 0.0)
        k_bytes  = [g(k, "dram__bytes.sum") for k in knames]
        k_ncu_ms = [g(k, "gpu__time_duration.sum") * 1e-6 for k in knames]
        k_flops  = if T === Float64
            [g(k, "smsp__sass_thread_inst_executed_op_dadd_pred_on.sum") +
             g(k, "smsp__sass_thread_inst_executed_op_dmul_pred_on.sum") +
             2.0 * g(k, "smsp__sass_thread_inst_executed_op_dfma_pred_on.sum") for k in knames]
        else
            [g(k, "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum") +
             g(k, "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum") +
             2.0 * g(k, "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum") for k in knames]
        end

        if all(==(0.0), k_flops) || all(==(0.0), k_bytes)
            preview = join(first(collect(eachline(IOBuffer(csv_text))), 25), "\n")
            @warn "ncu parsed zero FLOPs or DRAM bytes; first CSV lines:\n$preview"
        end

        return (; bytes = k_bytes, flops = k_flops, time_ms = k_ncu_ms)
    end
end

function _profile_gpu_run(
    nr::Int, nz::Int;
    problem::String = "waveguide",
    T::Type{<:AbstractFloat} = Float64,
    theta_max::Float64 = deg2rad(50.0),
    n_theta::Int = 801,
    omega::Float64 = 2.0 * pi * 500.0,
)
    is_free  = problem == "free"
    env      = is_free ? make_free_space_env_gpu(; T = T) : make_waveguide_env_gpu(100.0; T = T)
    z_s      = 50.0
    max_eigs = is_free ? 4 : 30

    kw = T === Float64 ? (;
        theta_max = theta_max,
        r_tol = 1e-3,
        z_tol = 1e-4,
        theta_tol = 1e-10,
        reltol_kin = 1e-8,
        abstol_kin = 1e-10,
        reltol_dyn = 1e-10,
        abstol_dyn = 1e-12,
        max_eigs_per_pt = max_eigs,
    ) : (;
        theta_max = theta_max,
        r_tol = 1e-3,
        z_tol = 1e-4,
        max_eigs_per_pt = max_eigs,
    )

    r_w, z_w = make_domain_grid(4, 4)
    CUDA.@sync RayTracingGPU.eigenray_tl_gpu(r_w, z_w, z_s, omega, env; T = T, n_theta = 51, kw...)

    r, z    = make_domain_grid(nr, nz)
    res_ref = Ref{Any}(nothing)
    CUDA.reclaim()
    prof = CUDA.@profile external = false begin
        res_ref[] = CUDA.@sync RayTracingGPU.eigenray_tl_gpu(r, z, z_s, omega, env; T = T, n_theta = n_theta, kw...)
    end
    res = res_ref[]

    stages = ["fan_kernel!", "bracket_kernel!", "brent_kernel!", "eigenray_pressure_kernel!", "Memcpy / Fill"]
    times_ms  = Dict(s => 0.0 for s in stages)
    regs      = Dict(s => 0   for s in stages)
    lmem_b    = Dict(s => 0   for s in stages)
    blk_th    = Dict(s => 0   for s in stages)
    n_threads = Dict(s => 0   for s in stages)

    d = prof.device
    for i in eachindex(d.name)
        nm = d.name[i]
        dt = (d.stop[i] - d.start[i]) * 1e3
        st = if occursin("fan_kernel", nm)
            "fan_kernel!"
        elseif occursin("bracket_kernel", nm)
            "bracket_kernel!"
        elseif occursin("brent_kernel", nm)
            "brent_kernel!"
        elseif occursin("eigenray_pressure_kernel", nm)
            "eigenray_pressure_kernel!"
        else
            "Memcpy / Fill"
        end
        times_ms[st] += dt
        if !ismissing(d.registers[i])
            regs[st] = max(regs[st], Int(d.registers[i]))
        end
        if !ismissing(d.local_mem[i])
            lmem_b[st] = max(lmem_b[st], Int(d.local_mem[i].thread))
        end
        if !ismissing(d.block[i]) && !ismissing(d.grid[i])
            bt = Int(d.block[i].x) * Int(d.block[i].y) * Int(d.block[i].z)
            gb = Int(d.grid[i].x)  * Int(d.grid[i].y)  * Int(d.grid[i].z)
            blk_th[st]    = bt
            n_threads[st] = max(n_threads[st], bt * gb)
        end
    end

    hw = _gpu_hw_specs()
    occ_pct = Dict{String, Float64}()
    for s in stages[1:4]
        bt = blk_th[s]
        rg = regs[s]
        if bt > 0 && rg > 0
            # Register allocation granularity is 256 regs per warp (32 threads) on Volta/Ampere/Ada
            warps_per_blk   = cld(bt, 32)
            regs_per_warp   = cld(rg * 32, 256) * 256
            regs_per_blk    = regs_per_warp * warps_per_blk
            max_blks_regs   = hw.max_regs_sm ÷ max(1, regs_per_blk)
            max_blks_th     = hw.max_threads_sm ÷ bt
            active_blks     = min(max_blks_regs, max_blks_th, 16)
            occ_pct[s]      = 100.0 * (active_blks * bt) / hw.max_threads_sm
        else
            occ_pct[s] = 0.0
        end
    end

    n_brk   = res.n_brackets
    n_eig   = sum(res.counts)
    knames  = stages[1:4]
    ncu_res = _collect_ncu_roofline(
        nr, nz;
        problem = problem, T = T, theta_max = theta_max,
        n_theta = n_theta, omega = omega,
    )
    k_bytes  = ncu_res.bytes
    k_flops  = ncu_res.flops
    k_ai     = k_flops ./ max.(k_bytes, 1.0)
    k_gflops = [
        let dt = ncu_res.time_ms[i] > 0.0 ? ncu_res.time_ms[i] : times_ms[knames[i]]
            dt > 0.0 ? k_flops[i] / (dt * 1e6) : 0.0
        end for i in 1:4
    ]

    return (;
        problem,
        T = string(T),
        nr, nz, n_theta,
        n_brackets = n_brk,
        total_eigs = n_eig,
        stages,
        times_ms = [times_ms[s] for s in stages],
        total_ms = sum(values(times_ms)),
        kernel_names = knames,
        registers = [regs[s] for s in knames],
        local_mem_bytes = [lmem_b[s] for s in knames],
        block_threads = [blk_th[s] for s in knames],
        occupancy_pct = [occ_pct[s] for s in knames],
        flops = k_flops,
        bytes = k_bytes,
        ai = k_ai,
        gflops = k_gflops,
    )
end

function compute_gpu_profile(; nr::Int = 100, nz::Int = 50, n_theta::Int = 801)
    hw = _gpu_hw_specs()
    println("\n=== GPU Profiling ($(hw.dev_name), $(hw.nsm) SMs, BW=$(round(hw.peak_bw_gbs; digits=1)) GB/s, FP64=$(round(hw.peak_fp64_gflops; digits=1)) GFLOP/s, FP32=$(round(hw.peak_fp32_gflops/1e3; digits=2)) TFLOP/s) ===")
    wg_f64   = _profile_gpu_run(nr, nz; problem = "waveguide", T = Float64, n_theta = n_theta)
    wg_f32   = _profile_gpu_run(nr, nz; problem = "waveguide", T = Float32, n_theta = n_theta)
    free_f64 = _profile_gpu_run(nr, nz; problem = "free",      T = Float64, n_theta = n_theta)

    for run in (wg_f64, wg_f32, free_f64)
        @printf("  %-10s %-7s total=%.2f ms (fan=%.2f, bracket=%.2f, brent=%.2f, dyn=%.2f, mem=%.2f)\n",
                run.problem, run.T, run.total_ms, run.times_ms...)
    end
    println("  Waveguide F64 registers & occupancy:")
    for i in 1:4
        @printf("    %-26s regs=%3d | spill=%4d B | blk=%3d | occ=%5.1f%% | F64/F32=%.1fx\n",
                wg_f64.kernel_names[i], wg_f64.registers[i], wg_f64.local_mem_bytes[i],
                wg_f64.block_threads[i], wg_f64.occupancy_pct[i],
                wg_f64.times_ms[i] / max(wg_f32.times_ms[i], 1e-6))
    end
    println("  Waveguide Roofline metrics (Nsight Compute):")
    for (lbl, run) in (("F64", wg_f64), ("F32", wg_f32))
        for i in 1:4
            @printf("    [%s] %-25s FLOP=%9.2e | DRAM=%9.2e B | AI=%8.2f F/B | %8.2f GFLOP/s\n",
                    lbl, run.kernel_names[i], run.flops[i], run.bytes[i], run.ai[i], run.gflops[i])
        end
    end
    return (; hw, wg_f64, wg_f32, free_f64)
end

# -------------------------------------------------------------------------
# Free-Space Ray-Fan Scaling: CPU vs. Custom GPU (RayTracingGPU) vs. DiffEqGPU
# (Pure ray tracing, no callbacks, no eigenrays)
# -------------------------------------------------------------------------
function _trace_free_rays_cpu(
    n_rays::Int;
    z_s::Float64 = 50.0,
    phi::Float64 = 0.0,
    theta_max::Float64 = deg2rad(50.0),
    t_max::Float64 = 1.5,
    g::Float64 = 0.05,
    reltol::Float64 = 1e-10,
    abstol::Float64 = 1e-12,
)
    env    = Environment(LinearSoundSpeed(1500.0, g), Domain())
    x0     = SVector(0.0, 0.0, z_s)
    thetas = range(-theta_max, theta_max; length = n_rays)
    out    = Vector{SVector{18, Float64}}(undef, n_rays)

    nt = Threads.maxthreadid()
    prob_base = ODEProblem(ray_rhs, RayTracing.launch(env, x0, 0.0, phi), (0.0, t_max), env)
    integs = [
        init(prob_base, Tsit5(); save_everystep = false, save_start = false, reltol = reltol, abstol = abstol)
        for _ in 1:nt
    ]

    Threads.@threads :static for i in 1:n_rays
        integ = integs[Threads.threadid()]
        reinit!(integ, RayTracing.launch(env, x0, Float64(thetas[i]), phi); t0 = 0.0, tf = t_max)
        solve!(integ)
        u = integ.u
        @inbounds out[i] = SVector{18, Float64}(
            u[1], u[2], u[3], u[4], u[5], u[6],
            u[7], u[8], u[9], u[10], u[11], u[12],
            u[13], u[14], u[15], u[16], u[17], u[18],
        )
    end
    return out
end

function _free_rays_custom_gpu_kernel!(
    out::CuDeviceVector{SVector{18, T}},
    env::RayTracingGPU.Environment{S, RayTracingGPU.FreeSpace},
    x0::SVector{3, T},
    theta0::T, dtheta::T, phi::T,
    t_max::T, reltol::T, abstol::T, n_rays::Int32,
) where {S, T <: AbstractFloat}
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if idx <= n_rays
        th = theta0 + T(idx - Int32(1)) * dtheta
        u  = RayTracingGPU.launch_dynamic(env, x0, th, phi)
        k1 = RayTracingGPU.ray_rhs(u, env)
        t  = zero(T)
        h  = min(t_max, T(0.01))
        h_min  = T(1e-9)
        dt_max = min(t_max, T(0.1))

        for _ in 1:100000
            t >= t_max && break
            h = min(h, t_max - t, dt_max)
            u_next, err_vec, k7 = RayTracingGPU.dp5_step(u, k1, env, h)
            err = RayTracingGPU.scaled_err(u, u_next, err_vec, reltol, abstol)
            if err > one(T) && h > h_min
                h = max(h_min, h * max(T(0.2), T(0.9) * RayTracingGPU._step_fac(err)))
                continue
            end
            t  += h
            u   = u_next
            k1  = k7
            fac = err == zero(T) ? T(2.0) : clamp(T(0.9) * RayTracingGPU._step_fac(err), T(0.2), T(2.5))
            h   = clamp(h * fac, h_min, dt_max)
        end
        @inbounds out[idx] = u
    end
    return nothing
end

function _trace_free_rays_custom_gpu(
    n_rays::Int;
    T::Type{<:AbstractFloat} = Float64,
    z_s::Real = 50.0,
    phi::Real = 0.0,
    theta_max::Real = deg2rad(50.0),
    t_max::Real = 1.5,
    g::Real = 0.05,
    reltol::Real = T === Float32 ? 1e-6 : 1e-10,
    abstol::Real = T === Float32 ? 1e-7 : 1e-12,
)
    env    = RayTracingGPU.Environment(RayTracingGPU.LinearSoundSpeed{T}(T(1500.0), T(g)), RayTracingGPU.FreeSpace())
    x0     = SVector{3, T}(zero(T), zero(T), T(z_s))
    th_max = T(theta_max)
    theta0 = -th_max
    dtheta = n_rays > 1 ? (T(2) * th_max) / T(n_rays - 1) : zero(T)
    out_d  = CuVector{SVector{18, T}}(undef, n_rays)
    tb     = 128
    @cuda threads=tb blocks=cld(n_rays, tb) _free_rays_custom_gpu_kernel!(
        out_d, env, x0, theta0, dtheta, T(phi), T(t_max), T(reltol), T(abstol), Int32(n_rays),
    )
    out = Array(out_d)
    CUDA.unsafe_free!(out_d)
    return out
end

function compute_diffeqgpu_ray_scaling(;
    cpu_counts = [1_000, 5_000, 20_000, 50_000, 200_000, 500_000],
    gpu_counts = [1_000, 5_000, 20_000, 50_000, 200_000, 500_000, 1_000_000, 2_000_000, 5_000_000],
    g::Float64 = 0.05,
    t_max::Float64 = 1.5,
    theta_max::Float64 = deg2rad(50.0),
    reps::Int = 3,
)
    nthreads = Threads.nthreads()
    dev_name = CUDA.name(CUDA.device())
    heap_mb  = CUDA.limit(CUDA.LIMIT_MALLOC_HEAP_SIZE) ÷ (1024 * 1024)
    println("\n=== Free-Space Ray-Fan Scaling: CPU ($nthreads threads) vs. Custom GPU vs. DiffEqGPU ($dev_name, g=$g, CUDA heap=$(heap_mb) MB) ===")

    ssp_d64 = RayTracingDiffEqGPU.LinearSoundSpeed{Float64}(1500.0, g)
    ssp_d32 = RayTracingDiffEqGPU.LinearSoundSpeed{Float32}(1500f0, Float32(g))

    # Warmup all implementations & verify numerical agreement on 1,000 rays
    u_cpu = _trace_free_rays_cpu(1_000; g = g, t_max = t_max, theta_max = theta_max)
    u_gpu = CUDA.@sync _trace_free_rays_custom_gpu(1_000; T = Float64, g = g, t_max = t_max, theta_max = theta_max)
    u_deq = CUDA.@sync RayTracingDiffEqGPU.trace_free_space_rays_diffeqgpu(1_000, ssp_d64; T = Float64, t_max = t_max, theta_max = theta_max)
    CUDA.@sync _trace_free_rays_custom_gpu(1_000; T = Float32, g = g, t_max = t_max, theta_max = theta_max)
    CUDA.@sync RayTracingDiffEqGPU.trace_free_space_rays_diffeqgpu(1_000, ssp_d32; T = Float32, t_max = t_max, theta_max = theta_max)

    err_gpu_cpu = maximum(norm(SVector(u_gpu[i][1], u_gpu[i][2], u_gpu[i][3]) - SVector(u_cpu[i][1], u_cpu[i][2], u_cpu[i][3])) for i in eachindex(u_cpu))
    err_deq_cpu = maximum(norm(SVector(u_deq[i][1], u_deq[i][2], u_deq[i][3]) - SVector(u_cpu[i][1], u_cpu[i][2], u_cpu[i][3])) for i in eachindex(u_cpu))
    @printf("  Verification (N=1000, F64): max pos diff vs CPU = %.2e m (Custom GPU), %.2e m (DiffEqGPU)\n", err_gpu_cpu, err_deq_cpu)
    flush(stdout)

    # CPU scaling
    t_cpu = Float64[]
    println("  CPU ($nthreads threads, Float64):")
    for N in cpu_counts
        ts = Vector{Float64}(undef, reps)
        for k in 1:reps
            GC.gc()
            t0 = time_ns()
            _trace_free_rays_cpu(N; g = g, t_max = t_max, theta_max = theta_max)
            ts[k] = (time_ns() - t0) * 1e-9
        end
        tm = median(ts)
        push!(t_cpu, tm)
        @printf("    N=%7d | median=%.4fs (%.2e rays/s)\n", N, tm, N / tm)
        flush(stdout)
    end

    # Custom GPU & DiffEqGPU scaling (Float64 & Float32)
    t_gpu_f64 = Float64[]
    t_gpu_f32 = Float64[]
    t_deq_f64 = Float64[]
    t_deq_f32 = Float64[]
    println("  Custom GPU vs. DiffEqGPU (Float64 & Float32):")
    for N in gpu_counts
        CUDA.reclaim()
        ts_g64 = Vector{Float64}(undef, reps)
        ts_g32 = Vector{Float64}(undef, reps)
        ts_d64 = Vector{Float64}(undef, reps)
        ts_d32 = Vector{Float64}(undef, reps)
        for k in 1:reps
            t0 = time_ns(); CUDA.@sync _trace_free_rays_custom_gpu(N; T = Float64, g = g, t_max = t_max, theta_max = theta_max); ts_g64[k] = (time_ns() - t0) * 1e-9
            t0 = time_ns(); CUDA.@sync RayTracingDiffEqGPU.trace_free_space_rays_diffeqgpu(N, ssp_d64; T = Float64, t_max = t_max, theta_max = theta_max); ts_d64[k] = (time_ns() - t0) * 1e-9
            t0 = time_ns(); CUDA.@sync _trace_free_rays_custom_gpu(N; T = Float32, g = g, t_max = t_max, theta_max = theta_max); ts_g32[k] = (time_ns() - t0) * 1e-9
            t0 = time_ns(); CUDA.@sync RayTracingDiffEqGPU.trace_free_space_rays_diffeqgpu(N, ssp_d32; T = Float32, t_max = t_max, theta_max = theta_max); ts_d32[k] = (time_ns() - t0) * 1e-9
        end
        mg64, md64, mg32, md32 = median(ts_g64), median(ts_d64), median(ts_g32), median(ts_d32)
        push!(t_gpu_f64, mg64); push!(t_deq_f64, md64)
        push!(t_gpu_f32, mg32); push!(t_deq_f32, md32)
        @printf("    N=%7d | F64: custom=%.4fs DiffEqGPU=%.4fs (%.2fx) | F32: custom=%.4fs DiffEqGPU=%.4fs (%.2fx)\n",
                N, mg64, md64, md64 / mg64, mg32, md32, md32 / mg32)
        flush(stdout)
    end

    return (;
        nthreads, dev_name, heap_mb, g, t_max,
        cpu_counts = collect(cpu_counts),
        gpu_counts = collect(gpu_counts),
        t_cpu, t_gpu_f64, t_gpu_f32, t_deq_f64, t_deq_f32,
        err_gpu_cpu, err_deq_cpu,
    )
end

# -------------------------------------------------------------------------
# Free-Space Ray-Fan GPU Profiling: DiffEqGPU (F64 & F32) vs. Custom CUDA
# -------------------------------------------------------------------------
const _NCU_STALL_METRICS = (
    "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_wait_per_warp_active.pct",
    "smsp__warp_issue_stalled_selected_per_warp_active.pct",
    "smsp__warp_issue_stalled_not_selected_per_warp_active.pct",
)

const _NCU_WARP_METRICS = join((
    _NCU_ROOFLINE_METRICS,
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__thread_inst_executed_per_inst_executed.ratio",
    _NCU_STALL_METRICS...,
), ",")

const _STALL_LABELS = [
    "Math Pipe",
    "MIO / FP64",
    "Mem Latency",
    "SFU / Short",
    "Mem Queue",
    "Exec Dep",
    "Eligible",
    "Other",
]

function _ncu_diffeqgpu_stage_name(nm::AbstractString)
    occursin("_pack_free_rays_kernel", nm) && return "_pack_free_rays_kernel!"
    occursin("gpu_ode_asolve_kernel", nm)  && return "gpu_ode_asolve_kernel"
    occursin("gpu_linear_copy_kernel", nm) && return "gpu_linear_copy_kernel!"
    return nothing
end

function _parse_ncu_csv_with_counts(csv_text::AbstractString, stage_fn)
    totals = Dict{Tuple{String, String}, Float64}()
    counts = Dict{Tuple{String, String}, Int}()
    ik = im = iv = 0
    for raw in eachline(IOBuffer(csv_text))
        line = strip(raw)
        (isempty(line) || startswith(line, "==")) && continue
        cols = strip.(_split_csv_line(line))
        if ik == 0
            if "Kernel Name" in cols && "Metric Name" in cols && "Metric Value" in cols
                ik = findfirst(==("Kernel Name"), cols)
                im = findfirst(==("Metric Name"), cols)
                iv = findfirst(==("Metric Value"), cols)
            end
            continue
        end
        length(cols) < max(ik, im, iv) && continue
        st = stage_fn(cols[ik])
        isnothing(st) && continue
        val = _parse_ncu_number(cols[iv])
        isnothing(val) && continue
        key = (st, cols[im])
        totals[key] = get(totals, key, 0.0) + val
        counts[key] = get(counts, key, 0) + 1
    end
    return totals, counts
end

function _collect_ncu_diffeqgpu_metrics(
    n_rays::Int;
    T::Type{<:AbstractFloat},
    g::Float64 = 0.05,
    t_max::Float64 = 1.5,
    theta_max::Float64 = deg2rad(50.0),
)
    ncu = Sys.which("ncu")
    isnothing(ncu) && error("`ncu` (NVIDIA Nsight Compute) not found on PATH.")

    deq_file = abspath(joinpath(@__DIR__, "ray_tracing_diffeqGPU.jl"))
    T_name   = string(T)

    return mktempdir() do tmpdir
        worker_path = joinpath(tmpdir, "ncu_diffeqgpu_worker.jl")
        csv_path    = joinpath(tmpdir, "ncu_diffeqgpu_metrics.csv")

        write(worker_path, """
        using CUDA
        include($(repr(deq_file)))
        using .RayTracingDiffEqGPU

        const T = $T_name
        ssp = RayTracingDiffEqGPU.LinearSoundSpeed{T}(T(1500.0), T($(g)))
        CUDA.@sync RayTracingDiffEqGPU.trace_free_space_rays_diffeqgpu(1_000, ssp; T = T, t_max = $(t_max), theta_max = $(theta_max))

        CUDA.reclaim()
        CUDA.@profile external = true begin
            CUDA.@sync RayTracingDiffEqGPU.trace_free_space_rays_diffeqgpu($(n_rays), ssp; T = T, t_max = $(t_max), theta_max = $(theta_max))
        end
        """)

        argv = String[
            ncu, "--profile-from-start", "off", "--csv", "--print-units", "base",
            "--clock-control", "none", "--metrics", _NCU_WARP_METRICS, "--log-file", csv_path,
        ]
        if !endswith(lowercase(ncu), ".bat")
            append!(argv, ("-k", "regex:_pack_free_rays_kernel|gpu_ode_asolve_kernel|gpu_linear_copy_kernel"))
        end
        append!(argv, Base.julia_cmd().exec)
        proj = Base.active_project()
        !isnothing(proj) && push!(argv, "--project=$proj")
        push!(argv, worker_path)

        println("  [ncu] Collecting DiffEqGPU Roofline, warp-stall & warp-efficiency counters (N=$n_rays, $T_name)...")
        proc     = run(ignorestatus(Cmd(argv)))
        csv_text = isfile(csv_path) ? read(csv_path, String) : ""
        !success(proc) && error("`ncu` failed (exit $(proc.exitcode)):\n$csv_text")

        totals, counts = _parse_ncu_csv_with_counts(csv_text, _ncu_diffeqgpu_stage_name)
        isempty(totals) && error("`ncu` produced no kernel metrics for DiffEqGPU Free-Space Ray-Fan.")

        knames = (
            "_pack_free_rays_kernel!",
            "gpu_ode_asolve_kernel",
            "gpu_linear_copy_kernel!",
        )
        gsum(k, m) = get(totals, (k, m), 0.0)
        gavg(k, m) = let c = get(counts, (k, m), 0)
            c > 0 ? get(totals, (k, m), 0.0) / c : 0.0
        end

        k_bytes  = [gsum(k, "dram__bytes.sum") for k in knames]
        k_ncu_ms = [gsum(k, "gpu__time_duration.sum") * 1e-6 for k in knames]
        k_flops  = if T === Float64
            [gsum(k, "smsp__sass_thread_inst_executed_op_dadd_pred_on.sum") +
             gsum(k, "smsp__sass_thread_inst_executed_op_dmul_pred_on.sum") +
             2.0 * gsum(k, "smsp__sass_thread_inst_executed_op_dfma_pred_on.sum") for k in knames]
        else
            [gsum(k, "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum") +
             gsum(k, "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum") +
             2.0 * gsum(k, "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum") for k in knames]
        end

        achieved_occ_pct        = [gavg(k, "sm__warps_active.avg.pct_of_peak_sustained_active") for k in knames]
        active_threads_per_warp = [gavg(k, "smsp__thread_inst_executed_per_inst_executed.ratio") for k in knames]
        warp_eff_pct            = 100.0 .* (active_threads_per_warp ./ 32.0)

        stall_pct = zeros(Float64, length(knames), length(_STALL_LABELS))
        for (i, k) in enumerate(knames)
            m_math = gavg(k, _NCU_STALL_METRICS[1])
            m_mio  = gavg(k, _NCU_STALL_METRICS[2])
            m_long = gavg(k, _NCU_STALL_METRICS[3])
            m_shrt = gavg(k, _NCU_STALL_METRICS[4])
            m_lg   = gavg(k, _NCU_STALL_METRICS[5])
            m_wait = gavg(k, _NCU_STALL_METRICS[6])
            m_elig = gavg(k, _NCU_STALL_METRICS[7]) + gavg(k, _NCU_STALL_METRICS[8])
            raw7   = [m_math, m_mio, m_long, m_shrt, m_lg, m_wait, m_elig]
            s7     = sum(raw7)
            if s7 > 100.0
                raw7 .*= 100.0 / s7
                m_oth = 0.0
            else
                m_oth = 100.0 - s7
            end
            stall_pct[i, 1:7] .= raw7
            stall_pct[i, 8]    = m_oth
        end

        if all(==(0.0), k_flops) || all(==(0.0), k_bytes)
            preview = join(first(collect(eachline(IOBuffer(csv_text))), 25), "\n")
            @warn "ncu parsed zero FLOPs or DRAM bytes; first CSV lines:\n$preview"
        end

        return (;
            bytes = k_bytes,
            flops = k_flops,
            time_ms = k_ncu_ms,
            achieved_occ_pct,
            active_threads_per_warp,
            warp_eff_pct,
            stall_labels = copy(_STALL_LABELS),
            stall_pct,
        )
    end
end

function _calc_occupancy_pct(hw, bt::Int, rg::Int)
    if bt > 0 && rg > 0
        warps_per_blk = cld(bt, 32)
        regs_per_warp = cld(rg * 32, 256) * 256
        regs_per_blk  = regs_per_warp * warps_per_blk
        max_blks_regs = hw.max_regs_sm ÷ max(1, regs_per_blk)
        max_blks_th   = hw.max_threads_sm ÷ bt
        active_blks   = min(max_blks_regs, max_blks_th, 16)
        return 100.0 * (active_blks * bt) / hw.max_threads_sm
    end
    return 0.0
end

function _profile_diffeqgpu_run(
    n_rays::Int;
    T::Type{<:AbstractFloat} = Float64,
    g::Float64 = 0.05,
    t_max::Float64 = 1.5,
    theta_max::Float64 = deg2rad(50.0),
)
    ssp = RayTracingDiffEqGPU.LinearSoundSpeed{T}(T(1500.0), T(g))

    # Warmup
    CUDA.@sync RayTracingDiffEqGPU.trace_free_space_rays_diffeqgpu(1_000, ssp; T = T, t_max = t_max, theta_max = theta_max)

    # Profile DiffEqGPU run
    CUDA.reclaim()
    prof = CUDA.@profile external = false begin
        CUDA.@sync RayTracingDiffEqGPU.trace_free_space_rays_diffeqgpu(n_rays, ssp; T = T, t_max = t_max, theta_max = theta_max)
    end

    stages = ["_pack_free_rays_kernel!", "gpu_ode_asolve_kernel", "gpu_linear_copy_kernel!", "Memcpy / Fill"]
    knames = stages[1:3]

    times_ms = Dict(s => 0.0 for s in stages)
    regs     = Dict(k => 0   for k in knames)
    lmem_b   = Dict(k => 0   for k in knames)
    lmem_tot = Dict(k => 0   for k in knames)
    blk_th   = Dict(k => 0   for k in knames)

    d = prof.device
    for i in eachindex(d.name)
        nm = d.name[i]
        dt = (d.stop[i] - d.start[i]) * 1e3
        st = if occursin("_pack_free_rays_kernel", nm)
            "_pack_free_rays_kernel!"
        elseif occursin("gpu_ode_asolve_kernel", nm)
            "gpu_ode_asolve_kernel"
        elseif occursin("gpu_linear_copy_kernel", nm)
            "gpu_linear_copy_kernel!"
        else
            "Memcpy / Fill"
        end
        times_ms[st] += dt
        if haskey(regs, st)
            !ismissing(d.registers[i]) && (regs[st] = max(regs[st], Int(d.registers[i])))
            if !ismissing(d.local_mem[i])
                lmem_b[st]   = max(lmem_b[st],   Int(d.local_mem[i].thread))
                lmem_tot[st] = max(lmem_tot[st], Int(d.local_mem[i].total))
            end
            if !ismissing(d.block[i])
                blk_th[st] = Int(d.block[i].x) * Int(d.block[i].y) * Int(d.block[i].z)
            end
        end
    end

    hw      = _gpu_hw_specs()
    occ_pct = [_calc_occupancy_pct(hw, blk_th[k], regs[k]) for k in knames]

    ncu_res    = _collect_ncu_diffeqgpu_metrics(n_rays; T = T, g = g, t_max = t_max, theta_max = theta_max)
    k_bytes    = ncu_res.bytes
    k_flops    = ncu_res.flops
    k_ai       = k_flops ./ max.(k_bytes, 1.0)
    k_times_ms = [times_ms[k] for k in knames]
    k_gflops   = [
        let dt = ncu_res.time_ms[i] > 0.0 ? ncu_res.time_ms[i] : k_times_ms[i]
            dt > 0.0 ? k_flops[i] / (dt * 1e6) : 0.0
        end for i in 1:length(knames)
    ]

    return (;
        T = string(T),
        n_rays, g, t_max,
        stages,
        times_ms = [times_ms[s] for s in stages],
        total_ms = sum(values(times_ms)),
        kernel_names = knames,
        kernel_times_ms = k_times_ms,
        registers = [regs[k] for k in knames],
        local_mem_bytes = [lmem_b[k] for k in knames],
        local_mem_total_bytes = [lmem_tot[k] for k in knames],
        block_threads = [blk_th[k] for k in knames],
        occupancy_pct = occ_pct,
        achieved_occ_pct = ncu_res.achieved_occ_pct,
        active_threads_per_warp = ncu_res.active_threads_per_warp,
        warp_eff_pct = ncu_res.warp_eff_pct,
        stall_labels = ncu_res.stall_labels,
        stall_pct = ncu_res.stall_pct,
        flops = k_flops,
        bytes = k_bytes,
        ai = k_ai,
        gflops = k_gflops,
    )
end

function compute_diffeqgpu_profile(;
    n_rays::Int = 100_000,
    g::Float64 = 0.05,
    t_max::Float64 = 1.5,
    theta_max::Float64 = deg2rad(50.0),
)
    hw = _gpu_hw_specs()
    println("\n=== DiffEqGPU Free-Space Ray-Fan Profiling (N=$n_rays, g=$g, $(hw.dev_name)) ===")
    f64 = _profile_diffeqgpu_run(n_rays; T = Float64, g = g, t_max = t_max, theta_max = theta_max)
    f32 = _profile_diffeqgpu_run(n_rays; T = Float32, g = g, t_max = t_max, theta_max = theta_max)

    for (lbl, run) in (("F64", f64), ("F32", f32))
        @printf("  [%s] total=%.2f ms (pack=%.2f, GPUTsit5=%.2f, copy=%.2f, mem=%.2f)\n",
                lbl, run.total_ms, run.times_ms...)
    end
    println("  Kernel registers, occupancy, warp efficiency & F64/F32 speedup:")
    for i in 1:3
        @printf("    %-25s F64: regs=%3d occ=%5.1f%% (ach=%4.1f%%) warp=%5.1f%% | F32: regs=%3d occ=%5.1f%% (ach=%4.1f%%) warp=%5.1f%% | F64/F32=%.2fx\n",
                f64.kernel_names[i],
                f64.registers[i], f64.occupancy_pct[i], f64.achieved_occ_pct[i], f64.warp_eff_pct[i],
                f32.registers[i], f32.occupancy_pct[i], f32.achieved_occ_pct[i], f32.warp_eff_pct[i],
                f64.kernel_times_ms[i] / max(f32.kernel_times_ms[i], 1e-6))
    end
    println("  DiffEqGPU Roofline & Warp Stall metrics (Nsight Compute):")
    for (lbl, run) in (("F64", f64), ("F32", f32))
        for i in 1:3
            @printf("    [%s] %-25s FLOP=%9.2e | DRAM=%9.2e B | AI=%6.2f F/B | %7.2f GFLOP/s\n",
                    lbl, run.kernel_names[i], run.flops[i], run.bytes[i], run.ai[i], run.gflops[i])
        end
    end
    return (; hw, n_rays, g, t_max, f64, f32)
end

# -------------------------------------------------------------------------
# Waveguide Ray-Fan Scaling: CPU vs. Custom GPU (RayTracingGPU)
# (Pure 3D dynamic ray tracing with reflections & caustics; DiffEqGPU unsupported)
# -------------------------------------------------------------------------
function _trace_waveguide_rays_cpu(
    n_rays::Int;
    H::Float64 = 100.0,
    z_s::Float64 = 50.0,
    phi::Float64 = 0.0,
    theta_max::Float64 = deg2rad(50.0),
    t_max::Float64 = 1.5,
    g::Float64 = 0.0,
    reltol::Float64 = 1e-10,
    abstol::Float64 = 1e-12,
)
    ssp = LinearSoundSpeed(1500.0, g)
    env = Environment(
        ssp,
        Domain(
            Boundary(x -> x[3],     PressureRelease()),
            Boundary(x -> H - x[3], Rigid()),
        ),
    )
    x0     = SVector(0.0, 0.0, z_s)
    thetas = range(-theta_max, theta_max; length = n_rays)
    out    = Vector{SVector{18, Float64}}(undef, n_rays)
    nt     = Threads.nthreads()

    @sync for tid in 1:nt
        Threads.@spawn begin
            cb = CallbackSet(
                flat_reflection_callback(save_positions = (false, false)),
                caustic_callback(),
            )
            prob  = ODEProblem(ray_rhs, RayTracing.launch(env, x0, 0.0, phi), (0.0, t_max), env)
            integ = init(
                prob, Tsit5();
                callback = cb,
                save_everystep = false,
                save_start = false,
                save_end = false,
                reltol = reltol,
                abstol = abstol,
            )
            for i in tid:nt:n_rays
                reinit!(integ, RayTracing.launch(env, x0, Float64(thetas[i]), phi); t0 = 0.0, tf = t_max, erase_sol = false)
                solve!(integ)
                u = integ.u
                @inbounds out[i] = SVector{18, Float64}(
                    u[1], u[2], u[3], u[4], u[5], u[6],
                    u[7], u[8], u[9], u[10], u[11], u[12],
                    u[13], u[14], u[15], u[16], u[17], u[18],
                )
            end
        end
    end
    return out
end

function _waveguide_rays_custom_gpu_kernel!(
    out::CuDeviceVector{SVector{18, T}},
    env::RayTracingGPU.Environment{S, B},
    x0::SVector{3, T},
    theta0::T, dtheta::T, phi::T,
    t_max::T, reltol::T, abstol::T, n_rays::Int32,
) where {S, B, T <: AbstractFloat}
    idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if idx <= n_rays
        th     = theta0 + T(idx - Int32(1)) * dtheta
        u      = RayTracingGPU.launch_dynamic(env, x0, th, phi)
        aux    = RayTracingGPU.DynAux{T}(zero(T), Int32(0), Int8(0))
        c0     = RayTracingGPU.sound_speed(env.ssp, x0)
        dt_max = RayTracingGPU.max_dt(env.topo, c0, t_max)
        h_min  = T(1e-9)
        h      = min(dt_max, T(0.01))
        t      = zero(T)
        eps_w  = T === Float32 ? T(1e-6) : T(1e-12)

        k1 = RayTracingGPU.ray_rhs(u, env)
        g0 = RayTracingGPU._wall_g(env.topo, u)

        for _ in 1:100000
            t >= t_max && break
            h = min(h, t_max - t, dt_max)
            u_next, err_vec, k7 = RayTracingGPU.dp5_step(u, k1, env, h)
            err = RayTracingGPU.scaled_err(u, u_next, err_vec, reltol, abstol)
            if err > one(T) && h > h_min
                h = max(h_min, h * max(T(0.2), T(0.9) * RayTracingGPU._step_fac(err)))
                continue
            end

            g1 = RayTracingGPU._wall_g(env.topo, u_next)
            if RayTracingGPU.has_boundary(env.topo) && g0 >= zero(T) && g1 < zero(T)
                dt_w, u_w = RayTracingGPU.locate_crossing(
                    u, k1, env, h, g0, g1,
                    v -> RayTracingGPU._wall_g(env.topo, v),
                    eps_w,
                )
                t += dt_w
                u, aux = RayTracingGPU.reflect_state(u_w, aux, env)
                k1 = RayTracingGPU.ray_rhs(u, env)
                g0 = RayTracingGPU._wall_g(env.topo, u)
                continue
            end

            t  += h
            u   = u_next
            k1  = k7
            g0  = g1
            aux = RayTracingGPU.update_caustics(u, aux)
            fac = err == zero(T) ? T(2.0) : clamp(T(0.9) * RayTracingGPU._step_fac(err), T(0.2), T(2.5))
            h   = clamp(h * fac, h_min, dt_max)
        end
        @inbounds out[idx] = u
    end
    return nothing
end

function _trace_waveguide_rays_custom_gpu(
    n_rays::Int;
    T::Type{<:AbstractFloat} = Float64,
    H::Real = 100.0,
    z_s::Real = 50.0,
    phi::Real = 0.0,
    theta_max::Real = deg2rad(50.0),
    t_max::Real = 1.5,
    g::Real = 0.0,
    reltol::Real = T === Float32 ? 1e-6 : 1e-10,
    abstol::Real = T === Float32 ? 1e-7 : 1e-12,
)
    ssp  = RayTracingGPU.LinearSoundSpeed{T}(T(1500.0), T(g))
    topo = RayTracingGPU.FlatWaveguide(H, RayTracingGPU.PRESSURE_RELEASE, RayTracingGPU.RIGID; T = T)
    env  = RayTracingGPU.Environment(ssp, topo)
    x0     = SVector{3, T}(zero(T), zero(T), T(z_s))
    th_max = T(theta_max)
    theta0 = -th_max
    dtheta = n_rays > 1 ? (T(2) * th_max) / T(n_rays - 1) : zero(T)
    out_d  = CuVector{SVector{18, T}}(undef, n_rays)
    args   = (out_d, env, x0, theta0, dtheta, T(phi), T(t_max), T(reltol), T(abstol), Int32(n_rays))
    k      = @cuda launch=false _waveguide_rays_custom_gpu_kernel!(args...)
    tb     = RayTracingGPU._threads_for(k, n_rays)
    k(args...; threads = tb, blocks = cld(n_rays, tb))
    out = Array(out_d)
    CUDA.unsafe_free!(out_d)
    return out
end

function compute_waveguide_ray_fan_scaling(;
    cpu_counts = [1_000, 5_000, 20_000, 50_000, 200_000, 500_000],
    gpu_counts = [1_000, 5_000, 20_000, 50_000, 200_000, 500_000, 1_000_000, 2_000_000, 5_000_000],
    H::Float64 = 100.0,
    g::Float64 = 0.0,
    t_max::Float64 = 1.5,
    theta_max::Float64 = deg2rad(50.0),
    reps::Int = 3,
)
    nthreads = Threads.nthreads()
    dev_name = CUDA.name(CUDA.device())
    println("\n=== Waveguide Ray-Fan Scaling: CPU ($nthreads threads) vs. Custom GPU ($dev_name, H=$H m, g=$g) ===")

    # Warmup & verify numerical agreement on 1,000 rays
    u_cpu = _trace_waveguide_rays_cpu(1_000; H = H, g = g, t_max = t_max, theta_max = theta_max)
    u_gpu = CUDA.@sync _trace_waveguide_rays_custom_gpu(1_000; T = Float64, H = H, g = g, t_max = t_max, theta_max = theta_max)
    CUDA.@sync _trace_waveguide_rays_custom_gpu(1_000; T = Float32, H = H, g = g, t_max = t_max, theta_max = theta_max)

    err_gpu_cpu = maximum(norm(SVector(u_gpu[i][1], u_gpu[i][2], u_gpu[i][3]) - SVector(u_cpu[i][1], u_cpu[i][2], u_cpu[i][3])) for i in eachindex(u_cpu))
    @printf("  Verification (N=1000, F64): max pos diff vs CPU = %.2e m (Custom GPU)\n", err_gpu_cpu)
    flush(stdout)

    # CPU scaling
    t_cpu = Float64[]
    println("  CPU ($nthreads threads, Float64):")
    for N in cpu_counts
        ts = Vector{Float64}(undef, reps)
        for k in 1:reps
            GC.gc()
            t0 = time_ns()
            _trace_waveguide_rays_cpu(N; H = H, g = g, t_max = t_max, theta_max = theta_max)
            ts[k] = (time_ns() - t0) * 1e-9
        end
        tm = median(ts)
        push!(t_cpu, tm)
        @printf("    N=%7d | median=%.4fs (%.2e rays/s)\n", N, tm, N / tm)
        flush(stdout)
    end

    # Custom GPU scaling (Float64 & Float32)
    t_gpu_f64 = Float64[]
    t_gpu_f32 = Float64[]
    println("  Custom GPU (Float64 & Float32):")
    for N in gpu_counts
        CUDA.reclaim()
        ts_g64 = Vector{Float64}(undef, reps)
        ts_g32 = Vector{Float64}(undef, reps)
        for k in 1:reps
            t0 = time_ns(); CUDA.@sync _trace_waveguide_rays_custom_gpu(N; T = Float64, H = H, g = g, t_max = t_max, theta_max = theta_max); ts_g64[k] = (time_ns() - t0) * 1e-9
            t0 = time_ns(); CUDA.@sync _trace_waveguide_rays_custom_gpu(N; T = Float32, H = H, g = g, t_max = t_max, theta_max = theta_max); ts_g32[k] = (time_ns() - t0) * 1e-9
        end
        mg64, mg32 = median(ts_g64), median(ts_g32)
        push!(t_gpu_f64, mg64)
        push!(t_gpu_f32, mg32)
        @printf("    N=%7d | F64: custom=%.4fs (%.2e rays/s) | F32: custom=%.4fs (%.2e rays/s, %.2fx)\n",
                N, mg64, N / mg64, mg32, N / mg32, mg64 / mg32)
        flush(stdout)
    end

    return (;
        nthreads, dev_name, H, g, t_max,
        cpu_counts = collect(cpu_counts),
        gpu_counts = collect(gpu_counts),
        t_cpu, t_gpu_f64, t_gpu_f32,
        err_gpu_cpu,
    )
end

# -------------------------------------------------------------------------
# Custom CUDA Ray-Fan GPU Profiling (Free-Space & Waveguide, F64 & F32)
# -------------------------------------------------------------------------
function _ncu_custom_fan_stage_name(nm::AbstractString)
    occursin("_free_rays_custom_gpu_kernel", nm)      && return "_free_rays_custom_gpu_kernel!"
    occursin("_waveguide_rays_custom_gpu_kernel", nm) && return "_waveguide_rays_custom_gpu_kernel!"
    return nothing
end

function _collect_ncu_custom_fan_metrics(
    n_rays::Int;
    T::Type{<:AbstractFloat},
    g_free::Float64 = 0.05,
    H::Float64 = 100.0,
    g_wg::Float64 = 0.0,
    t_max::Float64 = 1.5,
    theta_max::Float64 = deg2rad(50.0),
)
    ncu = Sys.which("ncu")
    isnothing(ncu) && error("`ncu` (NVIDIA Nsight Compute) not found on PATH.")

    gpu_file = abspath(joinpath(@__DIR__, "ray_tracing_gpu.jl"))
    T_name   = string(T)

    return mktempdir() do tmpdir
        worker_path = joinpath(tmpdir, "ncu_custom_fan_worker.jl")
        csv_path    = joinpath(tmpdir, "ncu_custom_fan_metrics.csv")

        write(worker_path, """
        using CUDA
        using StaticArrays
        include($(repr(gpu_file)))
        using .RayTracingGPU

        function _free_rays_custom_gpu_kernel!(
            out::CuDeviceVector{SVector{18, T}},
            env::RayTracingGPU.Environment{S, RayTracingGPU.FreeSpace},
            x0::SVector{3, T},
            theta0::T, dtheta::T, phi::T,
            t_max::T, reltol::T, abstol::T, n_rays::Int32,
        ) where {S, T <: AbstractFloat}
            idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
            if idx <= n_rays
                th = theta0 + T(idx - Int32(1)) * dtheta
                u  = RayTracingGPU.launch_dynamic(env, x0, th, phi)
                k1 = RayTracingGPU.ray_rhs(u, env)
                t  = zero(T)
                h  = min(t_max, T(0.01))
                h_min  = T(1e-9)
                dt_max = min(t_max, T(0.1))
                for _ in 1:100000
                    t >= t_max && break
                    h = min(h, t_max - t, dt_max)
                    u_next, err_vec, k7 = RayTracingGPU.dp5_step(u, k1, env, h)
                    err = RayTracingGPU.scaled_err(u, u_next, err_vec, reltol, abstol)
                    if err > one(T) && h > h_min
                        h = max(h_min, h * max(T(0.2), T(0.9) * RayTracingGPU._step_fac(err)))
                        continue
                    end
                    t  += h
                    u   = u_next
                    k1  = k7
                    fac = err == zero(T) ? T(2.0) : clamp(T(0.9) * RayTracingGPU._step_fac(err), T(0.2), T(2.5))
                    h   = clamp(h * fac, h_min, dt_max)
                end
                @inbounds out[idx] = u
            end
            return nothing
        end

        function _waveguide_rays_custom_gpu_kernel!(
            out::CuDeviceVector{SVector{18, T}},
            env::RayTracingGPU.Environment{S, B},
            x0::SVector{3, T},
            theta0::T, dtheta::T, phi::T,
            t_max::T, reltol::T, abstol::T, n_rays::Int32,
        ) where {S, B, T <: AbstractFloat}
            idx = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
            if idx <= n_rays
                th     = theta0 + T(idx - Int32(1)) * dtheta
                u      = RayTracingGPU.launch_dynamic(env, x0, th, phi)
                aux    = RayTracingGPU.DynAux{T}(zero(T), Int32(0), Int8(0))
                c0     = RayTracingGPU.sound_speed(env.ssp, x0)
                dt_max = RayTracingGPU.max_dt(env.topo, c0, t_max)
                h_min  = T(1e-9)
                h      = min(dt_max, T(0.01))
                t      = zero(T)
                eps_w  = T === Float32 ? T(1e-6) : T(1e-12)

                k1 = RayTracingGPU.ray_rhs(u, env)
                g0 = RayTracingGPU._wall_g(env.topo, u)

                for _ in 1:100000
                    t >= t_max && break
                    h = min(h, t_max - t, dt_max)
                    u_next, err_vec, k7 = RayTracingGPU.dp5_step(u, k1, env, h)
                    err = RayTracingGPU.scaled_err(u, u_next, err_vec, reltol, abstol)
                    if err > one(T) && h > h_min
                        h = max(h_min, h * max(T(0.2), T(0.9) * RayTracingGPU._step_fac(err)))
                        continue
                    end

                    g1 = RayTracingGPU._wall_g(env.topo, u_next)
                    if RayTracingGPU.has_boundary(env.topo) && g0 >= zero(T) && g1 < zero(T)
                        dt_w, u_w = RayTracingGPU.locate_crossing(
                            u, k1, env, h, g0, g1,
                            v -> RayTracingGPU._wall_g(env.topo, v),
                            eps_w,
                        )
                        t += dt_w
                        u, aux = RayTracingGPU.reflect_state(u_w, aux, env)
                        k1 = RayTracingGPU.ray_rhs(u, env)
                        g0 = RayTracingGPU._wall_g(env.topo, u)
                        continue
                    end

                    t  += h
                    u   = u_next
                    k1  = k7
                    g0  = g1
                    aux = RayTracingGPU.update_caustics(u, aux)
                    fac = err == zero(T) ? T(2.0) : clamp(T(0.9) * RayTracingGPU._step_fac(err), T(0.2), T(2.5))
                    h   = clamp(h * fac, h_min, dt_max)
                end
                @inbounds out[idx] = u
            end
            return nothing
        end

        function _run_free(n_rays::Int, ::Type{T}) where {T}
            env    = RayTracingGPU.Environment(RayTracingGPU.LinearSoundSpeed{T}(T(1500.0), T($(g_free))), RayTracingGPU.FreeSpace())
            x0     = SVector{3, T}(zero(T), zero(T), T(50.0))
            th_max = T($(theta_max))
            theta0 = -th_max
            dtheta = n_rays > 1 ? (T(2) * th_max) / T(n_rays - 1) : zero(T)
            reltol = T === Float32 ? T(1e-6) : T(1e-10)
            abstol = T === Float32 ? T(1e-7) : T(1e-12)
            out_d  = CuVector{SVector{18, T}}(undef, n_rays)
            tb     = 128
            @cuda threads=tb blocks=cld(n_rays, tb) _free_rays_custom_gpu_kernel!(
                out_d, env, x0, theta0, dtheta, zero(T), T($(t_max)), reltol, abstol, Int32(n_rays),
            )
            out = Array(out_d)
            CUDA.unsafe_free!(out_d)
            return out
        end

        function _run_wg(n_rays::Int, ::Type{T}) where {T}
            ssp  = RayTracingGPU.LinearSoundSpeed{T}(T(1500.0), T($(g_wg)))
            topo = RayTracingGPU.FlatWaveguide($(H), RayTracingGPU.PRESSURE_RELEASE, RayTracingGPU.RIGID; T = T)
            env  = RayTracingGPU.Environment(ssp, topo)
            x0     = SVector{3, T}(zero(T), zero(T), T(50.0))
            th_max = T($(theta_max))
            theta0 = -th_max
            dtheta = n_rays > 1 ? (T(2) * th_max) / T(n_rays - 1) : zero(T)
            reltol = T === Float32 ? T(1e-6) : T(1e-10)
            abstol = T === Float32 ? T(1e-7) : T(1e-12)
            out_d  = CuVector{SVector{18, T}}(undef, n_rays)
            args   = (out_d, env, x0, theta0, dtheta, zero(T), T($(t_max)), reltol, abstol, Int32(n_rays))
            k      = @cuda launch=false _waveguide_rays_custom_gpu_kernel!(args...)
            tb     = RayTracingGPU._threads_for(k, n_rays)
            k(args...; threads = tb, blocks = cld(n_rays, tb))
            out = Array(out_d)
            CUDA.unsafe_free!(out_d)
            return out
        end

        const T = $T_name
        CUDA.@sync _run_free(1_000, T)
        CUDA.@sync _run_wg(1_000, T)

        CUDA.reclaim()
        CUDA.@profile external = true begin
            CUDA.@sync _run_free($(n_rays), T)
            CUDA.@sync _run_wg($(n_rays), T)
        end
        """)

        argv = String[
            ncu, "--profile-from-start", "off", "--csv", "--print-units", "base",
            "--clock-control", "none", "--metrics", _NCU_WARP_METRICS, "--log-file", csv_path,
        ]
        if !endswith(lowercase(ncu), ".bat")
            append!(argv, ("-k", "regex:_free_rays_custom_gpu_kernel|_waveguide_rays_custom_gpu_kernel"))
        end
        append!(argv, Base.julia_cmd().exec)
        proj = Base.active_project()
        !isnothing(proj) && push!(argv, "--project=$proj")
        push!(argv, worker_path)

        println("  [ncu] Collecting Custom CUDA Ray-Fan Roofline, warp-stall & warp-efficiency counters (N=$n_rays, $T_name)...")
        proc     = run(ignorestatus(Cmd(argv)))
        csv_text = isfile(csv_path) ? read(csv_path, String) : ""
        !success(proc) && error("`ncu` failed (exit $(proc.exitcode)):\n$csv_text")

        totals, counts = _parse_ncu_csv_with_counts(csv_text, _ncu_custom_fan_stage_name)
        isempty(totals) && error("`ncu` produced no kernel metrics for Custom CUDA Ray-Fan.")

        knames = (
            "_free_rays_custom_gpu_kernel!",
            "_waveguide_rays_custom_gpu_kernel!",
        )
        gsum(k, m) = get(totals, (k, m), 0.0)
        gavg(k, m) = let c = get(counts, (k, m), 0)
            c > 0 ? get(totals, (k, m), 0.0) / c : 0.0
        end

        k_bytes  = [gsum(k, "dram__bytes.sum") for k in knames]
        k_ncu_ms = [gsum(k, "gpu__time_duration.sum") * 1e-6 for k in knames]
        k_flops  = if T === Float64
            [gsum(k, "smsp__sass_thread_inst_executed_op_dadd_pred_on.sum") +
             gsum(k, "smsp__sass_thread_inst_executed_op_dmul_pred_on.sum") +
             2.0 * gsum(k, "smsp__sass_thread_inst_executed_op_dfma_pred_on.sum") for k in knames]
        else
            [gsum(k, "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum") +
             gsum(k, "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum") +
             2.0 * gsum(k, "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum") for k in knames]
        end

        achieved_occ_pct        = [gavg(k, "sm__warps_active.avg.pct_of_peak_sustained_active") for k in knames]
        active_threads_per_warp = [gavg(k, "smsp__thread_inst_executed_per_inst_executed.ratio") for k in knames]
        warp_eff_pct            = 100.0 .* (active_threads_per_warp ./ 32.0)

        stall_pct = zeros(Float64, length(knames), length(_STALL_LABELS))
        for (i, k) in enumerate(knames)
            m_math = gavg(k, _NCU_STALL_METRICS[1])
            m_mio  = gavg(k, _NCU_STALL_METRICS[2])
            m_long = gavg(k, _NCU_STALL_METRICS[3])
            m_shrt = gavg(k, _NCU_STALL_METRICS[4])
            m_lg   = gavg(k, _NCU_STALL_METRICS[5])
            m_wait = gavg(k, _NCU_STALL_METRICS[6])
            m_elig = gavg(k, _NCU_STALL_METRICS[7]) + gavg(k, _NCU_STALL_METRICS[8])
            raw7   = [m_math, m_mio, m_long, m_shrt, m_lg, m_wait, m_elig]
            s7     = sum(raw7)
            if s7 > 100.0
                raw7 .*= 100.0 / s7
                m_oth = 0.0
            else
                m_oth = 100.0 - s7
            end
            stall_pct[i, 1:7] .= raw7
            stall_pct[i, 8]    = m_oth
        end

        if all(==(0.0), k_flops) || all(==(0.0), k_bytes)
            preview = join(first(collect(eachline(IOBuffer(csv_text))), 25), "\n")
            @warn "ncu parsed zero FLOPs or DRAM bytes; first CSV lines:\n$preview"
        end

        return (;
            bytes = k_bytes,
            flops = k_flops,
            time_ms = k_ncu_ms,
            achieved_occ_pct,
            active_threads_per_warp,
            warp_eff_pct,
            stall_labels = copy(_STALL_LABELS),
            stall_pct,
        )
    end
end

function _profile_custom_fan_run(
    n_rays::Int;
    T::Type{<:AbstractFloat} = Float64,
    g_free::Float64 = 0.05,
    H::Float64 = 100.0,
    g_wg::Float64 = 0.0,
    t_max::Float64 = 1.5,
    theta_max::Float64 = deg2rad(50.0),
)
    # Warmup
    CUDA.@sync _trace_free_rays_custom_gpu(1_000; T = T, g = g_free, t_max = t_max, theta_max = theta_max)
    CUDA.@sync _trace_waveguide_rays_custom_gpu(1_000; T = T, H = H, g = g_wg, t_max = t_max, theta_max = theta_max)

    CUDA.reclaim()
    prof_free = CUDA.@profile external = false begin
        CUDA.@sync _trace_free_rays_custom_gpu(n_rays; T = T, g = g_free, t_max = t_max, theta_max = theta_max)
    end

    CUDA.reclaim()
    prof_wg = CUDA.@profile external = false begin
        CUDA.@sync _trace_waveguide_rays_custom_gpu(n_rays; T = T, H = H, g = g_wg, t_max = t_max, theta_max = theta_max)
    end

    knames = ["_free_rays_custom_gpu_kernel!", "_waveguide_rays_custom_gpu_kernel!"]
    free_times = Dict("kernel" => 0.0, "mem" => 0.0)
    wg_times   = Dict("kernel" => 0.0, "mem" => 0.0)
    regs       = Dict(k => 0 for k in knames)
    lmem_b     = Dict(k => 0 for k in knames)
    lmem_tot   = Dict(k => 0 for k in knames)
    blk_th     = Dict(k => 0 for k in knames)

    for (prof, kname, tdict) in ((prof_free, knames[1], free_times), (prof_wg, knames[2], wg_times))
        d = prof.device
        pat = chop(kname)
        for i in eachindex(d.name)
            nm = d.name[i]
            dt = (d.stop[i] - d.start[i]) * 1e3
            if occursin(pat, nm)
                tdict["kernel"] += dt
                !ismissing(d.registers[i]) && (regs[kname] = max(regs[kname], Int(d.registers[i])))
                if !ismissing(d.local_mem[i])
                    lmem_b[kname]   = max(lmem_b[kname],   Int(d.local_mem[i].thread))
                    lmem_tot[kname] = max(lmem_tot[kname], Int(d.local_mem[i].total))
                end
                if !ismissing(d.block[i])
                    blk_th[kname] = Int(d.block[i].x) * Int(d.block[i].y) * Int(d.block[i].z)
                end
            else
                tdict["mem"] += dt
            end
        end
    end

    hw      = _gpu_hw_specs()
    occ_pct = [_calc_occupancy_pct(hw, blk_th[k], regs[k]) for k in knames]

    ncu_res    = _collect_ncu_custom_fan_metrics(
        n_rays; T = T, g_free = g_free, H = H, g_wg = g_wg, t_max = t_max, theta_max = theta_max,
    )
    k_bytes    = ncu_res.bytes
    k_flops    = ncu_res.flops
    k_ai       = k_flops ./ max.(k_bytes, 1.0)
    k_times_ms = [free_times["kernel"], wg_times["kernel"]]
    k_gflops   = [
        let dt = ncu_res.time_ms[i] > 0.0 ? ncu_res.time_ms[i] : k_times_ms[i]
            dt > 0.0 ? k_flops[i] / (dt * 1e6) : 0.0
        end for i in 1:2
    ]

    return (;
        T = string(T),
        n_rays, g_free, H, g_wg, t_max,
        free_times_ms = [free_times["kernel"], free_times["mem"]],
        free_total_ms = free_times["kernel"] + free_times["mem"],
        wg_times_ms   = [wg_times["kernel"], wg_times["mem"]],
        wg_total_ms   = wg_times["kernel"] + wg_times["mem"],
        kernel_names = knames,
        kernel_times_ms = k_times_ms,
        registers = [regs[k] for k in knames],
        local_mem_bytes = [lmem_b[k] for k in knames],
        local_mem_total_bytes = [lmem_tot[k] for k in knames],
        block_threads = [blk_th[k] for k in knames],
        occupancy_pct = occ_pct,
        achieved_occ_pct = ncu_res.achieved_occ_pct,
        active_threads_per_warp = ncu_res.active_threads_per_warp,
        warp_eff_pct = ncu_res.warp_eff_pct,
        stall_labels = ncu_res.stall_labels,
        stall_pct = ncu_res.stall_pct,
        flops = k_flops,
        bytes = k_bytes,
        ai = k_ai,
        gflops = k_gflops,
    )
end

function compute_custom_fan_profile(;
    n_rays::Int = 100_000,
    g_free::Float64 = 0.05,
    H::Float64 = 100.0,
    g_wg::Float64 = 0.0,
    t_max::Float64 = 1.5,
    theta_max::Float64 = deg2rad(50.0),
)
    hw = _gpu_hw_specs()
    println("\n=== Custom CUDA Ray-Fan Profiling (Free-Space & Waveguide, N=$n_rays, $(hw.dev_name)) ===")
    f64 = _profile_custom_fan_run(n_rays; T = Float64, g_free = g_free, H = H, g_wg = g_wg, t_max = t_max, theta_max = theta_max)
    f32 = _profile_custom_fan_run(n_rays; T = Float32, g_free = g_free, H = H, g_wg = g_wg, t_max = t_max, theta_max = theta_max)

    for (lbl, run) in (("F64", f64), ("F32", f32))
        @printf("  [%s] Free total=%.2f ms (dp5=%.2f, mem=%.2f) | WG total=%.2f ms (dp5=%.2f, mem=%.2f)\n",
                lbl, run.free_total_ms, run.free_times_ms..., run.wg_total_ms, run.wg_times_ms...)
    end
    println("  Kernel registers, occupancy, warp efficiency & F64/F32 speedup:")
    for i in 1:2
        @printf("    %-34s F64: regs=%3d occ=%5.1f%% (ach=%4.1f%%) warp=%5.1f%% | F32: regs=%3d occ=%5.1f%% (ach=%4.1f%%) warp=%5.1f%% | F64/F32=%.2fx\n",
                f64.kernel_names[i],
                f64.registers[i], f64.occupancy_pct[i], f64.achieved_occ_pct[i], f64.warp_eff_pct[i],
                f32.registers[i], f32.occupancy_pct[i], f32.achieved_occ_pct[i], f32.warp_eff_pct[i],
                f64.kernel_times_ms[i] / max(f32.kernel_times_ms[i], 1e-6))
    end
    println("  Custom CUDA Ray-Fan Roofline metrics (Nsight Compute):")
    for (lbl, run) in (("F64", f64), ("F32", f32))
        for i in 1:2
            @printf("    [%s] %-34s FLOP=%9.2e | DRAM=%9.2e B | AI=%6.2f F/B | %7.2f GFLOP/s\n",
                    lbl, run.kernel_names[i], run.flops[i], run.bytes[i], run.ai[i], run.gflops[i])
        end
    end
    return (; hw, n_rays, g_free, H, g_wg, t_max, f64, f32)
end

function parse_recompute_flags(args)
    recompute                   = false
    recompute_gpu               = false
    recompute_lloyd             = false
    recompute_free              = false
    recompute_free_strong       = false
    recompute_weak              = false
    recompute_fan               = false
    recompute_profile_cpu       = false
    recompute_profile_gpu       = false
    recompute_profile_diffeqgpu  = false
    recompute_profile_custom_fan = false
    recompute_diffeqgpu          = false
    recompute_waveguide_fan      = false

    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--recompute-gpu" || arg == "--recompute=gpu"
            recompute_gpu = true
        elseif arg == "--recompute-lloyd" || arg == "--recompute=lloyd"
            recompute_lloyd = true
        elseif arg == "--recompute-free" || arg == "--recompute=free"
            recompute_free = true
        elseif arg == "--recompute-free-strong" || arg == "--recompute=free-strong"
            recompute_free_strong = true
        elseif arg == "--recompute-weak" || arg == "--recompute=weak"
            recompute_weak = true
        elseif arg == "--recompute-fan" || arg == "--recompute=fan"
            recompute_fan = true
        elseif arg == "--recompute-profile" || arg == "--recompute=profile"
            recompute_profile_cpu        = true
            recompute_profile_gpu        = true
            recompute_profile_diffeqgpu  = true
            recompute_profile_custom_fan = true
        elseif arg == "--recompute-profile-cpu" || arg == "--recompute=profile-cpu"
            recompute_profile_cpu = true
        elseif arg == "--recompute-profile-gpu" || arg == "--recompute=profile-gpu"
            recompute_profile_gpu = true
        elseif arg == "--recompute-profile-diffeqgpu" || arg == "--recompute=profile-diffeqgpu"
            recompute_profile_diffeqgpu = true
        elseif arg == "--recompute-profile-custom-fan" || arg == "--recompute=profile-custom-fan"
            recompute_profile_custom_fan = true
        elseif arg == "--recompute-diffeqgpu" || arg == "--recompute=diffeqgpu"
            recompute_diffeqgpu = true
        elseif arg == "--recompute-waveguide-fan" || arg == "--recompute=waveguide-fan"
            recompute_waveguide_fan = true
        elseif arg == "--recompute"
            if i < length(args) && args[i + 1] in ("lloyd", "gpu", "free", "free-strong", "weak", "fan", "profile", "profile-cpu", "profile-gpu", "profile-diffeqgpu", "profile-custom-fan", "diffeqgpu", "waveguide-fan", "all")
                target = args[i + 1]
                i += 1
                if target == "lloyd"
                    recompute_lloyd = true
                elseif target == "gpu"
                    recompute_gpu = true
                elseif target == "free"
                    recompute_free = true
                elseif target == "free-strong"
                    recompute_free_strong = true
                elseif target == "weak"
                    recompute_weak = true
                elseif target == "fan"
                    recompute_fan = true
                elseif target == "profile"
                    recompute_profile_cpu        = true
                    recompute_profile_gpu        = true
                    recompute_profile_diffeqgpu  = true
                    recompute_profile_custom_fan = true
                elseif target == "profile-cpu"
                    recompute_profile_cpu = true
                elseif target == "profile-gpu"
                    recompute_profile_gpu = true
                elseif target == "profile-diffeqgpu"
                    recompute_profile_diffeqgpu = true
                elseif target == "profile-custom-fan"
                    recompute_profile_custom_fan = true
                elseif target == "diffeqgpu"
                    recompute_diffeqgpu = true
                elseif target == "waveguide-fan"
                    recompute_waveguide_fan = true
                else
                    recompute = true
                end
            else
                recompute = true
            end
        end
        i += 1
    end
    return (;
        recompute, recompute_gpu, recompute_lloyd, recompute_free, recompute_free_strong,
        recompute_weak, recompute_fan, recompute_profile_cpu, recompute_profile_gpu,
        recompute_profile_diffeqgpu, recompute_profile_custom_fan, recompute_diffeqgpu,
        recompute_waveguide_fan,
    )
end

function load_or_compute(;
    cache_file::String = CACHE_FILE,
    recompute::Bool = false,
    recompute_gpu::Bool = false,
    recompute_lloyd::Bool = false,
    recompute_free::Bool = false,
    recompute_free_strong::Bool = false,
    recompute_weak::Bool = false,
    recompute_fan::Bool = false,
    recompute_profile::Bool = false,
    recompute_profile_cpu::Bool = false,
    recompute_profile_gpu::Bool = false,
    recompute_profile_diffeqgpu::Bool = false,
    recompute_profile_custom_fan::Bool = false,
    recompute_diffeqgpu::Bool = false,
    recompute_waveguide_fan::Bool = false,
)
    recompute_profile_cpu        |= recompute_profile
    recompute_profile_gpu        |= recompute_profile
    recompute_profile_diffeqgpu  |= recompute_profile
    recompute_profile_custom_fan |= recompute_profile

    has_cache = isfile(cache_file)
    cached    = has_cache ? deserialize(cache_file) : (;)
    get_c(k)  = haskey(cached, k) ? getfield(cached, k) : nothing

    any_sub = recompute_gpu || recompute_lloyd || recompute_free || recompute_free_strong ||
              recompute_weak || recompute_fan || recompute_profile_cpu || recompute_profile_gpu ||
              recompute_profile_diffeqgpu || recompute_profile_custom_fan ||
              recompute_diffeqgpu || recompute_waveguide_fan

    if !recompute && !any_sub && has_cache
        println("Loading cached results from $cache_file")
        return cached
    end

    if !recompute && any_sub
        strong                = get_c(:strong)
        scaling               = get_c(:scaling)
        gpu_f64               = get_c(:gpu_f64)
        gpu_f32               = get_c(:gpu_f32)
        lloyd_strong          = get_c(:lloyd_strong)
        free_strong           = get_c(:free_strong)
        free_scaling          = get_c(:free_scaling)
        free_gpu_f64          = get_c(:free_gpu_f64)
        free_gpu_f32          = get_c(:free_gpu_f32)
        waveguide_weak        = get_c(:waveguide_weak)
        lloyd_weak            = get_c(:lloyd_weak)
        free_weak             = get_c(:free_weak)
        fan_strong            = get_c(:fan_strong)
        fan_weak              = get_c(:fan_weak)
        cpu_profile           = get_c(:cpu_profile)
        gpu_profile           = get_c(:gpu_profile)
        diffeqgpu_profile     = get_c(:diffeqgpu_profile)
        custom_fan_profile    = get_c(:custom_fan_profile)
        diffeqgpu_scaling     = get_c(:diffeqgpu_scaling)
        waveguide_fan_scaling = get_c(:waveguide_fan_scaling)

        if recompute_gpu
            println("Keeping cached CPU results; recomputing GPU benchmarks...")
            gpu_f64      = CUDA.functional() ? compute_gpu_scaling(; problem = "waveguide", T = Float64) : nothing
            gpu_f32      = CUDA.functional() ? compute_gpu_scaling(; problem = "waveguide", T = Float32) : nothing
            free_gpu_f64 = CUDA.functional() ? compute_gpu_scaling(; problem = "free",      T = Float64) : nothing
            free_gpu_f32 = CUDA.functional() ? compute_gpu_scaling(; problem = "free",      T = Float32) : nothing
        end
        if recompute_lloyd
            println("Keeping existing cache; recomputing Lloyd's mirror strong scaling...")
            lloyd_strong = compute_strong_scaling(; problem = "lloyd")
        end
        if recompute_free_strong || recompute_free
            println("Keeping existing cache; recomputing Free-Space CPU strong scaling...")
            free_strong = compute_strong_scaling(; problem = "free")
        end
        if recompute_free
            println("Keeping existing cache; recomputing Free-Space grid scaling (CPU + GPU)...")
            free_scaling = compute_grid_scaling(; problem = "free")
            if !recompute_gpu
                free_gpu_f64 = CUDA.functional() ? compute_gpu_scaling(; problem = "free", T = Float64) : nothing
                free_gpu_f32 = CUDA.functional() ? compute_gpu_scaling(; problem = "free", T = Float32) : nothing
            end
        end
        if recompute_weak
            println("Keeping existing cache; recomputing CPU weak scaling (Waveguide, Lloyd's Mirror, Free Space)...")
            waveguide_weak = compute_weak_scaling(; problem = "waveguide")
            lloyd_weak     = compute_weak_scaling(; problem = "lloyd")
            free_weak      = compute_weak_scaling(; problem = "free")
        end
        if recompute_fan
            println("Keeping existing cache; recomputing Single-Source Massive Ray-Fan strong & weak scaling...")
            fan_strong = compute_fan_strong_scaling()
            fan_weak   = compute_fan_weak_scaling()
        end
        if recompute_profile_cpu
            println("Keeping existing cache; recomputing CPU profiling data...")
            cpu_profile = compute_cpu_profile()
        end
        if recompute_profile_gpu
            println("Keeping existing cache; recomputing GPU profiling data...")
            gpu_profile = CUDA.functional() ? compute_gpu_profile() : nothing
        end
        if recompute_profile_diffeqgpu
            println("Keeping existing cache; recomputing DiffEqGPU Free-Space Ray-Fan profiling (F64 & F32)...")
            diffeqgpu_profile = CUDA.functional() ? compute_diffeqgpu_profile() : nothing
        end
        if recompute_profile_custom_fan
            println("Keeping existing cache; recomputing Custom CUDA Ray-Fan profiling (Free-Space & Waveguide, F64 & F32)...")
            custom_fan_profile = CUDA.functional() ? compute_custom_fan_profile() : nothing
        end
        if recompute_diffeqgpu
            println("Keeping existing cache; recomputing Free-Space Ray-Fan scaling (CPU vs. Custom GPU vs. DiffEqGPU)...")
            diffeqgpu_scaling = CUDA.functional() ? compute_diffeqgpu_ray_scaling() : nothing
        end
        if recompute_waveguide_fan
            println("Keeping existing cache; recomputing Waveguide Ray-Fan scaling (CPU vs. Custom GPU)...")
            waveguide_fan_scaling = CUDA.functional() ? compute_waveguide_ray_fan_scaling() : nothing
        end

        results = (;
            strong, scaling, gpu_f64, gpu_f32, lloyd_strong,
            free_strong, free_scaling, free_gpu_f64, free_gpu_f32,
            waveguide_weak, lloyd_weak, free_weak,
            fan_strong, fan_weak,
            cpu_profile, gpu_profile, diffeqgpu_profile, custom_fan_profile,
            diffeqgpu_scaling, waveguide_fan_scaling,
        )
        serialize(cache_file, results)
        println("Updated $cache_file")
        return results
    end

    strong                = compute_strong_scaling(; problem = "waveguide")
    scaling               = compute_grid_scaling(; problem = "waveguide")
    gpu_f64               = CUDA.functional() ? compute_gpu_scaling(; problem = "waveguide", T = Float64) : nothing
    gpu_f32               = CUDA.functional() ? compute_gpu_scaling(; problem = "waveguide", T = Float32) : nothing
    lloyd_strong          = compute_strong_scaling(; problem = "lloyd")
    free_strong           = compute_strong_scaling(; problem = "free")
    free_scaling          = compute_grid_scaling(; problem = "free")
    free_gpu_f64          = CUDA.functional() ? compute_gpu_scaling(; problem = "free", T = Float64) : nothing
    free_gpu_f32          = CUDA.functional() ? compute_gpu_scaling(; problem = "free", T = Float32) : nothing
    waveguide_weak        = compute_weak_scaling(; problem = "waveguide")
    lloyd_weak            = compute_weak_scaling(; problem = "lloyd")
    free_weak             = compute_weak_scaling(; problem = "free")
    fan_strong            = compute_fan_strong_scaling()
    fan_weak              = compute_fan_weak_scaling()
    cpu_profile           = compute_cpu_profile()
    gpu_profile           = CUDA.functional() ? compute_gpu_profile() : nothing
    diffeqgpu_profile     = CUDA.functional() ? compute_diffeqgpu_profile() : nothing
    custom_fan_profile    = CUDA.functional() ? compute_custom_fan_profile() : nothing
    diffeqgpu_scaling     = CUDA.functional() ? compute_diffeqgpu_ray_scaling() : nothing
    waveguide_fan_scaling = CUDA.functional() ? compute_waveguide_ray_fan_scaling() : nothing

    if !CUDA.functional()
        @warn "CUDA is not functional on this machine; skipping GPU benchmarks."
    end

    results = (;
        strong, scaling, gpu_f64, gpu_f32, lloyd_strong,
        free_strong, free_scaling, free_gpu_f64, free_gpu_f32,
        waveguide_weak, lloyd_weak, free_weak,
        fan_strong, fan_weak,
        cpu_profile, gpu_profile, diffeqgpu_profile, custom_fan_profile,
        diffeqgpu_scaling, waveguide_fan_scaling,
    )
    serialize(cache_file, results)
    println("Saved results to $cache_file")
    return results
end

# -------------------------------------------------------------------------
# Plotting functions — formatted for \documentclass[a4paper,11pt,twoside,pdftex]{article}
# Standard A4 \textwidth ≈ 127 mm (5.0 in); 480 px at 100 dpi ≈ 122 mm (~1:1 scale).
# -------------------------------------------------------------------------
# High-contrast blue-anchored complementary palette (deep navy + vibrant amber + emerald-teal + coral)
const PAL_BLUE  = colorant"#1B4F72"
const PAL_AMBER = colorant"#E67E22"
const PAL_TEAL  = colorant"#16A085"
const PAL_CORAL = colorant"#D94F3D"
const PAL_GRAY  = colorant"#5D6D7E"

const A4_FIG_SIZE   = (480, 315)
const A4_WIDE_SIZE  = (500, 325)
const A4_TWINX_SIZE = (500, 320)
const A4_STYLE = (;
    fontfamily     = "Computer Modern",
    titlefontsize  = 10,
    guidefontsize  = 10,
    tickfontsize   = 9,
    legendfontsize = 8,
    framestyle     = :box,
    margin         = 4Plots.mm,
)

function plot_strong_scaling(
    s;
    title::String = "Waveguide Strong Scaling (8 cores / 16 threads)",
    savepath::String = "waveguide_speedup.pdf",
)
    p = plot(
        s.thread_counts, s.speedup;
        marker = :circle, lw = 2, color = PAL_BLUE, label = "Measured speedup",
        xlabel = raw"Threads $p$", ylabel = raw"Speedup $T_1 / T_p$",
        title = title,
        xticks = s.thread_counts, legend = :topleft,
        size = A4_FIG_SIZE, A4_STYLE...,
    )
    plot!(p, s.thread_counts, Float64.(s.thread_counts); ls = :dash, color = PAL_GRAY, label = "Ideal linear")
    vline!(p, [8]; ls = :dot, lw = 1.8, color = PAL_CORAL, label = "8 physical cores")
    savefig(p, savepath)
    return p
end

function plot_weak_scaling(
    w;
    title::String = "Eigenray Weak Scaling",
    prefix::String = "weak_scaling",
)
    xlab = haskey(w, :n_rays_per_thread) ?
        "Threads \$p\$ (\$N_{\\mathrm{rays}} = $(w.n_rays_per_thread) \\times p\$)" :
        "Threads \$p\$ (\$n_r = $(w.nr_per_thread) \\times p\$)"

    p1 = plot(
        w.thread_counts, w.t_meds;
        marker = :circle, lw = 2, color = PAL_BLUE, label = "Measured runtime",
        xlabel = xlab,
        ylabel = "Runtime [s]",
        title = "$(title) — Runtime",
        xticks = w.thread_counts, ylims = (0, max(maximum(w.t_meds), w.t_meds[1]) * 1.18),
        legend = :topleft,
        size = A4_FIG_SIZE, A4_STYLE...,
    )
    hline!(p1, [w.t_meds[1]]; ls = :dash, color = PAL_GRAY, label = raw"Ideal constant ($T_1$)")
    vline!(p1, [8]; ls = :dot, lw = 1.8, color = PAL_CORAL, label = "8 physical cores")
    savefig(p1, "$(prefix)_runtime.pdf")

    p2 = plot(
        w.thread_counts, w.efficiency;
        marker = :square, lw = 2, color = PAL_TEAL, label = raw"Efficiency ($T_1 / T_p$)",
        xlabel = xlab,
        ylabel = raw"Weak-Scaling Efficiency $T_1 / T_p$",
        title = "$(title) — Efficiency",
        xticks = w.thread_counts, ylims = (0, 1.18),
        legend = :topright,
        size = A4_FIG_SIZE, A4_STYLE...,
    )
    hline!(p2, [1.0]; ls = :dash, color = PAL_GRAY, label = "Ideal (1.0)")
    vline!(p2, [8]; ls = :dot, lw = 1.8, color = PAL_CORAL, label = "8 physical cores")
    savefig(p2, "$(prefix)_efficiency.pdf")

    return (p1, p2)
end

function plot_grid_scaling(
    g_cpu;
    gpu_f64 = nothing,
    gpu_f32 = nothing,
    title::String = "Waveguide Grid Scaling: CPU vs. GPU",
    savepath::String = "waveguide_scaling.pdf",
)
    p = plot(
        g_cpu.Ns, g_cpu.t_meds;
        xscale = :log10, yscale = :log10,
        marker = :circle, lw = 2, color = PAL_BLUE,
        label = "CPU ($(g_cpu.nthreads)T, \$\\alpha = $(round(g_cpu.alpha; digits=2))\$)",
        xlabel = raw"Total Grid Points $N = n_r \times n_z$",
        ylabel = "Runtime [s]",
        title = title,
        legend = :topleft,
        size = A4_FIG_SIZE, A4_STYLE...,
    )
    if !isnothing(gpu_f64)
        plot!(
            p, gpu_f64.Ns, gpu_f64.t_meds;
            marker = :square, lw = 2, color = PAL_AMBER,
            label = "GPU F64 (\$\\alpha = $(round(gpu_f64.alpha; digits=2))\$)",
        )
    end
    if !isnothing(gpu_f32)
        plot!(
            p, gpu_f32.Ns, gpu_f32.t_meds;
            marker = :diamond, lw = 2, color = PAL_TEAL,
            label = "GPU F32 (\$\\alpha = $(round(gpu_f32.alpha; digits=2))\$)",
        )
    end
    savefig(p, savepath)
    return p
end

function plot_cpu_profile(cp; prefix::String = "cpu_profile")
    # 1. Stage time breakdown (%) for Waveguide vs Free Space
    wg   = cp.wg_stages
    fr   = cp.free_stages
    wg_t = [wg.t_setup, wg.t_fan, wg.t_brent, wg.t_dyn]
    fr_t = [fr.t_setup, fr.t_fan, fr.t_brent, fr.t_dyn]
    wg_p = 100.0 .* wg_t ./ max(sum(wg_t), 1e-12)
    fr_p = 100.0 .* fr_t ./ max(sum(fr_t), 1e-12)
    stage_labels = ["Setup", "Kinematic\nFan", "Bracket +\nBrent", "Dynamic\nTrace"]
    x_pos = 1:4

    p1 = bar(
        x_pos .- 0.18, wg_p;
        bar_width = 0.34, color = PAL_BLUE,
        label = @sprintf("Waveguide (%.2f s)", sum(wg_t)),
        xticks = (x_pos, stage_labels),
        ylabel = "Share of CPU Time [%]",
        ylims = (0, max(maximum(wg_p), maximum(fr_p)) * 1.24),
        title = "CPU Stage Breakdown (1 thread)",
        legend = :topright,
        size = A4_FIG_SIZE, A4_STYLE...,
        tickfontsize = 8,
    )
    bar!(
        p1, x_pos .+ 0.18, fr_p;
        bar_width = 0.34, color = PAL_AMBER,
        label = @sprintf("Free Space (%.2f s)", sum(fr_t)),
    )
    savefig(p1, "$(prefix)_stages.pdf")

    # 2. Sampling profile (Profile.@profile, active compute samples only)
    s     = cp.sampling
    ord   = sortperm(s.pcts; rev = true)
    short_cat = Dict(
        "ODE Solver & Callbacks" => "ODE Solver\n& Callbacks",
        "Reflections & AD"       => "Reflections\n& AD",
        "Ray Physics RHS"        => "Physics\nRHS",
        "Root Finding (Brent)"   => "Brent\nRooting",
        "GC & Allocator"         => "GC &\nAllocator",
        "Other / Runtime"        => "Other /\nRuntime",
    )
    cats = [get(short_cat, c, c) for c in s.categories[ord]]
    pcts = s.pcts[ord]
    ymax_b = max(maximum(pcts) * 1.24, 10.0)
    p2 = bar(
        1:length(cats), pcts;
        xticks = (1:length(cats), cats),
        ylabel = "Active CPU Time [%]",
        ylims = (0, ymax_b),
        color = PAL_BLUE, legend = false,
        title = "CPU Function Sampling ($(s.total_samples) active samples)",
        size = A4_WIDE_SIZE, A4_STYLE...,
        tickfontsize = 8,
        bottom_margin = 5Plots.mm,
    )
    for (idx, val) in enumerate(pcts)
        annotate!(p2, idx, val + ymax_b * 0.035,
                  text(@sprintf("%.1f%%", val), 8, "Computer Modern", :center))
    end
    savefig(p2, "$(prefix)_sampling.pdf")

    # 3. Per-range column runtime (exposes O(r^2) load imbalance)
    r_v = wg.r_vals
    c_t = wg.col_times .* 1e3  # ms
    r2_scale = sum(c_t .* (r_v .^ 2)) / max(sum(r_v .^ 4), 1e-12)
    p3 = plot(
        r_v, c_t;
        lw = 2, marker = :circle, ms = 2.5, color = PAL_BLUE,
        label = "Measured column time",
        xlabel = raw"Receiver Range $r$ [m]",
        ylabel = "Column Runtime [ms]",
        title = "CPU Work Skew Across Range Columns (Waveguide)",
        legend = :topleft,
        size = A4_FIG_SIZE, A4_STYLE...,
    )
    plot!(p3, r_v, r2_scale .* (r_v .^ 2); ls = :dash, lw = 1.8, color = PAL_AMBER, label = raw"$O(r^2)$ trend")
    savefig(p3, "$(prefix)_load_skew.pdf")

    # 4. GC overhead (%) and heap allocation rate (GB/s) vs threads
    ths = cp.gc_threads
    p4 = plot(
        ths, cp.alloc_gbs;
        marker = :circle, lw = 2, color = PAL_BLUE,
        label = "Alloc rate [GB/s]",
        xlabel = raw"CPU Threads $p$",
        ylabel = "Heap Alloc Rate [GB/s]",
        xticks = ths,
        ylims = (0, max(maximum(cp.alloc_gbs) * 1.28, 0.5)),
        title = "CPU Heap Allocation Rate & GC Time vs. Threads",
        legend = :topleft,
        size = A4_TWINX_SIZE, A4_STYLE...,
        right_margin = 14Plots.mm,
    )
    p4_r = twinx(p4)
    plot!(
        p4_r, ths, cp.gc_pcts;
        marker = :square, lw = 2, ls = :dash, color = PAL_AMBER,
        label = "GC time [%]",
        ylabel = "Stop-the-World GC [%]",
        ylims = (0, max(maximum(cp.gc_pcts) * 1.38, 10.0)),
        legend = :topright,
        fontfamily = "Computer Modern",
        guidefontsize = 10, tickfontsize = 9, legendfontsize = 8,
    )
    savefig(p4, "$(prefix)_gc_alloc.pdf")

    return (p1, p2, p3, p4)
end

function plot_gpu_profile(gp; prefix::String = "gpu_profile", title_tag::String = "GPU")
    hw  = gp.hw
    w64 = gp.wg_f64
    w32 = gp.wg_f32
    f64 = gp.free_f64

    # 1. Per-stage GPU time breakdown (%) across Waveguide F64, Waveguide F32, Free F64
    short_stages = ["Fan", "Bracket", "Brent", "Dynamic", "Memcpy/\nFill"]
    p_w64 = 100.0 .* w64.times_ms ./ max(w64.total_ms, 1e-12)
    p_w32 = 100.0 .* w32.times_ms ./ max(w32.total_ms, 1e-12)
    p_f64 = 100.0 .* f64.times_ms ./ max(f64.total_ms, 1e-12)
    x_s   = 1:5

    p1 = bar(
        x_s .- 0.26, p_w64;
        bar_width = 0.24, color = PAL_BLUE,
        label = @sprintf("WG F64 (%.1f ms)", w64.total_ms),
        xticks = (x_s, short_stages),
        ylabel = "Share of GPU Time [%]",
        ylims = (0, 114),
        title = "$(title_tag) Kernel & Transfer Breakdown\n($(hw.dev_name))",
        legend = :topleft,
        size = A4_FIG_SIZE, A4_STYLE...,
        tickfontsize = 8, top_margin = 5Plots.mm,
    )
    bar!(p1, x_s,        p_w32; bar_width = 0.24, color = PAL_AMBER,
         label = @sprintf("WG F32 (%.1f ms)", w32.total_ms))
    bar!(p1, x_s .+ 0.26, p_f64; bar_width = 0.24, color = PAL_TEAL,
         label = @sprintf("Free F64 (%.1f ms)", f64.total_ms))
    savefig(p1, "$(prefix)_breakdown.pdf")

    # 2. Compute-bound vs Memory-bound empirical test: F64 -> F32 speedup per kernel
    k_short  = title_tag == "DiffEqGPU" ? ["fan\n(GPUTsit5)", "bracket", "brent\n(GPUTsit5)", "dynamic\n(GPUTsit5)"] : ["fan", "bracket", "brent", "eigenray\npressure"]
    speedups = [w64.times_ms[i] / max(w32.times_ms[i], 1e-6) for i in 1:4]
    colors_b = [sp <= 2.5 ? PAL_AMBER : PAL_BLUE for sp in speedups]
    ymax_sp  = max(maximum(speedups) * 1.40, 6.0)

    p2 = bar(
        1:4, speedups;
        color = colors_b, label = false,
        xticks = (1:4, k_short),
        ylabel = raw"F64 / F32 Kernel Speedup [$\times$]",
        ylims = (0, ymax_sp),
        title = "$(title_tag) Compute vs. Memory Bound\n(F64 \$\\to\$ F32 Speedup)",
        legend = :topleft,
        size = A4_FIG_SIZE, A4_STYLE...,
        tickfontsize = 8, top_margin = 5Plots.mm,
    )
    hline!(p2, [2.0]; ls = :dash, lw = 1.6, color = :black, label = raw"$2\times$ Mem-BW limit")
    for (i, sp) in enumerate(speedups)
        tag = sp <= 2.5 ? "Mem-bound" : "Compute-bound"
        y_ann = max(sp, 2.0) + ymax_sp * 0.085
        annotate!(p2, i, y_ann,
                  text(@sprintf("%.1fx\n(%s)", sp, tag), 8, "Computer Modern", :center))
    end
    savefig(p2, "$(prefix)_f64_vs_f32.pdf")

    # 3. GPU Roofline Model (Waveguide Float64 vs Float32)
    ai_grid   = 10.0 .^ range(-2.0, 4.0; length = 300)
    roof_fp64 = min.(hw.peak_bw_gbs .* ai_grid, hw.peak_fp64_gflops)
    roof_fp32 = min.(hw.peak_bw_gbs .* ai_grid, hw.peak_fp32_gflops)
    ridge64   = hw.peak_fp64_gflops / hw.peak_bw_gbs

    p3 = plot(
        ai_grid, roof_fp32;
        xscale = :log10, yscale = :log10,
        lw = 1.6, ls = :dash, color = :gray60,
        label = @sprintf("FP32 Roof (%.1f TFLOP/s)", hw.peak_fp32_gflops / 1e3),
        xlabel = "Arithmetic Intensity [FLOP / Byte]",
        ylabel = "Performance [GFLOP/s]",
        xlims = (1e-2, 1e4),
        ylims = (1e-1, hw.peak_fp32_gflops * 4.0),
        title = "$(title_tag) Roofline: F64 (filled) vs. F32 (open)\n(Nsight Compute, BW = $(round(Int, hw.peak_bw_gbs)) GB/s)",
        legend = :topleft,
        size = A4_WIDE_SIZE, A4_STYLE...,
        legendfontsize = 7, top_margin = 5Plots.mm,
    )
    plot!(p3, ai_grid, roof_fp64; lw = 2.2, color = :black,
          label = @sprintf("FP64 Roof (%.0f GFLOP/s)", hw.peak_fp64_gflops))
    vline!(p3, [ridge64]; ls = :dot, color = :gray40,
           label = @sprintf("FP64 ridge (%.2f F/B)", ridge64))

    markers = [:circle, :diamond, :square, :utriangle]
    kcolors = [PAL_TEAL, PAL_BLUE, PAL_AMBER, PAL_CORAL]
    klabels = ["fan", "bracket", "brent", "dyn"]
    y_mults_64 = [0.38, 0.38, 0.38, 0.38]
    y_mults_32 = [2.4,  2.4,  2.4,  2.4]
    x_mults_64 = title_tag == "DiffEqGPU" ? [0.85, 1.0, 1.25, 1.0] : [1.0, 1.0, 1.35, 0.70]
    x_mults_32 = title_tag == "DiffEqGPU" ? [0.75, 1.0, 1.15, 1.0] : [1.0, 1.0, 1.0, 0.90]
    for i in 1:4
        ai64 = clamp(w64.ai[i], 1.5e-2, 7e3)
        gf64 = clamp(w64.gflops[i], 1.5e-1, hw.peak_fp64_gflops * 1.1)
        ai32 = clamp(w32.ai[i], 1.5e-2, 7e3)
        gf32 = clamp(w32.gflops[i], 1.5e-1, hw.peak_fp32_gflops * 1.1)

        plot!(p3, [ai64, ai32], [gf64, gf32]; ls = :dot, lw = 1.2, color = kcolors[i], label = false)
        scatter!(p3, [ai64], [gf64]; marker = markers[i], ms = 6, color = kcolors[i],
                 markerstrokecolor = :black, markerstrokewidth = 0.8, label = false)
        scatter!(p3, [ai32], [gf32]; marker = markers[i], ms = 6, color = :white,
                 markerstrokecolor = kcolors[i], markerstrokewidth = 1.6, label = false)

        annotate!(p3, ai64 * x_mults_64[i], gf64 * y_mults_64[i],
                  text("$(klabels[i]) (64)", 7, "Computer Modern", :center, kcolors[i]))
        annotate!(p3, ai32 * x_mults_32[i], gf32 * y_mults_32[i],
                  text("$(klabels[i]) (32)", 7, "Computer Modern", :center, kcolors[i]))
    end
    savefig(p3, "$(prefix)_roofline.pdf")

    # 4. Registers per thread & theoretical occupancy (Waveguide Float64)
    ymax_r = max(maximum(w64.registers) * 1.32, 64.0)
    p4 = bar(
        (1:4) .- 0.18, Float64.(w64.registers);
        bar_width = 0.34, color = PAL_BLUE,
        label = "Registers / thread",
        xticks = (1:4, k_short),
        ylabel = "Registers / Thread",
        ylims = (0, ymax_r),
        title = "$(title_tag) Register Pressure & Occupancy\n(Waveguide F64)",
        legend = :topleft,
        size = A4_TWINX_SIZE, A4_STYLE...,
        tickfontsize = 8, top_margin = 5Plots.mm, right_margin = 14Plots.mm,
    )
    for i in 1:4
        spill_str = w64.local_mem_bytes[i] > 0 ? "\n($(w64.local_mem_bytes[i])B spill)" : ""
        annotate!(p4, i - 0.18, w64.registers[i] + ymax_r * 0.055,
                  text("$(w64.registers[i])$spill_str", 7, "Computer Modern", :center))
    end
    p4_r = twinx(p4)
    bar!(
        p4_r, (1:4) .+ 0.18, w64.occupancy_pct;
        bar_width = 0.34, color = PAL_AMBER,
        label = "Occupancy [%]",
        ylabel = "Theoretical Occupancy [%]",
        ylims = (0, 122.0),
        legend = :topright,
        fontfamily = "Computer Modern",
        guidefontsize = 10, tickfontsize = 9, legendfontsize = 8,
    )
    savefig(p4, "$(prefix)_occupancy.pdf")

    return (p1, p2, p3, p4)
end

function plot_free_space_ray_fan_scaling(res; prefix::String = "free_space_ray_fan")
    sub = "(\$g = $(res.g)\\,\\mathrm{s}^{-1}\$, $(res.dev_name))"

    all_t = vcat(res.t_cpu, res.t_gpu_f64, res.t_deq_f64, res.t_gpu_f32, res.t_deq_f32)
    t_lo  = 10.0^floor(log10(minimum(all_t) * 0.6))
    t_hi  = 10.0^ceil(log10(maximum(all_t) * 8.0))

    p1 = plot(
        res.cpu_counts, res.t_cpu;
        xscale = :log10, yscale = :log10,
        marker = :circle, lw = 2.0, color = PAL_BLUE,
        label = "CPU ($(res.nthreads)T, Tsit5 F64)",
        xlabel = raw"Number of 3D Dynamic Rays $N$",
        ylabel = "Runtime [s]",
        ylims = (t_lo, t_hi),
        title = "Free-Space Ray-Fan Runtime\n$(sub)",
        legend = :topleft,
        size = A4_FIG_SIZE, A4_STYLE...,
        legendfontsize = 7, top_margin = 5Plots.mm,
    )
    plot!(p1, res.gpu_counts, res.t_gpu_f64; marker = :square, lw = 2.0, color = PAL_AMBER,
          label = "Custom CUDA (DP5 F64)")
    plot!(p1, res.gpu_counts, res.t_deq_f64; marker = :diamond, lw = 2.0, color = PAL_TEAL,
          label = "DiffEqGPU (GPUTsit5 F64)")
    plot!(p1, res.gpu_counts, res.t_gpu_f32; marker = :square, lw = 1.6, ls = :dash,
          color = PAL_AMBER, markercolor = :white, markerstrokecolor = PAL_AMBER,
          label = "Custom CUDA (DP5 F32)")
    plot!(p1, res.gpu_counts, res.t_deq_f32; marker = :diamond, lw = 1.6, ls = :dash,
          color = PAL_TEAL, markercolor = :white, markerstrokecolor = PAL_TEAL,
          label = "DiffEqGPU (GPUTsit5 F32)")
    savefig(p1, "$(prefix)_runtime.pdf")

    tp_cpu = res.cpu_counts ./ res.t_cpu
    tp_g64 = res.gpu_counts ./ res.t_gpu_f64
    tp_d64 = res.gpu_counts ./ res.t_deq_f64
    tp_g32 = res.gpu_counts ./ res.t_gpu_f32
    tp_d32 = res.gpu_counts ./ res.t_deq_f32
    all_tp = vcat(tp_cpu, tp_g64, tp_d64, tp_g32, tp_d32)
    tp_lo  = 10.0^floor(log10(minimum(all_tp) * 0.4))
    tp_hi  = 10.0^ceil(log10(maximum(all_tp) * 2.5))

    p2 = plot(
        res.cpu_counts, tp_cpu;
        xscale = :log10, yscale = :log10,
        marker = :circle, lw = 2.0, color = PAL_BLUE,
        label = "CPU ($(res.nthreads)T, F64)",
        xlabel = raw"Number of 3D Dynamic Rays $N$",
        ylabel = "Throughput [rays/s]",
        ylims = (tp_lo, tp_hi),
        title = "Free-Space Ray-Fan Throughput\n$(sub)",
        legend = :top, legend_columns = 2,
        size = A4_FIG_SIZE, A4_STYLE...,
        legendfontsize = 7, top_margin = 5Plots.mm,
    )
    plot!(p2, res.gpu_counts, tp_g64; marker = :square, lw = 2.0, color = PAL_AMBER,
          label = "Custom CUDA F64")
    plot!(p2, res.gpu_counts, tp_d64; marker = :diamond, lw = 2.0, color = PAL_TEAL,
          label = "DiffEqGPU F64")
    plot!(p2, res.gpu_counts, tp_g32; marker = :square, lw = 1.6, ls = :dash,
          color = PAL_AMBER, markercolor = :white, markerstrokecolor = PAL_AMBER,
          label = "Custom CUDA F32")
    plot!(p2, res.gpu_counts, tp_d32; marker = :diamond, lw = 1.6, ls = :dash,
          color = PAL_TEAL, markercolor = :white, markerstrokecolor = PAL_TEAL,
          label = "DiffEqGPU F32")
    savefig(p2, "$(prefix)_throughput.pdf")

    return (p1, p2)
end

function plot_diffeqgpu_profile(dp; prefix::String = "diffeqgpu_profile")
    hw  = dp.hw
    f64 = dp.f64
    f32 = dp.f32

    # 1. Per-stage DiffEqGPU time breakdown (%) for F64 vs F32
    short_stages = ["Pack", "GPUTsit5\nSolve", "Copy\nView", "Memcpy/\nFill"]
    p_f64 = 100.0 .* f64.times_ms ./ max(f64.total_ms, 1e-12)
    p_f32 = 100.0 .* f32.times_ms ./ max(f32.total_ms, 1e-12)
    x_s   = 1:4

    p1 = bar(
        x_s .- 0.18, p_f64;
        bar_width = 0.34, color = PAL_BLUE,
        label = @sprintf("Free-Space F64 (%.1f ms)", f64.total_ms),
        xticks = (x_s, short_stages),
        ylabel = "Share of GPU Time [%]",
        ylims = (0, 114),
        title = "DiffEqGPU Kernel & Transfer Breakdown\n($(hw.dev_name), \$N = $(dp.n_rays)\$)",
        legend = :topright,
        size = A4_FIG_SIZE, A4_STYLE...,
        tickfontsize = 8, top_margin = 5Plots.mm,
    )
    bar!(p1, x_s .+ 0.18, p_f32; bar_width = 0.34, color = PAL_AMBER,
         label = @sprintf("Free-Space F32 (%.1f ms)", f32.total_ms))
    savefig(p1, "$(prefix)_breakdown.pdf")

    # 2. Compute-bound vs Memory-bound empirical test: F64 -> F32 speedup per DiffEqGPU kernel
    k_short  = ["Pack", "GPUTsit5\nSolve", "Copy\nView"]
    speedups = [f64.kernel_times_ms[i] / max(f32.kernel_times_ms[i], 1e-6) for i in 1:3]
    colors_b = [sp <= 2.5 ? PAL_AMBER : PAL_BLUE for sp in speedups]
    ymax_sp  = max(maximum(speedups) * 1.55, 4.5)

    p2 = bar(
        1:3, speedups;
        bar_width = 0.52, color = colors_b, label = false,
        xticks = (1:3, k_short),
        ylabel = raw"F64 / F32 Kernel Speedup [$\times$]",
        ylims = (0, ymax_sp),
        title = "DiffEqGPU Compute vs. Memory Bound\n(F64 \$\\to\$ F32 Kernel Speedup)",
        legend = :topleft,
        size = A4_FIG_SIZE, A4_STYLE...,
        tickfontsize = 8, top_margin = 5Plots.mm,
    )
    hline!(p2, [2.0]; ls = :dash, lw = 1.6, color = :black, label = raw"$2\times$ Mem-BW limit")
    for (i, sp) in enumerate(speedups)
        tag = sp <= 2.5 ? "Mem-bound" : "Compute-bound"
        y_ann = max(sp, 2.0) + ymax_sp * 0.10
        annotate!(p2, i, y_ann,
                  text(@sprintf("%.2fx\n(%s)", sp, tag), 8, "Computer Modern", :center))
    end
    savefig(p2, "$(prefix)_f64_vs_f32.pdf")

    # 3. DiffEqGPU Roofline Model (Free-Space Ray-Fan F64 vs F32)
    ai_grid   = 10.0 .^ range(-2.0, 4.0; length = 300)
    roof_fp64 = min.(hw.peak_bw_gbs .* ai_grid, hw.peak_fp64_gflops)
    roof_fp32 = min.(hw.peak_bw_gbs .* ai_grid, hw.peak_fp32_gflops)
    ridge64   = hw.peak_fp64_gflops / hw.peak_bw_gbs

    p3 = plot(
        ai_grid, roof_fp32;
        xscale = :log10, yscale = :log10,
        lw = 1.6, ls = :dash, color = :gray60,
        label = @sprintf("FP32 Roof (%.1f TFLOP/s)", hw.peak_fp32_gflops / 1e3),
        xlabel = "Arithmetic Intensity [FLOP / Byte]",
        ylabel = "Performance [GFLOP/s]",
        xlims = (1e-2, 1e4),
        ylims = (1e-1, hw.peak_fp32_gflops * 4.0),
        title = "DiffEqGPU Roofline: F64 (filled) vs. F32 (open)\n(Nsight Compute, BW = $(round(Int, hw.peak_bw_gbs)) GB/s)",
        legend = :topleft,
        size = A4_WIDE_SIZE, A4_STYLE...,
        legendfontsize = 7, top_margin = 5Plots.mm,
    )
    plot!(p3, ai_grid, roof_fp64; lw = 2.2, color = :black,
          label = @sprintf("FP64 Roof (%.0f GFLOP/s)", hw.peak_fp64_gflops))
    vline!(p3, [ridge64]; ls = :dot, color = :gray40,
           label = @sprintf("FP64 ridge (%.2f F/B)", ridge64))

    markers    = [:circle, :diamond, :square]
    kcolors    = [PAL_TEAL, PAL_BLUE, PAL_AMBER]
    klabels    = ["pack", "GPUTsit5", "copy"]
    y_mults_64 = [0.34, 0.24, 0.38]
    y_mults_32 = [0.11, 2.75, 2.40]
    x_mults_64 = [1.80, 0.40, 1.00]
    x_mults_32 = [0.95, 1.55, 1.00]
    for i in 1:3
        (f64.flops[i] <= 0.0 && f32.flops[i] <= 0.0) && continue
        ai64 = clamp(f64.ai[i], 1.5e-2, 7e3)
        gf64 = clamp(f64.gflops[i], 1.5e-1, hw.peak_fp64_gflops * 1.1)
        ai32 = clamp(f32.ai[i], 1.5e-2, 7e3)
        gf32 = clamp(f32.gflops[i], 1.5e-1, hw.peak_fp32_gflops * 1.1)

        if f64.flops[i] > 0.0 && f32.flops[i] > 0.0
            plot!(p3, [ai64, ai32], [gf64, gf32]; ls = :dot, lw = 1.2, color = kcolors[i], label = false)
        end
        if f64.flops[i] > 0.0
            scatter!(p3, [ai64], [gf64]; marker = markers[i], ms = 6, color = kcolors[i],
                     markerstrokecolor = :black, markerstrokewidth = 0.8, label = false)
            annotate!(p3, ai64 * x_mults_64[i], gf64 * y_mults_64[i],
                      text("$(klabels[i]) (64)", 7, "Computer Modern", :center, kcolors[i]))
        end
        if f32.flops[i] > 0.0
            scatter!(p3, [ai32], [gf32]; marker = markers[i], ms = 6, color = :white,
                     markerstrokecolor = kcolors[i], markerstrokewidth = 1.6, label = false)
            annotate!(p3, ai32 * x_mults_32[i], gf32 * y_mults_32[i],
                      text("$(klabels[i]) (32)", 7, "Computer Modern", :center, kcolors[i]))
        end
    end
    savefig(p3, "$(prefix)_roofline.pdf")

    # 4. Registers per thread & occupancy (Theoretical vs Achieved, F64 & F32)
    occ_labels = ["Pack\nF64", "Pack\nF32", "GPUTsit5\nF64", "GPUTsit5\nF32", "Copy\nF64", "Copy\nF32"]
    occ_regs   = [f64.registers[1], f32.registers[1], f64.registers[2], f32.registers[2], f64.registers[3], f32.registers[3]]
    occ_spills = [f64.local_mem_bytes[1], f32.local_mem_bytes[1], f64.local_mem_bytes[2], f32.local_mem_bytes[2], f64.local_mem_bytes[3], f32.local_mem_bytes[3]]
    occ_theo   = [f64.occupancy_pct[1], f32.occupancy_pct[1], f64.occupancy_pct[2], f32.occupancy_pct[2], f64.occupancy_pct[3], f32.occupancy_pct[3]]
    occ_ach    = [f64.achieved_occ_pct[1], f32.achieved_occ_pct[1], f64.achieved_occ_pct[2], f32.achieved_occ_pct[2], f64.achieved_occ_pct[3], f32.achieved_occ_pct[3]]
    x_o        = 1:6
    ymax_r     = max(maximum(occ_regs) * 1.44, 64.0)

    p4 = bar(
        x_o .- 0.24, Float64.(occ_regs);
        bar_width = 0.22, color = PAL_BLUE,
        label = "Registers / thread",
        xticks = (x_o, occ_labels),
        ylabel = "Registers / Thread",
        ylims = (0, ymax_r),
        title = "DiffEqGPU Register Pressure & Occupancy\n(Free-Space Ray-Fan, F64 & F32)",
        legend = :topleft,
        size = A4_TWINX_SIZE, A4_STYLE...,
        tickfontsize = 7, top_margin = 5Plots.mm, right_margin = 14Plots.mm,
    )
    for i in x_o
        spill_str = occ_spills[i] > 0 ? "\n($(occ_spills[i])B)" : ""
        annotate!(p4, i - 0.24, occ_regs[i] + ymax_r * 0.045,
                  text("$(occ_regs[i])$spill_str", 7, "Computer Modern", :center))
    end
    p4_r = twinx(p4)
    bar!(
        p4_r, x_o, occ_theo;
        bar_width = 0.22, color = PAL_AMBER,
        label = "Theoretical Occ. [%]",
        ylabel = "Occupancy [%]",
        ylims = (0, 128.0),
        legend = :topright,
        fontfamily = "Computer Modern",
        guidefontsize = 10, tickfontsize = 9, legendfontsize = 7,
    )
    bar!(
        p4_r, x_o .+ 0.24, occ_ach;
        bar_width = 0.22, color = PAL_TEAL,
        label = "Achieved Occ. [%]",
    )
    savefig(p4, "$(prefix)_occupancy.pdf")

    # 5. SIMT Warp Execution Efficiency (Active Threads / 32, Nsight Compute)
    w_labels = ["pack", "GPUTsit5", "copy"]
    x_w      = 1:3
    p5 = bar(
        x_w .- 0.18, f64.warp_eff_pct;
        bar_width = 0.34, color = PAL_BLUE,
        label = "Free-Space F64",
        xticks = (x_w, w_labels),
        ylabel = "Warp Execution Efficiency [%]",
        ylims = (0, 130.0),
        title = "DiffEqGPU SIMT Warp Execution Efficiency\n(Active Threads / 32, Nsight Compute)",
        legend = :top, legend_columns = 2,
        size = A4_FIG_SIZE, A4_STYLE...,
        tickfontsize = 9, top_margin = 5Plots.mm,
    )
    bar!(p5, x_w .+ 0.18, f32.warp_eff_pct;
         bar_width = 0.34, color = PAL_AMBER, label = "Free-Space F32")
    hline!(p5, [100.0]; ls = :dash, lw = 1.4, color = PAL_GRAY, label = false)
    for i in x_w
        for (val, dx, col) in ((f64.warp_eff_pct[i], -0.18, PAL_BLUE), (f32.warp_eff_pct[i], 0.18, PAL_AMBER))
            if val >= 90.0 && val < 98.5
                annotate!(p5, i + dx, val - 7.5,
                          text(@sprintf("%.0f%%", val), 8, "Computer Modern", :center, :white))
            else
                annotate!(p5, i + dx, max(val, 100.0) + 4.5,
                          text(@sprintf("%.0f%%", val), 8, "Computer Modern", :center, col))
            end
        end
    end
    savefig(p5, "$(prefix)_warp_efficiency.pdf")

    # 6. Warp Stall Breakdown (Nsight Compute) — F64 vs F32 side-by-side stacked bars
    stall_xlabels = ["pack", "GPU\nTsit5", "copy"]
    stall_colors = [
        colorant"#D94F3D", # Math Pipe
        colorant"#C0392B", # MIO / FP64
        colorant"#1B4F72", # Mem Latency
        colorant"#16A085", # SFU / Short
        colorant"#E67E22", # Mem Queue
        colorant"#7D3C98", # Exec Dep
        colorant"#27AE60", # Eligible
        colorant"#5D6D7E", # Other
    ]

    function _stall_panel(mat, ttl; show_ylabel::Bool, show_legend::Bool)
        nk = size(mat, 1)
        ns = size(mat, 2)
        pp = plot(;
            xticks = (1:nk, stall_xlabels),
            xlims = (0.35, nk + 0.65),
            ylims = (0, 102),
            ylabel = show_ylabel ? "Share of Stalled Warps [%]" : "",
            title = ttl,
            legend = show_legend ? :outertopright : false,
            A4_STYLE...,
            tickfontsize = 8,
            legendfontsize = 7,
            top_margin = 5Plots.mm,
        )
        cum = zeros(Float64, nk)
        # Draw bottom-to-top; pass legend labels in reverse order or normal order
        for s in 1:ns
            vals = mat[:, s]
            top  = cum .+ vals
            for k in 1:nk
                x0, x1 = k - 0.34, k + 0.34
                y0, y1 = cum[k], top[k]
                if y1 > y0
                    plot!(
                        pp,
                        Shape([x0, x1, x1, x0], [y0, y0, y1, y1]);
                        fillcolor = stall_colors[s],
                        linecolor = :white,
                        linewidth = 0.6,
                        label = false,
                    )
                end
            end
            cum .= top
        end
        if show_legend
            for s in ns:-1:1
                plot!(pp, [NaN], [NaN]; seriestype = :bar, color = stall_colors[s],
                      linecolor = :black, lw = 0.4, label = f64.stall_labels[s])
            end
        end
        return pp
    end

    ps_64 = _stall_panel(f64.stall_pct, "Free-Space F64"; show_ylabel = true,  show_legend = false)
    ps_32 = _stall_panel(f32.stall_pct, "Free-Space F32"; show_ylabel = false, show_legend = true)
    p6 = plot(
        ps_64, ps_32;
        layout = Plots.grid(1, 2; widths = [0.42, 0.58]),
        plot_title = "DiffEqGPU Warp Stall Breakdown (Nsight Compute)",
        plot_titlefontfamily = "Computer Modern",
        plot_titlefontsize = 10,
        size = (520, 315),
        margin = 3Plots.mm,
    )
    savefig(p6, "$(prefix)_stalls.pdf")

    return (p1, p2, p3, p4, p5, p6)
end

function plot_custom_fan_profile(cp; prefix::String = "custom_fan_profile")
    hw  = cp.hw
    f64 = cp.f64
    f32 = cp.f32

    # 1. Per-stage Custom CUDA Ray-Fan time breakdown (%) for Free-Space & Waveguide (F64 & F32)
    short_stages = ["DP5\nKernel", "Memcpy/\nFill"]
    p_fr64 = 100.0 .* f64.free_times_ms ./ max(f64.free_total_ms, 1e-12)
    p_fr32 = 100.0 .* f32.free_times_ms ./ max(f32.free_total_ms, 1e-12)
    p_wg64 = 100.0 .* f64.wg_times_ms   ./ max(f64.wg_total_ms,   1e-12)
    p_wg32 = 100.0 .* f32.wg_times_ms   ./ max(f32.wg_total_ms,   1e-12)
    x_s    = 1:2

    p1 = bar(
        x_s .- 0.27, p_fr64;
        bar_width = 0.17, color = PAL_BLUE,
        label = @sprintf("Free F64 (%.1f ms)", f64.free_total_ms),
        xticks = (x_s, short_stages),
        xlims = (0.35, 2.65),
        ylabel = "Share of GPU Time [%]",
        ylims = (0, 128),
        title = "Custom CUDA Ray-Fan Breakdown\n($(hw.dev_name), \$N = $(cp.n_rays)\$)",
        legend = :top, legend_columns = 2,
        size = A4_FIG_SIZE, A4_STYLE...,
        tickfontsize = 9, legendfontsize = 7, top_margin = 5Plots.mm,
    )
    bar!(p1, x_s .- 0.09, p_fr32; bar_width = 0.17, color = PAL_AMBER,
         label = @sprintf("Free F32 (%.1f ms)", f32.free_total_ms))
    bar!(p1, x_s .+ 0.09, p_wg64; bar_width = 0.17, color = PAL_TEAL,
         label = @sprintf("WG F64 (%.1f ms)", f64.wg_total_ms))
    bar!(p1, x_s .+ 0.27, p_wg32; bar_width = 0.17, color = PAL_CORAL,
         label = @sprintf("WG F32 (%.1f ms)", f32.wg_total_ms))
    savefig(p1, "$(prefix)_breakdown.pdf")

    # 2. Compute-bound vs Memory-bound empirical test: F64 -> F32 speedup per kernel
    k_short  = ["Free-Space\nDP5", "Waveguide\nDP5"]
    speedups = [f64.kernel_times_ms[i] / max(f32.kernel_times_ms[i], 1e-6) for i in 1:2]
    colors_b = [sp <= 2.5 ? PAL_AMBER : PAL_BLUE for sp in speedups]
    ymax_sp  = max(maximum(speedups) * 1.38, 6.0)

    p2 = bar(
        1:2, speedups;
        bar_width = 0.45, color = colors_b, label = false,
        xticks = (1:2, k_short),
        xlims = (0.35, 2.65),
        ylabel = raw"F64 / F32 Kernel Speedup [$\times$]",
        ylims = (0, ymax_sp),
        title = "Custom CUDA Ray-Fan: Compute vs. Memory Bound\n(F64 \$\\to\$ F32 Kernel Speedup)",
        legend = :topright,
        size = A4_FIG_SIZE, A4_STYLE...,
        tickfontsize = 9, top_margin = 5Plots.mm,
    )
    hline!(p2, [2.0]; ls = :dash, lw = 1.6, color = :black, label = raw"$2\times$ Mem-BW limit")
    for (i, sp) in enumerate(speedups)
        tag = sp <= 2.5 ? "Mem-bound" : "Compute-bound"
        y_ann = max(sp, 2.0) + ymax_sp * 0.08
        annotate!(p2, i, y_ann,
                  text(@sprintf("%.1fx\n(%s)", sp, tag), 8, "Computer Modern", :center))
    end
    savefig(p2, "$(prefix)_f64_vs_f32.pdf")

    # 3. Custom CUDA Ray-Fan Roofline Model (Free-Space & Waveguide, F64 vs F32)
    ai_grid   = 10.0 .^ range(-2.0, 4.0; length = 300)
    roof_fp64 = min.(hw.peak_bw_gbs .* ai_grid, hw.peak_fp64_gflops)
    roof_fp32 = min.(hw.peak_bw_gbs .* ai_grid, hw.peak_fp32_gflops)
    ridge64   = hw.peak_fp64_gflops / hw.peak_bw_gbs

    p3 = plot(
        ai_grid, roof_fp32;
        xscale = :log10, yscale = :log10,
        lw = 1.6, ls = :dash, color = :gray60,
        label = @sprintf("FP32 Roof (%.1f TFLOP/s)", hw.peak_fp32_gflops / 1e3),
        xlabel = "Arithmetic Intensity [FLOP / Byte]",
        ylabel = "Performance [GFLOP/s]",
        xlims = (1e-2, 1e4),
        ylims = (1e-1, hw.peak_fp32_gflops * 4.0),
        title = "Custom CUDA Ray-Fan Roofline: F64 (filled) vs. F32 (open)\n(Nsight Compute, BW = $(round(Int, hw.peak_bw_gbs)) GB/s)",
        legend = :topleft,
        size = A4_WIDE_SIZE, A4_STYLE...,
        legendfontsize = 7, top_margin = 5Plots.mm,
    )
    plot!(p3, ai_grid, roof_fp64; lw = 2.2, color = :black,
          label = @sprintf("FP64 Roof (%.0f GFLOP/s)", hw.peak_fp64_gflops))
    vline!(p3, [ridge64]; ls = :dot, color = :gray40,
           label = @sprintf("FP64 ridge (%.2f F/B)", ridge64))

    markers    = [:circle, :utriangle]
    kcolors    = [PAL_BLUE, PAL_CORAL]
    klabels    = ["Free DP5", "WG DP5"]
    y_mults_64 = [0.35, 0.35]
    y_mults_32 = [1.55, 0.42]
    x_mults_64 = [0.28, 4.20]
    x_mults_32 = [3.80, 3.80]
    for i in 1:2
        ai64 = clamp(f64.ai[i], 1.5e-2, 7e3)
        gf64 = clamp(f64.gflops[i], 1.5e-1, hw.peak_fp64_gflops * 1.1)
        ai32 = clamp(f32.ai[i], 1.5e-2, 7e3)
        gf32 = clamp(f32.gflops[i], 1.5e-1, hw.peak_fp32_gflops * 1.1)

        plot!(p3, [ai64, ai32], [gf64, gf32]; ls = :dot, lw = 1.2, color = kcolors[i], label = false)
        scatter!(p3, [ai64], [gf64]; marker = markers[i], ms = 6, color = kcolors[i],
                 markerstrokecolor = :black, markerstrokewidth = 0.8, label = false)
        scatter!(p3, [ai32], [gf32]; marker = markers[i], ms = 6, color = :white,
                 markerstrokecolor = kcolors[i], markerstrokewidth = 1.6, label = false)

        annotate!(p3, ai64 * x_mults_64[i], gf64 * y_mults_64[i],
                  text("$(klabels[i]) (64)", 7, "Computer Modern", :center, kcolors[i]))
        annotate!(p3, ai32 * x_mults_32[i], gf32 * y_mults_32[i],
                  text("$(klabels[i]) (32)", 7, "Computer Modern", :center, kcolors[i]))
    end
    savefig(p3, "$(prefix)_roofline.pdf")

    # 4. Registers per thread & occupancy (Theoretical vs Achieved, F64 & F32)
    occ_labels = ["Free\nF64", "Free\nF32", "WG\nF64", "WG\nF32"]
    occ_regs   = [f64.registers[1], f32.registers[1], f64.registers[2], f32.registers[2]]
    occ_spills = [f64.local_mem_bytes[1], f32.local_mem_bytes[1], f64.local_mem_bytes[2], f32.local_mem_bytes[2]]
    occ_theo   = [f64.occupancy_pct[1], f32.occupancy_pct[1], f64.occupancy_pct[2], f32.occupancy_pct[2]]
    occ_ach    = [f64.achieved_occ_pct[1], f32.achieved_occ_pct[1], f64.achieved_occ_pct[2], f32.achieved_occ_pct[2]]
    x_o        = 1:4
    ymax_r     = max(maximum(occ_regs) * 1.44, 64.0)

    p4 = bar(
        x_o .- 0.24, Float64.(occ_regs);
        bar_width = 0.22, color = PAL_BLUE,
        label = "Registers / thread",
        xticks = (x_o, occ_labels),
        ylabel = "Registers / Thread",
        ylims = (0, ymax_r),
        title = "Custom CUDA Ray-Fan Register Pressure & Occupancy\n(Free-Space & Waveguide, F64 & F32)",
        legend = :topleft,
        size = A4_TWINX_SIZE, A4_STYLE...,
        tickfontsize = 8, top_margin = 5Plots.mm, right_margin = 14Plots.mm,
    )
    for i in x_o
        spill_str = occ_spills[i] > 0 ? "\n($(occ_spills[i])B)" : ""
        annotate!(p4, i - 0.24, occ_regs[i] + ymax_r * 0.045,
                  text("$(occ_regs[i])$spill_str", 7, "Computer Modern", :center))
    end
    p4_r = twinx(p4)
    bar!(
        p4_r, x_o, occ_theo;
        bar_width = 0.22, color = PAL_AMBER,
        label = "Theoretical Occ. [%]",
        ylabel = "Occupancy [%]",
        ylims = (0, 128.0),
        legend = :topright,
        fontfamily = "Computer Modern",
        guidefontsize = 10, tickfontsize = 9, legendfontsize = 7,
    )
    bar!(
        p4_r, x_o .+ 0.24, occ_ach;
        bar_width = 0.22, color = PAL_TEAL,
        label = "Achieved Occ. [%]",
    )
    savefig(p4, "$(prefix)_occupancy.pdf")

    # 5. SIMT Warp Execution Efficiency (Active Threads / 32, Nsight Compute)
    w_labels = ["Free-Space\nDP5", "Waveguide\nDP5"]
    x_w      = 1:2
    p5 = bar(
        x_w .- 0.16, f64.warp_eff_pct;
        bar_width = 0.30, color = PAL_BLUE,
        label = "Float64",
        xticks = (x_w, w_labels),
        xlims = (0.35, 2.65),
        ylabel = "Warp Execution Efficiency [%]",
        ylims = (0, 130.0),
        title = "Custom CUDA Ray-Fan SIMT Warp Efficiency\n(Active Threads / 32, Nsight Compute)",
        legend = :top, legend_columns = 2,
        size = A4_FIG_SIZE, A4_STYLE...,
        tickfontsize = 9, top_margin = 5Plots.mm,
    )
    bar!(p5, x_w .+ 0.16, f32.warp_eff_pct;
         bar_width = 0.30, color = PAL_AMBER, label = "Float32")
    hline!(p5, [100.0]; ls = :dash, lw = 1.4, color = PAL_GRAY, label = false)
    for i in x_w
        for (val, dx, col) in ((f64.warp_eff_pct[i], -0.16, PAL_BLUE), (f32.warp_eff_pct[i], 0.16, PAL_AMBER))
            if val >= 90.0 && val < 98.5
                annotate!(p5, i + dx, val - 7.5,
                          text(@sprintf("%.0f%%", val), 8, "Computer Modern", :center, :white))
            else
                annotate!(p5, i + dx, val >= 98.5 ? max(val, 100.0) + 4.5 : val + 4.5,
                          text(@sprintf("%.0f%%", val), 8, "Computer Modern", :center, col))
            end
        end
    end
    savefig(p5, "$(prefix)_warp_efficiency.pdf")

    # 6. Warp Stall Breakdown (Nsight Compute) — F64 vs F32 side-by-side stacked bars
    stall_xlabels = ["Free\nDP5", "WG\nDP5"]
    stall_colors = [
        colorant"#D94F3D", # Math Pipe
        colorant"#C0392B", # MIO / FP64
        colorant"#1B4F72", # Mem Latency
        colorant"#16A085", # SFU / Short
        colorant"#E67E22", # Mem Queue
        colorant"#7D3C98", # Exec Dep
        colorant"#27AE60", # Eligible
        colorant"#5D6D7E", # Other
    ]

    function _stall_panel_c(mat, ttl; show_ylabel::Bool, show_legend::Bool)
        nk = size(mat, 1)
        ns = size(mat, 2)
        pp = plot(;
            xticks = (1:nk, stall_xlabels),
            xlims = (0.35, nk + 0.65),
            ylims = (0, 102),
            ylabel = show_ylabel ? "Share of Stalled Warps [%]" : "",
            title = ttl,
            legend = show_legend ? :outertopright : false,
            A4_STYLE...,
            tickfontsize = 8,
            legendfontsize = 7,
            top_margin = 5Plots.mm,
        )
        cum = zeros(Float64, nk)
        for s in 1:ns
            vals = mat[:, s]
            top  = cum .+ vals
            for k in 1:nk
                x0, x1 = k - 0.30, k + 0.30
                y0, y1 = cum[k], top[k]
                if y1 > y0
                    plot!(
                        pp,
                        Shape([x0, x1, x1, x0], [y0, y0, y1, y1]);
                        fillcolor = stall_colors[s],
                        linecolor = :white,
                        linewidth = 0.6,
                        label = false,
                    )
                end
            end
            cum .= top
        end
        if show_legend
            for s in ns:-1:1
                plot!(pp, [NaN], [NaN]; seriestype = :bar, color = stall_colors[s],
                      linecolor = :black, lw = 0.4, label = f64.stall_labels[s])
            end
        end
        return pp
    end

    ps_64 = _stall_panel_c(f64.stall_pct, "Custom CUDA F64"; show_ylabel = true,  show_legend = false)
    ps_32 = _stall_panel_c(f32.stall_pct, "Custom CUDA F32"; show_ylabel = false, show_legend = true)
    p6 = plot(
        ps_64, ps_32;
        layout = Plots.grid(1, 2; widths = [0.42, 0.58]),
        plot_title = "Custom CUDA Ray-Fan Warp Stall Breakdown (Nsight Compute)",
        plot_titlefontfamily = "Computer Modern",
        plot_titlefontsize = 10,
        size = (520, 315),
        margin = 3Plots.mm,
    )
    savefig(p6, "$(prefix)_stalls.pdf")

    return (p1, p2, p3, p4, p5, p6)
end

function plot_waveguide_ray_fan_scaling(res; prefix::String = "waveguide_ray_fan")
    sub = res.g == 0.0 ?
        "(\$H = $(round(Int, res.H))\\,\\mathrm{m}\$, $(res.dev_name))" :
        "(\$H = $(round(Int, res.H))\\,\\mathrm{m}\$, \$g = $(res.g)\\,\\mathrm{s}^{-1}\$, $(res.dev_name))"

    all_t = vcat(res.t_cpu, res.t_gpu_f64, res.t_gpu_f32)
    t_lo  = 10.0^floor(log10(minimum(all_t) * 0.6))
    t_hi  = 10.0^ceil(log10(maximum(all_t) * 3.0))

    p1 = plot(
        res.cpu_counts, res.t_cpu;
        xscale = :log10, yscale = :log10,
        marker = :circle, lw = 2.0, color = PAL_BLUE,
        label = "CPU ($(res.nthreads)T, Tsit5 F64)",
        xlabel = raw"Number of 3D Dynamic Rays $N$",
        ylabel = "Runtime [s]",
        ylims = (t_lo, t_hi),
        title = "Waveguide Ray-Fan Runtime\n$(sub)",
        legend = :topleft,
        size = A4_FIG_SIZE, A4_STYLE...,
        legendfontsize = 7, top_margin = 5Plots.mm,
    )
    plot!(p1, res.gpu_counts, res.t_gpu_f64; marker = :square, lw = 2.0, color = PAL_AMBER,
          label = "Custom CUDA (DP5 F64)")
    plot!(p1, res.gpu_counts, res.t_gpu_f32; marker = :square, lw = 1.6, ls = :dash,
          color = PAL_AMBER, markercolor = :white, markerstrokecolor = PAL_AMBER,
          label = "Custom CUDA (DP5 F32)")
    savefig(p1, "$(prefix)_runtime.pdf")

    tp_cpu = res.cpu_counts ./ res.t_cpu
    tp_g64 = res.gpu_counts ./ res.t_gpu_f64
    tp_g32 = res.gpu_counts ./ res.t_gpu_f32
    all_tp = vcat(tp_cpu, tp_g64, tp_g32)
    tp_lo  = 10.0^floor(log10(minimum(all_tp) * 0.5))
    tp_hi  = 10.0^ceil(log10(maximum(all_tp) * 10.0))

    p2 = plot(
        res.cpu_counts, tp_cpu;
        xscale = :log10, yscale = :log10,
        marker = :circle, lw = 2.0, color = PAL_BLUE,
        label = "CPU ($(res.nthreads)T, F64)",
        xlabel = raw"Number of 3D Dynamic Rays $N$",
        ylabel = "Throughput [rays/s]",
        ylims = (tp_lo, tp_hi),
        title = "Waveguide Ray-Fan Throughput\n$(sub)",
        legend = :topleft,
        size = A4_FIG_SIZE, A4_STYLE...,
        legendfontsize = 7, top_margin = 5Plots.mm,
    )
    plot!(p2, res.gpu_counts, tp_g64; marker = :square, lw = 2.0, color = PAL_AMBER,
          label = "Custom CUDA F64")
    plot!(p2, res.gpu_counts, tp_g32; marker = :square, lw = 1.6, ls = :dash,
          color = PAL_AMBER, markercolor = :white, markerstrokecolor = PAL_AMBER,
          label = "Custom CUDA F32")
    savefig(p2, "$(prefix)_throughput.pdf")

    return (p1, p2)
end

if abspath(PROGRAM_FILE) == @__FILE__()
    flags   = parse_recompute_flags(ARGS)
    results = load_or_compute(;
        recompute                    = flags.recompute,
        recompute_gpu                = flags.recompute_gpu,
        recompute_lloyd              = flags.recompute_lloyd,
        recompute_free               = flags.recompute_free,
        recompute_free_strong        = flags.recompute_free_strong,
        recompute_weak               = flags.recompute_weak,
        recompute_fan                = flags.recompute_fan,
        recompute_profile_cpu        = flags.recompute_profile_cpu,
        recompute_profile_gpu        = flags.recompute_profile_gpu,
        recompute_profile_diffeqgpu  = flags.recompute_profile_diffeqgpu,
        recompute_profile_custom_fan = flags.recompute_profile_custom_fan,
        recompute_diffeqgpu          = flags.recompute_diffeqgpu,
        recompute_waveguide_fan      = flags.recompute_waveguide_fan,
    )

    strong                = haskey(results, :strong)                ? results.strong                : nothing
    scaling               = haskey(results, :scaling)               ? results.scaling               : nothing
    gpu_f64               = haskey(results, :gpu_f64)               ? results.gpu_f64               : nothing
    gpu_f32               = haskey(results, :gpu_f32)               ? results.gpu_f32               : nothing
    lloyd_strong          = haskey(results, :lloyd_strong)          ? results.lloyd_strong          : nothing
    free_strong           = haskey(results, :free_strong)           ? results.free_strong           : nothing
    free_scaling          = haskey(results, :free_scaling)          ? results.free_scaling          : nothing
    free_gpu_f64          = haskey(results, :free_gpu_f64)          ? results.free_gpu_f64          : nothing
    free_gpu_f32          = haskey(results, :free_gpu_f32)          ? results.free_gpu_f32          : nothing
    waveguide_weak        = haskey(results, :waveguide_weak)        ? results.waveguide_weak        : nothing
    lloyd_weak            = haskey(results, :lloyd_weak)            ? results.lloyd_weak            : nothing
    free_weak             = haskey(results, :free_weak)             ? results.free_weak             : nothing
    fan_strong            = haskey(results, :fan_strong)            ? results.fan_strong            : nothing
    fan_weak              = haskey(results, :fan_weak)              ? results.fan_weak              : nothing
    cpu_profile           = haskey(results, :cpu_profile)           ? results.cpu_profile           : nothing
    gpu_profile           = haskey(results, :gpu_profile)           ? results.gpu_profile           : nothing
    diffeqgpu_profile     = haskey(results, :diffeqgpu_profile)     ? results.diffeqgpu_profile     : nothing
    custom_fan_profile    = haskey(results, :custom_fan_profile)    ? results.custom_fan_profile    : nothing
    diffeqgpu_scaling     = haskey(results, :diffeqgpu_scaling)     ? results.diffeqgpu_scaling     : nothing
    waveguide_fan_scaling = haskey(results, :waveguide_fan_scaling) ? results.waveguide_fan_scaling : nothing

    any_subset = flags.recompute_lloyd || flags.recompute_free || flags.recompute_free_strong ||
                 flags.recompute_weak || flags.recompute_fan || flags.recompute_profile_cpu ||
                 flags.recompute_profile_gpu || flags.recompute_profile_diffeqgpu ||
                 flags.recompute_profile_custom_fan || flags.recompute_diffeqgpu ||
                 flags.recompute_waveguide_fan
    show_all   = !any_subset || flags.recompute || flags.recompute_gpu

    if show_all && !isnothing(strong)
        p_spd = plot_strong_scaling(strong)
        display(p_spd)
    end
    if show_all && !isnothing(scaling)
        p_scl = plot_grid_scaling(scaling; gpu_f64 = gpu_f64, gpu_f32 = gpu_f32)
        display(p_scl)
    end
    if (show_all || flags.recompute_free || flags.recompute_free_strong) && !isnothing(free_strong)
        p_free_spd = plot_strong_scaling(
            free_strong;
            title = "Free-Space Strong Scaling (8 cores / 16 threads)",
            savepath = "free_space_speedup.pdf",
        )
        display(p_free_spd)
    end
    if (show_all || flags.recompute_free) && !isnothing(free_scaling)
        p_free = plot_grid_scaling(
            free_scaling;
            gpu_f64 = free_gpu_f64,
            gpu_f32 = free_gpu_f32,
            title = "Free-Space Grid Scaling: CPU vs. GPU",
            savepath = "free_space_scaling.pdf",
        )
        display(p_free)
    end
    if (show_all || flags.recompute_lloyd) && !isnothing(lloyd_strong)
        p_lloyd = plot_strong_scaling(
            lloyd_strong;
            title = "Lloyd's Mirror Strong Scaling (8 cores / 16 threads)",
            savepath = "lloyds_mirror_speedup.pdf",
        )
        display(p_lloyd)
    end
    if (show_all || flags.recompute_weak) && !isnothing(waveguide_weak)
        for p in plot_weak_scaling(waveguide_weak; title = "Waveguide Weak Scaling", prefix = "waveguide_weak_scaling")
            display(p)
        end
    end
    if (show_all || flags.recompute_weak) && !isnothing(lloyd_weak)
        for p in plot_weak_scaling(lloyd_weak; title = "Lloyd's Mirror Weak Scaling", prefix = "lloyds_mirror_weak_scaling")
            display(p)
        end
    end
    if (show_all || flags.recompute_weak) && !isnothing(free_weak)
        for p in plot_weak_scaling(free_weak; title = "Free-Space Weak Scaling", prefix = "free_space_weak_scaling")
            display(p)
        end
    end
    if (show_all || flags.recompute_fan) && !isnothing(fan_strong)
        p_fan_strong = plot_strong_scaling(
            fan_strong;
            title = "Ray-Fan Strong Scaling ($(fan_strong.n_rays) rays, 8C / 16T)",
            savepath = "fan_strong_scaling.pdf",
        )
        display(p_fan_strong)
    end
    if (show_all || flags.recompute_fan) && !isnothing(fan_weak)
        for p in plot_weak_scaling(fan_weak; title = "Ray-Fan Weak Scaling", prefix = "fan_weak_scaling")
            display(p)
        end
    end
    if (show_all || flags.recompute_profile_cpu) && !isnothing(cpu_profile)
        for p in plot_cpu_profile(cpu_profile; prefix = "cpu_profile")
            display(p)
        end
    end
    if (show_all || flags.recompute_profile_gpu) && !isnothing(gpu_profile)
        for p in plot_gpu_profile(gpu_profile; prefix = "gpu_profile")
            display(p)
        end
    end
    if (show_all || flags.recompute_profile_diffeqgpu) && !isnothing(diffeqgpu_profile)
        for p in plot_diffeqgpu_profile(diffeqgpu_profile; prefix = "diffeqgpu_profile")
            display(p)
        end
    end
    if (show_all || flags.recompute_profile_custom_fan) && !isnothing(custom_fan_profile)
        for p in plot_custom_fan_profile(custom_fan_profile; prefix = "custom_fan_profile")
            display(p)
        end
    end
    if (show_all || flags.recompute_diffeqgpu) && !isnothing(diffeqgpu_scaling)
        for p in plot_free_space_ray_fan_scaling(diffeqgpu_scaling; prefix = "free_space_ray_fan")
            display(p)
        end
    end
    if (show_all || flags.recompute_waveguide_fan) && !isnothing(waveguide_fan_scaling)
        for p in plot_waveguide_ray_fan_scaling(waveguide_fan_scaling; prefix = "waveguide_ray_fan")
            display(p)
        end
    end
end