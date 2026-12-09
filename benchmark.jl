@isdefined(RayTracing) || include("ray_tracing.jl")
using .RayTracing
using StaticArrays
using DifferentialEquations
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

        for j in 1:nz
            z1 = Float64(z[j])
            eigs = find_eigenrays_kinematic(
                z_cached, thetas, z1, r1, x0, phi, integ_kin, integ_dyn;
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
@isdefined(RayTracingGPU) || include("ray_tracing_gpu.jl")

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

function parse_recompute_flags(args)
    recompute             = false
    recompute_gpu         = false
    recompute_lloyd       = false
    recompute_free        = false
    recompute_free_strong = false
    recompute_weak        = false
    recompute_fan         = false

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
        elseif arg == "--recompute"
            if i < length(args) && args[i + 1] in ("lloyd", "gpu", "free", "free-strong", "weak", "fan", "all")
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
                else
                    recompute = true
                end
            else
                recompute = true
            end
        end
        i += 1
    end
    return (; recompute, recompute_gpu, recompute_lloyd, recompute_free, recompute_free_strong, recompute_weak, recompute_fan)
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
)
    has_cache = isfile(cache_file)
    cached    = has_cache ? deserialize(cache_file) : (;)
    get_c(k)  = haskey(cached, k) ? getfield(cached, k) : nothing

    if !recompute && !recompute_gpu && !recompute_lloyd && !recompute_free && !recompute_free_strong && !recompute_weak && !recompute_fan && has_cache
        println("Loading cached results from $cache_file")
        return cached
    end

    if !recompute && (recompute_gpu || recompute_lloyd || recompute_free || recompute_free_strong || recompute_weak || recompute_fan)
        strong         = get_c(:strong)
        scaling        = get_c(:scaling)
        gpu_f64        = get_c(:gpu_f64)
        gpu_f32        = get_c(:gpu_f32)
        lloyd_strong   = get_c(:lloyd_strong)
        free_strong    = get_c(:free_strong)
        free_scaling   = get_c(:free_scaling)
        free_gpu_f64   = get_c(:free_gpu_f64)
        free_gpu_f32   = get_c(:free_gpu_f32)
        waveguide_weak = get_c(:waveguide_weak)
        lloyd_weak     = get_c(:lloyd_weak)
        free_weak      = get_c(:free_weak)
        fan_strong     = get_c(:fan_strong)
        fan_weak       = get_c(:fan_weak)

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

        results = (;
            strong, scaling, gpu_f64, gpu_f32, lloyd_strong,
            free_strong, free_scaling, free_gpu_f64, free_gpu_f32,
            waveguide_weak, lloyd_weak, free_weak,
            fan_strong, fan_weak,
        )
        serialize(cache_file, results)
        println("Updated $cache_file")
        return results
    end

    strong         = compute_strong_scaling(; problem = "waveguide")
    scaling        = compute_grid_scaling(; problem = "waveguide")
    gpu_f64        = CUDA.functional() ? compute_gpu_scaling(; problem = "waveguide", T = Float64) : nothing
    gpu_f32        = CUDA.functional() ? compute_gpu_scaling(; problem = "waveguide", T = Float32) : nothing
    lloyd_strong   = compute_strong_scaling(; problem = "lloyd")
    free_strong    = compute_strong_scaling(; problem = "free")
    free_scaling   = compute_grid_scaling(; problem = "free")
    free_gpu_f64   = CUDA.functional() ? compute_gpu_scaling(; problem = "free", T = Float64) : nothing
    free_gpu_f32   = CUDA.functional() ? compute_gpu_scaling(; problem = "free", T = Float32) : nothing
    waveguide_weak = compute_weak_scaling(; problem = "waveguide")
    lloyd_weak     = compute_weak_scaling(; problem = "lloyd")
    free_weak      = compute_weak_scaling(; problem = "free")
    fan_strong     = compute_fan_strong_scaling()
    fan_weak       = compute_fan_weak_scaling()

    if !CUDA.functional()
        @warn "CUDA is not functional on this machine; skipping GPU benchmarks."
    end

    results = (;
        strong, scaling, gpu_f64, gpu_f32, lloyd_strong,
        free_strong, free_scaling, free_gpu_f64, free_gpu_f32,
        waveguide_weak, lloyd_weak, free_weak,
        fan_strong, fan_weak,
    )
    serialize(cache_file, results)
    println("Saved results to $cache_file")
    return results
end

# -------------------------------------------------------------------------
# Plotting functions
# -------------------------------------------------------------------------
function plot_strong_scaling(
    s;
    title::String = "Waveguide Eigenray Strong Scaling (8 cores / 16 threads)",
    savepath::String = "waveguide_speedup.pdf",
)
    p = plot(
        s.thread_counts, s.speedup;
        marker = :circle, lw = 2, label = "Measured speedup",
        xlabel = "Threads", ylabel = "Speedup (T₁ / Tₚ)",
        title = title,
        xticks = s.thread_counts, legend = :topleft, framestyle = :box,
    )
    plot!(p, s.thread_counts, Float64.(s.thread_counts); ls = :dash, color = :gray, label = "Ideal linear")
    vline!(p, [8]; ls = :dot, color = :red, label = "8 physical cores")
    savefig(p, savepath)
    return p
end

function plot_weak_scaling(
    w;
    title::String = "Eigenray Weak Scaling (8 cores / 16 threads)",
    savepath::String = "weak_scaling.pdf",
)
    xlab = haskey(w, :n_rays_per_thread) ?
        "Threads (N_rays = $(w.n_rays_per_thread) × p)" :
        "Threads (nr = $(w.nr_per_thread) × p)"

    p1 = plot(
        w.thread_counts, w.t_meds;
        marker = :circle, lw = 2, label = "Measured runtime",
        xlabel = xlab,
        ylabel = "Runtime [s]",
        title = "(a) Runtime vs. Threads",
        xticks = w.thread_counts, ylims = (0, max(maximum(w.t_meds), w.t_meds[1]) * 1.15),
        legend = :topleft, framestyle = :box,
    )
    hline!(p1, [w.t_meds[1]]; ls = :dash, color = :gray, label = "Ideal constant (T₁)")
    vline!(p1, [8]; ls = :dot, color = :red, label = "8 physical cores")

    p2 = plot(
        w.thread_counts, w.efficiency;
        marker = :square, lw = 2, label = "Efficiency (T₁ / Tₚ)",
        xlabel = xlab,
        ylabel = "Weak-Scaling Efficiency",
        title = "(b) Efficiency vs. Threads",
        xticks = w.thread_counts, ylims = (0, 1.15),
        legend = :topright, framestyle = :box,
    )
    hline!(p2, [1.0]; ls = :dash, color = :gray, label = "Ideal (1.0)")
    vline!(p2, [8]; ls = :dot, color = :red, label = "8 physical cores")

    p = plot(p1, p2; layout = (1, 2), size = (1000, 420), plot_title = title, margin = 4Plots.mm)
    savefig(p, savepath)
    return p
end

function plot_grid_scaling(
    g_cpu;
    gpu_f64 = nothing,
    gpu_f32 = nothing,
    title::String = "Eigenray Grid-Density Scaling: CPU vs GPU",
    savepath::String = "waveguide_scaling.pdf",
)
    p = plot(
        g_cpu.Ns, g_cpu.t_meds;
        xscale = :log10, yscale = :log10,
        marker = :circle, lw = 2,
        label = "CPU ($(g_cpu.nthreads) threads, α=$(round(g_cpu.alpha; digits=2)))",
        xlabel = "Total grid points N = nr × nz",
        ylabel = "Runtime [s]",
        title = title,
        legend = :topleft, framestyle = :box,
    )
    if !isnothing(gpu_f64)
        plot!(
            p, gpu_f64.Ns, gpu_f64.t_meds;
            marker = :square, lw = 2,
            label = "GPU Float64 (α=$(round(gpu_f64.alpha; digits=2)))",
        )
    end
    if !isnothing(gpu_f32)
        plot!(
            p, gpu_f32.Ns, gpu_f32.t_meds;
            marker = :diamond, lw = 2,
            label = "GPU Float32 (α=$(round(gpu_f32.alpha; digits=2)))",
        )
    end
    savefig(p, savepath)
    return p
end

if abspath(PROGRAM_FILE) == @__FILE__()
    flags   = parse_recompute_flags(ARGS)
    results = load_or_compute(;
        recompute             = flags.recompute,
        recompute_gpu         = flags.recompute_gpu,
        recompute_lloyd       = flags.recompute_lloyd,
        recompute_free        = flags.recompute_free,
        recompute_free_strong = flags.recompute_free_strong,
        recompute_weak        = flags.recompute_weak,
        recompute_fan         = flags.recompute_fan,
    )

    strong         = haskey(results, :strong)         ? results.strong         : nothing
    scaling        = haskey(results, :scaling)        ? results.scaling        : nothing
    gpu_f64        = haskey(results, :gpu_f64)        ? results.gpu_f64        : nothing
    gpu_f32        = haskey(results, :gpu_f32)        ? results.gpu_f32        : nothing
    lloyd_strong   = haskey(results, :lloyd_strong)   ? results.lloyd_strong   : nothing
    free_strong    = haskey(results, :free_strong)    ? results.free_strong    : nothing
    free_scaling   = haskey(results, :free_scaling)   ? results.free_scaling   : nothing
    free_gpu_f64   = haskey(results, :free_gpu_f64)   ? results.free_gpu_f64   : nothing
    free_gpu_f32   = haskey(results, :free_gpu_f32)   ? results.free_gpu_f32   : nothing
    waveguide_weak = haskey(results, :waveguide_weak) ? results.waveguide_weak : nothing
    lloyd_weak     = haskey(results, :lloyd_weak)     ? results.lloyd_weak     : nothing
    free_weak      = haskey(results, :free_weak)      ? results.free_weak      : nothing
    fan_strong     = haskey(results, :fan_strong)     ? results.fan_strong     : nothing
    fan_weak       = haskey(results, :fan_weak)       ? results.fan_weak       : nothing

    any_subset = flags.recompute_lloyd || flags.recompute_free || flags.recompute_free_strong || flags.recompute_weak || flags.recompute_fan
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
            title = "Free-Space Eigenray Strong Scaling (8 cores / 16 threads)",
            savepath = "free_space_speedup.pdf",
        )
        display(p_free_spd)
    end
    if (show_all || flags.recompute_free) && !isnothing(free_scaling)
        p_free = plot_grid_scaling(
            free_scaling;
            gpu_f64 = free_gpu_f64,
            gpu_f32 = free_gpu_f32,
            title = "Free-Space Eigenray Grid-Density Scaling: CPU vs GPU",
            savepath = "free_space_scaling.pdf",
        )
        display(p_free)
    end
    if (show_all || flags.recompute_lloyd) && !isnothing(lloyd_strong)
        p_lloyd = plot_strong_scaling(
            lloyd_strong;
            title = "Lloyd's Mirror Eigenray Strong Scaling (8 cores / 16 threads)",
            savepath = "lloyds_mirror_speedup.pdf",
        )
        display(p_lloyd)
    end
    if (show_all || flags.recompute_weak) && !isnothing(waveguide_weak)
        p_wg_weak = plot_weak_scaling(
            waveguide_weak;
            title = "Waveguide Eigenray Weak Scaling (8 cores / 16 threads)",
            savepath = "waveguide_weak_scaling.pdf",
        )
        display(p_wg_weak)
    end
    if (show_all || flags.recompute_weak) && !isnothing(lloyd_weak)
        p_lloyd_weak = plot_weak_scaling(
            lloyd_weak;
            title = "Lloyd's Mirror Eigenray Weak Scaling (8 cores / 16 threads)",
            savepath = "lloyds_mirror_weak_scaling.pdf",
        )
        display(p_lloyd_weak)
    end
    if (show_all || flags.recompute_weak) && !isnothing(free_weak)
        p_free_weak = plot_weak_scaling(
            free_weak;
            title = "Free-Space Eigenray Weak Scaling (8 cores / 16 threads)",
            savepath = "free_space_weak_scaling.pdf",
        )
        display(p_free_weak)
    end
    if (show_all || flags.recompute_fan) && !isnothing(fan_strong)
        p_fan_strong = plot_strong_scaling(
            fan_strong;
            title = "Single-Source Ray-Fan Strong Scaling ($(fan_strong.n_rays) rays, 8 cores / 16 threads)",
            savepath = "fan_strong_scaling.pdf",
        )
        display(p_fan_strong)
    end
    if (show_all || flags.recompute_fan) && !isnothing(fan_weak)
        p_fan_weak = plot_weak_scaling(
            fan_weak;
            title = "Single-Source Ray-Fan Weak Scaling ($(fan_weak.n_rays_per_thread) rays/thread, 8 cores / 16 threads)",
            savepath = "fan_weak_scaling.pdf",
        )
        display(p_fan_weak)
    end
end