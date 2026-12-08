include("ray_tracing.jl")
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

        cb_kin = CallbackSet(
            kinematic_reflection_callback(save_positions = (false, false)),
            kinematic_range_stop_callback(x0, r1),
        )
        prob_kin = ODEProblem(ray_rhs_kinematic, launch_kinematic(env, x0, 0.0, phi), (0.0, t_max), env)
        z_cached, integ_kin = trace_fan_kinematic(
            prob_kin, x0, r1, thetas, phi, cb_kin;
            r_tol = r_tol,
            reltol = reltol_kin,
            abstol = abstol_kin,
        )

        cb_dyn = CallbackSet(
            flat_reflection_callback(save_positions = (false, false)),
            caustic_callback(),
            range_stop_callback(x0, r1),
        )
        prob_dyn = ODEProblem(ray_rhs, launch(env, x0, 0.0, phi), (0.0, t_max), env)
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
include("ray_tracing_gpu.jl")

function make_waveguide_env_gpu(H::Real = 100.0; T::Type{<:AbstractFloat} = Float64)
    ssp  = RayTracingGPU.LinearSoundSpeed(T(1500.0), zero(T))
    topo = RayTracingGPU.FlatWaveguide(
        H, RayTracingGPU.PRESSURE_RELEASE, RayTracingGPU.RIGID; T = T,
    )
    return RayTracingGPU.Environment(ssp, topo)
end

# -------------------------------------------------------------------------
# Compute functions
# -------------------------------------------------------------------------
function compute_strong_scaling(;
    problem::String = "waveguide",
    thread_counts = [1, 2, 4, 8, 12, 16],
    nr::Int = problem == "lloyd" ? 600 : 100,
    nz::Int = problem == "lloyd" ? 300 : 50,
    n_theta::Int = problem == "lloyd" ? 401 : 801,
    reps::Int = 3,
)
    label = problem == "lloyd" ? "Lloyd's Mirror" : "Waveguide"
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

function compute_grid_scaling(;
    grids = [(50, 25), (100, 50), (200, 100), (300, 150), (400, 200)],
    n_theta::Int = 801,
    reps::Int = 2,
)
    nthreads = Threads.nthreads()
    println("\n=== 2. CPU Grid Scaling (constant $nthreads threads, n_theta=$n_theta) ===")
    Ns         = Int[]
    t_mins     = Float64[]
    t_meds     = Float64[]
    total_eigs = Int[]

    for (nr, nz) in grids
        N = nr * nz
        t_min, t_med, n_eigs = time_eigenrays(nr, nz; n_theta = n_theta, reps = reps)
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

    return (; grids, Ns, n_theta, nthreads, t_mins, t_meds, total_eigs, alpha, a)
end

function time_eigenrays_gpu(
    nr::Int, nz::Int;
    T::Type{<:AbstractFloat} = Float64,
    theta_max::Float64 = deg2rad(50.0),
    n_theta::Int = 801,
    omega::Float64 = 2.0 * pi * 500.0,
    reps::Int = 3,
)
    env = make_waveguide_env_gpu(100.0; T = T)
    z_s = 50.0

    kw = T === Float64 ? (;
        theta_max = theta_max,
        r_tol = 1e-3,
        z_tol = 1e-4,
        theta_tol = 1e-10,
        reltol_kin = 1e-8,
        abstol_kin = 1e-10,
        reltol_dyn = 1e-10,
        abstol_dyn = 1e-12,
        max_eigs_per_pt = 30,
    ) : (;
        theta_max = theta_max,
        r_tol = 1e-3,
        z_tol = 1e-4,
        max_eigs_per_pt = 30,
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
    grids = [(50, 25), (100, 50), (200, 100), (300, 150), (1600, 800)],
    T::Type{<:AbstractFloat} = Float64,
    n_theta::Int = 801,
    reps::Int = 3,
)
    dev_name = CUDA.name(CUDA.device())
    println("\n=== 3. GPU Grid Scaling ($dev_name, $T, n_theta=$n_theta) ===")
    Ns         = Int[]
    t_mins     = Float64[]
    t_meds     = Float64[]
    total_eigs = Int[]

    for (nr, nz) in grids
        N = nr * nz
        t_min, t_med, n_eigs = time_eigenrays_gpu(nr, nz; T = T, n_theta = n_theta, reps = reps)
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

    return (; dev_name, T = string(T), grids, Ns, n_theta, t_mins, t_meds, total_eigs, alpha, a)
end

function parse_recompute_flags(args)
    recompute       = false
    recompute_gpu   = false
    recompute_lloyd = false

    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--recompute-gpu" || arg == "--recompute=gpu"
            recompute_gpu = true
        elseif arg == "--recompute-lloyd" || arg == "--recompute=lloyd"
            recompute_lloyd = true
        elseif arg == "--recompute"
            if i < length(args) && args[i + 1] in ("lloyd", "gpu", "all")
                target = args[i + 1]
                i += 1
                if target == "lloyd"
                    recompute_lloyd = true
                elseif target == "gpu"
                    recompute_gpu = true
                else
                    recompute = true
                end
            else
                recompute = true
            end
        end
        i += 1
    end
    return (; recompute, recompute_gpu, recompute_lloyd)
end

function load_or_compute(;
    cache_file::String = CACHE_FILE,
    recompute::Bool = false,
    recompute_gpu::Bool = false,
    recompute_lloyd::Bool = false,
)
    has_cache = isfile(cache_file)
    cached    = has_cache ? deserialize(cache_file) : (;)
    get_c(k)  = haskey(cached, k) ? getfield(cached, k) : nothing

    if !recompute && !recompute_gpu && !recompute_lloyd && has_cache
        println("Loading cached results from $cache_file")
        return cached
    end

    if !recompute && (recompute_gpu || recompute_lloyd)
        strong       = get_c(:strong)
        scaling      = get_c(:scaling)
        gpu_f64      = get_c(:gpu_f64)
        gpu_f32      = get_c(:gpu_f32)
        lloyd_strong = get_c(:lloyd_strong)

        if recompute_gpu
            println("Keeping cached CPU results; recomputing GPU benchmarks...")
            gpu_f64 = CUDA.functional() ? compute_gpu_scaling(; T = Float64) : nothing
            gpu_f32 = CUDA.functional() ? compute_gpu_scaling(; T = Float32) : nothing
        end
        if recompute_lloyd
            println("Keeping existing cache; recomputing Lloyd's mirror strong scaling...")
            lloyd_strong = compute_strong_scaling(; problem = "lloyd")
        end

        results = (; strong, scaling, gpu_f64, gpu_f32, lloyd_strong)
        serialize(cache_file, results)
        println("Updated $cache_file")
        return results
    end

    strong       = compute_strong_scaling(; problem = "waveguide")
    scaling      = compute_grid_scaling()
    gpu_f64      = CUDA.functional() ? compute_gpu_scaling(; T = Float64) : nothing
    gpu_f32      = CUDA.functional() ? compute_gpu_scaling(; T = Float32) : nothing
    lloyd_strong = compute_strong_scaling(; problem = "lloyd")

    if !CUDA.functional()
        @warn "CUDA is not functional on this machine; skipping GPU benchmarks."
    end

    results = (; strong, scaling, gpu_f64, gpu_f32, lloyd_strong)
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

function plot_grid_scaling(
    g_cpu;
    gpu_f64 = nothing,
    gpu_f32 = nothing,
    savepath::String = "waveguide_scaling.pdf",
)
    p = plot(
        g_cpu.Ns, g_cpu.t_meds;
        xscale = :log10, yscale = :log10,
        marker = :circle, lw = 2,
        label = "CPU ($(g_cpu.nthreads) threads, α=$(round(g_cpu.alpha; digits=2)))",
        xlabel = "Total grid points N = nr × nz",
        ylabel = "Runtime [s]",
        title = "Eigenray Grid-Density Scaling: CPU vs GPU",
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
        recompute       = flags.recompute,
        recompute_gpu   = flags.recompute_gpu,
        recompute_lloyd = flags.recompute_lloyd,
    )

    strong       = haskey(results, :strong)       ? results.strong       : nothing
    scaling      = haskey(results, :scaling)      ? results.scaling      : nothing
    gpu_f64      = haskey(results, :gpu_f64)      ? results.gpu_f64      : nothing
    gpu_f32      = haskey(results, :gpu_f32)      ? results.gpu_f32      : nothing
    lloyd_strong = haskey(results, :lloyd_strong) ? results.lloyd_strong : nothing

    lloyd_only = flags.recompute_lloyd && !flags.recompute && !flags.recompute_gpu

    if !lloyd_only && !isnothing(strong)
        p_spd = plot_strong_scaling(strong)
        display(p_spd)
    end
    if !lloyd_only && !isnothing(scaling)
        p_scl = plot_grid_scaling(scaling; gpu_f64 = gpu_f64, gpu_f32 = gpu_f32)
        display(p_scl)
    end
    if !isnothing(lloyd_strong)
        p_lloyd = plot_strong_scaling(
            lloyd_strong;
            title = "Lloyd's Mirror Eigenray Strong Scaling (8 cores / 16 threads)",
            savepath = "lloyds_mirror_speedup.pdf",
        )
        display(p_lloyd)
    end
end