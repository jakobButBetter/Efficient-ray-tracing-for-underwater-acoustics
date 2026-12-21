# Efficient Ray Tracing for Underwater Acoustics

High-accuracy 3D underwater acoustic ray tracing in Julia with both a **CPU** implementation ([`ray_tracing.jl`](ray_tracing.jl)) and a **CUDA GPU** implementation ([`ray_tracing_gpu.jl`](ray_tracing_gpu.jl)).

Both modules solve the 3D kinematic and dynamic (paraxial) ray equations in stratified sound speed profiles with arbitrary smooth implicit boundaries, tracking:
- 3D ray trajectories and travel times,
- Geometric spreading via the ray-tube Jacobian area,
- Boundary reflection phase shifts (rigid, pressure-release, or custom phase shifts),
- Caustic counting and KMAH phase shifts ($-\pi/2$ per caustic),
- Eigenray finding via angular fan bracketing + Brent's root-finding method,
- Coherent and incoherent acoustic pressure and Transmission Loss (TL) in dB.

---

## Repository Structure

| File | Description |
|---|---|
| [`ray_tracing.jl`](ray_tracing.jl) | CPU ray-tracing module (`RayTracing`), built on `DifferentialEquations.jl`, `ForwardDiff.jl`, and `Roots.jl`. |
| [`ray_tracing_gpu.jl`](ray_tracing_gpu.jl) | CUDA GPU ray-tracing module (`RayTracingGPU`), with a custom Dormand–Prince 5(4) integrator, 3D dual numbers (`Dual3`), and 4-stage GPU eigenray pipeline. |
| [`ray_tracing_diffeqGPU.jl`](ray_tracing_diffeqGPU.jl) | Minimal free-space 3D dynamic ray-fan module (`RayTracingDiffEqGPU`) built on unmodified `DiffEqGPU.jl` (`GPUTsit5` + `vectorized_asolve`, no callbacks). |
| [`analytical_solutions.jl`](analytical_solutions.jl) | Analytical point-source fields (free space, Lloyd's mirror) and analytical single-ray solutions for linear and $n^2$-linear profiles, plus TL plotting helpers. |
| [`tests.jl`](tests.jl) | CPU verification suite comparing numerical rays and TL fields against analytical solutions. |
| [`gpu_test.jl`](gpu_test.jl) | GPU verification script comparing `eigenray_tl_gpu` against analytical free-space and Lloyd's mirror solutions. |
| [`benchmark.jl`](benchmark.jl) | Strong scaling, weak scaling, grid-density scaling (CPU vs. GPU), and single-source massive ray-fan benchmarks. |

---

## Requirements & Installation

- **Julia 1.10+** (tested on Julia 1.13)
- **NVIDIA GPU with CUDA drivers** (required only for `ray_tracing_gpu.jl` and `gpu_test.jl`)
- **NVIDIA Nsight Compute (`ncu`)** (required only for GPU Roofline profiling via `benchmark.jl --recompute-profile`; standalone installer available at https://developer.nvidia.com/nsight-compute)

Install the required Julia packages from the Julia REPL:

```julia
using Pkg
Pkg.add([
    "StaticArrays",
    "ForwardDiff",
    "DifferentialEquations",
    "Roots",
    "Plots",
    "CUDA",   # only needed for GPU usage
])
```

---

## Coordinate & Sign Conventions

- Coordinates are 3D Cartesian $\mathbf{x} = (x, y, z)$ in meters, with depth $z$ pointing **downward** ($z = 0$ at the sea surface, $z = H$ at the seabed).
- Launch angles at the source $\mathbf{x}_0 = (0, 0, z_s)$:
  - Elevation $\theta \in (-\pi/2, \pi/2)$: positive $\theta$ points downward ($+z$), negative $\theta$ points upward ($-z$).
  - Azimuth $\phi$: angle in the horizontal $(x, y)$ plane ($\phi = 0$ is along $+x$).
- **Boundary functions** $g(\mathbf{x})$:
  - $g(\mathbf{x}) > 0$ inside the water domain,
  - $g(\mathbf{x}) = 0$ on the boundary wall,
  - $g(\mathbf{x}) < 0$ outside the domain (triggers reflection).

---

## Using `ray_tracing.jl` (`module RayTracing` — CPU)

### Loading the Module

```julia
include("ray_tracing.jl")
using .RayTracing
using StaticArrays
using DifferentialEquations
```

> **Note:** If you load both `RayTracing` and `RayTracingGPU` (or `CUDA`) in the same session, qualify overlapping names (e.g., `RayTracing.launch` since `CUDA` also exports `launch`, or alias `const RTG = RayTracingGPU`).

### 1. Defining the Sound Speed Profile & Environment

Built-in sound speed models:
- `LinearSoundSpeed(c0, g)`: $c(z) = c_0 + g z$ (set `g = 0.0` for constant sound speed).
- `N2LinearSoundSpeed(c0, g)`: $\frac{1}{c(z)^2} = \frac{1}{c_0^2} - \frac{2g}{c_0^3} z$.
- **Custom models**: Subtype `AbstractSoundSpeed` and implement `sound_speed(m::MySSP, x::SVector{3})`. Gradients (`grad_c`) and Hessians (`hess_c`) are computed automatically via `ForwardDiff`.

Boundaries are combined into a `Domain`:

```julia
ssp = LinearSoundSpeed(1500.0, 0.0) # or N2LinearSoundSpeed(1480.0, 1.0)

# Flat waveguide of depth H = 100 m (pressure-release surface, rigid bottom)
H   = 100.0
dom = Domain(
    Boundary(x -> x[3],     PressureRelease()), # z = 0 surface
    Boundary(x -> H - x[3], Rigid()),           # z = H seabed
)
env = Environment(ssp, dom)
```

Any smooth 3D boundary function can be used, for example a gently sloping seabed:

```julia
dom_slope = Domain(
    Boundary(x -> x[3], PressureRelease()),
    Boundary(x -> (100.0 + 0.02 * x[1]) - x[3], Rigid()),
)
```

### 2. Tracing a Single Dynamic Ray

```julia
x0    = SVector(0.0, 0.0, 50.0) # source at (0, 0, 50 m)
theta = deg2rad(10.0)
phi   = 0.0
tspan = (0.0, 1.0)              # travel time [s]

prob = build_ray_problem(env, x0, theta, phi, tspan; reflections = true, caustics = true)
sol  = solve(prob, Tsit5(); reltol = 1e-10, abstol = 1e-12)

u_end = sol.u[end]
pos   = u_end[1:3]              # final (x, y, z)
area  = ray_tube_area(u_end)    # signed ray-tube Jacobian
phase = ray_phase(u_end)        # boundary phase - n_caustics * pi/2
```

Each dynamic state `u::SVector{21, Float64}` packs:
- `u[1:3]`: position $\mathbf{x}$,
- `u[4:6]`: slowness $\mathbf{p} = \hat{\mathbf{t}}/c$,
- `u[7:9]`, `u[10:12]`: position sensitivities $\mathbf{q}_\theta, \mathbf{q}_\phi$,
- `u[13:15]`, `u[16:18]`: slowness sensitivities $\mathbf{P}_\theta, \mathbf{P}_\phi$,
- `u[19]`: accumulated boundary reflection phase (rad),
- `u[20]`: caustic count,
- `u[21]`: previous ray-tube area sign.

### 3. Tracing a Ray Fan in Parallel

```julia
thetas      = range(deg2rad(-45.0), deg2rad(45.0); length = 500)
angle_pairs = [(th, 0.0) for th in thetas]

prob_base = build_ray_problem(env, x0, 0.0, 0.0, (0.0, 1.0))
ens_prob  = build_ensemble(prob_base, x0, angle_pairs)
ens_sol   = solve(ens_prob, Tsit5(), EnsembleThreads();
                  trajectories = length(angle_pairs), reltol = 1e-10, abstol = 1e-12)
```

### 4. Finding Eigenrays & Computing Transmission Loss

The fastest CPU eigenray workflow shoots a 6-component **kinematic** fan (`trace_fan_kinematic`), refines bracketed roots with Brent's method using kinematic rays, and evaluates the 21-component **dynamic** ray only for converged eigenrays (`find_eigenrays_kinematic`):

```julia
r1        = 1000.0
z1        = 30.0
freq      = 100.0
S0        = 1.0 / (4π)
theta_max = deg2rad(50.0)
thetas    = range(-theta_max, theta_max; length = 801)
c0        = sound_speed(env.ssp, x0)
t_max     = 1.25 * (r1 / (c0 * cos(theta_max))) + 0.05

# 1. Kinematic fan to range r1
cb_kin = CallbackSet(
    kinematic_reflection_callback(save_positions = (false, false)),
    kinematic_range_stop_callback(x0, r1),
)
prob_kin = ODEProblem(ray_rhs_kinematic, launch_kinematic(env, x0, 0.0, 0.0), (0.0, t_max), env)
z_cached, integ_kin = trace_fan_kinematic(prob_kin, x0, r1, thetas, 0.0, cb_kin)

# 2. Dynamic integrator for converged eigenrays
cb_dyn = CallbackSet(
    flat_reflection_callback(save_positions = (false, false)),
    caustic_callback(),
    range_stop_callback(x0, r1),
)
prob_dyn  = ODEProblem(ray_rhs, launch(env, x0, 0.0, 0.0), (0.0, t_max), env)
integ_dyn = init(prob_dyn, Tsit5(); callback = cb_dyn, save_everystep = false, save_start = false,
                 reltol = 1e-10, abstol = 1e-12)

# 3. Find eigenrays at (r1, z1) and compute pressure & TL
eigs   = find_eigenrays_kinematic(z_cached, thetas, z1, r1, x0, 0.0, integ_kin, integ_dyn)
P_coh  = coherent_pressure(eigs, env, x0, freq; S0 = S0)
P_inc  = incoherent_pressure(eigs, env, x0; S0 = S0)
TL_coh = transmission_loss(P_coh; S0 = S0)
TL_inc = transmission_loss(P_inc; S0 = S0)
```

*(There is also `trace_fan_ensemble` + `find_eigenrays` if you prefer tracing 21-component dynamic rays during the fan stage.)*

---

## Using `ray_tracing_gpu.jl` (`module RayTracingGPU` — CUDA GPU)

`RayTracingGPU` executes the full 4-stage eigenray TL pipeline on an NVIDIA GPU:
1. **`fan_kernel!`**: traces each launch angle once across sorted receiver ranges (multi-range sweep),
2. **`bracket_kernel!`**: detects depth sign changes across all `(r, z)` grid points,
3. **`brent_kernel!`**: refines all brackets in parallel using 6-component kinematic rays,
4. **`eigenray_pressure_kernel!`**: traces 18-component dynamic rays for converged angles and atomically accumulates coherent and incoherent pressure.


### Loading the Module

```julia
include("ray_tracing_gpu.jl")
using .RayTracingGPU
using CUDA
```

### 1. Defining Sound Speed Profiles & Boundaries

All GPU structs are parameterized by floating-point type `T` (`Float64` or `Float32`):

```julia
T   = Float64
ssp = LinearSoundSpeed{T}(T(1500.0), zero(T))      # or N2LinearSoundSpeed{T}(T(1500.0), T(0.05))
```

Built-in boundary helpers:
- **Free space (unbounded)**:
  ```julia
  topo = FreeSpace()
  ```
- **Semi-bounded / Lloyd's mirror** ($z \ge 0$):
  ```julia
  topo = SemiBounded(PRESSURE_RELEASE; T = T, L_scale = 50.0)
  ```
- **Flat waveguide** ($0 \le z \le H$):
  ```julia
  topo = FlatWaveguide(100.0, PRESSURE_RELEASE, RIGID; T = T)
  ```
- **Custom single or combined 3D boundaries**:
  ```julia
  # Sloping bottom + wavy surface; surface gradients are computed automatically via Dual3 AD on GPU
  topo = combine_boundaries(
      (x -> x[3],                           PRESSURE_RELEASE),
      (x -> T(100.0) + T(0.01) * x[1] - x[3], RIGID);
      T = T, L_scale = 100.0,
  )
  ```
  Each boundary condition can be `RIGID` ($0$ rad), `PRESSURE_RELEASE` ($\pi$ rad), any constant phase shift `::Real` (rad), or a GPU-compatible function `x -> phase`.

> **Tip (`L_scale`)**: For custom boundaries, set `L_scale` to a characteristic length (e.g., minimum water depth) so the adaptive integrator caps its step size to $0.25 \, L_{\text{scale}} / c_0$ and cannot step past a wall undetected.

### 2. Computing 2D Pressure & Transmission Loss on the GPU

```julia
include("ray_tracing_gpu.jl")
using .RayTracingGPU
using CUDA

T     = Float64
ssp   = LinearSoundSpeed{T}(T(1500.0), zero(T))
topo  = FlatWaveguide(100.0, PRESSURE_RELEASE, RIGID; T = T)
env   = Environment(ssp, topo)

r     = range(50.0, 2000.0; length = 400)   # receiver ranges [m]
z     = range(2.0,   98.0;  length = 200)   # receiver depths [m]
z_s   = 50.0                                # source depth [m]
omega = 2π * 100.0                          # angular frequency [rad/s]

res = CUDA.@sync eigenray_tl_gpu(
    r, z, z_s, omega, env;
    T = T,
    theta_max = deg2rad(60.0),
    n_theta = 1501,
    max_eigs_per_pt = 30,
)

# Output fields (all CPU arrays of size (length(z), length(r))):
res.P_coh      # Complex{T} matrix: coherent acoustic pressure
res.P_inc      # T matrix: incoherent acoustic pressure
res.TL_coh     # T matrix: coherent Transmission Loss [dB]
res.TL_inc     # T matrix: incoherent Transmission Loss [dB]
res.counts     # Int32 matrix: number of converged eigenrays per receiver
res.n_brackets # Int: total brackets found across the grid
```

### `eigenray_tl_gpu` Keyword Arguments

| Keyword | Default | Description |
|---|---|---|
| `T` | `Float64` | Floating-point precision (`Float64` or `Float32`). Must match `env`. |
| `phi` | `0.0` | Receiver plane azimuth angle [rad]. |
| `theta_max` | `deg2rad(75.0)` | Fan sweeps `[−theta_max, +theta_max]`. |
| `n_theta` | `3001` | Number of launch angles in the initial fan. |
| `r_tol` | `1e-3` | Range crossing tolerance [m]. |
| `z_tol` | `1e-8` (`1e-4` for `Float32`) | Depth convergence tolerance for Brent's method [m]. |
| `theta_tol` | `1e-11` (`1e-6` for `Float32`) | Angle bracket tolerance for Brent's method [rad]. |
| `max_iter` | `100` | Maximum Brent iterations per bracket. |
| `reltol_kin`, `abstol_kin` | `1e-9, 1e-11` (`1e-5, 1e-6` for `Float32`) | ODE tolerances for kinematic traces (fan + Brent). |
| `reltol_dyn`, `abstol_dyn` | `1e-10, 1e-12` (`1e-6, 1e-7` for `Float32`) | ODE tolerances for dynamic traces (amplitude/phase). |
| `S0` | `1 / (4π)` | Reference source strength ($|P| = S_0 / R$ in free space). |
| `max_eigs_per_pt` | `20` | Initial bracket buffer capacity per grid point (auto-resizes if exceeded). |
| `fan_chunks` | `0` | Range chunks per angle in `fan_kernel!` (`0` = auto based on GPU SM count). |

> **Precision Note:** `Float64` matches analytical solutions to $\sim 10^{-10}\text{–}10^{-12}\text{ dB}$. `Float32` is much faster on consumer GPUs, but loses accuracy in multi-bounce waveguides where travel times and steep reflections accumulate rounding error.

---

## CPU (`RayTracing`) vs. GPU (`RayTracingGPU`) Summary

| Aspect | `RayTracing` (CPU) | `RayTracingGPU` (CUDA) |
|---|---|---|
| ODE Integrator | `DifferentialEquations.jl` (`Tsit5`) | Custom Dormand–Prince 5(4) with FSAL |
| Boundary Gradients | `ForwardDiff.jl` | Custom GPU-safe `Dual3` forward AD |
| Root Finding | `Roots.Brent()` | Custom inline `brent_kinematic` |
| Dynamic State | `SVector{21, Float64}` (phase/caustics packed in `u[19:21]`) | `SVector{18, T}` + `DynAux{T}` |
| Main Use Case | Flexible single-ray exploration, custom SSPs, trajectory plotting | Fast large-grid 2D eigenray & TL sweeps |

---

## Running Tests & Benchmarks

### Analytical Validation

```powershell
# CPU validation (free space, Lloyd's mirror, single-ray error & eikonal residual)
julia -t 8 tests.jl

# GPU validation (free space & Lloyd's mirror 2D TL comparison vs. analytical)
julia gpu_test.jl
```

### Performance & Scaling Benchmarks

[`benchmark.jl`](benchmark.jl) caches results in `waveguide_bench_cache.jls` and generates PDF plots. You can run all benchmarks or selectively recompute individual suites:

```powershell
# Load from cache and regenerate all plots (or run everything if no cache exists)
julia -t 16 benchmark.jl
julia benchmark.jl --help

# Recompute specific suites (preserves other cached results; flags are combinable):
#   Forms supported: --recompute=<target>, --recompute-<target>, or --recompute <target>
julia -t 16 benchmark.jl --recompute=strong              # Eigenray CPU strong scaling (Waveguide, Lloyd, Free Space)
julia -t 16 benchmark.jl --recompute=weak                # Eigenray CPU weak scaling (Waveguide, Lloyd, Free Space)
julia -t 16 benchmark.jl --recompute=grid                # Eigenray grid scaling: CPU + GPU (Waveguide & Free Space)
julia -t 16 benchmark.jl --recompute=grid-gpu            # Eigenray GPU grid scaling only (F64 & F32)
julia -t 16 benchmark.jl --recompute=fan                 # All 3D dynamic ray-fan scaling suites (fan-cpu, fan-free, fan-waveguide)
julia -t 16 benchmark.jl --recompute=fan-cpu             # CPU massive 3D ray-fan strong & weak scaling
julia -t 16 benchmark.jl --recompute=fan-free            # Free-Space 3D ray-fan scaling: CPU vs. Custom GPU vs. DiffEqGPU
julia -t 16 benchmark.jl --recompute=fan-waveguide       # Waveguide 3D ray-fan scaling: CPU vs. Custom GPU
julia -t 16 benchmark.jl --recompute=profile             # All profiling suites (CPU, GPU eigenray, DiffEqGPU, Custom CUDA ray-fan)
julia -t 16 benchmark.jl --recompute=profile-cpu         # CPU profiling graphs only (cpu_profile_*.pdf)
julia -t 16 benchmark.jl --recompute=profile-gpu         # Custom GPU eigenray profiling graphs only (gpu_profile_*.pdf)
julia -t 16 benchmark.jl --recompute=profile-diffeqgpu   # DiffEqGPU free-space 3D ray-fan profiling (diffeqgpu_profile_*.pdf)
julia -t 16 benchmark.jl --recompute=profile-custom-fan  # Custom CUDA 3D ray-fan profiling: Free & WG (custom_fan_profile_*.pdf)
julia -t 16 benchmark.jl --recompute                     # Recompute everything from scratch
```

> **GPU Profiling Note (`--recompute-profile`):** GPU Roofline metrics (FLOPs, DRAM bytes, arithmetic intensity, and GFLOP/s) are measured using **NVIDIA Nsight Compute (`ncu`)**. Make sure `ncu` is installed.

---

## License

See [`LICENSE.md`](LICENSE.md).
