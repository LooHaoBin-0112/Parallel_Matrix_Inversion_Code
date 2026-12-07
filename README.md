//Parallel Matrix Inversion
A C++ project that implements and benchmarks matrix inversion using four computing approaches: Sequential, OpenMP, MPI, and CUDA.

The project uses a shared numerical algorithm and consistent benchmark inputs to compare execution time, parallel performance, and numerical accuracy across different computing models.

// Features
- 4 matrix inversion implementations: Sequential, OpenMP, MPI, and CUDA.
- Gauss-Jordan Elimination with Partial Pivoting.
- Double-precision floating-point calculations.
- Deterministic, strictly diagonally dominant matrix generation.
- Consistent benchmark inputs across all implementations.
- Warm-up execution and repeated performance measurements.
- Numerical verification using maximum absolute error and relative residual.
- CSV export for benchmark results.
- Interactive controller for running individual implementations or all implementations.

// Computing Approaches
| Approach   | Implementation                                               |
|------------|--------------------------------------------------------------|
| Sequential | Single-threaded matrix inversion                             |
| OpenMP     | Shared-memory parallel processing using multiple CPU threads |
| MPI        | Distributed-memory processing using multiple processes       |
| CUDA       | GPU-based parallel processing using CUDA kernels             |

// Algorithm and Benchmark Configuration
All four implementations use Gauss-Jordan Elimination with Partial Pivoting and double-precision arithmetic.

| Setting                            | Default Configuration         |
|------------------------------------|-------------------------------|
| Matrix sizes                       | 128, 256, 512, 768, 1024 |
| Random seed                        | 2026                          | // you can choose any number you want between 0 to 4294967295 
| Random value range                 | [-10, 10)                     |
| Warm-up runs                       | 1                             |
| Benchmark runs                     | 10                            |
| Numerical precision                | Double                        |
| Pivot threshold                    | 1 × 10⁻¹²                     | // Minimum pivot value to avoid unstable division
| Maximum absolute error threshold   | 1 × 10⁻⁹                      | // Maximum allowed difference between inverse matrices
| Relative residual threshold        | 1 × 10⁻¹⁰                     | // Maximum allowed residual to verify inversion accuracy

Input matrices are generated deterministically and are strictly diagonally dominant. The diagonal element of each row is greater than the sum of the absolute values of its off-diagonal elements.

Using the same random seed and matrix generation procedure ensures that all implementations receive equivalent input matrices.

// Project Structure
Parallel_Matrix_Inversion_Code/
│
├── Controller/
│   └── Controller.cpp
│
├── Sequential/
│   └── Sequential.cpp
│
├── OpenMP/
│   └── OpenMP.cpp
│
├── MPI/
│   └── MPI.cpp
│
├── CUDA/
│   ├── Cuda.cu
│   └── Results/
│       └── cuda.csv
│
├── Common/
│   ├── Benchmark.h
│   ├── BenchmarkConfig.h
│   ├── Matrix.h
│   ├── MatrixUtils.h
│   └── MatrixUtils.cpp
│
├── Results/
│   ├── sequential.csv
│   ├── openmp.csv
│   └── mpi.csv
│
└── Parallel_Matrix_Inversion_Code.slnx


// Environemnt
- Windows 11
- Visual Studio 2026 with C++ development tools
- CUDA Toolkit 13.2
- NVIDIA GPU compatible with the configured CUDA architecture
- MPI implementation and runtime for MPI execution

The CUDA project is currently configured for NVIDIA Compute Capability 8.9 (`compute_89`, `sm_89`). Different GPU architectures may require changes to the CUDA project configuration.

// Build and Run
1. Open "Parallel_Matrix_Inversion_Code.slnx" in Visual Studio.
2. Select the "x64" platform.
3. Build the complete solution.
4. Set "Controller" as the startup project.
5. Run the application.

The controller provides the following options:
| Option | Description              |
|--------|--------------------------|
| 1      | Run Sequential           |
| 2      | Run OpenMP               |
| 3      | Run MPI                  |
| 4      | Run CUDA                 |
| 5      | Run All                  |
| 6      | Run 2×2 Matrix Testing   |
| 7      | View Benchmark Settings  |
| 0      | Exit                     |

OpenMP and MPI benchmark runs use the following thread or process counts:
[ 1, 2, 4, 8, 16 ]

// CUDA Benchmark Metrics

The CUDA implementation records two main timing measurements.
| Metric | Description 
|--------|----------------
| GPU Execution Pipeline Time | Measures the CUDA execution pipeline using CUDA Events, including GPU kernels and the associated pivot-processing synchronization and transfers. Recorded as "Kernel Time (ms)" in the CSV file. |
| End-to-End Execution Time   | Measures the complete inversion operation, including host-side initialization, GPU memory allocation, data transfers, GPU execution, and resource cleanup. |
| Execution Time              | Currently records the same value as End-to-End Execution Time in the CUDA CSV output. |

The GPU Execution Pipeline Time should not be interpreted as pure kernel computation time because pivot information is transferred back to the host during the elimination process.

The CUDA implementation does not currently record separate Host-to-Device or Device-to-Host transfer durations.

// Results and Verification
Benchmark results are exported as CSV files:
- Results/sequential.csv
- Results/openmp.csv
- Results/mpi.csv
- CUDA/Results/cuda.csv

The results include execution times, statistical summaries, and numerical verification information.

Numerical correctness is evaluated using:
- Maximum absolute error.
- Relative residual.
- Verification status ("PASS" or "FAIL").

The inverse matrix is checked against the original matrix using numerical verification criteria shared by the project.

// Notes
- Benchmark results depend on the CPU, GPU, memory, operating system, and software environment.
- CUDA execution requires a compatible NVIDIA GPU and CUDA runtime.
- Performance comparisons should use the same matrix sizes, random seed, and benchmark settings.
- The included CSV files contain previously recorded results; new benchmark runs generate updated result files.

Thank you.


## Matrix Size Interpretation

The configured size N refers to the original square input matrix A (N x N).
Gauss-Jordan elimination operates on the augmented matrix [A | I], which has
dimensions N x 2N. For example, N = 1000 means a 1000 x 1000 original matrix
and a 1000 x 2000 augmented matrix.

The benchmark size list is 128, 256, 512, 768 and 1024, providing five
workloads from smaller to larger matrices for performance and scalability analysis. All reported timing values must be
generated by running the current implementation; previously committed CSV
files are historical output and are not guaranteed to match the current source.


## OpenMP Schedule Comparison

Controller menu option 8 runs a fixed-size experiment with N = 2000 and 16
OpenMP threads. It compares static, dynamic, guided and auto schedules using
four measured iterations after one warm-up. Results are written to
Results/openmp_schedule.csv. The original matrix is 2000 x 2000 and the
augmented matrix is 2000 x 4000.

The OpenMP inversion reuses one persistent parallel region across pivot stages.
Pivot selection, row swapping and normalization are coordinated by one thread;
target-row elimination uses schedule(runtime). Implicit barriers preserve the
dependency between consecutive pivot stages.


### OpenMP Compiler Runtime Requirement

The OpenMP project uses the MSVC `/openmp:llvm` option for the runtime schedule
API used by the static, dynamic, guided and auto comparison. The default MSVC
`/openmp` mode targets OpenMP 2.0 and does not provide the same newer runtime
schedule support. Ensure the Visual Studio C++ Clang/LLVM tools and the required
LLVM OpenMP runtime are installed on the machine used to build and run the
OpenMP executable. Microsoft documents `/openmp:llvm` as experimental and
notes that its required libomp DLLs are not redistributable; therefore, this
configuration is intended for the local assignment environment, not as a
standalone redistributable binary.


## Unified Performance Summary

After selecting Controller menu option 5 (Run All), the controller reads the
Sequential, OpenMP, MPI and CUDA CSV summary records and generates
`Results/performance_summary.csv`. The same report can be regenerated with
menu option 9 without rerunning the benchmark.

The summary contains the original and augmented matrix dimensions, the
Sequential baseline time, parallel time, speedup and efficiency. OpenMP
efficiency is calculated using the thread count; MPI efficiency uses the
process count. CUDA uses End-to-End Time for the cross-implementation speedup
and reports GPU Execution Pipeline Time separately. CUDA efficiency is left
blank because a GPU's hardware execution resources are not directly comparable
to a CPU thread or MPI process count.

Only matrix sizes with a successful Sequential baseline are included.
All timings are measured values read from the generated CSV files; the
summary utility does not invent or estimate benchmark results.


## Shared Augmented-Matrix Representation

Sequential and OpenMP now construct the same contiguous row-major
\`N x 2N\` augmented matrix \`[A | I]\` used by the MPI and CUDA implementations.
Pivot swaps, normalization and elimination operate across the complete
augmented row. The inverse is extracted from the right half only after all
pivot stages have completed. This keeps the mathematical input, storage
representation and row-operation definition aligned across all four versions.
