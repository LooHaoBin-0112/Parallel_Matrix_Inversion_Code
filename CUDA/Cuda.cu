#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include <random>
#include <iomanip>
#include <fstream>
#include <chrono>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <limits>
#include <cstdint>
#include <direct.h>

#include <cuda_runtime.h>

#include "Matrix.h"
#include "MatrixUtils.h"
#include "Benchmark.h"
#include "BenchmarkConfig.h"

using namespace std;

//Benchmark Configuration
const string CSV_FILE = "Results/cuda.csv";

//CUDA Configuration
constexpr int THREADS_PER_BLOCK = 256;
constexpr int REDUCTION_THREADS = 256;


//CUDA Error Handling
//Checks CUDA API and kernel execution errors.
void checkCuda(cudaError_t error, const string& message) {
    if (error != cudaSuccess) {
        throw runtime_error(
            message + ": " + cudaGetErrorString(error)
        );
    }
}


//CUDA Kernel 1: Parallel Pivot Reduction
//Each thread searches part of the remaining pivot column.
//Shared-memory reduction identifies the largest absolute pivot value and its row.
__global__ void findPivotKernel(
    const double* augmented,
    int size,
    int pivotColumn,
    int* pivotRow,
    double* pivotValue
) {
    __shared__ double sharedValues[REDUCTION_THREADS];
    __shared__ int sharedRows[REDUCTION_THREADS];

    int tid = threadIdx.x;

    double localMaximum = -1.0;
    int localRow = size;

    //Each thread examines different candidate rows.
    for (int row = pivotColumn + tid; row < size; row += blockDim.x) {
        double value = augmented[row * (2 * size) + pivotColumn];
        double absoluteValue = fabs(value);

        //Keep the largest absolute pivot value.
        if (isfinite(absoluteValue) &&
            (absoluteValue > localMaximum ||
                (absoluteValue == localMaximum && row < localRow))) {
            localMaximum = absoluteValue;
            localRow = row;
        }
    }

    //Store local results in shared memory.
    sharedValues[tid] = localMaximum;
    sharedRows[tid] = localRow;

    __syncthreads();

    //Perform parallel reduction within the block.
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            double otherValue = sharedValues[tid + stride];
            int otherRow = sharedRows[tid + stride];

            if (otherValue > sharedValues[tid] ||
                (otherValue == sharedValues[tid] &&
                    otherRow < sharedRows[tid])) {
                sharedValues[tid] = otherValue;
                sharedRows[tid] = otherRow;
            }
        }

        __syncthreads();
    }

    //Thread zero stores the final pivot information.
    if (tid == 0) {
        int selectedRow = sharedRows[0];

        *pivotRow = selectedRow;

        *pivotValue = (selectedRow < size)
            ? augmented[selectedRow * (2 * size) + pivotColumn]
            : 0.0;
    }
}


//CUDA Kernel 2: Swap Rows
//Each CUDA thread swaps one pair of matrix elements.
__global__ void swapRowsKernel(
    double* augmented,
    int size,
    int pivotColumn,
    int pivotRow
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int totalColumns = 2 * size;

    if (col < totalColumns && pivotColumn != pivotRow) {
        int firstIndex = pivotColumn * totalColumns + col;
        int secondIndex = pivotRow * totalColumns + col;

        //Exchange corresponding elements between both rows.
        double temporary = augmented[firstIndex];

        augmented[firstIndex] = augmented[secondIndex];
        augmented[secondIndex] = temporary;
    }
}


//CUDA Kernel 3: Normalize Pivot Row
//Each CUDA thread normalizes one pivot-row element.
__global__ void normalizePivotRowKernel(
    double* augmented,
    int size,
    int pivotColumn,
    double pivotValue
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int totalColumns = 2 * size;

    if (col < totalColumns) {
        int index = pivotColumn * totalColumns + col;

        //Divide every pivot-row element by the pivot value.
        augmented[index] /= pivotValue;
    }
}


//CUDA Kernel 4: Parallel Row Elimination
//Uses two-dimensional thread mapping.
//Thread X processes columns, while Thread Y processes rows.
//Each CUDA thread updates one matrix element.
__global__ void eliminateRowsKernel(
    double* augmented,
    int size,
    int pivotColumn
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    int totalColumns = 2 * size;

    if (row < size &&
        col < totalColumns &&
        row != pivotColumn) {
        int rowIndex = row * totalColumns;

        //Obtain the elimination factor for the assigned row.
        double factor = augmented[rowIndex + pivotColumn];

        //Keep the pivot-column value unchanged during elimination.
        //It is cleared by a separate kernel after all row updates finish.
        if (col != pivotColumn) {
            augmented[rowIndex + col] -=
                factor * augmented[pivotColumn * totalColumns + col];
        }
    }
}

//CUDA Kernel 5: Clear the Eliminated Pivot Column
//Launched after the elimination kernel in the same stream.
//This avoids racing with threads that still need to read the row factor.
__global__ void clearPivotColumnKernel(
    double* augmented,
    int size,
    int pivotColumn
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < size && row != pivotColumn) {
        augmented[row * (2 * size) + pivotColumn] = 0.0;
    }
}


//CUDA Inversion Result
//Stores inversion status, inverse matrix and timing results.
struct CudaInversionResult {
    bool success;
    Matrix inverse;
    double kernelTime;
    double endToEndTime;
};


//CUDA Matrix Inversion
//Performs Gauss-Jordan elimination with partial pivoting.
//Matrix operations are executed on the GPU.
CudaInversionResult invertMatrixCUDA(const Matrix& original) {
    //Validate matrix dimensions before GPU allocation.
    if (original.rows == 0 ||
        original.rows != original.cols) {
        throw invalid_argument(
            "CUDA requires a non-empty square matrix."
        );
    }

    if (!isFiniteMatrix(original)) {
        throw invalid_argument(
            "Input matrix contains non-finite values."
        );
    }

    if (original.rows > static_cast<size_t>(
        numeric_limits<int>::max() / 2)) {
        throw invalid_argument(
            "Matrix size exceeds CUDA integer indexing limits."
        );
    }

    const int size = static_cast<int>(original.rows);
    const int totalColumns = 2 * size;

    const size_t augmentedElements =
        static_cast<size_t>(size) * totalColumns;

    const size_t augmentedBytes =
        augmentedElements * sizeof(double);

    auto endToEndStart = chrono::steady_clock::now();

    CudaInversionResult result{
        false,
        Matrix(size, size),
        0.0,
        0.0
    };

    //Allocate host memory for the augmented matrix [A | I].
    vector<double> hostAugmented(augmentedElements, 0.0);

    //Initialize the left side with A and the right side with I.
    for (int row = 0; row < size; row++) {
        for (int col = 0; col < size; col++) {
            hostAugmented[row * totalColumns + col] = original(row, col);

            hostAugmented[row * totalColumns + size + col] =
                (row == col) ? 1.0 : 0.0;
        }
    }

    double* deviceAugmented = nullptr;
    int* devicePivotRow = nullptr;
    double* devicePivotValue = nullptr;

    cudaEvent_t startEvent = nullptr;
    cudaEvent_t stopEvent = nullptr;

    //Centralized cleanup prevents resource leaks on failure.
    auto releaseResources = [&]() {
        if (deviceAugmented != nullptr) {
            cudaFree(deviceAugmented);
            deviceAugmented = nullptr;
        }

        if (devicePivotRow != nullptr) {
            cudaFree(devicePivotRow);
            devicePivotRow = nullptr;
        }

        if (devicePivotValue != nullptr) {
            cudaFree(devicePivotValue);
            devicePivotValue = nullptr;
        }

        if (startEvent != nullptr) {
            cudaEventDestroy(startEvent);
            startEvent = nullptr;
        }

        if (stopEvent != nullptr) {
            cudaEventDestroy(stopEvent);
            stopEvent = nullptr;
        }
        };

    try {
        //Create CUDA timing events.
        checkCuda(
            cudaEventCreate(&startEvent),
            "Failed to create CUDA start event"
        );

        checkCuda(
            cudaEventCreate(&stopEvent),
            "Failed to create CUDA stop event"
        );

        //Allocate GPU memory for the augmented matrix.
        checkCuda(
            cudaMalloc(
                reinterpret_cast<void**>(&deviceAugmented),
                augmentedBytes
            ),
            "Failed to allocate augmented matrix"
        );

        //Allocate GPU memory for pivot information.
        checkCuda(
            cudaMalloc(
                reinterpret_cast<void**>(&devicePivotRow),
                sizeof(int)
            ),
            "Failed to allocate pivot row"
        );

        checkCuda(
            cudaMalloc(
                reinterpret_cast<void**>(&devicePivotValue),
                sizeof(double)
            ),
            "Failed to allocate pivot value"
        );

        //Transfer the augmented matrix from CPU to GPU.
        checkCuda(
            cudaMemcpy(
                deviceAugmented,
                hostAugmented.data(),
                augmentedBytes,
                cudaMemcpyHostToDevice
            ),
            "Host-to-Device transfer failed"
        );

        //Configure one-dimensional kernel execution.
        const int columnBlocks =
            (totalColumns + THREADS_PER_BLOCK - 1)
            / THREADS_PER_BLOCK;

        //Configure two-dimensional elimination execution.
        dim3 eliminationBlock(16, 16);

        dim3 eliminationGrid(
            (totalColumns + eliminationBlock.x - 1)
            / eliminationBlock.x,
            (size + eliminationBlock.y - 1)
            / eliminationBlock.y
        );

        //Start measuring the CUDA execution pipeline.
        checkCuda(
            cudaEventRecord(startEvent),
            "Failed to record CUDA start event"
        );

        bool allPivotsCompleted = true;

        //Gauss-Jordan Elimination
        //Each pivot step follows the required execution order.
        for (int pivot = 0; pivot < size; pivot++) {
            //Step 1: Find the pivot using parallel reduction.
            findPivotKernel << <1, REDUCTION_THREADS >> > (
                deviceAugmented,
                size,
                pivot,
                devicePivotRow,
                devicePivotValue
                );

            checkCuda(
                cudaGetLastError(),
                "Pivot kernel launch failed"
            );

            int hostPivotRow = -1;
            double hostPivotValue = 0.0;

            //Retrieve pivot information for validation and control.
            checkCuda(
                cudaMemcpy(
                    &hostPivotRow,
                    devicePivotRow,
                    sizeof(int),
                    cudaMemcpyDeviceToHost
                ),
                "Pivot row transfer failed"
            );

            checkCuda(
                cudaMemcpy(
                    &hostPivotValue,
                    devicePivotValue,
                    sizeof(double),
                    cudaMemcpyDeviceToHost
                ),
                "Pivot value transfer failed"
            );

            //Reject singular or numerically invalid pivots.
            if (!isValidPivot(hostPivotValue) ||
                hostPivotRow < pivot ||
                hostPivotRow >= size) {
                allPivotsCompleted = false;
                break;
            }

            //Step 2: Swap the selected pivot row into position.
            swapRowsKernel << <columnBlocks, THREADS_PER_BLOCK >> > (
                deviceAugmented,
                size,
                pivot,
                hostPivotRow
                );

            checkCuda(
                cudaGetLastError(),
                "Row swap kernel launch failed"
            );

            //Step 3: Normalize the pivot row.
            normalizePivotRowKernel << <columnBlocks, THREADS_PER_BLOCK >> > (
                deviceAugmented,
                size,
                pivot,
                hostPivotValue
                );

            checkCuda(
                cudaGetLastError(),
                "Pivot normalization kernel launch failed"
            );

            //Step 4: Eliminate the pivot column from other rows.
            eliminateRowsKernel << <eliminationGrid, eliminationBlock >> > (
                deviceAugmented,
                size,
                pivot
                );

            checkCuda(
                cudaGetLastError(),
                "Elimination kernel launch failed"
            );

            //Clear the pivot column only after every elimination thread
            //has finished reading its original row factor.
            const int rowBlocks =
                (size + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

            clearPivotColumnKernel << <rowBlocks, THREADS_PER_BLOCK >> > (
                deviceAugmented,
                size,
                pivot
            );

            checkCuda(
                cudaGetLastError(),
                "Pivot-column clearing kernel launch failed"
            );
        }

        //Record and synchronize the end of GPU execution.
        checkCuda(
            cudaEventRecord(stopEvent),
            "Failed to record CUDA stop event"
        );

        checkCuda(
            cudaEventSynchronize(stopEvent),
            "CUDA execution synchronization failed"
        );

        float executionMilliseconds = 0.0f;

        checkCuda(
            cudaEventElapsedTime(
                &executionMilliseconds,
                startEvent,
                stopEvent
            ),
            "Failed to calculate CUDA execution time"
        );

        result.kernelTime = executionMilliseconds;

        //Device-to-Host Transfer
        //Retrieve the inverse matrix after successful elimination.
        if (allPivotsCompleted) {
            checkCuda(
                cudaMemcpy(
                    hostAugmented.data(),
                    deviceAugmented,
                    augmentedBytes,
                    cudaMemcpyDeviceToHost
                ),
                "Device-to-Host transfer failed"
            );

            bool valid = true;

            //Extract the right half of the augmented matrix.
            for (int row = 0; row < size && valid; row++) {
                for (int col = 0; col < size; col++) {
                    double value = hostAugmented[
                        row * totalColumns + size + col
                    ];

                    if (!isfinite(value)) {
                        valid = false;
                        break;
                    }

                    result.inverse(row, col) = value;
                }
            }

            result.success = valid;
        }
    }
    catch (...) {
        releaseResources();
        throw;
    }

    //Release GPU allocations and CUDA events.
    releaseResources();

    auto endToEndEnd = chrono::steady_clock::now();

    //End-to-end time includes host initialization, GPU allocation,
    //transfers, execution and resource cleanup.
    result.endToEndTime =
        chrono::duration<double, milli>(
            endToEndEnd - endToEndStart
        ).count();

    return result;
}


//CUDA CSV Initialization
//Creates the result directory and initializes the CSV file.
void initializeCSV() {
    //Use standard filesystem operations for Windows and Linux.
    _mkdir("Results");

    ofstream outputFile(CSV_FILE, ios::trunc);

    if (!outputFile) {
        throw runtime_error(
            "Unable to create CUDA CSV file."
        );
    }

    outputFile
        << "Matrix Size,Algorithm,Threads / Processes,"
        << "Record Type,Run Number,"
        << "Execution Time (ms),Kernel Time (ms),End-to-End Time (ms),"
        << "Mean (ms),Standard Deviation (ms),"
        << "Verification Status,Maximum Absolute Residual,Relative Residual,Maximum Reference Error\n";
}


//CUDA Individual Run Output
//Records execution pipeline time and end-to-end time.
void appendCudaRun(
    size_t matrixSize,
    int runNumber,
    double kernelTime,
    double endToEndTime,
    const string& status,
    double maxError,
    double relativeResidual,
    double maxReferenceError
) {
    ofstream outputFile(CSV_FILE, ios::app);

    if (!outputFile) {
        throw runtime_error(
            "Unable to append CUDA run result."
        );
    }

    outputFile << fixed << setprecision(10)
        << matrixSize << ","
        << "Gauss-Jordan,"
        << "CUDA,"
        << "RUN,"
        << runNumber << ","
        << endToEndTime << ","
        << kernelTime << ","
        << endToEndTime << ","
        << ",,"
        << status << ","
        << maxError << ","
        << relativeResidual << ","
        << maxReferenceError << "\n";
}


//CUDA Summary Output
//Records mean execution times and standard deviation.
void appendCudaSummary(
    size_t matrixSize,
    double meanKernelTime,
    double meanEndToEndTime,
    double standardDeviation,
    const string& status,
    double maxError,
    double relativeResidual,
    double maxReferenceError
) {
    ofstream outputFile(CSV_FILE, ios::app);

    if (!outputFile) {
        throw runtime_error(
            "Unable to append CUDA summary."
        );
    }

    outputFile << fixed << setprecision(10)
        << matrixSize << ","
        << "Gauss-Jordan,"
        << "CUDA,"
        << "SUMMARY,"
        << ","
        << meanEndToEndTime << ","
        << meanKernelTime << ","
        << meanEndToEndTime << ","
        << meanEndToEndTime << ","
        << standardDeviation << ","
        << status << ","
        << maxError << ","
        << relativeResidual << ","
        << maxReferenceError << "\n";
}


//CUDA Benchmark Execution
//Performs warm-up, formal measurements and verification.
int main(int argc, char* argv[]) {
    try {
        BenchmarkSettings settings;
        string configError;
        if (!parseBenchmarkArguments(argc, argv, settings, configError)) {
            cerr << "Invalid benchmark settings: " << configError << '\n';
            return 1;
        }
        cout << string(55, '=') << '\n';
        cout << "CUDA Matrix Inversion\n";
        cout << string(55, '=') << '\n';

        //Detect available CUDA devices.
        int deviceCount = 0;

        checkCuda(
            cudaGetDeviceCount(&deviceCount),
            "Unable to detect CUDA device"
        );

        if (deviceCount == 0) {
            cout << "No CUDA-compatible GPU detected.\n";
            return 1;
        }

        //Retrieve GPU hardware information.
        cudaDeviceProp deviceProperties{};

        checkCuda(
            cudaGetDeviceProperties(&deviceProperties, 0),
            "Unable to obtain GPU information"
        );

        checkCuda(
            cudaSetDevice(0),
            "Unable to select CUDA device"
        );

        printAlignedResult("GPU", deviceProperties.name);
        printAlignedResult(
            "Compute Capability",
            to_string(deviceProperties.major) + "." +
            to_string(deviceProperties.minor)
        );
        printAlignedResult(
            "Multiprocessors",
            to_string(deviceProperties.multiProcessorCount)
        );
        printAlignedResult(
            "Global Memory",
            to_string(deviceProperties.totalGlobalMem / (1024 * 1024)) + " MB"
        );

        if (settings.testingOnly) {
            const Matrix original = generateMatrix(2, settings.randomSeed);
            Matrix reference(2, 2);
            const bool referenceSuccess = invertMatrixReference(original, reference);
            vector<double> kernelTimes, endToEndTimes;
            kernelTimes.reserve(BENCHMARK_RUNS);
            endToEndTimes.reserve(BENCHMARK_RUNS);
            CudaInversionResult warmupResult = invertMatrixCUDA(original);
            bool allRunsSuccessful = warmupResult.success;
            Matrix finalInverse(2, 2);

            if (allRunsSuccessful) {
                for (int run = 0; run < BENCHMARK_RUNS; run++) {
                    CudaInversionResult runResult = invertMatrixCUDA(original);
                    if (!runResult.success) { allRunsSuccessful = false; break; }
                    kernelTimes.push_back(runResult.kernelTime);
                    endToEndTimes.push_back(runResult.endToEndTime);
                    finalInverse = runResult.inverse;
                }
            }

            VerificationResult verification{ false, 0.0, 0.0, 0.0 };
            if (allRunsSuccessful && referenceSuccess) verification = verifyInverse(original, finalInverse, reference);
            if (verification.passed) printMatrixFull(finalInverse, "Inverse Matrix (CUDA)");
            const string status = (allRunsSuccessful && verification.passed) ? "PASS" : "FAIL";
            const BenchmarkResult kernelStatistics = calculateStatistics(kernelTimes);
            const BenchmarkResult endToEndStatistics = calculateStatistics(endToEndTimes);

            ostringstream meanKernelTime, meanEndToEndTime, endToEndDeviation, maxResidual, relativeResidual, maxReferenceResidual;
            meanKernelTime << fixed << setprecision(4) << kernelStatistics.mean;
            meanEndToEndTime << fixed << setprecision(4) << endToEndStatistics.mean;
            endToEndDeviation << fixed << setprecision(4) << endToEndStatistics.standardDeviation;
            maxResidual << scientific << setprecision(2) << verification.maxAbsoluteError;
            relativeResidual << scientific << setprecision(2) << verification.relativeResidual;
            maxReferenceResidual << scientific << setprecision(2) << verification.maxReferenceError;

            printBenchmarkSectionTitle(2);
            const vector<string> tableHeaders = {
                "Threads/Block", "Mean Pipeline (ms)", "Mean End-to-End (ms)",
                "Std Dev (ms)", "Max Abs Res", "Rel Res", "Max Ref Error", "Status"
            };
            const vector<size_t> columnWidths = { 14, 19, 21, 14, 13, 10, 15, 8 };
            printBenchmarkTableHeader(tableHeaders, columnWidths);
            printBenchmarkTableRow({
                to_string(THREADS_PER_BLOCK), meanKernelTime.str(),
                meanEndToEndTime.str(), endToEndDeviation.str(),
                maxResidual.str(), relativeResidual.str(), maxReferenceResidual.str(), status
            }, columnWidths);
            printBenchmarkSectionEnd();
            return status == "PASS" ? 0 : 1;
        }

        printAlignedResult("Random Seed", to_string(settings.randomSeed));

        ostringstream matrixSizesText;
        for (size_t i = 0; i < settings.matrixSizes.size(); i++) {
            if (i > 0) matrixSizesText << " ";
            matrixSizesText << settings.matrixSizes[i];
        }
        printAlignedResult("Matrix Sizes", matrixSizesText.str());
        printAlignedResult("Warm-up Runs", to_string(WARM_UP_RUNS));
        printAlignedResult("Benchmark Runs", to_string(BENCHMARK_RUNS));

        //Initialize CUDA benchmark output.
        initializeCSV();

        bool overallSuccess = true;

        //Matrix Size Benchmark Loop
        //Each matrix size uses the same random seed.
        for (size_t matrixSize : settings.matrixSizes) {
            printBenchmarkSectionTitle(matrixSize);

            //Generate the shared benchmark input matrix.
            Matrix original = generateMatrix(matrixSize, settings.randomSeed);
            Matrix reference(matrixSize, matrixSize);
            const bool referenceSuccess = invertMatrixReference(original, reference);
            printMatrixPreview(original);

            //Warm-up Execution
            //Runs before formal performance measurements.
bool warmupSuccess = true;

            for (int warmup = 0; warmup < WARM_UP_RUNS; warmup++) {
                CudaInversionResult warmupResult =
                    invertMatrixCUDA(original);

                if (!warmupResult.success) {
                    warmupSuccess = false;
                    break;
                }
            }

            if (!warmupSuccess) {
                cout << "Warm-up inversion failed.\n";
                overallSuccess = false;
                continue;
            }

//Formal Benchmark
            //Stores individual timing measurements.
            vector<double> kernelTimes;
            vector<double> endToEndTimes;

            kernelTimes.reserve(BENCHMARK_RUNS);
            endToEndTimes.reserve(BENCHMARK_RUNS);

            Matrix finalInverse(matrixSize, matrixSize);
            bool inversionSuccess = true;

            for (int run = 1; run <= BENCHMARK_RUNS; run++) {
CudaInversionResult runResult =
                    invertMatrixCUDA(original);

                if (!runResult.success) {
                    cerr << "CUDA inversion failed on Run " << run << ".\\n";
inversionSuccess = false;
                    overallSuccess = false;
                    break;
                }

                kernelTimes.push_back(runResult.kernelTime);
                endToEndTimes.push_back(runResult.endToEndTime);

                finalInverse = runResult.inverse;

}

            if (!inversionSuccess) {
                continue;
            }

            //Correctness Verification
            //Uses the shared numerical validation criteria.
VerificationResult verification{ false, 0.0, 0.0, 0.0 };
            if (referenceSuccess) verification = verifyInverse(original, finalInverse, reference);

            string verificationStatus =
                verification.passed ? "PASS" : "FAIL";

            if (!verification.passed) {
                overallSuccess = false;
            }

ostringstream maxResidual;
            ostringstream relativeResidual;

            maxResidual << fixed << setprecision(4)
                        << verification.maxAbsoluteError;
            relativeResidual << fixed << setprecision(4)
                             << verification.relativeResidual;

//Benchmark Statistics
            //Calculate mean and sample standard deviation.
            BenchmarkResult kernelStatistics =
                calculateStatistics(kernelTimes);

            BenchmarkResult endToEndStatistics =
                calculateStatistics(endToEndTimes);

            //Individual CSV Records
            //Store every formal benchmark run.
            for (int i = 0; i < BENCHMARK_RUNS; i++) {
                appendCudaRun(
                    matrixSize,
                    i + 1,
                    kernelTimes[i],
                    endToEndTimes[i],
                    verificationStatus,
                    verification.maxAbsoluteError,
                    verification.relativeResidual,
                    verification.maxReferenceError
                );
            }

            //CSV Summary
            //Store mean and standard deviation.
            appendCudaSummary(
                matrixSize,
                kernelStatistics.mean,
                endToEndStatistics.mean,
                endToEndStatistics.standardDeviation,
                verificationStatus,
                verification.maxAbsoluteError,
                verification.relativeResidual,
                verification.maxReferenceError
            );

            //Display all timing runs and summary metrics in one table.
            ostringstream meanKernelTime;
            ostringstream meanEndToEndTime;
            ostringstream endToEndDeviation;
            ostringstream maxResidualFormatted;
            ostringstream relativeResidualFormatted;
            ostringstream maxReferenceResidualFormatted;

            meanKernelTime << fixed << setprecision(4) << kernelStatistics.mean;
            meanEndToEndTime << fixed << setprecision(4) << endToEndStatistics.mean;
            endToEndDeviation << fixed << setprecision(4)
                              << endToEndStatistics.standardDeviation;
            maxResidualFormatted << scientific << setprecision(2)
                                 << verification.maxAbsoluteError;
            relativeResidualFormatted << scientific << setprecision(2)
                                      << verification.relativeResidual;
            maxReferenceResidualFormatted << scientific << setprecision(2)
                                          << verification.maxReferenceError;

            printBenchmarkRunTable(
                {
                    { "Device Execution Pipeline (ms)", kernelTimes },
                    { "End-to-End Time (ms)", endToEndTimes }
                },
                {
                    { "Mean Pipeline (ms)", meanKernelTime.str() },
                    { "Mean End-to-End (ms)", meanEndToEndTime.str() },
                    { "Std Dev (ms)", endToEndDeviation.str() },
                    { "Max Abs Res", maxResidualFormatted.str() },
                    { "Rel Res", relativeResidualFormatted.str() },
                    { "Max Reference Error", maxReferenceResidualFormatted.str() },
                    { "Verification", verificationStatus }
                },
                true
            );
            printBenchmarkSectionEnd();
        }

        //Final Benchmark Result
        cout << "\n" << string(55, '=') << '\n';

        if (overallSuccess) {
            cout << "CUDA Benchmark Completed Successfully\n";
        }
        else {
            cout << "CUDA Benchmark Completed With Errors\n";
        }

        printAlignedResult("Results saved to", CSV_FILE);
        cout << string(55, '=') << '\n';

        return overallSuccess ? 0 : 1;
    }
    catch (const exception& error) {
        cerr << "\nCUDA Benchmark Error: "
            << error.what() << "\n";

        return 1;
    }
}
