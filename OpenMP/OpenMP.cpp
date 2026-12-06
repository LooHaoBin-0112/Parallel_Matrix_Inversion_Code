#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include <filesystem>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <omp.h>

#include "Matrix.h"
#include "MatrixUtils.h"
#include "Benchmark.h"

using namespace std;

//Benchmark Configuration
const vector<size_t> MATRIX_SIZES = { 64, 128, 256, 512, 1024, 2048 };
const vector<int> THREAD_COUNTS = { 1, 2, 4, 8, 16 };
const uint32_t RANDOM_SEED = 2026;
const string OUTPUT_FILE = "Results/openmp.csv";


//Matrix Inversion using Gauss-Jordan Elimination with Partial Pivoting
bool invertMatrix(
    const Matrix& original,
    Matrix& inverse
) {
    //Validate dimensions, storage and input values.
    if (original.rows == 0 ||
        original.rows != original.cols ||
        original.empty() ||
        !isFiniteMatrix(original)) {
        return false;
    }

    const size_t size = original.rows;

    Matrix working = original;
    inverse = createIdentityMatrix(size);

    //Gauss-Jordan Elimination
    for (size_t pivotCol = 0; pivotCol < size; pivotCol++) {
        //Find the row with the largest absolute pivot value.
        size_t pivotRow = pivotCol;
        double maxPivot = abs(working(pivotCol, pivotCol));

        for (size_t row = pivotCol + 1; row < size; row++) {
            const double currentValue = abs(working(row, pivotCol));

            if (currentValue > maxPivot) {
                maxPivot = currentValue;
                pivotRow = row;
            }
        }

        //Reject zero, extremely small or non-finite pivots.
        if (!isValidPivot(maxPivot)) {
            return false;
        }

        //Swap pivot rows when necessary.
        if (pivotRow != pivotCol) {
            for (size_t col = 0; col < size; col++) {
                swap(
                    working(pivotCol, col),
                    working(pivotRow, col)
                );

                swap(
                    inverse(pivotCol, col),
                    inverse(pivotRow, col)
                );
            }
        }

        const double pivotValue = working(pivotCol, pivotCol);

        //Normalize the pivot row.
        for (size_t col = pivotCol; col < size; col++) {
            working(pivotCol, col) /= pivotValue;
        }

        for (size_t col = 0; col < size; col++) {
            inverse(pivotCol, col) /= pivotValue;
        }

        working(pivotCol, pivotCol) = 1.0;

        //Eliminate the pivot column from all other rows.
        //Each thread updates a different matrix row.
#pragma omp parallel for schedule(static)
        for (long long row = 0;
            row < static_cast<long long>(size);
            row++) {
            if (row == static_cast<long long>(pivotCol)) {
                continue;
            }

            const double factor = working(row, pivotCol);

            if (factor == 0.0) {
                continue;
            }

            //Update the remaining elements in the working matrix.
            for (size_t col = pivotCol + 1; col < size; col++) {
                working(row, col) -=
                    factor * working(pivotCol, col);
            }

            //Apply the same elimination operation to the inverse.
            for (size_t col = 0; col < size; col++) {
                inverse(row, col) -=
                    factor * inverse(pivotCol, col);
            }

            working(row, pivotCol) = 0.0;
        }
    }

    //Reject invalid numerical results.
    return isFiniteMatrix(inverse);
}


//Main
int main() {
    cout << string(55, '=') << '\n';
    cout << "OpenMP Matrix Inversion\n";
    cout << string(55, '=') << "\n\n";

    filesystem::create_directories("Results");

    //Disable dynamic adjustment for consistent thread counts.
    omp_set_dynamic(0);

    //Reset the CSV file and write its header.
    writeCsvHeader(OUTPUT_FILE);

    //Matrix Size Benchmark Loop
    for (size_t matrixSize : MATRIX_SIZES) {
        cout << '\n';
        printAlignedResult("Matrix Size", to_string(matrixSize) + " x " + to_string(matrixSize));

        //Generate the same deterministic input matrix.
        const Matrix original = generateMatrix(
            matrixSize,
            RANDOM_SEED
        );

        //Thread Count Benchmark Loop
        for (int threadCount : THREAD_COUNTS) {
            printAlignedResult("Threads", to_string(threadCount));

            omp_set_num_threads(threadCount);

            Matrix inverse(matrixSize, matrixSize);
            bool allRunsSuccessful = true;

            //Reuse the same input matrix for every benchmark run.
            auto inversionTask = [&]() {
                const bool successful = invertMatrix(original, inverse);

                if (!successful) {
                    allRunsSuccessful = false;
                }
                };

            //Perform warm-up and formal benchmark executions.
            const BenchmarkResult benchmark = runBenchmark(inversionTask);

            //Verification
            VerificationResult verification{ false, 0.0, 0.0, 0.0 };

            if (allRunsSuccessful) {
                verification = verifySequentialInverse(
                    original,
                    inverse
                );
            }

            const string status = verification.passed ? "PASS" : "FAIL";

            //CSV Individual Run Output
            for (size_t run = 0; run < benchmark.runTimes.size(); run++) {
                appendCsvRun(
                    OUTPUT_FILE,
                    matrixSize,
                    "OpenMP",
                    threadCount,
                    static_cast<int>(run + 1),
                    benchmark.runTimes[run],
                    status,
                    verification.maxAbsoluteError,
                    verification.relativeResidual
                );
            }

            //CSV Benchmark Summary
            appendCsvSummary(
                OUTPUT_FILE,
                matrixSize,
                "OpenMP",
                threadCount,
                benchmark.mean,
                benchmark.standardDeviation,
                status,
                verification.maxAbsoluteError,
                verification.relativeResidual
            );

            //Display Benchmark Results
            ostringstream meanTime;
            ostringstream standardDeviation;
            ostringstream maxResidual;
            ostringstream relativeResidual;

            meanTime << fixed << setprecision(4) << benchmark.mean << " ms";
            standardDeviation << fixed << setprecision(4)
                              << benchmark.standardDeviation << " ms";
            maxResidual << fixed << setprecision(4)
                        << verification.maxAbsoluteError;
            relativeResidual << fixed << setprecision(4)
                             << verification.relativeResidual;

            printAlignedResult("Mean Execution Time", meanTime.str());
            printAlignedResult("Standard Deviation", standardDeviation.str());
            printAlignedResult("Maximum Absolute Residual", maxResidual.str());
            printAlignedResult("Relative Residual", relativeResidual.str());
            printAlignedResult("Verification", status);
        }
    }

    //Final Summary
    cout << "\nOpenMP Benchmark completed.\n";
    cout << "Results saved to: " << OUTPUT_FILE << "\n";

    return 0;
}
