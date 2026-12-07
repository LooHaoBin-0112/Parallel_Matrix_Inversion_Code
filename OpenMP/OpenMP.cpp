#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include <filesystem>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <new>
#include <omp.h>

#include "Matrix.h"
#include "MatrixUtils.h"
#include "Benchmark.h"
#include "BenchmarkConfig.h"

using namespace std;

//Benchmark Configuration
const vector<int> THREAD_COUNTS = { 1, 2, 4, 8, 16 };
const string OUTPUT_FILE = "Results/openmp.csv";


//Matrix Inversion using Gauss-Jordan Elimination with Partial Pivoting
//Reuse one OpenMP team across pivot stages; each stage has coordinated pivot
//operations followed by independent target-row elimination on [A | I].
bool invertMatrix(const Matrix& original, Matrix& inverse,
    int threadCount) {
    if (original.rows == 0 || original.rows != original.cols ||
        original.empty() || !isFiniteMatrix(original) || threadCount < 1) return false;

    const size_t size = original.rows;
    const size_t width = 2 * size;
    Matrix augmented = createAugmentedMatrix(original);
    bool singular = false;

#pragma omp parallel num_threads(threadCount) shared(augmented, singular)
    {
        //Pivot stages are sequential because stage k+1 depends on stage k.
        for (size_t pivotCol = 0; pivotCol < size; pivotCol++) {
#pragma omp single
            {
                size_t pivotRow = pivotCol;
                double maxPivot = std::abs(augmented(pivotCol, pivotCol));

                for (size_t row = pivotCol + 1; row < size; row++) {
                    const double value = std::abs(augmented(row, pivotCol));
                    if (value > maxPivot) {
                        maxPivot = value;
                        pivotRow = row;
                    }
                }

                if (!isValidPivot(maxPivot)) {
                    singular = true;
                }
                else {
                    //Swap all 2N elements so both halves remain aligned.
                    if (pivotRow != pivotCol) {
                        for (size_t col = 0; col < width; col++) {
                            std::swap(
                                augmented(pivotCol, col),
                                augmented(pivotRow, col)
                            );
                        }
                    }

                    const double pivotValue = augmented(pivotCol, pivotCol);
                    for (size_t col = 0; col < width; col++) {
                        augmented(pivotCol, col) /= pivotValue;
                    }
                    augmented(pivotCol, pivotCol) = 1.0;
                }
            }
            //The single barrier publishes the normalized pivot row.
            if (singular) break;

#pragma omp for schedule(static)
            for (long long row = 0; row < static_cast<long long>(size); row++) {
                if (row == static_cast<long long>(pivotCol)) continue;

                const size_t target = static_cast<size_t>(row);
                const double factor = augmented(target, pivotCol);
                if (factor == 0.0) continue;

                //Each iteration reads the pivot row and writes one target row.
                for (size_t col = 0; col < width; col++) {
                    augmented(target, col) -=
                        factor * augmented(pivotCol, col);
                }
                augmented(target, pivotCol) = 0.0;
            }
            //The omp-for barrier completes this stage before the next pivot.
        }
    }

    return !singular && extractInverseMatrix(augmented, inverse);
}

//Main
int main(int argc, char* argv[]) {
    try {
        BenchmarkSettings settings;
        string configError;
        if (!parseBenchmarkArguments(argc, argv, settings, configError)) {
            cerr << "Invalid benchmark settings: " << configError << '\n';
            return 1;
        }
    cout << string(55, '=') << '\n';
    cout << "OpenMP Matrix Inversion\n";
    cout << string(55, '=') << '\n';

    //Disable dynamic adjustment for consistent thread counts.
    omp_set_dynamic(0);

    if (settings.testingOnly) {
        const Matrix original = generateMatrix(2, settings.randomSeed);
        Matrix reference(2, 2);
        const bool referenceSuccess = invertMatrixReference(original, reference);
        bool overallSuccess = true;
        printBenchmarkSectionTitle(2);

        const vector<string> tableHeaders = {
            "Threads", "Mean Time (ms)", "Std Dev (ms)",
            "Max Abs Res", "Rel Res", "Max Ref Error", "Status"
        };
        const vector<size_t> columnWidths = { 10, 16, 14, 13, 10, 15, 8 };
        printBenchmarkTableHeader(tableHeaders, columnWidths);

        for (int threadCount : THREAD_COUNTS) {
            omp_set_num_threads(threadCount);
            Matrix inverse(2, 2);
            bool allRunsSuccessful = true;
            auto inversionTask = [&]() {
                if (!invertMatrix(original, inverse, threadCount)) allRunsSuccessful = false;
            };
            const BenchmarkResult benchmark = runBenchmark(inversionTask);
            VerificationResult verification{ false, 0.0, 0.0, 0.0 };
            if (allRunsSuccessful && referenceSuccess) verification = verifyInverse(original, inverse, reference);
            if (threadCount == THREAD_COUNTS.front() && verification.passed) {
                printMatrixFull(inverse, "Inverse Matrix (OpenMP)");
            }
            const string status = (allRunsSuccessful && verification.passed) ? "PASS" : "FAIL";

            ostringstream meanTime, standardDeviation, maxResidual, relativeResidual, maxReferenceResidual;
            meanTime << fixed << setprecision(4) << benchmark.mean;
            standardDeviation << fixed << setprecision(4) << benchmark.standardDeviation;
            maxResidual << scientific << setprecision(2) << verification.maxAbsoluteError;
            relativeResidual << scientific << setprecision(2) << verification.relativeResidual;
            maxReferenceResidual << scientific << setprecision(2) << verification.maxReferenceError;

            printBenchmarkTableRow({
                to_string(threadCount), meanTime.str(), standardDeviation.str(),
                maxResidual.str(), relativeResidual.str(), maxReferenceResidual.str(), status
            }, columnWidths);
            if (status != "PASS") overallSuccess = false;
        }
        printBenchmarkSectionEnd();
        return overallSuccess ? 0 : 1;
    }

    filesystem::create_directories("Results");

    //Reset the CSV file and write its header.
    writeCsvHeader(OUTPUT_FILE);

    //Matrix Size Benchmark Loop
    for (size_t matrixSize : settings.matrixSizes) {
        printBenchmarkSectionTitle(matrixSize);

        //Generate the same deterministic input matrix.
        const Matrix original = generateMatrix(
            matrixSize,
            settings.randomSeed
        );
        Matrix reference(matrixSize, matrixSize);
        const bool referenceSuccess = invertMatrixReference(original, reference);
        printMatrixPreview(original);

        //Thread Count Benchmark Loop
        for (int threadCount : THREAD_COUNTS) {
            omp_set_num_threads(threadCount);

            Matrix inverse(matrixSize, matrixSize);
            bool allRunsSuccessful = true;

            //Reuse the same input matrix for every benchmark run.
            auto inversionTask = [&]() {
                const bool successful = invertMatrix(original, inverse, threadCount);

                if (!successful) {
                    allRunsSuccessful = false;
                }
                };

            //Perform warm-up and formal benchmark executions.
            const BenchmarkResult benchmark = runBenchmark(inversionTask);

            //Verification
            VerificationResult verification{ false, 0.0, 0.0, 0.0 };

            if (allRunsSuccessful && referenceSuccess) {
                verification = verifyInverse(original, inverse, reference);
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
                    verification.relativeResidual,
                    verification.maxReferenceError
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
                verification.relativeResidual,
                verification.maxReferenceError
            );

            //Display run measurements and summary metrics for this thread count.
            ostringstream meanTime;
            ostringstream standardDeviation;
            ostringstream maxResidual;
            ostringstream relativeResidual;
            ostringstream maxReferenceError;

            meanTime << fixed << setprecision(4) << benchmark.mean;
            standardDeviation << fixed << setprecision(4)
                              << benchmark.standardDeviation;
            maxResidual << scientific << setprecision(2)
                        << verification.maxAbsoluteError;
            relativeResidual << scientific << setprecision(2)
                             << verification.relativeResidual;
            maxReferenceError << scientific << setprecision(2)
                              << verification.maxReferenceError;

            printBenchmarkRunTable(
                { { "Time (ms)", benchmark.runTimes } },
                {
                    { "Threads", to_string(threadCount) },
                    { "Mean Time (ms)", meanTime.str() },
                    { "Std Dev (ms)", standardDeviation.str() },
                    { "Max Abs Res", maxResidual.str() },
                    { "Rel Res", relativeResidual.str() },
                    { "Max Reference Error", maxReferenceError.str() },
                    { "Verification", status }
                }
            );
            printBenchmarkSectionEnd();
        }
    }

    //Final Summary
    cout << "\nOpenMP Benchmark completed.\n";
    cout << "Results saved to: " << OUTPUT_FILE << "\n";

        return 0;
    }
    catch (const bad_alloc&) {
        cerr << "Memory allocation failed. Reduce the matrix size and try again.\n";
        return 1;
    }
    catch (const exception& error) {
        cerr << "Benchmark error: " << error.what() << '\n';
        return 1;
    }
}
