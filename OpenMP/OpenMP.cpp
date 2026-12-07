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
    int threadCount, omp_sched_t scheduleKind) {
    if (original.rows == 0 || original.rows != original.cols ||
        original.empty() || !isFiniteMatrix(original) || threadCount < 1) return false;

    const size_t size = original.rows;
    const size_t width = 2 * size;
    Matrix augmented = createAugmentedMatrix(original);
    bool singular = false;
    omp_set_schedule(scheduleKind, 0);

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

#pragma omp for schedule(runtime)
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

//Run the teacher-template schedule comparison at a fixed matrix size.
int runScheduleComparison(size_t matrixSize, int threadCount) {
    if (matrixSize < MIN_CUSTOM_MATRIX_SIZE || matrixSize > MAX_CUSTOM_MATRIX_SIZE ||
        threadCount < 1) {
        cerr << "Invalid schedule benchmark configuration.\n";
        return 1;
    }
    filesystem::create_directories("Results");
    const string output = "Results/openmp_schedule.csv";
    ofstream csv(output, ios::trunc);
    if (!csv) { cerr << "Unable to create " << output << '\n'; return 1; }

    csv << "Matrix Size,Augmented Rows,Augmented Columns,Threads,Schedule,Iteration,"
        << "Execution Time (ms),Mean Time (ms),Std Dev (ms),Max Absolute Residual,"
        << "Relative Residual,Maximum Reference Error,Verification\n";

    const Matrix original = generateMatrix(matrixSize, 2026);
    Matrix reference(matrixSize, matrixSize);
    const bool referenceSuccess = invertMatrixReference(original, reference);
    const vector<pair<string, omp_sched_t>> schedules = {
        {"static", omp_sched_static}, {"dynamic", omp_sched_dynamic},
        {"guided", omp_sched_guided}, {"auto", omp_sched_auto}
    };
    omp_set_dynamic(0);
    bool overallSuccess = true;

    cout << "\nOpenMP Schedule Comparison\n";
    printAlignedResult("Original Matrix", to_string(matrixSize) + " x " + to_string(matrixSize));
    printAlignedResult("Augmented Matrix", to_string(matrixSize) + " x " + to_string(2 * matrixSize));
    printAlignedResult("Threads", to_string(threadCount));
    printAlignedResult("Formal Iterations", "4");
    cout << string(78, '-') << '\n';
    cout << left << setw(12) << "Schedule" << right << setw(16) << "1st (ms)"
         << setw(16) << "2nd (ms)" << setw(16) << "3rd (ms)"
         << setw(16) << "4th (ms)" << setw(16) << "Average (ms)" << '\n';

    for (const auto& item : schedules) {
        Matrix inverse(matrixSize, matrixSize);
        if (!invertMatrix(original, inverse, threadCount, item.second)) {
            cerr << "Warm-up failed for schedule " << item.first << '\n';
            overallSuccess = false;
            continue;
        }
        vector<double> times;
        times.reserve(4);
        bool successful = true;
        for (int iteration = 1; iteration <= 4; iteration++) {
            Timer timer;
            timer.start();
            const bool ok = invertMatrix(original, inverse, threadCount, item.second);
            const double elapsed = timer.stop();
            if (!ok) { successful = false; break; }
            times.push_back(elapsed);
        }
        VerificationResult verification{false, 0.0, 0.0, 0.0};
        if (successful && referenceSuccess) verification = verifyInverse(original, inverse, reference);
        const string status = successful && verification.passed ? "PASS" : "FAIL";
        if (status != "PASS") overallSuccess = false;
        const BenchmarkResult stats = calculateStatistics(times);

        cout << left << setw(12) << item.first;
        for (size_t i = 0; i < 4; i++) {
            cout << right << setw(16);
            if (i < times.size()) cout << fixed << setprecision(4) << times[i];
            else cout << "N/A";
        }
        cout << right << setw(16) << fixed << setprecision(4) << stats.mean << '\n';

        for (size_t i = 0; i < times.size(); i++)
            csv << matrixSize << ',' << matrixSize << ',' << 2 * matrixSize << ','
                << threadCount << ',' << item.first << ',' << (i + 1) << ','
                << fixed << setprecision(10) << times[i] << ',' << stats.mean << ','
                << stats.standardDeviation << ',' << verification.maxAbsoluteError << ','
                << verification.relativeResidual << ',' << verification.maxReferenceError
                << ',' << status << '\n';
    }
    printAlignedResult("Verification", overallSuccess ? "PASS" : "FAIL");
    printAlignedResult("CSV Output", output);
    return overallSuccess ? 0 : 1;
}


//Main
int main(int argc, char* argv[]) {
    try {
        BenchmarkSettings settings;
        string configError;
        if (argc == 4 && string(argv[1]) == "--schedule-benchmark") {
            unsigned long long n = 0, threads = 0;
            if (!parseUnsignedInteger(argv[2], n) || !parseUnsignedInteger(argv[3], threads) ||
                n < MIN_CUSTOM_MATRIX_SIZE || n > MAX_CUSTOM_MATRIX_SIZE ||
                threads == 0 || threads > 1024) {
                cerr << "Usage: OpenMP.exe --schedule-benchmark <N> <threads>\n";
                return 1;
            }
            return runScheduleComparison(static_cast<size_t>(n), static_cast<int>(threads));
        }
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
                if (!invertMatrix(original, inverse, threadCount, omp_sched_static)) allRunsSuccessful = false;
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
                const bool successful = invertMatrix(original, inverse, threadCount, omp_sched_static);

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
