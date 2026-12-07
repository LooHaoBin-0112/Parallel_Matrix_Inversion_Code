#include "Matrix.h"
#include "MatrixUtils.h"
#include "Benchmark.h"
#include "BenchmarkConfig.h"

#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include <filesystem>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <new>

using namespace std;

//Benchmark Configuration
const string OUTPUT_FILE = "Results/sequential.csv";


//Matrix Inversion using Gauss-Jordan Elimination with Partial Pivoting
//Uses one contiguous row-major N x 2N augmented matrix [A | I].
bool invertMatrix(
    const Matrix& original,
    Matrix& inverse
) {
    if (original.rows == 0 ||
        original.rows != original.cols ||
        original.empty() ||
        !isFiniteMatrix(original)) {
        return false;
    }

    const size_t size = original.rows;
    const size_t width = 2 * size;
    Matrix augmented = createAugmentedMatrix(original);

    //Gauss-Jordan Elimination with Partial Pivoting.
    for (size_t pivotCol = 0; pivotCol < size; pivotCol++) {
        size_t pivotRow = pivotCol;
        double maxPivot = std::abs(augmented(pivotCol, pivotCol));

        //Find the largest absolute pivot in the remaining column.
        for (size_t row = pivotCol + 1; row < size; row++) {
            const double value = std::abs(augmented(row, pivotCol));
            if (value > maxPivot) {
                maxPivot = value;
                pivotRow = row;
            }
        }

        if (!isValidPivot(maxPivot)) return false;

        //Swap the complete augmented rows, including both [A | I] halves.
        if (pivotRow != pivotCol) {
            for (size_t col = 0; col < width; col++) {
                std::swap(
                    augmented(pivotCol, col),
                    augmented(pivotRow, col)
                );
            }
        }

        //Normalize the complete pivot row.
        const double pivotValue = augmented(pivotCol, pivotCol);
        for (size_t col = 0; col < width; col++) {
            augmented(pivotCol, col) /= pivotValue;
        }
        augmented(pivotCol, pivotCol) = 1.0;

        //Eliminate the pivot column from every other row.
        for (size_t row = 0; row < size; row++) {
            if (row == pivotCol) continue;

            const double factor = augmented(row, pivotCol);
            if (factor == 0.0) continue;

            for (size_t col = 0; col < width; col++) {
                augmented(row, col) -=
                    factor * augmented(pivotCol, col);
            }
            augmented(row, pivotCol) = 0.0;
        }
    }

    return extractInverseMatrix(augmented, inverse);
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
    cout << "Sequential Matrix Inversion\n";
    cout << string(55, '=') << '\n';

    if (settings.testingOnly) {
        const Matrix original = generateMatrix(2, settings.randomSeed);
        Matrix inverse(2, 2);
        bool allRunsSuccessful = true;
        auto inversionTask = [&]() {
            if (!invertMatrix(original, inverse)) allRunsSuccessful = false;
        };
        const BenchmarkResult benchmark = runBenchmark(inversionTask);
        VerificationResult verification{ false, 0.0, 0.0, 0.0 };
        if (allRunsSuccessful) verification = verifySequentialInverse(original, inverse);
        if (verification.passed) printMatrixFull(inverse, "Inverse Matrix (Sequential)");
        const string status = (allRunsSuccessful && verification.passed) ? "PASS" : "FAIL";

        ostringstream meanTime, standardDeviation, maxResidual, relativeResidual;
        meanTime << fixed << setprecision(4) << benchmark.mean;
        standardDeviation << fixed << setprecision(4) << benchmark.standardDeviation;
        maxResidual << scientific << setprecision(2) << verification.maxAbsoluteError;
        relativeResidual << scientific << setprecision(2) << verification.relativeResidual;

        printBenchmarkSectionTitle(2);
        const vector<string> tableHeaders = {
            "Mode", "Mean Time (ms)", "Std Dev (ms)",
            "Max Abs Res", "Rel Res", "Status"
        };
        const vector<size_t> columnWidths = { 10, 16, 14, 13, 10, 8 };
        printBenchmarkTableHeader(tableHeaders, columnWidths);
        printBenchmarkTableRow({
            "Sequential", meanTime.str(), standardDeviation.str(),
            maxResidual.str(), relativeResidual.str(), status
        }, columnWidths);
        printBenchmarkSectionEnd();
        return status == "PASS" ? 0 : 1;
    }

    filesystem::create_directories("Results");

    //Reset the CSV file and write its header.
    writeCsvHeader(OUTPUT_FILE);

    //Matrix Size Benchmark Loop
    for (size_t matrixSize : settings.matrixSizes) {
        printBenchmarkSectionTitle(matrixSize);

        //Generate the deterministic input matrix.
        const Matrix original = generateMatrix(
            matrixSize,
            settings.randomSeed
        );
        printMatrixPreview(original);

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
                "Sequential",
                1,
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
            "Sequential",
            1,
            benchmark.mean,
            benchmark.standardDeviation,
            status,
            verification.maxAbsoluteError,
            verification.relativeResidual
        );

        //Display all run measurements and summary metrics in one table.
        ostringstream meanTime;
        ostringstream standardDeviation;
        ostringstream maxResidual;
        ostringstream relativeResidual;

        meanTime << fixed << setprecision(4) << benchmark.mean;
        standardDeviation << fixed << setprecision(4)
                          << benchmark.standardDeviation;
        maxResidual << scientific << setprecision(2)
                    << verification.maxAbsoluteError;
        relativeResidual << scientific << setprecision(2)
                         << verification.relativeResidual;

        printBenchmarkRunTable(
            { { "Time (ms)", benchmark.runTimes } },
            {
                { "Mean Time (ms)", meanTime.str() },
                { "Std Dev (ms)", standardDeviation.str() },
                { "Max Abs Res", maxResidual.str() },
                { "Rel Res", relativeResidual.str() },
                { "Verification", status }
            }
        );
        printBenchmarkSectionEnd();
    }

    //Final Summary
    cout << "\nSequential Benchmark completed.\n";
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
