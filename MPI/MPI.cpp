#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include <filesystem>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <climits>
#include <mpi.h>

#include "Matrix.h"
#include "MatrixUtils.h"
#include "Benchmark.h"
#include "BenchmarkConfig.h"

using namespace std;

//Benchmark Configuration
const vector<int> PROCESS_COUNTS = { 1, 2, 4, 8, 16 };
const string OUTPUT_FILE = "Results/mpi.csv";


//Output Utility
void printLine(const string& message){
    cout << message << '\n';
    cout.flush();
}


//CSV Initialization
void initializeCsv(const string& fileName){
    filesystem::create_directories("Results");

    if (!filesystem::exists(fileName) ||
        filesystem::file_size(fileName) == 0) {
        writeCsvHeader(fileName);
        return;
    }

    //Upgrade an older CSV header while preserving historical rows.
    //Rows without the new reference-error field are ignored by the summary reader.
    ifstream inputFile(fileName);
    string existingHeader;
    getline(inputFile, existingHeader);
    if (existingHeader.find("Maximum Reference Error") == string::npos) {
        vector<string> historicalRows;
        string line;
        while (getline(inputFile, line)) historicalRows.push_back(line);
        inputFile.close();

        writeCsvHeader(fileName);
        ofstream outputFile(fileName, ios::app);
        for (const string& row : historicalRows) outputFile << row << '\\n';
    }
}


//MPI Utility Functions
void calculateRowDistribution(
    int matrixSize,
    int processCount,
    vector<int>& rowCounts,
    vector<int>& rowDisplacements
){
    rowCounts.resize(processCount);
    rowDisplacements.resize(processCount);

    const int baseRows = matrixSize / processCount;
    const int remainder = matrixSize % processCount;
    int displacement = 0;

    for (int rank = 0; rank < processCount; rank++) {
        rowCounts[rank] = baseRows + (rank < remainder ? 1 : 0);
        rowDisplacements[rank] = displacement;
        displacement += rowCounts[rank];
    }
}


int findRowOwner(
    int globalRow,
    const vector<int>& rowCounts,
    const vector<int>& rowDisplacements
){
    for (int rank = 0; rank < static_cast<int>(rowCounts.size()); rank++) {
        const int start = rowDisplacements[rank];
        const int end = start + rowCounts[rank];

        if (globalRow >= start && globalRow < end) {
            return rank;
        }
    }

    return -1;
}


//Distributed Matrix Inversion
bool distributedInvert(
    const Matrix* original,
    Matrix* inverse,
    int matrixSize,
    int rank,
    int processCount,
    const vector<int>& rowCounts,
    const vector<int>& rowDisplacements
){
    const int width = matrixSize * 2;
    const int localRows = rowCounts[rank];
    const int localElementCount = localRows * width;

    vector<double> localData(localElementCount, 0.0);
    vector<double> pivotRow(width, 0.0);
    Matrix augmented(0, 0);

    int inputValid = 1;

    if (rank == 0) {
        if (original == nullptr ||
            original->rows != static_cast<size_t>(matrixSize) ||
            original->cols != static_cast<size_t>(matrixSize) ||
            !isFiniteMatrix(*original)) {
            inputValid = 0;
        }
    }

    MPI_Bcast(&inputValid, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (!inputValid) {
        return false;
    }

    if (rank == 0) {
        augmented = Matrix(matrixSize, width);

        for (int row = 0; row < matrixSize; row++) {
            for (int col = 0; col < matrixSize; col++) {
                augmented(row, col) = (*original)(row, col);
            }

            augmented(row, matrixSize + row) = 1.0;
        }
    }

    vector<int> scatterCounts(processCount);
    vector<int> scatterDisplacements(processCount);

    for (int p = 0; p < processCount; p++) {
        scatterCounts[p] = rowCounts[p] * width;
        scatterDisplacements[p] = rowDisplacements[p] * width;
    }

    MPI_Scatterv(
        rank == 0 ? augmented.data.data() : nullptr,
        scatterCounts.data(),
        scatterDisplacements.data(),
        MPI_DOUBLE,
        localData.data(),
        localElementCount,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    //Gauss-Jordan Elimination with Partial Pivoting
    for (int pivotCol = 0; pivotCol < matrixSize; pivotCol++) {
        double localMax = -1.0;
        int localPivotRow = -1;
        const int localStart = rowDisplacements[rank];

        for (int localRow = 0; localRow < localRows; localRow++) {
            const int globalRow = localStart + localRow;

            if (globalRow < pivotCol) {
                continue;
            }

            const double value = abs(localData[localRow * width + pivotCol]);

            if (value > localMax) {
                localMax = value;
                localPivotRow = globalRow;
            }
        }

        struct {
            double value;
            int index;
        } localCandidate, globalCandidate;

        localCandidate.value = localMax;
        localCandidate.index = localPivotRow;

        MPI_Allreduce(
            &localCandidate,
            &globalCandidate,
            1,
            MPI_DOUBLE_INT,
            MPI_MAXLOC,
            MPI_COMM_WORLD
        );

        if (globalCandidate.index < 0 ||
            !isValidPivot(globalCandidate.value)) {
            return false;
        }

        const int selectedPivotRow = globalCandidate.index;
        const int pivotOwner = findRowOwner(
            selectedPivotRow, rowCounts, rowDisplacements
        );
        const int currentPivotOwner = findRowOwner(
            pivotCol, rowCounts, rowDisplacements
        );

        if (pivotOwner < 0 || currentPivotOwner < 0) {
            return false;
        }

        //Swap pivot rows when necessary
        if (selectedPivotRow != pivotCol) {
            if (pivotOwner == currentPivotOwner) {
                if (rank == pivotOwner) {
                    const int firstLocalRow = pivotCol - rowDisplacements[rank];
                    const int secondLocalRow = selectedPivotRow - rowDisplacements[rank];

                    for (int col = 0; col < width; col++) {
                        swap(
                            localData[firstLocalRow * width + col],
                            localData[secondLocalRow * width + col]
                        );
                    }
                }
            }
            else if (rank == currentPivotOwner || rank == pivotOwner) {
                const int localRow = (rank == currentPivotOwner)
                    ? pivotCol - rowDisplacements[rank]
                    : selectedPivotRow - rowDisplacements[rank];

                vector<double> sendRow(width);
                vector<double> receiveRow(width);

                for (int col = 0; col < width; col++) {
                    sendRow[col] = localData[localRow * width + col];
                }

                const int partner = (rank == currentPivotOwner)
                    ? pivotOwner
                    : currentPivotOwner;

                MPI_Sendrecv(
                    sendRow.data(),
                    width,
                    MPI_DOUBLE,
                    partner,
                    100,
                    receiveRow.data(),
                    width,
                    MPI_DOUBLE,
                    partner,
                    100,
                    MPI_COMM_WORLD,
                    MPI_STATUS_IGNORE
                );

                for (int col = 0; col < width; col++) {
                    localData[localRow * width + col] = receiveRow[col];
                }
            }
        }

        //Normalize the pivot row
        int pivotValid = 1;

        if (rank == currentPivotOwner) {
            const int localPivotIndex = pivotCol - rowDisplacements[rank];
            const double pivotValue = localData[localPivotIndex * width + pivotCol];

            if (!isValidPivot(pivotValue)) {
                pivotValid = 0;
            }
            else {
                for (int col = 0; col < width; col++) {
                    localData[localPivotIndex * width + col] /= pivotValue;
                }

                localData[localPivotIndex * width + pivotCol] = 1.0;

                for (int col = 0; col < width; col++) {
                    pivotRow[col] = localData[localPivotIndex * width + col];
                }
            }
        }

        MPI_Bcast(&pivotValid, 1, MPI_INT, currentPivotOwner, MPI_COMM_WORLD);

        if (!pivotValid) {
            return false;
        }

        MPI_Bcast(
            pivotRow.data(),
            width,
            MPI_DOUBLE,
            currentPivotOwner,
            MPI_COMM_WORLD
        );

        //Eliminate the pivot column from local rows
        for (int localRow = 0; localRow < localRows; localRow++) {
            const int globalRow = rowDisplacements[rank] + localRow;

            if (globalRow == pivotCol) {
                continue;
            }

            const double factor = localData[localRow * width + pivotCol];

            if (factor == 0.0) {
                continue;
            }

            for (int col = 0; col < width; col++) {
                localData[localRow * width + col] -= factor * pivotRow[col];
            }

            localData[localRow * width + pivotCol] = 0.0;
        }
    }

    //Gather distributed matrix
    vector<int> gatherCounts(processCount);
    vector<int> gatherDisplacements(processCount);

    for (int p = 0; p < processCount; p++) {
        gatherCounts[p] = rowCounts[p] * width;
        gatherDisplacements[p] = rowDisplacements[p] * width;
    }

    Matrix finalAugmented(0, 0);

    if (rank == 0) {
        finalAugmented = Matrix(matrixSize, width);
    }

    MPI_Gatherv(
        localData.data(),
        localElementCount,
        MPI_DOUBLE,
        rank == 0 ? finalAugmented.data.data() : nullptr,
        gatherCounts.data(),
        gatherDisplacements.data(),
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    if (rank == 0) {
        *inverse = Matrix(matrixSize, matrixSize);

        for (int row = 0; row < matrixSize; row++) {
            for (int col = 0; col < matrixSize; col++) {
                (*inverse)(row, col) = finalAugmented(row, matrixSize + col);
            }
        }

        if (!isFiniteMatrix(*inverse)) {
            return false;
        }
    }

    return true;
}


//MPI Benchmark Iteration
bool runMPIIteration(
    const Matrix& original,
    Matrix& inverse,
    int matrixSize,
    int rank,
    int processCount,
    const vector<int>& rowCounts,
    const vector<int>& rowDisplacements,
    double& elapsedTime
){
    const Matrix* originalPointer = (rank == 0) ? &original : nullptr;
    Matrix* inversePointer = (rank == 0) ? &inverse : nullptr;

    MPI_Barrier(MPI_COMM_WORLD);
    const double startTime = MPI_Wtime();

    const bool successful = distributedInvert(
        originalPointer,
        inversePointer,
        matrixSize,
        rank,
        processCount,
        rowCounts,
        rowDisplacements
    );

    const double localElapsed = (MPI_Wtime() - startTime) * 1000.0;
    const int localSuccess = successful ? 1 : 0;
    int globalSuccess = 0;

    MPI_Allreduce(
        &localSuccess,
        &globalSuccess,
        1,
        MPI_INT,
        MPI_MIN,
        MPI_COMM_WORLD
    );

    double maximumElapsed = 0.0;

    MPI_Reduce(
        &localElapsed,
        &maximumElapsed,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        MPI_COMM_WORLD
    );

    if (rank == 0) {
        elapsedTime = maximumElapsed;
    }

    return globalSuccess == 1;
}


//Main
int main(int argc, char* argv[]){
    MPI_Init(&argc, &argv);

    int rank = 0;
    int processCount = 1;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processCount);

    try {
    BenchmarkSettings settings;
    string configError;
    if (!parseBenchmarkArguments(argc, argv, settings, configError)) {
        if (rank == 0) cerr << "Invalid benchmark settings: " << configError << '\n';
        MPI_Finalize();
        return 1;
    }

    if (rank == 0) {
        printLine(string(55, '='));
        printLine("MPI Matrix Inversion");
        printLine(string(55, '='));
        cout.flush();
    }

    const bool supportedProcessCount = find(
        PROCESS_COUNTS.begin(),
        PROCESS_COUNTS.end(),
        processCount
    ) != PROCESS_COUNTS.end();

    if (!supportedProcessCount) {
        if (rank == 0) {
            cerr << "Unsupported process count: " << processCount << "\n";
            cerr.flush();
        }

        MPI_Finalize();
        return 1;
    }

    if (settings.testingOnly) {
        const int testMatrixSize = 2;
        vector<int> testRowCounts, testRowDisplacements;
        calculateRowDistribution(testMatrixSize, processCount, testRowCounts, testRowDisplacements);
        Matrix original(0, 0), inverse(0, 0), reference(0, 0);
        if (rank == 0) {
            original = generateMatrix(2, settings.randomSeed);
            inverse = Matrix(2, 2);
            reference = Matrix(2, 2);
        }

        bool referenceSuccess = true;
        if (rank == 0) referenceSuccess = invertMatrixReference(original, reference);
        double warmupTime = 0.0;
        bool allRunsSuccessful = runMPIIteration(original, inverse, testMatrixSize,
            rank, processCount, testRowCounts, testRowDisplacements, warmupTime);
        vector<double> runTimes;
        if (rank == 0) runTimes.reserve(BENCHMARK_RUNS);

        if (allRunsSuccessful) {
            for (int run = 0; run < BENCHMARK_RUNS; run++) {
                double elapsedTime = 0.0;
                const bool successful = runMPIIteration(original, inverse, testMatrixSize,
                    rank, processCount, testRowCounts, testRowDisplacements, elapsedTime);
                if (!successful) allRunsSuccessful = false;
                if (rank == 0) runTimes.push_back(elapsedTime);
            }
        }

        int testPassed = 0;
        if (rank == 0) {
            VerificationResult verification{ false, 0.0, 0.0, 0.0 };
            if (allRunsSuccessful && referenceSuccess) verification = verifyInverse(original, inverse, reference);
            if (verification.passed) printMatrixFull(inverse, "Inverse Matrix (MPI)");
            const BenchmarkResult benchmark = calculateStatistics(runTimes);
            const string status = (allRunsSuccessful && verification.passed) ? "PASS" : "FAIL";
            ostringstream meanTime, standardDeviation, maxResidual, relativeResidual, maxReferenceResidual;
            meanTime << fixed << setprecision(4) << benchmark.mean;
            standardDeviation << fixed << setprecision(4) << benchmark.standardDeviation;
            maxResidual << scientific << setprecision(2) << verification.maxAbsoluteError;
            relativeResidual << scientific << setprecision(2) << verification.relativeResidual;
            maxReferenceResidual << scientific << setprecision(2) << verification.maxReferenceError;

            printBenchmarkSectionTitle(2);
            const vector<string> tableHeaders = {
                "Processes", "Mean Time (ms)", "Std Dev (ms)",
                "Max Abs Res", "Rel Res", "Max Ref Error", "Status"
            };
            const vector<size_t> columnWidths = { 10, 16, 14, 13, 10, 15, 8 };
            printBenchmarkTableHeader(tableHeaders, columnWidths);
            printBenchmarkTableRow({
                to_string(processCount), meanTime.str(), standardDeviation.str(),
                maxResidual.str(), relativeResidual.str(), maxReferenceResidual.str(), status
            }, columnWidths);
            printBenchmarkSectionEnd();
            testPassed = status == "PASS" ? 1 : 0;
        }
        MPI_Bcast(&testPassed, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Finalize();
        return testPassed ? 0 : 1;
    }

    if (rank == 0) {
        initializeCsv(OUTPUT_FILE);

        cout << "Output file: " << OUTPUT_FILE << "\n";
        cout << "Warm-up runs: " << WARM_UP_RUNS << "\n";
        cout << "Benchmark runs: " << BENCHMARK_RUNS << "\n";
        cout << "Random seed: " << settings.randomSeed << "\n";
        cout << "Matrix sizes: ";
        for (size_t size : settings.matrixSizes) cout << size << " ";
        cout << "\n";
        cout.flush();
    }

    MPI_Barrier(MPI_COMM_WORLD);

    int completedMatrixCount = 0;
    bool overallSuccess = true;

    for (size_t matrixSizeValue : settings.matrixSizes) {
        if (matrixSizeValue > static_cast<size_t>(INT_MAX / 2)) {
            if (rank == 0) {
                cerr << "Matrix size exceeds supported range.\n";
                cerr.flush();
            }

            MPI_Finalize();
            return 1;
        }

        const int matrixSize = static_cast<int>(matrixSizeValue);

        if (rank == 0) {
            printBenchmarkSectionTitle(static_cast<size_t>(matrixSize));
}

        vector<int> rowCounts;
        vector<int> rowDisplacements;

        calculateRowDistribution(
            matrixSize,
            processCount,
            rowCounts,
            rowDisplacements
        );

        Matrix original(0, 0);
        Matrix inverse(0, 0);
        Matrix reference(0, 0);
        bool referenceSuccess = true;

        if (rank == 0) {
            original = generateMatrix(matrixSizeValue, settings.randomSeed);
            printMatrixPreview(original);
            inverse = Matrix(matrixSizeValue, matrixSizeValue);
            reference = Matrix(matrixSizeValue, matrixSizeValue);
            referenceSuccess = invertMatrixReference(original, reference);
        }

        if (rank == 0) {
}

        double warmupTime = 0.0;

        const bool warmupSuccessful = runMPIIteration(
            original,
            inverse,
            matrixSize,
            rank,
            processCount,
            rowCounts,
            rowDisplacements,
            warmupTime
        );

        if (!warmupSuccessful) {
            if (rank == 0) {
                cerr << "Warm-up failed for matrix size " << matrixSize << ".\n";
                cerr.flush();
            }

            MPI_Finalize();
            return 1;
        }

        vector<double> runTimes;

        if (rank == 0) {
            runTimes.reserve(BENCHMARK_RUNS);
        }

        bool allRunsSuccessful = true;

        for (int run = 0; run < BENCHMARK_RUNS; run++) {
            double elapsedTime = 0.0;

            const bool successful = runMPIIteration(
                original,
                inverse,
                matrixSize,
                rank,
                processCount,
                rowCounts,
                rowDisplacements,
                elapsedTime
            );

            if (!successful) {
                allRunsSuccessful = false;
            }

            if (rank == 0) {
                runTimes.push_back(elapsedTime);

}
        }

        VerificationResult verification{ false, 0.0, 0.0, 0.0 };

        if (rank == 0) {
if (allRunsSuccessful && referenceSuccess) {
                verification = verifyInverse(original, inverse, reference);
            }

}

        if (rank == 0) {
            const BenchmarkResult benchmark = calculateStatistics(runTimes);
            const string status = (allRunsSuccessful && verification.passed)
                ? "PASS"
                : "FAIL";

            if (status == "FAIL") {
                overallSuccess = false;
            }

            for (size_t run = 0; run < runTimes.size(); run++) {
                appendCsvRun(
                    OUTPUT_FILE,
                    matrixSizeValue,
                    "MPI",
                    processCount,
                    static_cast<int>(run + 1),
                    runTimes[run],
                    status,
                    verification.maxAbsoluteError,
                    verification.relativeResidual,
                    verification.maxReferenceError
                );
            }

            appendCsvSummary(
                OUTPUT_FILE,
                matrixSizeValue,
                "MPI",
                processCount,
                benchmark.mean,
                benchmark.standardDeviation,
                status,
                verification.maxAbsoluteError,
                verification.relativeResidual,
                verification.maxReferenceError
            );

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
                { { "Time (ms)", runTimes } },
                {
                    { "Processes", to_string(processCount) },
                    { "Mean Time (ms)", meanTime.str() },
                    { "Std Dev (ms)", standardDeviation.str() },
                    { "Max Abs Res", maxResidual.str() },
                    { "Rel Res", relativeResidual.str() },
                    { "Max Reference Error", maxReferenceError.str() },
                    { "Verification", status }
                }
            );
            printBenchmarkSectionEnd();
            cout.flush();

            completedMatrixCount++;
        }

        MPI_Barrier(MPI_COMM_WORLD);
    }

    if (rank == 0) {
        cout << "\n\n" << string(55, '=') << '\n';
        cout << "MPI BENCHMARK COMPLETED\n";
        cout << string(55, '=') << '\n';
        printAlignedResult("Completed Matrix Sizes", to_string(completedMatrixCount)
            + " / " + to_string(settings.matrixSizes.size()));
        printAlignedResult("Processes", to_string(processCount));
        printAlignedResult("Formal Benchmark Runs",
            to_string(settings.matrixSizes.size() * BENCHMARK_RUNS));
        printAlignedResult("Overall Verification",
            overallSuccess ? "PASS" : "FAIL");
        printAlignedResult("Results saved to", OUTPUT_FILE);
        cout.flush();
    }

    MPI_Finalize();
    return 0;
    }
    catch (const exception& error) {
        if (rank == 0) {
            cerr << "MPI benchmark error: " << error.what() << '\n';
            cerr.flush();
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}
