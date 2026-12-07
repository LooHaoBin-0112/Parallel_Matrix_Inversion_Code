#include <iostream>
#include <string>
#include <vector>
#include <filesystem>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <limits>
#include <algorithm>
#include <cctype>
#include <random>
#include <cstdint>
#include <cmath>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

using namespace std;
namespace fs = std::filesystem;

struct BenchmarkSettings {
    vector<size_t> matrixSizes = { 64, 128, 256, 512, 1024, 2048 };
    unsigned long long randomSeed = 2026;
};

const vector<size_t> DEFAULT_MATRIX_SIZES = { 64, 128, 256, 512, 1024, 2048 };
const vector<int> PROCESS_COUNTS = { 1, 2, 4, 8, 16 };
const int WARM_UP_RUNS = 1;
const int BENCHMARK_RUNS = 10;
const double PIVOT_THRESHOLD = 1e-12;
const double MAX_ERROR_THRESHOLD = 1e-9;
const double RESIDUAL_THRESHOLD = 1e-10;
const size_t MIN_MATRIX_SIZE = 2;
const size_t MAX_MATRIX_SIZE = 4096;
const size_t MAX_MATRIX_COUNT = 20;


//Get the executable directory
fs::path getExecutableDirectory() {
    wchar_t executablePath[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, executablePath, MAX_PATH);
    return fs::path(executablePath).parent_path();
}


//Display one menu option
void printMenuOption(const string& option) {
    cout << "  " << left << option << '\n';
}


//Display one benchmark setting
void printDetail(const string& label, const string& value) {
    cout << left << setw(29) << label << ":  " << value << '\n';
}


//Format a threshold in scientific notation
string formatScientific(double value) {
    ostringstream output;
    output << scientific << setprecision(0) << value;
    return output.str();
}


//Display the fixed benchmark configuration.
void displayBenchmarkSettings(const BenchmarkSettings& settings) {
    (void)settings;

    cout << "\n" << string(55, '=') << '\n';
    cout << "BENCHMARK DETAILS\n";
    cout << string(55, '=') << '\n';
    printDetail("Matrix Sizes", "64, 128, 256, 512, 1024, 2048");
    printDetail("Random Seed", "2026");
    printDetail("Random Range", "-10 to +10");
    printDetail("Warm-up Runs", to_string(WARM_UP_RUNS));
    printDetail("Benchmark Runs", to_string(BENCHMARK_RUNS));
    printDetail("Numerical Precision", "Double");
    cout << string(55, '=') << '\n';
}


//Display the active benchmark settings.
void displayBenchmarkSettings(const BenchmarkSettings& settings) {
    ostringstream sizes;
    for (size_t index = 0; index < settings.matrixSizes.size(); index++) {
        if (index > 0) sizes << ", ";
        sizes << settings.matrixSizes[index];
    }

    cout << "\n" << string(55, '=') << '\n';
    cout << "BENCHMARK SETTINGS\n";
    cout << string(55, '=') << '\n';
    printDetail("Matrix Sizes", sizes.str());
    printDetail("Random Seed", to_string(settings.randomSeed));
    printDetail("Off-diagonal Range", "-10.0 to 10.0");
    printDetail("Diagonal Values", "Row Sum of Absolute Values + 1");
    printDetail("Warm-up Runs", to_string(WARM_UP_RUNS));
    printDetail("Benchmark Runs", to_string(BENCHMARK_RUNS));
    printDetail("Pivot Threshold", formatScientific(PIVOT_THRESHOLD));
    printDetail("Maximum Error", formatScientific(MAX_ERROR_THRESHOLD));
    printDetail("Residual Threshold", formatScientific(RESIDUAL_THRESHOLD));
    printDetail("Precision", "double");
    printDetail("Algorithm", "Gauss-Jordan with Partial Pivoting");
    cout << string(55, '=') << '\n';
}


//Build the same command-line settings for every implementation.
string buildBenchmarkArguments(const BenchmarkSettings& settings, bool testingOnly = false) {
    ostringstream arguments;
    arguments << settings.randomSeed << " " << settings.matrixSizes.size();
    for (size_t matrixSize : settings.matrixSizes) {
        arguments << " " << matrixSize;
    }
    if (testingOnly) arguments << " --test-only";
    return arguments.str();
}


//Display the deterministic 2x2 matrix used by all four implementations.
void displayTestingMatrix(unsigned int seed) {
    mt19937 generator(seed);
    uniform_real_distribution<double> distribution(-10.0, 10.0);
    double values[2][2] = {};

    for (size_t row = 0; row < 2; row++) {
        double rowSum = 0.0;
        for (size_t col = 0; col < 2; col++) {
            if (row != col) {
                values[row][col] = distribution(generator);
                rowSum += abs(values[row][col]);
            }
        }
        values[row][row] = rowSum + 1.0;
    }

    const auto previousFlags = cout.flags();
    const auto previousPrecision = cout.precision();

    cout << "\n" << string(55, '=') << '\n';
    cout << "2x2 MATRIX TESTING\n";
    cout << string(55, '=') << '\n';
    cout << "Random Seed : " << seed << '\n';
    cout << "Random Range: -10 to +10 (off-diagonal values)\n";
    cout << "Generated Matrix A:\n";
    cout << fixed << setprecision(4);
    for (size_t row = 0; row < 2; row++) {
        cout << setw(12) << values[row][0]
             << setw(12) << values[row][1] << '\n';
    }
    cout.flags(previousFlags);
    cout.precision(previousPrecision);
    cout << string(55, '=') << '\n';
}


//Run a single implementation in correctness-testing mode.
int runTestProgram(const fs::path& executable, const string& arguments, const string& label) {
    cout << "\nTesting " << label << "...\n";
    const int result = runProgram(executable, arguments);
    printAlignedResult(label, result == 0 ? "PASS" : "FAIL");
    return result;
}


//Run MPI correctness testing with two processes; do not run benchmark process counts.
int runMPITest(const fs::path& executable, const string& arguments) {
    if (!fs::exists(executable)) {
        cerr << "\nMPI executable not found: " << executable.string() << '\n';
        return 1;
    }

    cout << "\nTesting MPI with 2 processes...\n";
    const string command = "mpiexec -n 2 \"" + executable.string() + "\" " + arguments;
    const int result = system(command.c_str());
    printAlignedResult("MPI", result == 0 ? "PASS" : "FAIL");
    return result;
}


//Run a benchmark executable
int runProgram(const fs::path& executable, const string& arguments) {
    if (!fs::exists(executable)) {
        cerr << "\nExecutable not found: " << executable.string() << "\n";
        cerr << "Build the full solution in Visual Studio first.\n";
        return 1;
    }

    cout << "\nStarting: " << executable.filename().string() << "\n";
    cout.flush();

    const string command = "\"" + executable.string() + "\" " + arguments;
    const int result = system(command.c_str());
    if (result != 0) {
        cerr << "Program exited with an error code: " << result << "\n";
    }
    return result;
}


//Run MPI with all supported process counts
int runMPI(const fs::path& executable, const fs::path& solutionDirectory, const string& arguments) {
    if (!fs::exists(executable)) {
        cerr << "\nMPI executable not found: " << executable.string() << "\n";
        cerr << "Build the full solution in Visual Studio first.\n";
        return 1;
    }

    const fs::path csvFile = solutionDirectory / "Results" / "mpi.csv";
    fs::create_directories(csvFile.parent_path());
    if (fs::exists(csvFile)) fs::remove(csvFile);

    for (int processCount : PROCESS_COUNTS) {
        cout << "\nStarting MPI with " << processCount << " processes...\n";
        const string command = "mpiexec -n " + to_string(processCount) +
            " \"" + executable.string() + "\" " + arguments;
        const int result = system(command.c_str());

        if (result != 0) {
            cerr << "MPI benchmark failed with " << processCount << " processes.\n";
            return result;
        }
    }
    return 0;
}


//Run all benchmark implementations
bool runAll(const fs::path& outputDirectory, const fs::path& solutionDirectory, const string& arguments) {
    bool successful = true;
    if (runProgram(outputDirectory / "Sequential.exe", arguments) != 0) successful = false;
    if (runProgram(outputDirectory / "OpenMP.exe", arguments) != 0) successful = false;
    if (runMPI(outputDirectory / "MPI.exe", solutionDirectory, arguments) != 0) successful = false;
    if (runProgram(outputDirectory / "CUDA.exe", arguments) != 0) successful = false;
    return successful;
}


//Main
int main() {
    const fs::path outputDirectory = getExecutableDirectory();
    const fs::path solutionDirectory = outputDirectory.parent_path().parent_path();
    fs::current_path(solutionDirectory);

    BenchmarkSettings settings;
    string choice;

    while (true) {
        cout << string(55, '=') << '\n';
        cout << "             PARALLEL MATRIX INVERSION\n";
        cout << string(55, '=') << "\n\n";
        printMenuOption("[1]  Run Sequential");
        printMenuOption("[2]  Run OpenMP");
        printMenuOption("[3]  Run MPI");
        printMenuOption("[4]  Run CUDA");
        printMenuOption("[5]  Run All");
        cout << '\n';
        printMenuOption("[6]  2x2 Matrix Testing");
        cout << '\n';
        printMenuOption("[7]  Benchmark Settings");
        printMenuOption("[0]  Exit");
        cout << "\nEnter your choice: ";

        if (!getline(cin, choice)) break;
        const string arguments = buildBenchmarkArguments(settings);

        if (choice == "0") {
            cout << "\nExiting Matrix Inversion Benchmark.\n";
            break;
        }
        else if (choice == "1") {
            runProgram(outputDirectory / "Sequential.exe", arguments);
        }
        else if (choice == "2") {
            runProgram(outputDirectory / "OpenMP.exe", arguments);
        }
        else if (choice == "3") {
            runMPI(outputDirectory / "MPI.exe", solutionDirectory, arguments);
        }
        else if (choice == "4") {
            runProgram(outputDirectory / "CUDA.exe", arguments);
        }
        else if (choice == "5") {
            if (runAll(outputDirectory, solutionDirectory, arguments)) {
                cout << "\nAll benchmark implementations completed.\n";
            }
            else {
                cout << "\nOne or more benchmark implementations failed.\n";
            }
        }
        else if (choice == "6") {
            const string testArguments = buildBenchmarkArguments(settings, true);
            displayTestingMatrix(static_cast<unsigned int>(settings.randomSeed));

            bool testPassed = true;
            if (runTestProgram(outputDirectory / "Sequential.exe", testArguments, "Sequential") != 0) testPassed = false;
            if (runTestProgram(outputDirectory / "OpenMP.exe", testArguments, "OpenMP") != 0) testPassed = false;
            if (runMPITest(outputDirectory / "MPI.exe", testArguments) != 0) testPassed = false;
            if (runTestProgram(outputDirectory / "CUDA.exe", testArguments, "CUDA") != 0) testPassed = false;

            cout << "\n" << string(55, '=') << '\n';
            printAlignedResult("2x2 Matrix Testing", testPassed ? "ALL PASS" : "FAILED");
            cout << string(55, '=') << '\n';
        }
        else if (choice == "7") {
            displayBenchmarkSettings(settings);
        }
        else {
            cout << "\nInvalid option. Please select 0 to 7.\n";
        }

        cout << "\nPress Enter to return to the main menu...";
        getline(cin, choice);
    }

    return 0;
}
