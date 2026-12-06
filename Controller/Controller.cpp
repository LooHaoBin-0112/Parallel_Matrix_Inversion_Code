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


//Parse an unsigned integer without signs or decimal points.
bool parseUnsignedInput(const string& input, unsigned long long& value) {
    if (input.empty()) return false;
    for (unsigned char character : input) {
        if (!isdigit(character)) return false;
    }
    try {
        size_t parsedCharacters = 0;
        value = stoull(input, &parsedCharacters);
        return parsedCharacters == input.size();
    }
    catch (...) {
        return false;
    }
}


//Remove leading and trailing spaces.
string trimInput(const string& input) {
    const size_t first = input.find_first_not_of(" \t");
    if (first == string::npos) return "";
    const size_t last = input.find_last_not_of(" \t");
    return input.substr(first, last - first + 1);
}


//Read and validate custom matrix sizes.
bool parseMatrixSizes(const string& input, vector<size_t>& sizes, string& errorMessage) {
    if (input.empty() || input.back() == ',') {
        errorMessage = "Enter a complete comma-separated list of matrix sizes.";
        return false;
    }

    stringstream stream(input);
    string token;
    vector<size_t> parsedSizes;

    while (getline(stream, token, ',')) {
        token = trimInput(token);
        unsigned long long value = 0;

        if (!parseUnsignedInput(token, value) ||
            value < MIN_MATRIX_SIZE || value > MAX_MATRIX_SIZE) {
            errorMessage = "Use whole numbers from 2 to 4096. Zero, negative values, decimals and letters are not allowed.";
            return false;
        }

        const size_t matrixSize = static_cast<size_t>(value);
        if (find(parsedSizes.begin(), parsedSizes.end(), matrixSize) != parsedSizes.end()) {
            errorMessage = "Duplicate matrix sizes are not allowed.";
            return false;
        }

        parsedSizes.push_back(matrixSize);
        if (parsedSizes.size() > MAX_MATRIX_COUNT) {
            errorMessage = "Enter no more than 20 matrix sizes.";
            return false;
        }
    }

    if (parsedSizes.empty()) {
        errorMessage = "Enter at least one matrix size.";
        return false;
    }

    sizes = parsedSizes;
    return true;
}


//Prompt for a custom matrix size list.
void promptMatrixSizes(BenchmarkSettings& settings) {
    while (true) {
        cout << "\nEnter matrix sizes separated by commas.\n";
        cout << "Allowed range: 2 to 4096. Maximum 20 sizes.\n";
        cout << "Do not enter zero, negative values, decimals, letters or duplicates.\n";
        cout << "Large sizes may require substantial memory and execution time.\n";
        cout << "Matrix sizes: ";

        string input;
        if (!getline(cin, input)) return;

        vector<size_t> parsedSizes;
        string errorMessage;
        if (parseMatrixSizes(input, parsedSizes, errorMessage)) {
            settings.matrixSizes = parsedSizes;
            cout << "Matrix sizes updated successfully.\n";
            return;
        }

        cout << "Invalid matrix sizes: " << errorMessage << '\n';
    }
}


//Prompt for a random seed.
void promptRandomSeed(BenchmarkSettings& settings) {
    while (true) {
        cout << "Random Seed (0 to 4294967295, Enter for 2026): ";
        string input;
        if (!getline(cin, input)) return;

        if (input.empty()) {
            settings.randomSeed = 2026;
            cout << "Using default seed 2026.\n";
            return;
        }

        unsigned long long value = 0;
        if (parseUnsignedInput(input, value) &&
            value <= (numeric_limits<unsigned int>::max)()) {
            settings.randomSeed = value;
            cout << "Random seed updated successfully.\n";
            return;
        }

        cout << "Invalid seed. Enter a whole number from 0 to 4294967295.\n";
    }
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


//Settings submenu
void settingsMenu(BenchmarkSettings& settings) {
    string choice;
    while (true) {
        cout << "\n" << string(55, '=') << '\n';
        cout << "BENCHMARK SETTINGS MENU\n";
        cout << string(55, '=') << '\n';
        printMenuOption("[1]  Use Default Matrix Sizes");
        printMenuOption("[2]  Use Custom Matrix Sizes");
        printMenuOption("[3]  View Current Settings");
        printMenuOption("[0]  Back");
        cout << "\nSelect an option: ";

        if (!getline(cin, choice) || choice == "0") return;

        if (choice == "1") {
            settings.matrixSizes = DEFAULT_MATRIX_SIZES;
            cout << "\nDefault matrix sizes selected.\n";
            promptRandomSeed(settings);
            displayBenchmarkSettings(settings);
        }
        else if (choice == "2") {
            promptMatrixSizes(settings);
            promptRandomSeed(settings);
            displayBenchmarkSettings(settings);
        }
        else if (choice == "3") {
            displayBenchmarkSettings(settings);
        }
        else {
            cout << "Invalid option. Please select 0 to 3.\n";
        }
    }
}


//Build the same command-line settings for every implementation.
string buildBenchmarkArguments(const BenchmarkSettings& settings) {
    ostringstream arguments;
    arguments << settings.randomSeed << " " << settings.matrixSizes.size();
    for (size_t matrixSize : settings.matrixSizes) {
        arguments << " " << matrixSize;
    }
    return arguments.str();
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
        cout << "\n" << string(55, '=') << '\n';
        cout << "MATRIX INVERSION BENCHMARK\n";
        cout << "PARALLEL COMPUTING\n";
        cout << string(55, '=') << "\n\n";
        printMenuOption("[1]  Run Sequential");
        printMenuOption("[2]  Run OpenMP");
        printMenuOption("[3]  Run MPI");
        printMenuOption("[4]  Run CUDA");
        printMenuOption("[5]  Run All");
        printMenuOption("[6]  Benchmark Settings");
        printMenuOption("[0]  Exit");
        cout << "\nSelect an option: ";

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
            settingsMenu(settings);
        }
        else {
            cout << "\nInvalid option. Please select 0 to 6.\n";
        }

        cout << "\nPress Enter to return to the main menu...";
        getline(cin, choice);
    }

    return 0;
}
