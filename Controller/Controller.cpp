#include <iostream>
#include <string>
#include <vector>
#include <filesystem>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <windows.h>

using namespace std;
namespace fs = std::filesystem;

//Controller Configuration
const vector<size_t> MATRIX_SIZES = { 64, 128, 256, 512, 1024, 2048 };
const vector<int> PROCESS_COUNTS = { 1, 2, 4, 8, 16 };
const unsigned int RANDOM_SEED = 2026;
const int WARM_UP_RUNS = 1;
const int BENCHMARK_RUNS = 10;
const double PIVOT_THRESHOLD = 1e-12;
const double MAX_ERROR_THRESHOLD = 1e-9;
const double RESIDUAL_THRESHOLD = 1e-10;


//Get the executable directory
fs::path getExecutableDirectory(){
    wchar_t executablePath[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, executablePath, MAX_PATH);

    return fs::path(executablePath).parent_path();
}


//Display one menu option
void printMenuOption(const string& option){
    cout << "  " << left << option << '\n';
}


//Display one benchmark setting
void printDetail(const string& label, const string& value){
    cout << left << setw(29) << label << ":  " << value << '\n';
}


//Format a threshold in scientific notation
string formatScientific(double value){
    ostringstream output;
    output << scientific << setprecision(0) << value;
    return output.str();
}


//Display the main menu
void displayMenu(){
    cout << string(55, '=') << '\n';
    cout << "MATRIX INVERSION BENCHMARK\n";
    cout << "PARALLEL COMPUTING\n";
    cout << string(55, '=') << "\n\n";
    printMenuOption("[1]  Run Sequential");
    printMenuOption("[2]  Run OpenMP");
    printMenuOption("[3]  Run MPI");
    printMenuOption("[4]  Run CUDA");
    printMenuOption("[5]  Run All");
    printMenuOption("[6]  Benchmark Details");
    printMenuOption("[0]  Exit");
    cout << "\nSelect an option: ";
}


//Display benchmark settings
void displayBenchmarkDetails(){
    ostringstream firstSizes;
    ostringstream secondSizes;

    for (size_t i = 0; i < MATRIX_SIZES.size(); i++) {
        ostringstream& output = (i < 4) ? firstSizes : secondSizes;

        if ((i < 4 && i > 0) || i > 4) {
            output << ", ";
        }

        output << MATRIX_SIZES[i];
    }

    cout << "\n" << string(55, '=') << '\n';
    cout << "BENCHMARK DETAILS\n";
    cout << string(55, '=') << '\n';
    printDetail("Matrix Sizes", firstSizes.str());
    cout << setw(29) << left << "" << "   "
         << secondSizes.str() << '\n';
    printDetail("Random Seed", to_string(RANDOM_SEED));
    printDetail("Warm-up Runs", to_string(WARM_UP_RUNS));
    printDetail("Benchmark Runs", to_string(BENCHMARK_RUNS));
    printDetail("Pivot Threshold", formatScientific(PIVOT_THRESHOLD));
    printDetail("Maximum Error", formatScientific(MAX_ERROR_THRESHOLD));
    printDetail("Residual Threshold", formatScientific(RESIDUAL_THRESHOLD));
    printDetail("Precision", "double");
    printDetail("Algorithm", "Gauss-Jordan");
    cout << setw(29) << left << "" << "   "
         << "Elimination with\n";
    cout << setw(29) << left << "" << "   "
         << "Partial Pivoting\n";
    cout << string(55, '=') << '\n';
}


//Run a benchmark executable
int runProgram(const fs::path& executable){
    if (!fs::exists(executable)) {
        cerr << "\nExecutable not found: " << executable.string() << "\n";
        cerr << "Build the full solution in Visual Studio first.\n";
        return 1;
    }

    cout << "\nStarting: " << executable.filename().string() << "\n";
    cout.flush();

    const string command = "\"" + executable.string() + "\"";
    const int result = system(command.c_str());

    if (result != 0) {
        cerr << "Program exited with an error code: " << result << "\n";
    }

    return result;
}


//Run MPI with all supported process counts
int runMPI(const fs::path& executable, const fs::path& solutionDirectory){
    if (!fs::exists(executable)) {
        cerr << "\nMPI executable not found: " << executable.string() << "\n";
        cerr << "Build the full solution in Visual Studio first.\n";
        return 1;
    }

    const fs::path csvFile = solutionDirectory / "Results" / "mpi.csv";
    fs::create_directories(csvFile.parent_path());

    if (fs::exists(csvFile)) {
        fs::remove(csvFile);
    }

    for (int processCount : PROCESS_COUNTS) {
        cout << "\nStarting MPI with " << processCount << " processes...\n";

        const string command = "mpiexec -n " + to_string(processCount) +
            " \"" + executable.string() + "\"";

        const int result = system(command.c_str());

        if (result != 0) {
            cerr << "MPI benchmark failed with " << processCount
                 << " processes.\n";
            return result;
        }
    }

    return 0;
}


//Run all benchmark implementations
bool runAll(const fs::path& outputDirectory, const fs::path& solutionDirectory){
    bool successful = true;

    if (runProgram(outputDirectory / "Sequential.exe") != 0) {
        successful = false;
    }

    if (runProgram(outputDirectory / "OpenMP.exe") != 0) {
        successful = false;
    }

    if (runMPI(outputDirectory / "MPI.exe", solutionDirectory) != 0) {
        successful = false;
    }

    if (runProgram(outputDirectory / "CUDA.exe") != 0) {
        successful = false;
    }

    return successful;
}


//Main
int main(){
    const fs::path outputDirectory = getExecutableDirectory();
    const fs::path solutionDirectory = outputDirectory.parent_path().parent_path();

    fs::current_path(solutionDirectory);

    string choice;

    while (true) {
        displayMenu();

        if (!getline(cin, choice)) {
            break;
        }

        if (choice == "0") {
            cout << "\nExiting Matrix Inversion Benchmark.\n";
            break;
        }
        else if (choice == "1") {
            runProgram(outputDirectory / "Sequential.exe");
        }
        else if (choice == "2") {
            runProgram(outputDirectory / "OpenMP.exe");
        }
        else if (choice == "3") {
            runMPI(outputDirectory / "MPI.exe", solutionDirectory);
        }
        else if (choice == "4") {
            runProgram(outputDirectory / "CUDA.exe");
        }
        else if (choice == "5") {
            if (runAll(outputDirectory, solutionDirectory)) {
                cout << "\nAll benchmark implementations completed.\n";
            }
            else {
                cout << "\nOne or more benchmark implementations failed.\n";
            }
        }
        else if (choice == "6") {
            displayBenchmarkDetails();
        }
        else {
            cout << "\nInvalid option. Please select 0 to 6.\n";
        }

        cout << "\nPress Enter to return to the main menu...";
        getline(cin, choice);
        cout << "\n";
    }

    return 0;
}
