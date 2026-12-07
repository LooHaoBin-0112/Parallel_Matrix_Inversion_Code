#ifndef BENCHMARK_SUMMARY_H
#define BENCHMARK_SUMMARY_H

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

// Reads the project's simple comma-separated benchmark files.
// Current algorithm names do not contain commas or quoted fields.
namespace benchmark_summary {

struct Record {
    size_t matrixSize = 0;
    std::string algorithm;
    std::string parallelUnits;
    int parallelCount = 0;
    double meanMs = 0.0;
    double gpuPipelineMs = 0.0;
    std::string status;
};

inline std::vector<std::string> splitCsvLine(const std::string& line) {
    std::vector<std::string> fields;
    std::stringstream stream(line);
    std::string field;
    while (std::getline(stream, field, ',')) fields.push_back(field);
    if (!line.empty() && line.back() == ',') fields.emplace_back();
    return fields;
}

inline bool parsePositiveSize(const std::string& text, size_t& value) {
    try {
        size_t used = 0;
        const unsigned long long parsed = std::stoull(text, &used);
        if (used != text.size() || parsed == 0) return false;
        value = static_cast<size_t>(parsed);
        return true;
    }
    catch (...) {
        return false;
    }
}

inline bool parseDouble(const std::string& text, double& value) {
    try {
        size_t used = 0;
        value = std::stod(text, &used);
        return used == text.size() && std::isfinite(value) && value >= 0.0;
    }
    catch (...) {
        return false;
    }
}

inline std::vector<Record> readSummaryRecords(
    const std::filesystem::path& file,
    const std::string& expectedAlgorithm
) {
    std::vector<Record> records;
    std::ifstream input(file);
    if (!input) return records;

    std::string line;
    std::getline(input, line); // CSV header

    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto fields = splitCsvLine(line);
        if (fields.size() < 11 || fields[3] != "SUMMARY") continue;

        Record record;
        if (!parsePositiveSize(fields[0], record.matrixSize)) continue;
        if (fields[1] != expectedAlgorithm) continue;
        if (!parseDouble(fields[8], record.meanMs) || record.meanMs <= 0.0) continue;

        record.algorithm = fields[1];
        record.parallelUnits = fields[2];
        record.status = fields[10];

        if (expectedAlgorithm == "Sequential") {
            record.parallelCount = 1;
        }
        else if (expectedAlgorithm == "OpenMP" || expectedAlgorithm == "MPI") {
            try {
                size_t used = 0;
                const int count = std::stoi(fields[2], &used);
                if (used != fields[2].size() || count < 1) continue;
                record.parallelCount = count;
            }
            catch (...) {
                continue;
            }
        }
        else if (expectedAlgorithm == "Gauss-Jordan" && fields[2] == "CUDA") {
            record.parallelUnits = "GPU";
            record.parallelCount = 0; // A GPU is not assigned a CPU process/thread count.
            if (fields.size() > 6) parseDouble(fields[6], record.gpuPipelineMs);
        }
        else {
            continue;
        }

        records.push_back(record);
    }

    return records;
}

inline int generateAndDisplay(const std::filesystem::path& projectDirectory) {
    const auto resultsDirectory = projectDirectory / "Results";
    const auto sequentialFile = resultsDirectory / "sequential.csv";
    const auto openmpFile = resultsDirectory / "openmp.csv";
    const auto mpiFile = resultsDirectory / "mpi.csv";
    const auto cudaFile = projectDirectory / "CUDA" / "Results" / "cuda.csv";
    const auto outputFile = resultsDirectory / "performance_summary.csv";

    const auto sequential = readSummaryRecords(sequentialFile, "Sequential");
    const auto openmp = readSummaryRecords(openmpFile, "OpenMP");
    const auto mpi = readSummaryRecords(mpiFile, "MPI");
    const auto cuda = readSummaryRecords(cudaFile, "Gauss-Jordan");

    if (sequential.empty()) {
        std::cerr << "\nNo Sequential SUMMARY records were found.\n"
                  << "Run the Sequential benchmark before generating comparisons.\n";
        return 1;
    }

    std::map<size_t, Record> baselines;
    for (const auto& record : sequential) {
        if (record.status == "PASS") baselines[record.matrixSize] = record;
    }

    std::ofstream output(outputFile, std::ios::trunc);
    if (!output) {
        std::cerr << "Unable to create " << outputFile.string() << '\n';
        return 1;
    }

    output << "Matrix Size,Original Matrix,Augmented Matrix,Sequential Ts (ms),"
           << "Implementation,Parallel Units,Parallel Count,Tp (ms),"
           << "Speedup,Efficiency,GPU Pipeline Time (ms),Verification\n";
    output << std::fixed << std::setprecision(6);

    struct DisplayRow {
        size_t n;
        std::string algorithm;
        std::string units;
        int count;
        double ts;
        double tp;
        double speedup;
        double efficiency;
        double pipeline;
        std::string status;
    };
    std::vector<DisplayRow> rows;

    auto addRecords = [&](const std::vector<Record>& records, bool gpu) {
        for (const auto& record : records) {
            // Never calculate or display performance ratios for an invalid result.
            if (record.status != "PASS") continue;
            const auto baseline = baselines.find(record.matrixSize);
            if (baseline == baselines.end()) continue;

            const double speedup = baseline->second.meanMs / record.meanMs;
            const double efficiency = (!gpu && record.parallelCount > 0)
                ? speedup / static_cast<double>(record.parallelCount)
                : 0.0;

            rows.push_back({
                record.matrixSize,
                gpu ? "CUDA" : record.algorithm,
                gpu ? "GPU" : record.algorithm == "MPI" ? "Processes" : "Threads",
                record.parallelCount,
                baseline->second.meanMs,
                record.meanMs,
                speedup,
                efficiency,
                record.gpuPipelineMs,
                record.status
            });
        }
    };

    addRecords(openmp, false);
    addRecords(mpi, false);
    addRecords(cuda, true);

    std::sort(rows.begin(), rows.end(), [](const DisplayRow& a, const DisplayRow& b) {
        if (a.n != b.n) return a.n < b.n;
        if (a.algorithm != b.algorithm) return a.algorithm < b.algorithm;
        return a.count < b.count;
    });

    std::cout << "\n" << std::string(112, '=') << '\n';
    std::cout << "BENCHMARK COMPARISON SUMMARY\n";
    std::cout << "Speedup = Sequential Ts / Parallel Tp; Efficiency = Speedup / Threads or Processes.\n";
    std::cout << "CUDA Tp uses End-to-End Time; GPU Pipeline Time is reported separately.\n";
    std::cout << std::string(112, '-') << '\n';
    std::cout << std::left << std::setw(8) << "N"
              << std::setw(12) << "Method"
              << std::right << std::setw(9) << "P"
              << std::setw(14) << "Ts (ms)"
              << std::setw(14) << "Tp (ms)"
              << std::setw(12) << "Speedup"
              << std::setw(13) << "Efficiency"
              << std::setw(14) << "GPU Pipe"
              << "  Status\n";
    std::cout << std::string(112, '-') << '\n';

    for (const auto& row : rows) {
        std::cout << std::left << std::setw(8) << row.n
                  << std::setw(12) << row.algorithm
                  << std::right << std::setw(9)
                  << (row.count == 0 ? std::string("-") : std::to_string(row.count))
                  << std::setw(14) << row.ts
                  << std::setw(14) << row.tp
                  << std::setw(12) << row.speedup
                  << std::setw(13);
        if (row.algorithm == "CUDA") std::cout << "N/A";
        else std::cout << row.efficiency;
        std::cout << std::setw(14);
        if (row.algorithm == "CUDA" && row.pipeline > 0.0) std::cout << row.pipeline;
        else std::cout << "N/A";
        std::cout << "  " << row.status << '\n';

        output << row.n << ',' << row.n << "x" << row.n << ','
               << row.n << "x" << (2 * row.n) << ','
               << row.ts << ',' << row.algorithm << ',' << row.units << ','
               << (row.count == 0 ? std::string() : std::to_string(row.count)) << ','
               << row.tp << ',' << row.speedup << ',';
        if (row.algorithm != "CUDA") output << row.efficiency;
        output << ',';
        if (row.algorithm == "CUDA" && row.pipeline > 0.0) output << row.pipeline;
        output << ',' << row.status << '\n';
    }

    output.close();
    std::cout << std::string(112, '-') << '\n';
    std::cout << "Rows exported: " << rows.size() << '\n';
    std::cout << "CSV: " << outputFile.string() << '\n';
    std::cout << "Note: rows with missing/failed Sequential baselines are excluded.\n";
    std::cout << std::string(112, '=') << "\n\n";

    if (rows.empty()) {
        std::cerr << "No comparable parallel SUMMARY records were found.\n";
        return 1;
    }
    return 0;
}

} // namespace benchmark_summary

#endif
