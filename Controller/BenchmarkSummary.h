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
#include <utility>

namespace benchmark_summary {

struct Record {
    size_t n = 0;
    std::string method;
    int count = 0;
    double mean = 0.0;
    double sd = 0.0;
    double pipeline = 0.0;
    double maxResidual = 0.0;
    double relativeResidual = 0.0;
    double maxReferenceError = 0.0;
    bool hasReferenceError = false;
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

inline bool positiveSize(const std::string& value, size_t& result) {
    try {
        size_t used = 0;
        const auto parsed = std::stoull(value, &used);
        if (used != value.size() || parsed == 0) return false;
        result = static_cast<size_t>(parsed);
        return true;
    }
    catch (...) { return false; }
}

inline bool number(const std::string& value, double& result) {
    try {
        size_t used = 0;
        result = std::stod(value, &used);
        return used == value.size() && std::isfinite(result) && result >= 0.0;
    }
    catch (...) { return false; }
}

inline bool getField(
    const std::vector<std::string>& fields,
    const std::map<std::string, size_t>& columns,
    const std::string& name,
    std::string& value
) {
    const auto found = columns.find(name);
    if (found == columns.end() || found->second >= fields.size()) return false;
    value = fields[found->second];
    return true;
}

// Read by CSV header names rather than fixed positions. This prevents a changed
// or older CSV schema from silently shifting numerical verification columns.
inline std::vector<Record> readRecords(
    const std::filesystem::path& path,
    const std::string& expected,
    size_t& suspiciousZeroRows
) {
    std::map<std::pair<size_t, int>, Record> latest;
    std::ifstream input(path);
    if (!input) return {};

    std::string line;
    if (!std::getline(input, line)) return {};
    if (!line.empty() && line.back() == '\r') line.pop_back();

    const auto header = splitCsvLine(line);
    std::map<std::string, size_t> columns;
    for (size_t i = 0; i < header.size(); ++i) columns[header[i]] = i;

    const std::vector<std::string> required = {
        "Matrix Size", "Algorithm", "Threads / Processes", "Record Type",
        "Mean (ms)", "Standard Deviation (ms)", "Verification Status",
        "Maximum Absolute Residual", "Relative Residual"
    };
    // Accept the earlier CUDA header spelling for backward compatibility.
    // New benchmark files use the shared "Maximum Absolute Residual" name.
    if (columns.find("Maximum Absolute Residual") == columns.end() &&
        columns.find("Maximum Absolute Error") != columns.end()) {
        columns["Maximum Absolute Residual"] = columns["Maximum Absolute Error"];
    }

    for (const auto& name : required) {
        if (columns.find(name) == columns.end()) {
            std::cerr << "CSV schema error in " << path.string()
                      << ": missing column '" << name << "'.\n";
            return {};
        }
    }

    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto fields = splitCsvLine(line);

        std::string sizeText, method, countText, recordType;
        std::string meanText, sdText, statusText, residualText, relativeText;
        if (!getField(fields, columns, "Matrix Size", sizeText) ||
            !getField(fields, columns, "Algorithm", method) ||
            !getField(fields, columns, "Threads / Processes", countText) ||
            !getField(fields, columns, "Record Type", recordType) ||
            !getField(fields, columns, "Mean (ms)", meanText) ||
            !getField(fields, columns, "Standard Deviation (ms)", sdText) ||
            !getField(fields, columns, "Verification Status", statusText) ||
            !getField(fields, columns, "Maximum Absolute Residual", residualText) ||
            !getField(fields, columns, "Relative Residual", relativeText)) {
            continue;
        }

        if (recordType != "SUMMARY" || method != expected) continue;

        Record record;
        if (!positiveSize(sizeText, record.n) ||
            !number(meanText, record.mean) || record.mean <= 0.0 ||
            !number(sdText, record.sd) ||
            !number(residualText, record.maxResidual) ||
            !number(relativeText, record.relativeResidual)) {
            continue;
        }

        record.method = method;
        record.status = statusText;

        std::string referenceText;
        if (getField(fields, columns, "Maximum Reference Error", referenceText) &&
            !referenceText.empty()) {
            if (!number(referenceText, record.maxReferenceError)) continue;
            record.hasReferenceError = true;
        }

        // For these nontrivial generated matrices, two exactly-zero residual
        // metrics indicate stale/incorrect CSV verification data. Do not report
        // such records as numerically verified; rerun the benchmark instead.
        if (record.n > 2 &&
            record.maxResidual == 0.0 &&
            record.relativeResidual == 0.0) {
            ++suspiciousZeroRows;
            continue;
        }

        if (expected == "Sequential") {
            record.count = 1;
        }
        else if (expected == "OpenMP" || expected == "MPI") {
            try {
                size_t used = 0;
                record.count = std::stoi(countText, &used);
                if (used != countText.size() || record.count < 1) continue;
            }
            catch (...) { continue; }
        }
        else if (expected == "CUDA") {
            record.count = 0;
            std::string pipelineText;
            if (!getField(fields, columns, "Kernel Time (ms)", pipelineText) ||
                !number(pipelineText, record.pipeline)) continue;
        }
        else {
            continue;
        }

        latest[{record.n, record.count}] = record;
    }

    std::vector<Record> records;
    for (const auto& item : latest) records.push_back(item.second);
    return records;
}

inline int generateAndDisplay(const std::filesystem::path& root) {
    const auto directory = root / "Results";
    size_t suspiciousZeroRows = 0;

    const auto sequential = readRecords(directory / "sequential.csv", "Sequential", suspiciousZeroRows);
    const auto openmp = readRecords(directory / "openmp.csv", "OpenMP", suspiciousZeroRows);
    const auto mpi = readRecords(directory / "mpi.csv", "MPI", suspiciousZeroRows);
    // All benchmark executables inherit the Controller working directory
    // (the solution root), so CUDA writes to the same Results directory.
    // Keep the old project-local location as a fallback for older runs.
    const auto rootCudaCsv = directory / "cuda.csv";
    const auto legacyCudaCsv = root / "CUDA" / "Results" / "cuda.csv";
    const auto cudaPath = std::filesystem::exists(rootCudaCsv)
        ? rootCudaCsv
        : legacyCudaCsv;
    const auto cuda = readRecords(cudaPath, "CUDA", suspiciousZeroRows);

    std::map<size_t, Record> baselines;
    for (const auto& record : sequential) {
        if (record.status == "PASS") baselines[record.n] = record;
    }

    if (baselines.empty()) {
        std::cerr << "No valid Sequential SUMMARY records. Run option 5 to regenerate all benchmark CSV files.\n";
        if (suspiciousZeroRows > 0) {
            std::cerr << "Skipped " << suspiciousZeroRows
                      << " SUMMARY rows with exactly-zero residual metrics; these may be stale verification records.\n";
        }
        return 1;
    }

    struct Row {
        size_t n;
        std::string method, units;
        int count;
        double sequentialMean, sequentialSd, executionMean, executionSd;
        double speedup, efficiency, pipeline, maxResidual, relativeResidual, maxReferenceError;
        bool hasReferenceError;
        std::string status;
    };

    std::vector<Row> rows;
    auto add = [&](const Record& record, bool gpu) {
        if (record.status != "PASS") return;
        const auto baseline = baselines.find(record.n);
        if (baseline == baselines.end()) return;

        if (!gpu && record.method == "Sequential") {
            rows.push_back({
                record.n, "Sequential", "-", 1,
                record.mean, record.sd, record.mean, record.sd,
                1.0, 0.0, 0.0, record.maxResidual, record.relativeResidual,
                0.0, false, record.status
            });
            return;
        }

        const double speedup = baseline->second.mean / record.mean;
        const double efficiency = (!gpu && record.count > 0)
            ? speedup / record.count : 0.0;

        rows.push_back({
            record.n,
            gpu ? "CUDA" : record.method,
            gpu ? "GPU" : record.method == "MPI" ? "Processes" : "Threads",
            record.count,
            baseline->second.mean, baseline->second.sd,
            record.mean, record.sd,
            speedup, efficiency, record.pipeline,
            record.maxResidual, record.relativeResidual,
            record.maxReferenceError, record.hasReferenceError, record.status
        });
    };

    for (const auto& record : sequential) add(record, false);
    for (const auto& record : openmp) add(record, false);
    for (const auto& record : mpi) add(record, false);
    for (const auto& record : cuda) add(record, true);

    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) {
        if (a.n != b.n) return a.n < b.n;
        if (a.method != b.method) return a.method < b.method;
        return a.count < b.count;
    });

    std::ofstream output(directory / "performance_summary.csv", std::ios::trunc);
    if (!output) {
        std::cerr << "Unable to create performance_summary.csv\n";
        return 1;
    }

    output << "Matrix Size,Original Matrix,Augmented Matrix,Method,Parallel Units,Parallel Count,"
           << "Sequential Mean (ms),Sequential SD (ms),Execution Mean (ms),Execution SD (ms),"
           << "Speedup,Efficiency,GPU Pipeline Mean (ms),Maximum Absolute Residual,"
           << "Relative Residual,Maximum Reference Error,Verification\n";
    output << std::fixed << std::setprecision(8);

    std::cout << "\n" << std::string(190, '=') << "\nCOMPLETE BENCHMARK COMPARISON SUMMARY\n";
    std::cout << "Speedup = Sequential Mean / Execution Mean; Efficiency = Speedup / CPU Threads or MPI Processes.\n";
    std::cout << "CUDA speedup uses End-to-End Mean; GPU Pipeline Mean is shown separately. CUDA efficiency is N/A.\n";
    std::cout << "CSV fields are matched by header name; Sequential has no reference-comparison error (N/A).\n";
    std::cout << std::string(190, '-') << "\n";
    std::cout << std::left << std::setw(7) << "N" << std::setw(12) << "Method"
              << std::setw(9) << "P" << std::right
              << std::setw(13) << "Seq Mean" << std::setw(11) << "Seq SD"
              << std::setw(13) << "Mean" << std::setw(11) << "SD"
              << std::setw(11) << "Speedup" << std::setw(11) << "Eff.(%)"
              << std::setw(13) << "GPU Pipe" << std::setw(15) << "Max Abs Res"
              << std::setw(15) << "Rel Residual" << std::setw(17) << "Max Ref Error"
              << "  Status\n";
    std::cout << std::string(190, '-') << "\n";

    for (const auto& row : rows) {
        std::cout << std::left << std::setw(7) << row.n
                  << std::setw(12) << row.method
                  << std::setw(9) << (row.count == 0 ? "-" : std::to_string(row.count))
                  << std::right << std::fixed << std::setprecision(4)
                  << std::setw(13) << row.sequentialMean
                  << std::setw(11) << row.sequentialSd
                  << std::setw(13) << row.executionMean
                  << std::setw(11) << row.executionSd
                  << std::setprecision(3) << std::setw(11) << row.speedup
                  << std::setw(11);

        if (row.method == "CUDA" || row.method == "Sequential") std::cout << std::setw(11) << "N/A";
        else std::cout << std::fixed << std::setprecision(2) << std::setw(10) << (row.efficiency * 100.0) << "%";

        std::cout << std::fixed << std::setprecision(4) << std::setw(13);
        if (row.method == "CUDA") std::cout << row.pipeline;
        else std::cout << "N/A";

        std::cout << std::scientific << std::setprecision(3)
                  << std::setw(15) << row.maxResidual
                  << std::setw(15) << row.relativeResidual
                  << std::setw(17);
        if (row.hasReferenceError) std::cout << row.maxReferenceError;
        else std::cout << "N/A";
        std::cout << "  " << row.status << "\n";

        output << row.n << "," << row.n << "x" << row.n << ","
               << row.n << "x" << (2 * row.n) << ","
               << row.method << "," << row.units << ","
               << (row.count == 0 ? "" : std::to_string(row.count)) << ","
               << row.sequentialMean << "," << row.sequentialSd << ","
               << row.executionMean << "," << row.executionSd << ","
               << row.speedup << ",";
        if (row.method != "CUDA" && row.method != "Sequential") output << row.efficiency;
        output << ",";
        if (row.method == "CUDA") output << row.pipeline;
        output << "," << row.maxResidual << "," << row.relativeResidual << ",";
        if (row.hasReferenceError) output << row.maxReferenceError;
        output << "," << row.status << "\n";
    }

    output.close();
    std::cout << std::string(190, '-') << "\nRows exported: " << rows.size()
              << "\nCSV: " << (directory / "performance_summary.csv").string()
              << "\nOnly PASS records with a matching PASS Sequential baseline are included.\n";
    if (suspiciousZeroRows > 0) {
        std::cout << "WARNING: skipped " << suspiciousZeroRows
                  << " SUMMARY rows with exactly-zero residual metrics. Rerun option 5 before using the report.\n";
    }
    std::cout << std::string(190, '=') << "\n\n";

    return rows.empty() ? 1 : 0;
}

} // namespace benchmark_summary

#endif
