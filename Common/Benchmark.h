#ifndef BENCHMARK_H
#define BENCHMARK_H

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>

//Benchmark Configuration
//Defines the warm-up and formal benchmark repetitions.
constexpr int WARM_UP_RUNS = 1;
constexpr int BENCHMARK_RUNS = 10;

//Benchmark Result
struct BenchmarkResult {
    double mean;
    double standardDeviation;
    std::vector<double> runTimes;
};

//Timer to measure elapsed execution time.
class Timer {
private:
    std::chrono::steady_clock::time_point startTime;

public:
    void start() {                                                //Record the starting time.
        startTime = std::chrono::steady_clock::now();
    }

    double stop() const {
        const auto endTime = std::chrono::steady_clock::now();  //Return elapsed time in ms
        return std::chrono::duration<double, std::milli>(
            endTime - startTime).count();
    }
};


//Benchmark for Mean & SD
inline BenchmarkResult calculateStatistics(
    const std::vector<double>& runTimes
) {
    BenchmarkResult result{ 0.0, 0.0, runTimes };

    if (runTimes.empty()) { return result; }

    //Validate execution times and calculate their total.
    for (double time : runTimes) {
        if (!std::isfinite(time) || time < 0.0) {
            throw std::invalid_argument("Benchmark contains an invalid execution time."
            );
        }
        result.mean += time;
    }

    //Calculate the average execution time.
    result.mean /= static_cast<double>(runTimes.size());

    //Calculate the sum of squared differences from the mean.
    double squaredDifferences = 0.0;

    for (double time : runTimes) {
        const double difference = time - result.mean;
        squaredDifferences += difference * difference;
    }

    //Use n - 1 to calculate the sample SD
    if (runTimes.size() > 1) {
        result.standardDeviation = std::sqrt(
            squaredDifferences / static_cast<double>(runTimes.size() - 1)
        );
    }

    return result;
}


//Warm-up for formal benchmark execution
template <typename Function>
inline BenchmarkResult runBenchmark(Function function) {
    for (int i = 0; i < WARM_UP_RUNS; i++) { function(); }        //Execute warm-up runs, not record it

    std::vector<double> runTimes;
    runTimes.reserve(BENCHMARK_RUNS);

    for (int i = 0; i < BENCHMARK_RUNS; i++) {                  //Measure each formal execution independently.
        Timer timer;

        timer.start();
        function();

        runTimes.push_back(timer.stop());
    }

    return calculateStatistics(runTimes);
}


//CSV Header Initialization
//Creates or overwrites the CSV file and writes its column names.
inline void writeCsvHeader(const std::string& fileName) {
    std::ofstream outputFile(fileName, std::ios::trunc);

    if (!outputFile) {
        throw std::runtime_error(
            "Unable to create benchmark CSV file."
        );
    }

    outputFile
        << "Matrix Size,Algorithm,Threads / Processes,"
        << "Record Type,Run Number,"
        << "Execution Time (ms),Kernel Time (ms),End-to-End Time (ms),"
        << "Mean (ms),Standard Deviation (ms),"
        << "Verification Status,Maximum Absolute Residual,Relative Residual\n";
}


//CSV Individual Run Output
//Records execution time and verification results for each run.
inline void appendCsvRun(
    const std::string& fileName,
    size_t matrixSize,
    const std::string& algorithm,
    int parallelCount,
    int runNumber,
    double executionTime,
    const std::string& verificationStatus,
    double maxAbsoluteError,
    double relativeResidual
) {
    std::ofstream outputFile(fileName, std::ios::app);

    if (!outputFile) {
        throw std::runtime_error(
            "Unable to append benchmark run result."
        );
    }

    outputFile << std::fixed << std::setprecision(10)
        << matrixSize << ","
        << algorithm << ","
        << parallelCount << ","
        << "RUN,"
        << runNumber << ","
        << executionTime << ","
        << ",,"
        << ",,"
        << verificationStatus << ","
        << maxAbsoluteError << ","
        << relativeResidual << "\n";

    if (!outputFile) {
        throw std::runtime_error(
            "Failed to write benchmark run result."
        );
    }
}


//CSV Summary Output
//Records the mean execution time and standard deviation.
inline void appendCsvSummary(
    const std::string& fileName,
    size_t matrixSize,
    const std::string& algorithm,
    int parallelCount,
    double mean,
    double standardDeviation,
    const std::string& verificationStatus,
    double maxAbsoluteError,
    double relativeResidual
) {
    std::ofstream outputFile(fileName, std::ios::app);

    if (!outputFile) {
        throw std::runtime_error(
            "Unable to append benchmark summary."
        );
    }

    outputFile << std::fixed << std::setprecision(10)
        << matrixSize << ","
        << algorithm << ","
        << parallelCount << ","
        << "SUMMARY,"
        << ","
        << ","
        << ",,"
        << mean << ","
        << standardDeviation << ","
        << verificationStatus << ","
        << maxAbsoluteError << ","
        << relativeResidual << "\n";

    if (!outputFile) {
        throw std::runtime_error(
            "Failed to write benchmark summary."
        );
    }
}

 
//Display a result with aligned labels, colons and values.
inline void printAlignedResult(
    const std::string& label,
    const std::string& value
) {
    std::cout << std::left << std::setw(29) << label
              << ":  " << value << '\n';
}


//Display a consistent matrix-size heading for benchmark tables.
inline void printBenchmarkSectionTitle(size_t matrixSize) {
    const std::string separator(80, '=');
    std::cout << separator << '\n';
    std::cout << "Matrix Size: " << matrixSize
              << " x " << matrixSize << '\n';
    std::cout << separator << '\n';
}



//Display all formal run measurements and summary metrics in one aligned table.
inline void printBenchmarkRunTable(
    const std::vector<std::pair<std::string, std::vector<double>>>& runRows,
    const std::vector<std::pair<std::string, std::string>>& summary,
    bool includeMetricHeader = false
) {
    size_t metricWidth = 6;
    for (const auto& row : runRows) {
        metricWidth = std::max(metricWidth, row.first.size());
    }

    const size_t runWidth = 8;
    const size_t runCount = runRows.empty() ? 0 : runRows.front().second.size();

    //Print run-number headings.
    std::cout << std::left << std::setw(static_cast<int>(metricWidth))
              << (includeMetricHeader ? "Metric" : "Run");
    for (size_t run = 0; run < runCount; run++) {
        const std::string heading = includeMetricHeader
            ? "Run " + std::to_string(run + 1)
            : std::to_string(run + 1);
        std::cout << " | " << std::right
                  << std::setw(static_cast<int>(runWidth))
                  << heading;
    }
    std::cout << '\n';

    //Print the separator below the run headings.
    std::cout << std::string(metricWidth, '-');
    for (size_t run = 0; run < runCount; run++) {
        std::cout << "-+-" << std::string(runWidth, '-');
    }
    std::cout << '\n';

    //Print each measured metric as one horizontal row.
    for (const auto& row : runRows) {
        std::cout << std::left << std::setw(static_cast<int>(metricWidth))
                  << row.first;
        for (double value : row.second) {
            std::ostringstream formatted;
            formatted << std::fixed << std::setprecision(4) << value;
            std::cout << " | " << std::right
                      << std::setw(static_cast<int>(runWidth))
                      << formatted.str();
        }
        std::cout << '\n';
    }

    //Separate measured run values from the summary metrics.
    if (!summary.empty()) {
        std::cout << std::string(metricWidth, '-');
        for (size_t run = 0; run < runCount; run++) {
            std::cout << "-+-" << std::string(runWidth, '-');
        }
        std::cout << '\\n';
    }

    //Print summary label/value pairs horizontally with calculated widths.
    if (!summary.empty()) {
        size_t summaryLabelWidth = 0;
        size_t summaryValueWidth = 0;

        for (const auto& item : summary) {
            summaryLabelWidth = std::max(summaryLabelWidth, item.first.size());
            summaryValueWidth = std::max(summaryValueWidth, item.second.size());
        }

        for (size_t i = 0; i < summary.size(); i++) {
            if (i > 0) std::cout << " | ";
            std::cout << std::left
                      << std::setw(static_cast<int>(summaryLabelWidth))
                      << summary[i].first
                      << " | " << std::right
                      << std::setw(static_cast<int>(summaryValueWidth))
                      << summary[i].second;
        }
        std::cout << '\n';
    }
}

//Display a separator after a completed benchmark table.
inline void printBenchmarkSectionEnd() {
    std::cout << std::string(80, '=') << '\n';
}


//Display a benchmark table header and separator.
inline void printBenchmarkTableHeader(
    const std::vector<std::string>& headers,
    const std::vector<size_t>& widths
) {
    for (size_t column = 0; column < headers.size(); column++) {
        std::cout << std::left << std::setw(static_cast<int>(widths[column]))
                  << headers[column];
        if (column + 1 < headers.size()) std::cout << " | ";
    }
    std::cout << '\n';

    for (size_t column = 0; column < widths.size(); column++) {
        std::cout << std::string(widths[column], '-');
        if (column + 1 < widths.size()) std::cout << "-+-";
    }
    std::cout << '\n';
}


//Display one benchmark table row.
inline void printBenchmarkTableRow(
    const std::vector<std::string>& values,
    const std::vector<size_t>& widths
) {
    for (size_t column = 0; column < values.size(); column++) {
        if (column == 0 || column + 1 == values.size()) {
            std::cout << std::left;
        }
        else {
            std::cout << std::right;
        }

        std::cout << std::setw(static_cast<int>(widths[column]))
                  << values[column];

        if (column + 1 < values.size()) std::cout << " | ";
    }
    std::cout << '\n';
}

#endif
