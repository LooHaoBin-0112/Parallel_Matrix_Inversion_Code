#ifndef BENCHMARK_CONFIG_H
#define BENCHMARK_CONFIG_H

#include "Matrix.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

//Benchmark Configuration
//Provides shared settings for all benchmark implementations.
struct BenchmarkSettings {
    std::vector<size_t> matrixSizes = { 128, 256, 500, 1000, 1500, 2000, 2500 };
    uint32_t randomSeed = 2026;
    bool testingOnly = false;
};

constexpr size_t MIN_CUSTOM_MATRIX_SIZE = 2;
constexpr size_t MAX_CUSTOM_MATRIX_SIZE = 4096;
constexpr size_t MAX_CUSTOM_MATRIX_COUNT = 20;

//Parse a non-negative integer without accepting signs or decimal points.
inline bool parseUnsignedInteger(const std::string& text, unsigned long long& value) {
    if (text.empty()) return false;
    for (unsigned char character : text) {
        if (!std::isdigit(character)) return false;
    }
    try {
        size_t parsedCharacters = 0;
        value = std::stoull(text, &parsedCharacters);
        return parsedCharacters == text.size();
    }
    catch (...) {
        return false;
    }
}

//Parse benchmark settings passed by the controller.
inline bool parseBenchmarkArguments(
    int argc,
    char* argv[],
    BenchmarkSettings& settings,
    std::string& errorMessage
) {
    settings.testingOnly = false;
    if (argc == 1) return true;

    if (argc < 3) {
        errorMessage = "Expected a seed, a matrix count and matrix sizes.";
        return false;
    }

    unsigned long long seedValue = 0;
    unsigned long long countValue = 0;

    if (!parseUnsignedInteger(argv[1], seedValue) ||
        seedValue > (std::numeric_limits<uint32_t>::max)()) {
        errorMessage = "Seed must be an integer from 0 to 4294967295.";
        return false;
    }

    if (!parseUnsignedInteger(argv[2], countValue) ||
        countValue == 0 ||
        countValue > MAX_CUSTOM_MATRIX_COUNT) {
        errorMessage = "The matrix count or number of matrix sizes is invalid.";
        return false;
    }

    const int expectedArguments = static_cast<int>(countValue) + 3;
    if (argc == expectedArguments + 1 &&
        std::string(argv[argc - 1]) == "--test-only") {
        settings.testingOnly = true;
    }
    else if (argc != expectedArguments) {
        errorMessage = "The matrix count or number of matrix sizes is invalid.";
        return false;
    }

    std::vector<size_t> parsedSizes;
    parsedSizes.reserve(static_cast<size_t>(countValue));

    for (int index = 0; index < static_cast<int>(countValue); index++) {
        unsigned long long sizeValue = 0;
        if (!parseUnsignedInteger(argv[index + 3], sizeValue) ||
            sizeValue < MIN_CUSTOM_MATRIX_SIZE ||
            sizeValue > MAX_CUSTOM_MATRIX_SIZE) {
            errorMessage = "Each matrix size must be a whole number from 2 to 4096.";
            return false;
        }

        const size_t matrixSize = static_cast<size_t>(sizeValue);
        if (std::find(parsedSizes.begin(), parsedSizes.end(), matrixSize) != parsedSizes.end()) {
            errorMessage = "Duplicate matrix sizes are not allowed.";
            return false;
        }
        parsedSizes.push_back(matrixSize);
    }

    settings.randomSeed = static_cast<uint32_t>(seedValue);
    settings.matrixSizes = std::move(parsedSizes);
    if (settings.testingOnly && settings.matrixSizes.size() != 1) {
        errorMessage = "Testing mode accepts exactly one matrix size.";
        return false;
    }
    return true;
}

//Display the complete input matrix only when its size is at most 5 x 5.
inline void printMatrixPreview(const Matrix& matrix) {
    if (matrix.rows > 5 || matrix.cols > 5) return;

    const std::ios::fmtflags previousFlags = std::cout.flags();
    const std::streamsize previousPrecision = std::cout.precision();

    std::cout << "Input Matrix:\n";
    std::cout << std::fixed << std::setprecision(4);

    for (size_t row = 0; row < matrix.rows; row++) {
        for (size_t col = 0; col < matrix.cols; col++) {
            std::cout << std::setw(12) << matrix(row, col);
        }
        std::cout << '\n';
    }

    std::cout.flags(previousFlags);
    std::cout.precision(previousPrecision);
}

#endif
