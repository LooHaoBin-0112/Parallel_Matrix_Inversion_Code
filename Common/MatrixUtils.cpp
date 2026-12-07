#include "MatrixUtils.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>

//Internal Matrix Validation
//Checks whether matrix dimensions match the allocated storage.
namespace {
    bool hasValidStorage(const Matrix& matrix) {
        //Prevent dimension multiplication from overflowing.
        if (matrix.rows != 0 &&
            matrix.cols > std::numeric_limits<size_t>::max() / matrix.rows) {
            return false;
        }

        return matrix.data.size() == matrix.rows * matrix.cols;
    }
}


//Matrix Generation
//Generates a strictly diagonally dominant matrix.
Matrix generateMatrix(size_t size, uint32_t seed) {
    if (size == 0) {
        throw std::invalid_argument("Matrix size must be greater than zero.");
    }

    Matrix matrix(size, size);

    std::mt19937 generator(seed);
    constexpr double RANDOM_MIN = -10.0;
    constexpr double RANDOM_MAX = 10.0;
    if (RANDOM_MIN >= RANDOM_MAX) {
        throw std::invalid_argument("Random range minimum must be less than maximum.");
    }
    std::uniform_real_distribution<double> distribution(RANDOM_MIN, RANDOM_MAX);

    for (size_t row = 0; row < size; row++) {
        double rowSum = 0.0;

        for (size_t col = 0; col < size; col++) {
            if (row != col) {
                const double value = distribution(generator);

                matrix(row, col) = value;
                rowSum += std::abs(value);
            }
        }

        //Make the diagonal larger than the sum of other row elements.
        matrix(row, row) = rowSum + 1.0;
    }

    return matrix;
}


//Full Matrix Display
//Prints every element for small correctness tests; large benchmarks use previews.
void printMatrixFull(const Matrix& matrix, const std::string& title) {
    if (matrix.rows == 0 || matrix.cols == 0 ||
        matrix.data.size() != matrix.rows * matrix.cols) {
        std::cout << title << ": <invalid or empty matrix>\n";
        return;
    }
    const auto previousFlags = std::cout.flags();
    const auto previousPrecision = std::cout.precision();
    std::cout << title << " (" << matrix.rows << " x " << matrix.cols << "):\n";
    std::cout << std::scientific << std::setprecision(8);
    for (size_t row = 0; row < matrix.rows; row++) {
        for (size_t col = 0; col < matrix.cols; col++)
            std::cout << std::setw(17) << matrix(row, col);
        std::cout << '\n';
    }
    std::cout.flags(previousFlags);
    std::cout.precision(previousPrecision);
}


//Augmented Matrix Construction
//Builds [A | I] in one contiguous row-major N x 2N matrix.
Matrix createAugmentedMatrix(const Matrix& original) {
    if (original.rows == 0 ||
        original.rows != original.cols ||
        !isFiniteMatrix(original)) {
        throw std::invalid_argument("Cannot augment an invalid square matrix.");
    }

    const size_t size = original.rows;
    if (size > std::numeric_limits<size_t>::max() / 2) {
        throw std::length_error("Augmented matrix dimensions are too large.");
    }

    Matrix augmented(size, 2 * size);
    for (size_t row = 0; row < size; row++) {
        for (size_t col = 0; col < size; col++) {
            augmented(row, col) = original(row, col);
        }
        augmented(row, size + row) = 1.0;
    }
    return augmented;
}


//Inverse Extraction
//Copies the right half of [A | A^-1] into an N x N result matrix.
bool extractInverseMatrix(const Matrix& augmented, Matrix& inverse) {
    if (augmented.rows == 0 ||
        augmented.rows > std::numeric_limits<size_t>::max() / 2 ||
        augmented.cols != 2 * augmented.rows ||
        !isFiniteMatrix(augmented)) {
        return false;
    }

    const size_t size = augmented.rows;
    inverse = Matrix(size, size);
    for (size_t row = 0; row < size; row++) {
        for (size_t col = 0; col < size; col++) {
            inverse(row, col) = augmented(row, size + col);
        }
    }
    return isFiniteMatrix(inverse);
}

//Identity Matrix Initialization
//Creates an identity matrix with diagonal elements equal to 1.
Matrix createIdentityMatrix(size_t size) {
    Matrix identity(size, size);

    for (size_t i = 0; i < size; i++) {
        identity(i, i) = 1.0;
    }

    return identity;
}


//Matrix Copy
//Creates an independent copy of the input matrix.
Matrix copyMatrix(const Matrix& matrix) {
    return matrix;
}


//Maximum Absolute Difference
//Compares corresponding elements of two matrices.
double calculateMaxAbsoluteError(
    const Matrix& matrixA,
    const Matrix& matrixB
) {
    if (!hasValidStorage(matrixA) ||
        !hasValidStorage(matrixB) ||
        matrixA.rows != matrixB.rows ||
        matrixA.cols != matrixB.cols) {
        throw std::invalid_argument("Matrix dimensions or storage are invalid.");
    }

    double maxError = 0.0;

    for (size_t i = 0; i < matrixA.size(); i++) {
        const double error = std::abs(
            matrixA.data[i] - matrixB.data[i]
        );

        if (!std::isfinite(error)) {
            return std::numeric_limits<double>::infinity();
        }

        maxError = std::max(maxError, error);
    }

    return maxError;
}


//Maximum Absolute Residual
//Calculates the maximum difference between A * A_inverse and identity.
double calculateMaxResidual(
    const Matrix& original,
    const Matrix& inverse
) {
    if (!hasValidStorage(original) ||
        !hasValidStorage(inverse) ||
        original.rows == 0 ||
        original.rows != original.cols ||
        inverse.rows != inverse.cols ||
        original.rows != inverse.rows) {
        throw std::invalid_argument("Matrix dimensions or storage are invalid.");
    }

    const size_t size = original.rows;
    double maxResidual = 0.0;

    for (size_t row = 0; row < size; row++) {
        for (size_t col = 0; col < size; col++) {
            long double product = 0.0L;

            //Use extended precision for matrix multiplication.
            for (size_t k = 0; k < size; k++) {
                product +=
                    static_cast<long double>(original(row, k)) *
                    static_cast<long double>(inverse(k, col));
            }

            const long double expected = (row == col) ? 1.0L : 0.0L;
            const long double residual = std::abs(product - expected);

            if (!std::isfinite(product) ||
                !std::isfinite(residual) ||
                residual > static_cast<long double>(
                    std::numeric_limits<double>::max())) {
                return std::numeric_limits<double>::infinity();
            }

            maxResidual = std::max(
                maxResidual,
                static_cast<double>(residual)
            );
        }
    }

    return maxResidual;
}


//Relative Residual
//Measures numerical accuracy using the normalized Frobenius norm.
double calculateRelativeResidual(
    const Matrix& original,
    const Matrix& inverse
) {
    if (!hasValidStorage(original) ||
        !hasValidStorage(inverse) ||
        original.rows == 0 ||
        original.rows != original.cols ||
        inverse.rows != inverse.cols ||
        original.rows != inverse.rows) {
        throw std::invalid_argument("Matrix dimensions or storage are invalid.");
    }

    const size_t size = original.rows;

    long double residualSquared = 0.0L;
    long double originalSquared = 0.0L;
    long double inverseSquared = 0.0L;

    for (size_t row = 0; row < size; row++) {
        for (size_t col = 0; col < size; col++) {
            const long double originalValue =
                static_cast<long double>(original(row, col));

            const long double inverseValue =
                static_cast<long double>(inverse(row, col));

            //Accumulate the squared Frobenius norms.
            originalSquared += originalValue * originalValue;
            inverseSquared += inverseValue * inverseValue;

            long double product = 0.0L;

            //Calculate one element of A * A_inverse.
            for (size_t k = 0; k < size; k++) {
                product +=
                    static_cast<long double>(original(row, k)) *
                    static_cast<long double>(inverse(k, col));
            }

            const long double expected = (row == col) ? 1.0L : 0.0L;
            const long double difference = product - expected;

            if (!std::isfinite(product) ||
                !std::isfinite(difference)) {
                return std::numeric_limits<double>::infinity();
            }

            residualSquared += difference * difference;
        }
    }

    //Calculate the Frobenius norms.
    const long double originalNorm = std::sqrt(originalSquared);
    const long double inverseNorm = std::sqrt(inverseSquared);

    //The Frobenius norm of an n x n identity matrix is sqrt(n).
    const long double identityNorm = std::sqrt(
        static_cast<long double>(size)
    );

    //Normalize the residual using the matrix and identity norms.
    const long double denominator =
        originalNorm * inverseNorm + identityNorm;

    if (!std::isfinite(denominator) || denominator <= 0.0L) {
        return std::numeric_limits<double>::infinity();
    }

    const long double residual = std::sqrt(residualSquared) / denominator;

    if (!std::isfinite(residual) ||
        residual > static_cast<long double>(
            std::numeric_limits<double>::max())) {
        return std::numeric_limits<double>::infinity();
    }

    return static_cast<double>(residual);
}


//Finite Matrix Validation
//Checks matrix storage and ensures all elements are finite.
bool isFiniteMatrix(const Matrix& matrix) {
    if (!hasValidStorage(matrix)) {
        return false;
    }

    for (double value : matrix.data) {
        if (!std::isfinite(value)) {
            return false;
        }
    }

    return true;
}


//Pivot Validation
//Rejects zero, extremely small and non-finite pivot values.
bool isValidPivot(double pivotValue) {
    return std::isfinite(pivotValue) &&
        std::abs(pivotValue) > PIVOT_THRESHOLD;
}


//Sequential Reference Inversion
//Uses the same Gauss-Jordan elimination with partial pivoting and double precision.
bool invertMatrixReference(const Matrix& original, Matrix& inverse) {
    if (original.rows == 0 || original.rows != original.cols ||
        !isFiniteMatrix(original)) return false;

    const size_t n = original.rows;
    if (n > std::numeric_limits<size_t>::max() / 2) return false;
    const size_t width = 2 * n;
    Matrix augmented = createAugmentedMatrix(original);

    for (size_t pivotCol = 0; pivotCol < n; ++pivotCol) {
        size_t pivotRow = pivotCol;
        double maxPivot = std::abs(augmented(pivotCol, pivotCol));
        for (size_t row = pivotCol + 1; row < n; ++row) {
            const double value = std::abs(augmented(row, pivotCol));
            if (value > maxPivot) {
                maxPivot = value;
                pivotRow = row;
            }
        }
        if (!isValidPivot(maxPivot)) return false;

        if (pivotRow != pivotCol) {
            for (size_t col = 0; col < width; ++col)
                std::swap(augmented(pivotCol, col), augmented(pivotRow, col));
        }

        const double pivotValue = augmented(pivotCol, pivotCol);
        for (size_t col = 0; col < width; ++col)
            augmented(pivotCol, col) /= pivotValue;
        augmented(pivotCol, pivotCol) = 1.0;

        for (size_t row = 0; row < n; ++row) {
            if (row == pivotCol) continue;
            const double factor = augmented(row, pivotCol);
            if (factor == 0.0) continue;
            for (size_t col = 0; col < width; ++col)
                augmented(row, col) -= factor * augmented(pivotCol, col);
            augmented(row, pivotCol) = 0.0;
        }
    }
    return extractInverseMatrix(augmented, inverse);
}


//Sequential Matrix Verification
//Validates the inverse using residual-based criteria.
VerificationResult verifySequentialInverse(
    const Matrix& original,
    const Matrix& candidate
) {
    VerificationResult result{ false, 0.0, 0.0, 0.0 };

    //Reject invalid dimensions and non-finite matrix elements.
    if (original.rows == 0 ||
        original.rows != original.cols ||
        candidate.rows != original.rows ||
        candidate.cols != original.cols ||
        !isFiniteMatrix(original) ||
        !isFiniteMatrix(candidate)) {
        return result;
    }

    //Store the maximum absolute residual.
    result.maxAbsoluteError =
        calculateMaxResidual(original, candidate);

    //Calculate the normalized Frobenius residual.
    result.relativeResidual =
        calculateRelativeResidual(original, candidate);

    //Both numerical error criteria must satisfy their thresholds.
    result.passed =
        std::isfinite(result.maxAbsoluteError) &&
        std::isfinite(result.relativeResidual) &&
        result.maxAbsoluteError <= MAX_ERROR_THRESHOLD &&
        result.relativeResidual <= RESIDUAL_THRESHOLD;

    return result;
}


//Parallel Implementation Verification
//Compares numerical residual and the sequential reference.
VerificationResult verifyInverse(
    const Matrix& original,
    const Matrix& candidate,
    const Matrix& reference
) {
    VerificationResult result{ false, 0.0, 0.0, 0.0 };

    //Validate all matrices before performing numerical checks.
    if (original.rows == 0 ||
        original.rows != original.cols ||
        candidate.rows != original.rows ||
        candidate.cols != original.cols ||
        reference.rows != original.rows ||
        reference.cols != original.cols ||
        !isFiniteMatrix(original) ||
        !isFiniteMatrix(candidate) ||
        !isFiniteMatrix(reference)) {
        return result;
    }

    //Calculate the residual using the same criteria as sequential.
    result.maxAbsoluteError =
        calculateMaxResidual(original, candidate);

    result.relativeResidual =
        calculateRelativeResidual(original, candidate);

    //Compare the parallel result against the sequential reference.
    result.maxReferenceError =
        calculateMaxAbsoluteError(candidate, reference);

    //All verification criteria must pass.
    result.passed =
        std::isfinite(result.maxAbsoluteError) &&
        std::isfinite(result.relativeResidual) &&
        std::isfinite(result.maxReferenceError) &&
        result.maxAbsoluteError <= MAX_ERROR_THRESHOLD &&
        result.relativeResidual <= RESIDUAL_THRESHOLD &&
        result.maxReferenceError <= MAX_ERROR_THRESHOLD;

    return result;
}
