#ifndef MATRIX_UTILS_H
#define MATRIX_UTILS_H

#include "Matrix.h"

#include <cstddef>
#include <cstdint>
#include <string>

//Numerical Configuration
//Shared by Sequential, OpenMP, MPI and CUDA.
constexpr double PIVOT_THRESHOLD = 1e-12;
constexpr double MAX_ERROR_THRESHOLD = 1e-9;
constexpr double RESIDUAL_THRESHOLD = 1e-10;

//Matrix Verification Result
struct VerificationResult {
    bool passed;
    double maxAbsoluteError;
    double relativeResidual;

    //Difference between candidate and sequential reference.
    double maxReferenceError = 0.0;
};

//Matrix Utility Function Declarations
Matrix generateMatrix(size_t size, uint32_t seed);

//Display every matrix element for the small correctness test.
void printMatrixFull(const Matrix& matrix, const std::string& title);

Matrix createIdentityMatrix(size_t size);

//Build and extract the shared row-major [A | I] augmented representation.
Matrix createAugmentedMatrix(const Matrix& original);
bool extractInverseMatrix(const Matrix& augmented, Matrix& inverse);

Matrix copyMatrix(const Matrix& matrix);

double calculateMaxAbsoluteError(
    const Matrix& matrixA,
    const Matrix& matrixB
);

double calculateMaxResidual(
    const Matrix& original,
    const Matrix& inverse
);

double calculateRelativeResidual(
    const Matrix& original,
    const Matrix& inverse
);

bool isFiniteMatrix(const Matrix& matrix);

bool isValidPivot(double pivotValue);

bool invertMatrixReference(const Matrix& original, Matrix& inverse);

VerificationResult verifySequentialInverse(
    const Matrix& original,
    const Matrix& candidate
);

VerificationResult verifyInverse(
    const Matrix& original,
    const Matrix& candidate,
    const Matrix& reference
);

#endif
