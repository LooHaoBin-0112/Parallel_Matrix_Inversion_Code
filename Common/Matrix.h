#ifndef MATRIX_H
#define MATRIX_H

#include <vector>
#include <cstddef>
#include <limits>
#include <stdexcept>

//Matrix Data Structure
//Stores matrix elements in row-major order.
struct Matrix {
    size_t rows;
    size_t cols;
    std::vector<double> data;

    //Initialize matrix dimensions and allocate memory.
    Matrix(size_t rowCount, size_t colCount)
        : rows(rowCount), cols(colCount) {
        //Prevent integer overflow during memory allocation.
        if (rowCount != 0 &&
            colCount > (std::numeric_limits<size_t>::max)() / rowCount) {
            throw std::length_error("Matrix dimensions are too large.");
        }

        const size_t elementCount = rowCount * colCount;
        if (elementCount > data.max_size()) {
            throw std::length_error("Matrix exceeds the maximum supported storage size.");
        }
        data.assign(elementCount, 0.0);
    }

    //Access matrix elements using row-major indexing.
    double& operator()(size_t row, size_t col) {
        return data[row * cols + col];
    }

    //Provide read-only access to matrix elements.
    const double& operator()(size_t row, size_t col) const {
        return data[row * cols + col];
    }

    //Return the total number of matrix elements.
    size_t size() const {
        return data.size();
    }

    //Check whether the matrix contains any elements.
    bool empty() const {
        return data.empty();
    }
};

#endif
