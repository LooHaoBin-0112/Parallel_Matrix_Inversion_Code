#include <iostream>
#include <cstdio>
#include <cuda_runtime.h>

__global__ void helloCUDA()
{
    printf("Hello from CUDA GPU! Thread ID: %d\n",
        (int)threadIdx.x);
}

int main()
{
    helloCUDA << <1, 5 >> > ();

    cudaError_t error = cudaDeviceSynchronize();

    if (error != cudaSuccess)
    {
        std::cerr << "CUDA Error: "
            << cudaGetErrorString(error) << std::endl;
        return 1;
    }

    std::cout << "CUDA test successful!" << std::endl;
    return 0;
}