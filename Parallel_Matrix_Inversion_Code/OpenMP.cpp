#include <iostream>
#include <omp.h>

int main()
{
    std::cout << "OpenMP Test Started\n";

#pragma omp parallel
    {
        int threadID = omp_get_thread_num();
        int totalThreads = omp_get_num_threads();

#pragma omp critical
        {
            std::cout << "Hello from Thread "
                << threadID
                << " of "
                << totalThreads
                << std::endl;
        }
    }

    std::cout << "OpenMP Test Completed\n";

    return 0;
}
