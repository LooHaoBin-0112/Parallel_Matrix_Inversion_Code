
#include <iostream>
#include <omp.h>

int main()
{
    std::cout << "OpenMP Test Started\n";

#pragma omp parallel
    {
        int thread_id = omp_get_thread_num();
        int total_threads = omp_get_num_threads();

#pragma omp critical
        {
            std::cout << "Hello from Thread "
                << thread_id
                << " of "
                << total_threads
                << std::endl;
        }
    }

    std::cout << "OpenMP Test Completed\n";

    return 0;
}
