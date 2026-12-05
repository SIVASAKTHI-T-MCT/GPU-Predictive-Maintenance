
#include <cuda_runtime.h>

#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <stdexcept>
#include <cstdlib>
#include <chrono>

constexpr int WINDOW_SIZE = 4096;
constexpr int THREADS = 256;

struct Features
{
    double mean;
    double rms;
    double stddev;
    double peak;
    double crest_factor;
    double kurtosis;
    double energy;
};


// CUDA error checking
#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t error = (call);                                \
    if (error != cudaSuccess)                                  \
    {                                                         \
        std::cerr << "CUDA error: "                            \
                  << cudaGetErrorString(error)                 \
                  << " at line " << __LINE__ << '\n';           \
        std::exit(EXIT_FAILURE);                               \
    }                                                         \
} while (0)


// Load binary vibration dataset
std::vector<float> load_binary(
    const std::string& filename)
{
    std::ifstream file(
        filename,
        std::ios::binary | std::ios::ate
    );

    if (!file)
        throw std::runtime_error("Cannot open dataset");

    std::streamoff bytes = file.tellg();

    if (bytes <= 0 ||
        bytes % sizeof(float) != 0)
    {
        throw std::runtime_error("Invalid binary size");
    }

    std::vector<float> data(
        static_cast<size_t>(bytes) / sizeof(float)
    );

    file.seekg(0, std::ios::beg);

    if (!file.read(
        reinterpret_cast<char*>(data.data()),
        static_cast<std::streamsize>(bytes)))
    {
        throw std::runtime_error("Binary read failed");
    }

    return data;
}


// CUDA feature extraction kernel
__global__ void extract_features_gpu(
    const float* data,
    Features* results,
    int num_windows)
{
    int window_id = blockIdx.x;
    int tid = threadIdx.x;

    if (window_id >= num_windows)
        return;

    const float* signal =
        data + window_id * WINDOW_SIZE;

    // Shared memory for parallel reduction
    __shared__ double s_sum[THREADS];
    __shared__ double s_sq[THREADS];
    __shared__ double s_peak[THREADS];

    __shared__ double s_var[THREADS];
    __shared__ double s_fourth[THREADS];

    __shared__ double window_mean;

    double local_sum = 0.0;
    double local_sq = 0.0;
    double local_peak = 0.0;

    // Each thread processes 16 samples
    for (int i = tid;
         i < WINDOW_SIZE;
         i += blockDim.x)
    {
        double x = signal[i];

        local_sum += x;
        local_sq += x * x;

        local_peak = fmax(
            local_peak, fabs(x)
        );
    }

    s_sum[tid] = local_sum;
    s_sq[tid] = local_sq;
    s_peak[tid] = local_peak;

    __syncthreads();

    // First parallel reduction
    for (int stride = blockDim.x / 2;
         stride > 0;
         stride /= 2)
    {
        if (tid < stride)
        {
            s_sum[tid] += s_sum[tid + stride];
            s_sq[tid] += s_sq[tid + stride];

            s_peak[tid] = fmax(
                s_peak[tid],
                s_peak[tid + stride]
            );
        }

        __syncthreads();
    }

    if (tid == 0)
    {
        window_mean = s_sum[0] / WINDOW_SIZE;
    }

    __syncthreads();

    double local_var = 0.0;
    double local_fourth = 0.0;

    // Second pass: centered moments
    for (int i = tid;
         i < WINDOW_SIZE;
         i += blockDim.x)
    {
        double difference =
            signal[i] - window_mean;

        double squared =
            difference * difference;

        local_var += squared;
        local_fourth += squared * squared;
    }

    s_var[tid] = local_var;
    s_fourth[tid] = local_fourth;

    __syncthreads();

    // Second parallel reduction
    for (int stride = blockDim.x / 2;
         stride > 0;
         stride /= 2)
    {
        if (tid < stride)
        {
            s_var[tid] += s_var[tid + stride];

            s_fourth[tid] +=
                s_fourth[tid + stride];
        }

        __syncthreads();
    }

    // Thread zero writes final features
    if (tid == 0)
    {
        double mean = window_mean;

        double energy = s_sq[0];

        double rms =
            sqrt(energy / WINDOW_SIZE);

        double peak = s_peak[0];

        double variance =
            s_var[0] / WINDOW_SIZE;

        double stddev = sqrt(variance);

        double crest_factor =
            rms > 0.0 ? peak / rms : 0.0;

        double kurtosis =
            variance > 0.0
            ? (s_fourth[0] / WINDOW_SIZE) /
              (variance * variance)
            : 0.0;

        results[window_id] = {
            mean,
            rms,
            stddev,
            peak,
            crest_factor,
            kurtosis,
            energy
        };
    }
}


int main()
{
    try
    {
        std::cout
            << "CUDA GPU SIGNAL PROCESSING ENGINE\n";

        int device = 0;

        CUDA_CHECK(cudaSetDevice(device));

        cudaDeviceProp properties;

        CUDA_CHECK(
            cudaGetDeviceProperties(
                &properties, device
            )
        );

        std::cout
            << "GPU: " << properties.name << '\n';

        auto data = load_binary(
            "data/processed/vibration_windows.bin"
        );

        if (data.size() % WINDOW_SIZE != 0)
        {
            throw std::runtime_error(
                "Incomplete vibration window"
            );
        }

        int num_windows =
            static_cast<int>(
                data.size() / WINDOW_SIZE
            );

        size_t input_bytes =
            data.size() * sizeof(float);

        size_t output_bytes =
            num_windows * sizeof(Features);

        std::cout << "Total samples: "
                  << data.size() << '\n';

        std::cout << "Total windows: "
                  << num_windows << '\n';

        std::cout << "CUDA blocks: "
                  << num_windows << '\n';

        std::cout << "Threads per block: "
                  << THREADS << '\n';

        float* d_data = nullptr;

        Features* d_results = nullptr;

        std::vector<Features> results(num_windows);

        // Allocate GPU memory
        CUDA_CHECK(
            cudaMalloc(&d_data, input_bytes)
        );

        CUDA_CHECK(
            cudaMalloc(&d_results, output_bytes)
        );

        CUDA_CHECK(cudaDeviceSynchronize());

        auto total_start =
            std::chrono::steady_clock::now();

        // Transfer input to GPU
        CUDA_CHECK(
            cudaMemcpy(
                d_data,
                data.data(),
                input_bytes,
                cudaMemcpyHostToDevice
            )
        );

        auto upload_end =
            std::chrono::steady_clock::now();

        // Warm-up kernel
        extract_features_gpu
            <<<num_windows, THREADS>>>(
                d_data,
                d_results,
                num_windows
            );

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        // GPU kernel timing
        cudaEvent_t start, stop;

        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        constexpr int REPEATS = 100;

        CUDA_CHECK(cudaEventRecord(start));

        for (int i = 0; i < REPEATS; ++i)
        {
            extract_features_gpu
                <<<num_windows, THREADS>>>(
                    d_data,
                    d_results,
                    num_windows
                );

            CUDA_CHECK(cudaGetLastError());
        }

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float elapsed_ms = 0.0f;

        CUDA_CHECK(
            cudaEventElapsedTime(
                &elapsed_ms,
                start,
                stop
            )
        );

        double average_kernel_ms =
            elapsed_ms / REPEATS;

        auto download_start =
            std::chrono::steady_clock::now();

        // Transfer results back to CPU
        CUDA_CHECK(
            cudaMemcpy(
                results.data(),
                d_results,
                output_bytes,
                cudaMemcpyDeviceToHost
            )
        );

        auto download_end =
            std::chrono::steady_clock::now();

        double upload_ms =
            std::chrono::duration<double, std::milli>(
                upload_end - total_start
            ).count();

        double download_ms =
            std::chrono::duration<double, std::milli>(
                download_end - download_start
            ).count();

        // Export GPU feature results
        std::ofstream output("gpu_features.csv");

        if (!output)
        {
            throw std::runtime_error(
                "Cannot create output CSV"
            );
        }

        output << std::setprecision(12);

        output
            << "window_id,mean,rms,stddev,"
            << "peak,crest_factor,kurtosis,energy\n";

        for (int i = 0; i < num_windows; ++i)
        {
            const Features& f = results[i];

            output
                << i << ","
                << f.mean << ","
                << f.rms << ","
                << f.stddev << ","
                << f.peak << ","
                << f.crest_factor << ","
                << f.kurtosis << ","
                << f.energy << '\n';
        }

        output.close();

        if (!output)
            throw std::runtime_error("CSV write failed");

        const Features& f = results[0];

        std::cout << std::fixed
                  << std::setprecision(6);

        std::cout << "\nFirst window features:\n";

        std::cout << "Mean: " << f.mean << '\n';
        std::cout << "RMS: " << f.rms << '\n';
        std::cout << "Standard deviation: "
                  << f.stddev << '\n';

        std::cout << "Peak: " << f.peak << '\n';
        std::cout << "Crest factor: "
                  << f.crest_factor << '\n';

        std::cout << "Kurtosis: "
                  << f.kurtosis << '\n';

        std::cout << "Energy: "
                  << f.energy << '\n';

        std::cout << "\nPERFORMANCE RESULTS\n";

        std::cout << "Host to Device: "
                  << upload_ms << " ms\n";

        std::cout << "Average GPU kernel: "
                  << average_kernel_ms << " ms\n";

        std::cout << "Device to Host: "
                  << download_ms << " ms\n";

        std::cout << "Estimated processing + transfers: "
                  << upload_ms +
                     average_kernel_ms +
                     download_ms
                  << " ms\n";

        std::cout << "Benchmark repetitions: "
                  << REPEATS << '\n';

        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));

        CUDA_CHECK(cudaFree(d_data));
        CUDA_CHECK(cudaFree(d_results));

        std::cout
            << "\nFeatures saved to gpu_features.csv\n";

        std::cout
            << "GPU PROCESSING COMPLETE\n";

        return 0;
    }

    catch (const std::exception& e)
    {
        std::cerr
            << "Error: " << e.what() << '\n';

        return 1;
    }
}
