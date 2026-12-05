
#define main original_gpu_main
#include "gpu_engine.cu"
#undef main

#include <algorithm>
#include <numeric>
#include <array>

using Clock = std::chrono::steady_clock;

constexpr int WARMUP = 10;
constexpr int RUNS = 100;


// CPU reference calculation
void cpu_extract(
    const float* data,
    Features* output,
    int windows)
{
    for (int w = 0; w < windows; ++w)
    {
        const float* x =
            data + w * WINDOW_SIZE;

        double sum = 0.0;
        double energy = 0.0;
        double peak = 0.0;

        for (int i = 0; i < WINDOW_SIZE; ++i)
        {
            double v = x[i];

            sum += v;
            energy += v * v;

            peak = std::max(
                peak, std::fabs(v)
            );
        }

        double mean = sum / WINDOW_SIZE;

        double variance = 0.0;
        double fourth = 0.0;

        for (int i = 0; i < WINDOW_SIZE; ++i)
        {
            double d = x[i] - mean;
            double sq = d * d;

            variance += sq;
            fourth += sq * sq;
        }

        variance /= WINDOW_SIZE;
        fourth /= WINDOW_SIZE;

        double rms =
            std::sqrt(energy / WINDOW_SIZE);

        output[w] = {
            mean,
            rms,
            std::sqrt(variance),
            peak,
            rms > 0.0 ? peak / rms : 0.0,
            variance > 0.0
                ? fourth / (variance * variance)
                : 0.0,
            energy
        };
    }
}


// Calculate timing statistics
struct Statistics
{
    double minimum;
    double maximum;
    double average;
    double median;
};


Statistics calculate_stats(
    std::vector<double> times)
{
    std::sort(times.begin(), times.end());

    size_t n = times.size();

    double average = std::accumulate(
        times.begin(), times.end(), 0.0
    ) / n;

    double median =
        n % 2 == 0
        ? (times[n / 2 - 1] + times[n / 2]) / 2
        : times[n / 2];

    return {
        times.front(),
        times.back(),
        average,
        median
    };
}


void print_stats(
    const std::string& name,
    const Statistics& s)
{
    std::cout << "\n" << name << "\n";

    std::cout << "Minimum: "
              << s.minimum << " ms\n";

    std::cout << "Maximum: "
              << s.maximum << " ms\n";

    std::cout << "Average: "
              << s.average << " ms\n";

    std::cout << "Median:  "
              << s.median << " ms\n";
}


// Convert features for validation
std::array<double, 7> feature_array(
    const Features& f)
{
    return {
        f.mean,
        f.rms,
        f.stddev,
        f.peak,
        f.crest_factor,
        f.kurtosis,
        f.energy
    };
}


int main()
{
    try
    {
        CUDA_CHECK(cudaSetDevice(0));

        auto data = load_binary(
            "data/processed/vibration_windows.bin"
        );

        if (data.empty() ||
            data.size() % WINDOW_SIZE != 0)
        {
            throw std::runtime_error(
                "Invalid dataset"
            );
        }

        int windows =
            data.size() / WINDOW_SIZE;

        size_t input_bytes =
            data.size() * sizeof(float);

        size_t output_bytes =
            windows * sizeof(Features);

        std::vector<Features> cpu_output(windows);
        std::vector<Features> gpu_output(windows);

        std::vector<double> cpu_times;
        std::vector<double> kernel_times;
        std::vector<double> total_times;

        float* d_input = nullptr;
        Features* d_output = nullptr;

        CUDA_CHECK(
            cudaMalloc(&d_input, input_bytes)
        );

        CUDA_CHECK(
            cudaMalloc(&d_output, output_bytes)
        );

        cudaEvent_t start, stop;

        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        std::cout << std::fixed
                  << std::setprecision(6);

        std::cout << "STANDARDIZED CUDA BENCHMARK\n";
        std::cout << "Windows: " << windows << '\n';
        std::cout << "Samples: " << data.size() << '\n';
        std::cout << "Warm-up runs: " << WARMUP << '\n';
        std::cout << "Measured runs: " << RUNS << '\n';

        // CPU warm-up
        for (int i = 0; i < WARMUP; ++i)
        {
            cpu_extract(
                data.data(),
                cpu_output.data(),
                windows
            );
        }

        // Prevent unused computation
        volatile double checksum = 0.0;

        // CPU benchmark
        for (int i = 0; i < RUNS; ++i)
        {
            auto t1 = Clock::now();

            cpu_extract(
                data.data(),
                cpu_output.data(),
                windows
            );

            auto t2 = Clock::now();

            double ms =
                std::chrono::duration<
                    double, std::milli
                >(t2 - t1).count();

            cpu_times.push_back(ms);

            for (const auto& f : cpu_output)
            {
                checksum += f.energy
                          + f.mean
                          + f.rms
                          + f.stddev
                          + f.peak
                          + f.crest_factor
                          + f.kurtosis;
            }
        }

        // Upload data once
        CUDA_CHECK(cudaMemcpy(
            d_input,
            data.data(),
            input_bytes,
            cudaMemcpyHostToDevice
        ));

        // GPU warm-up
        for (int i = 0; i < WARMUP; ++i)
        {
            extract_features_gpu
                <<<windows, THREADS>>>(
                    d_input,
                    d_output,
                    windows
                );

            CUDA_CHECK(cudaGetLastError());
        }

        CUDA_CHECK(cudaDeviceSynchronize());

        // GPU kernel-only benchmark
        for (int i = 0; i < RUNS; ++i)
        {
            CUDA_CHECK(cudaEventRecord(start));

            extract_features_gpu
                <<<windows, THREADS>>>(
                    d_input,
                    d_output,
                    windows
                );

            CUDA_CHECK(cudaGetLastError());

            CUDA_CHECK(cudaEventRecord(stop));

            CUDA_CHECK(cudaEventSynchronize(stop));

            float ms = 0.0f;

            CUDA_CHECK(cudaEventElapsedTime(
                &ms, start, stop
            ));

            kernel_times.push_back(ms);
        }

        // GPU transfer-inclusive benchmark
        for (int i = 0; i < WARMUP + RUNS; ++i)
        {
            auto t1 = Clock::now();

            CUDA_CHECK(cudaMemcpy(
                d_input,
                data.data(),
                input_bytes,
                cudaMemcpyHostToDevice
            ));

            extract_features_gpu
                <<<windows, THREADS>>>(
                    d_input,
                    d_output,
                    windows
                );

            CUDA_CHECK(cudaGetLastError());

            CUDA_CHECK(cudaMemcpy(
                gpu_output.data(),
                d_output,
                output_bytes,
                cudaMemcpyDeviceToHost
            ));

            auto t2 = Clock::now();

            double ms =
                std::chrono::duration<
                    double, std::milli
                >(t2 - t1).count();

            if (i >= WARMUP)
                total_times.push_back(ms);
        }

        // Validate benchmark outputs
        double max_error = 0.0;
        bool passed = true;

        for (int w = 0; w < windows; ++w)
        {
            auto cpu = feature_array(cpu_output[w]);
            auto gpu = feature_array(gpu_output[w]);

            for (int f = 0; f < 7; ++f)
            {
                double error =
                    std::fabs(cpu[f] - gpu[f]);

                max_error = std::max(
                    max_error, error
                );

                double tolerance =
                    1e-10 + 1e-8 * std::fabs(cpu[f]);

                if (!std::isfinite(cpu[f]) ||
                    !std::isfinite(gpu[f]) ||
                    error > tolerance)
                {
                    passed = false;
                }
            }
        }

        auto cpu_stats =
            calculate_stats(cpu_times);

        auto kernel_stats =
            calculate_stats(kernel_times);

        auto total_stats =
            calculate_stats(total_times);

        print_stats(
            "CPU BENCHMARK", cpu_stats
        );

        print_stats(
            "GPU KERNEL BENCHMARK", kernel_stats
        );

        print_stats(
            "GPU TRANSFER-INCLUSIVE BENCHMARK",
            total_stats
        );

        std::cout << "\nNUMERICAL VALIDATION\n";

        std::cout << "Maximum absolute error: "
                  << std::scientific
                  << max_error << '\n';

        std::cout << "Validation: "
                  << (passed ? "PASS" : "FAIL")
                  << '\n';

        std::cout << std::fixed;

        if (passed)
        {
            std::cout << "\nSPEEDUP RESULTS\n";

            std::cout << "Kernel-only speedup: "
                      << cpu_stats.median /
                         kernel_stats.median
                      << "x\n";

            std::cout << "Transfer-inclusive speedup: "
                      << cpu_stats.median /
                         total_stats.median
                      << "x\n";
        }

        // Save individual benchmark measurements
        std::ofstream csv("benchmark_results.csv");

        if (!csv)
            throw std::runtime_error(
                "Cannot create benchmark CSV"
            );

        csv << "iteration,cpu_ms,"
            << "gpu_kernel_ms,gpu_total_ms\n";

        csv << std::setprecision(10);

        for (int i = 0; i < RUNS; ++i)
        {
            csv << i + 1 << ","
                << cpu_times[i] << ","
                << kernel_times[i] << ","
                << total_times[i] << '\n';
        }

        csv.close();

        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));

        CUDA_CHECK(cudaFree(d_input));
        CUDA_CHECK(cudaFree(d_output));

        std::cout
            << "\nResults saved to benchmark_results.csv\n";

        return passed ? 0 : 1;
    }

    catch (const std::exception& e)
    {
        std::cerr << "Error: "
                  << e.what() << '\n';

        return 1;
    }
}
