
#define main original_gpu_main
#include "gpu_engine.cu"
#undef main

#include <algorithm>
#include <numeric>
#include <cstring>
#include <array>

using Clock = std::chrono::steady_clock;

constexpr int WARMUP = 10;
constexpr int RUNS = 100;


double elapsed_ms(
    Clock::time_point start,
    Clock::time_point end)
{
    return std::chrono::duration<
        double, std::milli
    >(end - start).count();
}


double median(std::vector<double> values)
{
    std::sort(values.begin(), values.end());

    size_t n = values.size();

    return n % 2 == 0
        ? (values[n / 2 - 1] + values[n / 2]) / 2
        : values[n / 2];
}


double average(
    const std::vector<double>& values)
{
    return std::accumulate(
        values.begin(),
        values.end(),
        0.0
    ) / values.size();
}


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


struct Timing
{
    double upload;
    double kernel;
    double download;
    double total;
};


struct Benchmark
{
    std::vector<double> upload;
    std::vector<double> kernel;
    std::vector<double> download;
    std::vector<double> total;

    void add(const Timing& t)
    {
        upload.push_back(t.upload);
        kernel.push_back(t.kernel);
        download.push_back(t.download);
        total.push_back(t.total);
    }
};


void print_benchmark(
    const std::string& name,
    const Benchmark& b)
{
    std::cout << "\n" << name << '\n';

    std::cout << "Median H2D: "
              << median(b.upload) << " ms\n";

    std::cout << "Median kernel: "
              << median(b.kernel) << " ms\n";

    std::cout << "Median D2H: "
              << median(b.download) << " ms\n";

    std::cout << "Median total: "
              << median(b.total) << " ms\n";

    std::cout << "Average total: "
              << average(b.total) << " ms\n";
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

        // Normal pageable host memory
        std::vector<Features>
            pageable_output(windows);

        // Pinned host memory
        float* pinned_input = nullptr;
        Features* pinned_output = nullptr;

        CUDA_CHECK(cudaMallocHost(
            &pinned_input, input_bytes
        ));

        CUDA_CHECK(cudaMallocHost(
            &pinned_output, output_bytes
        ));

        // Prepare pinned input before benchmarking
        std::memcpy(
            pinned_input,
            data.data(),
            input_bytes
        );

        // Allocate GPU memory
        float* d_input = nullptr;
        Features* d_output = nullptr;

        CUDA_CHECK(cudaMalloc(
            &d_input, input_bytes
        ));

        CUDA_CHECK(cudaMalloc(
            &d_output, output_bytes
        ));

        cudaEvent_t start, stop;

        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        Benchmark pageable;
        Benchmark pinned;

        std::cout << std::fixed
                  << std::setprecision(6);

        std::cout
            << "PINNED MEMORY OPTIMIZATION BENCHMARK\n";

        std::cout << "Windows: "
                  << windows << '\n';

        std::cout << "Samples: "
                  << data.size() << '\n';

        std::cout << "Input memory: "
                  << input_bytes / 1048576.0
                  << " MiB\n";

        std::cout << "Warm-up runs: "
                  << WARMUP << '\n';

        std::cout << "Measured runs: "
                  << RUNS << '\n';

        // Measure individual stages
        auto measure_stages =
            [&](const float* input,
                Features* output)
        {
            Timing t{};

            auto t0 = Clock::now();

            CUDA_CHECK(cudaMemcpy(
                d_input,
                input,
                input_bytes,
                cudaMemcpyHostToDevice
            ));

            CUDA_CHECK(cudaDeviceSynchronize());

            auto t1 = Clock::now();

            t.upload = elapsed_ms(t0, t1);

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

            float kernel_ms = 0.0f;

            CUDA_CHECK(cudaEventElapsedTime(
                &kernel_ms, start, stop
            ));

            t.kernel = kernel_ms;

            auto t2 = Clock::now();

            CUDA_CHECK(cudaMemcpy(
                output,
                d_output,
                output_bytes,
                cudaMemcpyDeviceToHost
            ));

            auto t3 = Clock::now();

            t.download = elapsed_ms(t2, t3);

            return t;
        };

        // Measure complete processing path
        // without extra synchronization between stages
        auto measure_total =
            [&](const float* input,
                Features* output)
        {
            auto t0 = Clock::now();

            CUDA_CHECK(cudaMemcpy(
                d_input,
                input,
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
                output,
                d_output,
                output_bytes,
                cudaMemcpyDeviceToHost
            ));

            auto t1 = Clock::now();

            return elapsed_ms(t0, t1);
        };

        // Alternate benchmark order to reduce
        // thermal and clock-frequency bias
        for (int i = 0; i < WARMUP + RUNS; ++i)
        {
            Timing p{}, q{};

            auto run_pageable = [&]()
            {
                p = measure_stages(
                    data.data(),
                    pageable_output.data()
                );

                p.total = measure_total(
                    data.data(),
                    pageable_output.data()
                );
            };

            auto run_pinned = [&]()
            {
                q = measure_stages(
                    pinned_input,
                    pinned_output
                );

                q.total = measure_total(
                    pinned_input,
                    pinned_output
                );
            };

            if (i % 2 == 0)
            {
                run_pageable();
                run_pinned();
            }
            else
            {
                run_pinned();
                run_pageable();
            }

            if (i >= WARMUP)
            {
                pageable.add(p);
                pinned.add(q);
            }
        }

        // Validate pinned results against
        // the existing pageable GPU implementation
        bool passed = true;
        double max_error = 0.0;

        for (int w = 0; w < windows; ++w)
        {
            auto a =
                feature_array(pageable_output[w]);

            auto b =
                feature_array(pinned_output[w]);

            for (int f = 0; f < 7; ++f)
            {
                double error =
                    std::fabs(a[f] - b[f]);

                max_error =
                    std::max(max_error, error);

                double tolerance =
                    1e-10 + 1e-8 * std::fabs(a[f]);

                if (!std::isfinite(a[f]) ||
                    !std::isfinite(b[f]) ||
                    error > tolerance)
                {
                    passed = false;
                }
            }
        }

        print_benchmark(
            "PAGEABLE MEMORY RESULTS",
            pageable
        );

        print_benchmark(
            "PINNED MEMORY RESULTS",
            pinned
        );

        std::cout << "\nNUMERICAL VALIDATION\n";

        std::cout << "Maximum absolute error: "
                  << std::scientific
                  << max_error << '\n';

        std::cout << "Validated features: "
                  << windows * 7 << '\n';

        std::cout << "Validation: "
                  << (passed ? "PASS" : "FAIL")
                  << '\n';

        std::cout << std::fixed;

        if (passed)
        {
            std::cout
                << "\nOPTIMIZATION RESULTS\n";

            double upload_speedup =
                median(pageable.upload) /
                median(pinned.upload);

            double total_speedup =
                median(pageable.total) /
                median(pinned.total);

            double reduction =
                100.0 * (
                    1.0 -
                    median(pinned.total) /
                    median(pageable.total)
                );

            std::cout << "H2D speedup: "
                      << upload_speedup << "x\n";

            std::cout << "Total speedup: "
                      << total_speedup << "x\n";

            std::cout << "Total latency reduction: "
                      << reduction << "%\n";
        }

        // Save benchmark measurements
        std::ofstream csv(
            "benchmark_pinned_results.csv"
        );

        if (!csv)
            throw std::runtime_error(
                "Cannot create benchmark CSV"
            );

        csv << "iteration,"
            << "pageable_h2d_ms,"
            << "pageable_kernel_ms,"
            << "pageable_d2h_ms,"
            << "pageable_total_ms,"
            << "pinned_h2d_ms,"
            << "pinned_kernel_ms,"
            << "pinned_d2h_ms,"
            << "pinned_total_ms\n";

        csv << std::setprecision(10);

        for (int i = 0; i < RUNS; ++i)
        {
            csv << i + 1 << ","
                << pageable.upload[i] << ","
                << pageable.kernel[i] << ","
                << pageable.download[i] << ","
                << pageable.total[i] << ","
                << pinned.upload[i] << ","
                << pinned.kernel[i] << ","
                << pinned.download[i] << ","
                << pinned.total[i] << '\n';
        }

        csv.close();

        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));

        CUDA_CHECK(cudaFree(d_input));
        CUDA_CHECK(cudaFree(d_output));

        CUDA_CHECK(cudaFreeHost(pinned_input));
        CUDA_CHECK(cudaFreeHost(pinned_output));

        std::cout
            << "\nResults saved to "
            << "benchmark_pinned_results.csv\n";

        return passed ? 0 : 1;
    }

    catch (const std::exception& e)
    {
        std::cerr << "Error: "
                  << e.what() << '\n';

        return 1;
    }
}
