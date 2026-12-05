
#define main original_gpu_main
#include "gpu_engine.cu"
#undef main

#include "warp_kernel.cuh"

#include <algorithm>
#include <numeric>
#include <array>
#include <cstring>

using Clock = std::chrono::steady_clock;

constexpr int WARMUP = 10;
constexpr int RUNS = 100;

constexpr double ATOL = 1e-7;
constexpr double RTOL = 1e-5;


struct Result
{
    int count = 0;

    std::vector<cudaStream_t> streams;
    std::vector<double> times;

    Features* output = nullptr;

    double max_error = 0.0;
    bool passed = false;
};


double median(std::vector<double> values)
{
    std::sort(values.begin(), values.end());

    size_t n = values.size();

    return n % 2 == 0
        ? (values[n / 2 - 1] +
           values[n / 2]) / 2.0
        : values[n / 2];
}


double average(const std::vector<double>& values)
{
    return std::accumulate(
        values.begin(), values.end(), 0.0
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


int main()
{
    try
    {
        CUDA_CHECK(cudaSetDevice(0));

        cudaDeviceProp prop;

        CUDA_CHECK(cudaGetDeviceProperties(
            &prop, 0
        ));

        auto data = load_binary(
            "data/processed/vibration_windows.bin"
        );

        if (data.empty() ||
            data.size() % WINDOW_SIZE != 0)
        {
            throw std::runtime_error(
                "Invalid vibration dataset"
            );
        }

        int windows =
            data.size() / WINDOW_SIZE;

        size_t input_bytes =
            data.size() * sizeof(float);

        size_t output_bytes =
            windows * sizeof(Features);


        // Allocate reusable pinned memory
        float* pinned_input = nullptr;

        CUDA_CHECK(cudaMallocHost(
            &pinned_input,
            input_bytes
        ));

        std::memcpy(
            pinned_input,
            data.data(),
            input_bytes
        );


        // Allocate GPU buffers
        float* d_input = nullptr;
        Features* d_output = nullptr;

        CUDA_CHECK(cudaMalloc(
            &d_input, input_bytes
        ));

        CUDA_CHECK(cudaMalloc(
            &d_output, output_bytes
        ));


        // Generate FP64 reference values
        std::vector<Features> reference(windows);

        CUDA_CHECK(cudaMemcpy(
            d_input,
            pinned_input,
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
            reference.data(),
            d_output,
            output_bytes,
            cudaMemcpyDeviceToHost
        ));


        // Create stream configurations
        std::vector<int> configs = {
            1, 2, 4, 8, 16
        };

        std::vector<Result> results;

        for (int count : configs)
        {
            if (count > windows)
                continue;

            Result r;

            r.count = count;

            r.streams.resize(count);

            r.times.reserve(RUNS);

            CUDA_CHECK(cudaMallocHost(
                &r.output,
                output_bytes
            ));

            for (auto& stream : r.streams)
            {
                CUDA_CHECK(
                    cudaStreamCreateWithFlags(
                        &stream,
                        cudaStreamNonBlocking
                    )
                );
            }

            results.push_back(std::move(r));
        }


        // Complete optimized pipeline
        auto execute = [&](Result& r)
        {
            auto start = Clock::now();

            for (int s = 0; s < r.count; ++s)
            {
                int first =
                    windows * s / r.count;

                int last =
                    windows * (s + 1) / r.count;

                int chunk_windows =
                    last - first;

                size_t offset =
                    static_cast<size_t>(first)
                    * WINDOW_SIZE;

                size_t chunk_bytes =
                    static_cast<size_t>(
                        chunk_windows
                    )
                    * WINDOW_SIZE
                    * sizeof(float);

                cudaStream_t stream =
                    r.streams[s];


                // Asynchronous input transfer
                CUDA_CHECK(cudaMemcpyAsync(
                    d_input + offset,
                    pinned_input + offset,
                    chunk_bytes,
                    cudaMemcpyHostToDevice,
                    stream
                ));


                // Optimized FP32 warp kernel
                extract_features_warp
                    <<<chunk_windows,
                       THREADS,
                       0,
                       stream>>>(
                        d_input + offset,
                        d_output + first,
                        chunk_windows
                    );

                CUDA_CHECK(cudaGetLastError());


                // Asynchronous output transfer
                CUDA_CHECK(cudaMemcpyAsync(
                    r.output + first,
                    d_output + first,
                    chunk_windows * sizeof(Features),
                    cudaMemcpyDeviceToHost,
                    stream
                ));
            }


            // Synchronize all streams
            for (auto stream : r.streams)
            {
                CUDA_CHECK(
                    cudaStreamSynchronize(stream)
                );
            }

            auto stop = Clock::now();

            return std::chrono::duration<
                double, std::milli
            >(stop - start).count();
        };


        // Original FP64 + pageable memory
        // transfer-inclusive baseline
        std::vector<Features>
            baseline_output(windows);

        std::vector<double> baseline_times;

        auto run_baseline = [&]()
        {
            auto start = Clock::now();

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
                baseline_output.data(),
                d_output,
                output_bytes,
                cudaMemcpyDeviceToHost
            ));

            auto stop = Clock::now();

            return std::chrono::duration<
                double, std::milli
            >(stop - start).count();
        };


        std::cout << std::fixed
                  << std::setprecision(6);

        std::cout
            << "COMBINED CUDA OPTIMIZATION BENCHMARK\n";

        std::cout << "GPU: "
                  << prop.name << '\n';

        std::cout << "Windows: "
                  << windows << '\n';

        std::cout << "Samples: "
                  << data.size() << '\n';

        std::cout << "Warm-up runs: "
                  << WARMUP << '\n';

        std::cout << "Measured runs: "
                  << RUNS << '\n';


        // Rotate benchmark order
        size_t configurations =
            results.size() + 1;

        for (int i = 0; i < WARMUP + RUNS; ++i)
        {
            for (size_t j = 0;
                 j < configurations;
                 ++j)
            {
                size_t index =
                    (i + j) % configurations;

                if (index == 0)
                {
                    double ms = run_baseline();

                    if (i >= WARMUP)
                        baseline_times.push_back(ms);
                }
                else
                {
                    auto& r = results[index - 1];

                    double ms = execute(r);

                    if (i >= WARMUP)
                        r.times.push_back(ms);
                }
            }
        }


        // Validate all optimized configurations
        bool all_passed = true;

        for (auto& r : results)
        {
            r.passed = true;

            for (int w = 0; w < windows; ++w)
            {
                auto ref =
                    feature_array(reference[w]);

                auto out =
                    feature_array(r.output[w]);

                for (int f = 0; f < 7; ++f)
                {
                    double error =
                        std::fabs(ref[f] - out[f]);

                    r.max_error =
                        std::max(r.max_error, error);

                    double tolerance =
                        ATOL + RTOL * std::fabs(ref[f]);

                    if (!std::isfinite(ref[f]) ||
                        !std::isfinite(out[f]) ||
                        error > tolerance)
                    {
                        r.passed = false;
                    }
                }
            }

            all_passed =
                all_passed && r.passed;
        }


        // Compare all results
        double baseline_ms =
            median(baseline_times);

        int best_index = -1;
        double best_ms = 0.0;

        std::cout
            << "\nORIGINAL FP64 GPU BASELINE\n";

        std::cout << "Median: "
                  << baseline_ms << " ms\n";


        for (size_t i = 0;
             i < results.size();
             ++i)
        {
            const auto& r = results[i];

            double ms = median(r.times);

            std::cout
                << "\nOPTIMIZED CONFIGURATION\n";

            std::cout << "Streams: "
                      << r.count << '\n';

            std::cout << "Median: "
                      << ms << " ms\n";

            std::cout << "Average: "
                      << average(r.times)
                      << " ms\n";

            std::cout << "Speedup vs FP64: "
                      << baseline_ms / ms
                      << "x\n";

            std::cout << "Max absolute error: "
                      << std::scientific
                      << r.max_error << '\n';

            std::cout << std::fixed;

            std::cout << "Validation: "
                      << (r.passed
                          ? "PASS" : "FAIL")
                      << '\n';

            if (r.passed &&
                (best_index < 0 || ms < best_ms))
            {
                best_index = static_cast<int>(i);

                best_ms = ms;
            }
        }


        // Export benchmark measurements
        std::ofstream csv(
            "optimized_benchmark_results.csv"
        );

        if (!csv)
            throw std::runtime_error(
                "Cannot create benchmark CSV"
            );

        csv << "iteration,configuration,"
            << "streams,latency_ms\n";

        csv << std::setprecision(12);

        for (int i = 0; i < RUNS; ++i)
        {
            csv << i + 1
                << ",fp64_pageable,1,"
                << baseline_times[i]
                << '\n';
        }

        for (const auto& r : results)
        {
            for (int i = 0; i < RUNS; ++i)
            {
                csv << i + 1
                    << ",fp32_warp_pinned,"
                    << r.count << ","
                    << r.times[i] << '\n';
            }
        }

        csv.close();


        // Save fastest validated configuration
        if (best_index >= 0)
        {
            const auto& best =
                results[best_index];

            std::cout
                << "\nBEST OPTIMIZED CONFIGURATION\n";

            std::cout << "Streams: "
                      << best.count << '\n';

            std::cout << "Median latency: "
                      << best_ms << " ms\n";

            std::cout << "Speedup vs original GPU: "
                      << baseline_ms / best_ms
                      << "x\n";

            std::cout << "Latency reduction: "
                      << 100.0 * (
                          1.0 - best_ms / baseline_ms
                      )
                      << "%\n";

            std::cout << "Sample throughput: "
                      << data.size() /
                         (best_ms / 1000.0) /
                         1e9
                      << " billion samples/s\n";


            std::ofstream features(
                "gpu_optimized_features.csv"
            );

            if (!features)
                throw std::runtime_error(
                    "Cannot create feature CSV"
                );

            features
                << "window_id,mean,rms,stddev,"
                << "peak,crest_factor,kurtosis,energy\n";

            features << std::setprecision(12);

            for (int w = 0; w < windows; ++w)
            {
                auto f =
                    feature_array(best.output[w]);

                features << w;

                for (double value : f)
                    features << "," << value;

                features << '\n';
            }

            features.close();
        }


        std::cout << "\nOverall validation: "
                  << (all_passed ? "PASS" : "FAIL")
                  << '\n';


        // Release resources
        for (auto& r : results)
        {
            for (auto stream : r.streams)
            {
                CUDA_CHECK(
                    cudaStreamDestroy(stream)
                );
            }

            CUDA_CHECK(cudaFreeHost(r.output));
        }

        CUDA_CHECK(cudaFree(d_input));
        CUDA_CHECK(cudaFree(d_output));

        CUDA_CHECK(cudaFreeHost(pinned_input));

        std::cout
            << "\nOPTIMIZED ENGINE COMPLETE\n";

        return all_passed ? 0 : 1;
    }
    catch (const std::exception& e)
    {
        std::cerr << "Error: "
                  << e.what() << '\n';

        return 1;
    }
}
