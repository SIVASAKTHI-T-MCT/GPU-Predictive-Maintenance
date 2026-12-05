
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

double median(std::vector<double> values)
{
    std::sort(values.begin(), values.end());

    size_t n = values.size();

    return n % 2 == 0
        ? (values[n / 2 - 1] + values[n / 2]) / 2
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

struct BenchmarkResult
{
    int stream_count;

    std::vector<cudaStream_t> streams;
    std::vector<double> times;

    Features* output = nullptr;

    double max_error = 0.0;
    bool passed = false;
};

int main()
{
    try
    {
        CUDA_CHECK(cudaSetDevice(0));

        cudaDeviceProp properties;

        CUDA_CHECK(cudaGetDeviceProperties(
            &properties, 0
        ));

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

        float* pinned_input = nullptr;
        float* d_input = nullptr;

        Features* d_output = nullptr;

        CUDA_CHECK(cudaMallocHost(
            &pinned_input, input_bytes
        ));

        std::memcpy(
            pinned_input,
            data.data(),
            input_bytes
        );

        CUDA_CHECK(cudaMalloc(
            &d_input, input_bytes
        ));

        CUDA_CHECK(cudaMalloc(
            &d_output, output_bytes
        ));

        std::vector<int> configurations = {
            1, 2, 4, 8, 16
        };

        std::vector<BenchmarkResult> results;

        // Allocate resources before benchmarking
        for (int count : configurations)
        {
            if (count > windows)
                continue;

            BenchmarkResult result;

            result.stream_count = count;

            result.streams.resize(count);

            result.times.reserve(RUNS);

            CUDA_CHECK(cudaMallocHost(
                &result.output, output_bytes
            ));

            for (auto& stream : result.streams)
            {
                CUDA_CHECK(
                    cudaStreamCreateWithFlags(
                        &stream,
                        cudaStreamNonBlocking
                    )
                );
            }

            results.push_back(std::move(result));
        }

        std::cout << std::fixed
                  << std::setprecision(6);

        std::cout
            << "CUDA MULTI-STREAM BENCHMARK\n";

        std::cout << "GPU: "
                  << properties.name << '\n';

        std::cout << "Async copy engines: "
                  << properties.asyncEngineCount
                  << '\n';

        std::cout << "Concurrent kernels: "
                  << properties.concurrentKernels
                  << '\n';

        std::cout << "Total windows: "
                  << windows << '\n';

        std::cout << "Total samples: "
                  << data.size() << '\n';

        std::cout << "Warm-up runs: "
                  << WARMUP << '\n';

        std::cout << "Measured runs: "
                  << RUNS << '\n';


        // Process complete dataset using
        // the selected number of CUDA streams
        auto execute =
            [&](BenchmarkResult& result)
        {
            int count = result.stream_count;

            auto begin = Clock::now();

            for (int s = 0; s < count; ++s)
            {
                // Divide windows between streams
                int first =
                    windows * s / count;

                int last =
                    windows * (s + 1) / count;

                int chunk_windows =
                    last - first;

                size_t sample_offset =
                    static_cast<size_t>(first)
                    * WINDOW_SIZE;

                size_t chunk_input_bytes =
                    static_cast<size_t>(chunk_windows)
                    * WINDOW_SIZE
                    * sizeof(float);

                size_t chunk_output_bytes =
                    chunk_windows * sizeof(Features);

                cudaStream_t stream =
                    result.streams[s];


                // Asynchronous host-to-device copy
                CUDA_CHECK(cudaMemcpyAsync(
                    d_input + sample_offset,
                    pinned_input + sample_offset,
                    chunk_input_bytes,
                    cudaMemcpyHostToDevice,
                    stream
                ));


                // Launch existing CUDA kernel
                // on this specific stream
                extract_features_gpu
                    <<<chunk_windows,
                       THREADS,
                       0,
                       stream>>>(
                        d_input + sample_offset,
                        d_output + first,
                        chunk_windows
                    );

                CUDA_CHECK(cudaGetLastError());


                // Asynchronous device-to-host copy
                CUDA_CHECK(cudaMemcpyAsync(
                    result.output + first,
                    d_output + first,
                    chunk_output_bytes,
                    cudaMemcpyDeviceToHost,
                    stream
                ));
            }

            // Wait until every stream completes
            for (auto stream : result.streams)
            {
                CUDA_CHECK(
                    cudaStreamSynchronize(stream)
                );
            }

            auto end = Clock::now();

            return std::chrono::duration<
                double, std::milli
            >(end - begin).count();
        };


        // Rotate test order to reduce
        // clock-frequency and thermal bias
        for (int i = 0; i < WARMUP + RUNS; ++i)
        {
            for (size_t j = 0;
                 j < results.size();
                 ++j)
            {
                size_t index =
                    (i + j) % results.size();

                double ms =
                    execute(results[index]);

                if (i >= WARMUP)
                {
                    results[index].times
                        .push_back(ms);
                }
            }
        }


        // One-stream GPU reference
        const Features* reference =
            results.front().output;

        bool all_passed = true;

        // Validate every stream configuration
        for (auto& result : results)
        {
            result.passed = true;
            result.max_error = 0.0;

            for (int w = 0; w < windows; ++w)
            {
                auto a =
                    feature_array(reference[w]);

                auto b =
                    feature_array(result.output[w]);

                for (int f = 0; f < 7; ++f)
                {
                    double error =
                        std::fabs(a[f] - b[f]);

                    result.max_error =
                        std::max(
                            result.max_error,
                            error
                        );

                    double tolerance =
                        1e-10 +
                        1e-8 * std::fabs(a[f]);

                    if (!std::isfinite(a[f]) ||
                        !std::isfinite(b[f]) ||
                        error > tolerance)
                    {
                        result.passed = false;
                    }
                }
            }

            all_passed =
                all_passed && result.passed;
        }


        double baseline =
            median(results.front().times);

        int best_streams = 0;
        double best_time = 0.0;

        std::cout
            << "\nSTREAM BENCHMARK RESULTS\n";

        std::cout
            << std::string(65, '=') << '\n';

        for (const auto& result : results)
        {
            double med = median(result.times);

            double avg = average(result.times);

            double minimum = *std::min_element(
                result.times.begin(),
                result.times.end()
            );

            double maximum = *std::max_element(
                result.times.begin(),
                result.times.end()
            );

            std::cout << "\nStreams: "
                      << result.stream_count
                      << '\n';

            std::cout << "Minimum: "
                      << minimum << " ms\n";

            std::cout << "Maximum: "
                      << maximum << " ms\n";

            std::cout << "Average: "
                      << avg << " ms\n";

            std::cout << "Median:  "
                      << med << " ms\n";

            std::cout << "Speedup: "
                      << baseline / med
                      << "x\n";

            std::cout << "Maximum error: "
                      << std::scientific
                      << result.max_error
                      << '\n';

            std::cout << std::fixed;

            std::cout << "Validation: "
                      << (result.passed
                          ? "PASS" : "FAIL")
                      << '\n';

            if (result.passed &&
                (best_streams == 0 ||
                 med < best_time))
            {
                best_time = med;

                best_streams =
                    result.stream_count;
            }
        }

        std::cout
            << "\nBEST CONFIGURATION\n";

        std::cout
            << std::string(65, '=') << '\n';

        if (best_streams > 0)
        {
            std::cout << "Optimal streams: "
                      << best_streams << '\n';

            std::cout << "Median latency: "
                      << best_time << " ms\n";

            std::cout << "Speedup over one stream: "
                      << baseline / best_time
                      << "x\n";

            std::cout << "Latency reduction: "
                      << 100.0 *
                         (1.0 - best_time / baseline)
                      << "%\n";
        }

        std::cout << "Overall validation: "
                  << (all_passed ? "PASS" : "FAIL")
                  << '\n';


        // Save individual measurements
        std::ofstream csv(
            "benchmark_streams_results.csv"
        );

        if (!csv)
            throw std::runtime_error(
                "Cannot create benchmark CSV"
            );

        csv << "iteration,streams,latency_ms\n";

        csv << std::setprecision(10);

        for (const auto& result : results)
        {
            for (int i = 0; i < RUNS; ++i)
            {
                csv << i + 1 << ","
                    << result.stream_count << ","
                    << result.times[i] << '\n';
            }
        }

        csv.close();


        // Release allocated resources
        for (auto& result : results)
        {
            for (auto stream : result.streams)
            {
                CUDA_CHECK(
                    cudaStreamDestroy(stream)
                );
            }

            CUDA_CHECK(
                cudaFreeHost(result.output)
            );
        }

        CUDA_CHECK(cudaFree(d_input));
        CUDA_CHECK(cudaFree(d_output));

        CUDA_CHECK(cudaFreeHost(pinned_input));

        std::cout
            << "\nResults saved to "
            << "benchmark_streams_results.csv\n";

        return all_passed ? 0 : 1;
    }

    catch (const std::exception& e)
    {
        std::cerr
            << "Error: " << e.what() << '\n';

        return 1;
    }
}
