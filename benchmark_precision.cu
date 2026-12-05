
#define main original_gpu_main
#include "gpu_engine.cu"
#undef main

#include <algorithm>
#include <numeric>
#include <array>

constexpr int WARMUP = 10;
constexpr int RUNS = 100;


// Single-precision feature extraction kernel
__global__ void extract_features_fp32(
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

    __shared__ float s_sum[THREADS];
    __shared__ float s_sq[THREADS];
    __shared__ float s_peak[THREADS];

    __shared__ float s_var[THREADS];
    __shared__ float s_fourth[THREADS];

    __shared__ float window_mean;

    float local_sum = 0.0f;
    float local_sq = 0.0f;
    float local_peak = 0.0f;

    // First pass
    for (int i = tid;
         i < WINDOW_SIZE;
         i += blockDim.x)
    {
        float x = signal[i];

        local_sum += x;
        local_sq += x * x;

        local_peak = fmaxf(
            local_peak, fabsf(x)
        );
    }

    s_sum[tid] = local_sum;
    s_sq[tid] = local_sq;
    s_peak[tid] = local_peak;

    __syncthreads();

    // Parallel reduction
    for (int stride = blockDim.x / 2;
         stride > 0;
         stride /= 2)
    {
        if (tid < stride)
        {
            s_sum[tid] += s_sum[tid + stride];

            s_sq[tid] += s_sq[tid + stride];

            s_peak[tid] = fmaxf(
                s_peak[tid],
                s_peak[tid + stride]
            );
        }

        __syncthreads();
    }

    if (tid == 0)
    {
        window_mean =
            s_sum[0] / WINDOW_SIZE;
    }

    __syncthreads();

    float local_var = 0.0f;
    float local_fourth = 0.0f;

    // Second pass
    for (int i = tid;
         i < WINDOW_SIZE;
         i += blockDim.x)
    {
        float difference =
            signal[i] - window_mean;

        float squared =
            difference * difference;

        local_var += squared;
        local_fourth += squared * squared;
    }

    s_var[tid] = local_var;
    s_fourth[tid] = local_fourth;

    __syncthreads();

    for (int stride = blockDim.x / 2;
         stride > 0;
         stride /= 2)
    {
        if (tid < stride)
        {
            s_var[tid] +=
                s_var[tid + stride];

            s_fourth[tid] +=
                s_fourth[tid + stride];
        }

        __syncthreads();
    }

    if (tid == 0)
    {
        float mean = window_mean;

        float energy = s_sq[0];

        float rms =
            sqrtf(energy / WINDOW_SIZE);

        float peak = s_peak[0];

        float variance =
            s_var[0] / WINDOW_SIZE;

        float stddev =
            sqrtf(variance);

        float crest_factor =
            rms > 0.0f
            ? peak / rms
            : 0.0f;

        float kurtosis =
            variance > 0.0f
            ? (s_fourth[0] / WINDOW_SIZE) /
              (variance * variance)
            : 0.0f;

        // Keep the same output structure
        // for a fair comparison.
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


// Benchmark statistics
double median(std::vector<double> values)
{
    std::sort(values.begin(), values.end());

    size_t n = values.size();

    return n % 2 == 0
        ? (values[n / 2 - 1] +
           values[n / 2]) / 2.0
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

        float* d_input = nullptr;

        Features* d_fp64 = nullptr;
        Features* d_fp32 = nullptr;

        CUDA_CHECK(cudaMalloc(
            &d_input, input_bytes
        ));

        CUDA_CHECK(cudaMalloc(
            &d_fp64, output_bytes
        ));

        CUDA_CHECK(cudaMalloc(
            &d_fp32, output_bytes
        ));

        CUDA_CHECK(cudaMemcpy(
            d_input,
            data.data(),
            input_bytes,
            cudaMemcpyHostToDevice
        ));

        std::vector<Features>
            fp64_output(windows);

        std::vector<Features>
            fp32_output(windows);

        std::vector<double> fp64_times;
        std::vector<double> fp32_times;

        cudaEvent_t start, stop;

        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        std::cout << std::fixed
                  << std::setprecision(6);

        std::cout
            << "CUDA FP32 VS FP64 BENCHMARK\n";

        std::cout << "Windows: "
                  << windows << '\n';

        std::cout << "Samples: "
                  << data.size() << '\n';

        std::cout << "Warm-up runs: "
                  << WARMUP << '\n';

        std::cout << "Measured runs: "
                  << RUNS << '\n';


        // Time either precision configuration
        auto measure = [&](bool use_fp32)
        {
            CUDA_CHECK(cudaEventRecord(start));

            if (use_fp32)
            {
                extract_features_fp32
                    <<<windows, THREADS>>>(
                        d_input,
                        d_fp32,
                        windows
                    );
            }
            else
            {
                extract_features_gpu
                    <<<windows, THREADS>>>(
                        d_input,
                        d_fp64,
                        windows
                    );
            }

            CUDA_CHECK(cudaGetLastError());

            CUDA_CHECK(cudaEventRecord(stop));

            CUDA_CHECK(cudaEventSynchronize(stop));

            float ms = 0.0f;

            CUDA_CHECK(cudaEventElapsedTime(
                &ms, start, stop
            ));

            return static_cast<double>(ms);
        };


        // Alternate precision configurations
        for (int i = 0; i < WARMUP + RUNS; ++i)
        {
            double a, b;

            if (i % 2 == 0)
            {
                a = measure(false);
                b = measure(true);
            }
            else
            {
                b = measure(true);
                a = measure(false);
            }

            if (i >= WARMUP)
            {
                fp64_times.push_back(a);
                fp32_times.push_back(b);
            }
        }


        // Download feature values
        CUDA_CHECK(cudaMemcpy(
            fp64_output.data(),
            d_fp64,
            output_bytes,
            cudaMemcpyDeviceToHost
        ));

        CUDA_CHECK(cudaMemcpy(
            fp32_output.data(),
            d_fp32,
            output_bytes,
            cudaMemcpyDeviceToHost
        ));


        const char* feature_names[] = {
            "mean",
            "rms",
            "stddev",
            "peak",
            "crest_factor",
            "kurtosis",
            "energy"
        };

        std::array<double, 7> max_abs{};
        std::array<double, 7> max_rel{};

        std::array<bool, 7> feature_pass;

        feature_pass.fill(true);

        constexpr double ATOL = 1e-7;
        constexpr double RTOL = 1e-5;


        // Validate FP32 against FP64
        for (int w = 0; w < windows; ++w)
        {
            auto reference =
                feature_array(fp64_output[w]);

            auto optimized =
                feature_array(fp32_output[w]);

            for (int f = 0; f < 7; ++f)
            {
                double a = reference[f];
                double b = optimized[f];

                double error =
                    std::fabs(a - b);

                double relative =
                    error / std::max(
                        std::fabs(a), 1e-12
                    );

                max_abs[f] =
                    std::max(max_abs[f], error);

                max_rel[f] =
                    std::max(max_rel[f], relative);

                double tolerance =
                    ATOL + RTOL * std::fabs(a);

                if (!std::isfinite(a) ||
                    !std::isfinite(b) ||
                    error > tolerance)
                {
                    feature_pass[f] = false;
                }
            }
        }


        // Print performance results
        double fp64_median =
            median(fp64_times);

        double fp32_median =
            median(fp32_times);

        std::cout << "\nFP64 RESULTS\n";

        std::cout << "Average: "
                  << average(fp64_times)
                  << " ms\n";

        std::cout << "Median:  "
                  << fp64_median
                  << " ms\n";

        std::cout << "\nFP32 RESULTS\n";

        std::cout << "Average: "
                  << average(fp32_times)
                  << " ms\n";

        std::cout << "Median:  "
                  << fp32_median
                  << " ms\n";


        std::cout
            << "\nFEATURE ACCURACY VALIDATION\n";

        bool passed = true;

        for (int f = 0; f < 7; ++f)
        {
            std::cout
                << std::left
                << std::setw(15)
                << feature_names[f]

                << " | Max abs: "
                << std::scientific
                << max_abs[f]

                << " | Max rel: "
                << max_rel[f]

                << " | "
                << (feature_pass[f]
                    ? "PASS" : "FAIL")
                << '\n';

            passed =
                passed && feature_pass[f];
        }

        std::cout << std::fixed;

        std::cout << "\nValidated features: "
                  << windows * 7 << '\n';

        std::cout << "Overall validation: "
                  << (passed ? "PASS" : "FAIL")
                  << '\n';

        std::cout << "\nPERFORMANCE COMPARISON\n";

        std::cout << "FP32 kernel speedup: "
                  << fp64_median / fp32_median
                  << "x\n";

        std::cout << "Latency reduction: "
                  << 100.0 * (
                      1.0 -
                      fp32_median / fp64_median
                  )
                  << "%\n";

        if (!passed)
        {
            std::cout
                << "WARNING: FP32 accuracy "
                << "requirements were not met.\n";
        }


        // Save benchmark measurements
        std::ofstream csv(
            "benchmark_precision_results.csv"
        );

        if (!csv)
            throw std::runtime_error(
                "Cannot create benchmark CSV"
            );

        csv << "iteration,fp64_ms,fp32_ms\n";

        csv << std::setprecision(12);

        for (int i = 0; i < RUNS; ++i)
        {
            csv << i + 1 << ","
                << fp64_times[i] << ","
                << fp32_times[i] << '\n';
        }

        csv.close();


        // Save FP32 feature values
        std::ofstream features(
            "gpu_fp32_features.csv"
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
            const auto& f = fp32_output[w];

            features
                << w << ","
                << f.mean << ","
                << f.rms << ","
                << f.stddev << ","
                << f.peak << ","
                << f.crest_factor << ","
                << f.kurtosis << ","
                << f.energy << '\n';
        }

        features.close();

        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));

        CUDA_CHECK(cudaFree(d_input));
        CUDA_CHECK(cudaFree(d_fp64));
        CUDA_CHECK(cudaFree(d_fp32));

        std::cout
            << "\nSaved benchmark_precision_results.csv\n";

        std::cout
            << "Saved gpu_fp32_features.csv\n";

        return passed ? 0 : 1;
    }

    catch (const std::exception& e)
    {
        std::cerr << "Error: "
                  << e.what() << '\n';

        return 1;
    }
}
