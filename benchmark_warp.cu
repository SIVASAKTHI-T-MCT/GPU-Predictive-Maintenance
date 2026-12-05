
#define main original_gpu_main
#include "gpu_engine.cu"
#undef main

#include "fp32_kernel.cuh"

#include <algorithm>
#include <numeric>
#include <array>

constexpr int WARP_SIZE = 32;
constexpr int WARPS = THREADS / WARP_SIZE;

constexpr int WARMUP = 10;
constexpr int RUNS = 100;

static_assert(THREADS == 256);


// Warp-level sum reduction
__device__ __forceinline__
float warp_sum(float value)
{
    for (int offset = 16;
         offset > 0;
         offset /= 2)
    {
        value += __shfl_down_sync(
            0xffffffff, value, offset
        );
    }

    return value;
}


// Warp-level maximum reduction
__device__ __forceinline__
float warp_max(float value)
{
    for (int offset = 16;
         offset > 0;
         offset /= 2)
    {
        value = fmaxf(
            value,
            __shfl_down_sync(
                0xffffffff, value, offset
            )
        );
    }

    return value;
}


// Optimized FP32 CUDA kernel
__global__ void extract_features_warp(
    const float* data,
    Features* results,
    int num_windows)
{
    int window_id = blockIdx.x;
    int tid = threadIdx.x;

    if (window_id >= num_windows)
        return;

    int lane = tid % WARP_SIZE;
    int warp_id = tid / WARP_SIZE;

    const float* signal =
        data + window_id * WINDOW_SIZE;

    // One shared-memory value per warp
    __shared__ float s_sum[WARPS];
    __shared__ float s_sq[WARPS];
    __shared__ float s_peak[WARPS];
    __shared__ float s_var[WARPS];
    __shared__ float s_fourth[WARPS];

    __shared__ float window_mean;
    __shared__ float window_energy;
    __shared__ float window_peak;

    float sum = 0.0f;
    float energy = 0.0f;
    float peak = 0.0f;

    // First pass: individual thread calculations
    for (int i = tid;
         i < WINDOW_SIZE;
         i += blockDim.x)
    {
        float x = signal[i];

        sum += x;
        energy += x * x;
        peak = fmaxf(peak, fabsf(x));
    }

    // Reduce inside each warp
    sum = warp_sum(sum);
    energy = warp_sum(energy);
    peak = warp_max(peak);

    // Warp leader stores its partial result
    if (lane == 0)
    {
        s_sum[warp_id] = sum;
        s_sq[warp_id] = energy;
        s_peak[warp_id] = peak;
    }

    __syncthreads();

    // First warp reduces all warp results
    if (warp_id == 0)
    {
        float a = lane < WARPS
            ? s_sum[lane] : 0.0f;

        float b = lane < WARPS
            ? s_sq[lane] : 0.0f;

        float c = lane < WARPS
            ? s_peak[lane] : 0.0f;

        a = warp_sum(a);
        b = warp_sum(b);
        c = warp_max(c);

        if (lane == 0)
        {
            window_mean = a / WINDOW_SIZE;
            window_energy = b;
            window_peak = c;
        }
    }

    __syncthreads();

    // Second pass: centered moments
    float variance = 0.0f;
    float fourth = 0.0f;

    for (int i = tid;
         i < WINDOW_SIZE;
         i += blockDim.x)
    {
        float d = signal[i] - window_mean;
        float squared = d * d;

        variance += squared;
        fourth += squared * squared;
    }

    variance = warp_sum(variance);
    fourth = warp_sum(fourth);

    if (lane == 0)
    {
        s_var[warp_id] = variance;
        s_fourth[warp_id] = fourth;
    }

    __syncthreads();

    // Final reduction and feature calculation
    if (warp_id == 0)
    {
        float v = lane < WARPS
            ? s_var[lane] : 0.0f;

        float m4 = lane < WARPS
            ? s_fourth[lane] : 0.0f;

        v = warp_sum(v);
        m4 = warp_sum(m4);

        if (lane == 0)
        {
            v /= WINDOW_SIZE;
            m4 /= WINDOW_SIZE;

            float rms = sqrtf(
                window_energy / WINDOW_SIZE
            );

            float stddev = sqrtf(v);

            float crest = rms > 0.0f
                ? window_peak / rms
                : 0.0f;

            float kurtosis = v > 0.0f
                ? m4 / (v * v)
                : 0.0f;

            results[window_id] = {
                window_mean,
                rms,
                stddev,
                window_peak,
                crest,
                kurtosis,
                window_energy
            };
        }
    }
}


double median(std::vector<double> values)
{
    std::sort(values.begin(), values.end());

    size_t n = values.size();

    return n % 2 == 0
        ? (values[n / 2 - 1] +
           values[n / 2]) / 2.0
        : values[n / 2];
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

        Features* d_reference = nullptr;
        Features* d_baseline = nullptr;
        Features* d_optimized = nullptr;

        CUDA_CHECK(cudaMalloc(
            &d_input, input_bytes
        ));

        CUDA_CHECK(cudaMalloc(
            &d_reference, output_bytes
        ));

        CUDA_CHECK(cudaMalloc(
            &d_baseline, output_bytes
        ));

        CUDA_CHECK(cudaMalloc(
            &d_optimized, output_bytes
        ));

        CUDA_CHECK(cudaMemcpy(
            d_input,
            data.data(),
            input_bytes,
            cudaMemcpyHostToDevice
        ));

        std::vector<Features>
            reference(windows);

        std::vector<Features>
            baseline(windows);

        std::vector<Features>
            optimized(windows);

        std::vector<double> baseline_times;
        std::vector<double> optimized_times;

        cudaEvent_t start, stop;

        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        // Generate validated FP64 reference
        extract_features_gpu
            <<<windows, THREADS>>>(
                d_input,
                d_reference,
                windows
            );

        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpy(
            reference.data(),
            d_reference,
            output_bytes,
            cudaMemcpyDeviceToHost
        ));

        // Measure kernel execution
        auto measure = [&](bool use_warp)
        {
            CUDA_CHECK(cudaEventRecord(start));

            if (use_warp)
            {
                extract_features_warp
                    <<<windows, THREADS>>>(
                        d_input,
                        d_optimized,
                        windows
                    );
            }
            else
            {
                extract_features_fp32
                    <<<windows, THREADS>>>(
                        d_input,
                        d_baseline,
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

        // Alternate benchmark order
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
                baseline_times.push_back(a);
                optimized_times.push_back(b);
            }
        }

        CUDA_CHECK(cudaMemcpy(
            baseline.data(),
            d_baseline,
            output_bytes,
            cudaMemcpyDeviceToHost
        ));

        CUDA_CHECK(cudaMemcpy(
            optimized.data(),
            d_optimized,
            output_bytes,
            cudaMemcpyDeviceToHost
        ));

        // Validate both FP32 kernels against FP64
        constexpr double ATOL = 1e-7;
        constexpr double RTOL = 1e-5;

        const char* names[] = {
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

        for (int w = 0; w < windows; ++w)
        {
            auto a = feature_array(reference[w]);
            auto b = feature_array(baseline[w]);
            auto c = feature_array(optimized[w]);

            for (int f = 0; f < 7; ++f)
            {
                double error =
                    std::fabs(a[f] - c[f]);

                double baseline_error =
                    std::fabs(a[f] - b[f]);

                double relative =
                    error / std::max(
                        std::fabs(a[f]), 1e-12
                    );

                max_abs[f] = std::max(
                    max_abs[f], error
                );

                max_rel[f] = std::max(
                    max_rel[f], relative
                );

                double tolerance =
                    ATOL + RTOL * std::fabs(a[f]);

                if (!std::isfinite(a[f]) ||
                    !std::isfinite(b[f]) ||
                    !std::isfinite(c[f]) ||
                    error > tolerance ||
                    baseline_error > tolerance)
                {
                    feature_pass[f] = false;
                }
            }
        }

        double baseline_ms =
            median(baseline_times);

        double optimized_ms =
            median(optimized_times);

        std::cout << std::fixed
                  << std::setprecision(6);

        std::cout
            << "CUDA WARP REDUCTION BENCHMARK\n";

        std::cout << "Windows: "
                  << windows << '\n';

        std::cout << "Samples: "
                  << data.size() << '\n';

        std::cout << "Threads per block: "
                  << THREADS << '\n';

        std::cout << "Warps per block: "
                  << WARPS << '\n';

        std::cout << "Measured runs: "
                  << RUNS << '\n';

        std::cout << "\nPERFORMANCE RESULTS\n";

        std::cout << "Original FP32 median: "
                  << baseline_ms << " ms\n";

        std::cout << "Warp FP32 median: "
                  << optimized_ms << " ms\n";

        std::cout << "Speedup: "
                  << baseline_ms / optimized_ms
                  << "x\n";

        std::cout << "Latency reduction: "
                  << 100.0 * (
                      1.0 -
                      optimized_ms / baseline_ms
                  )
                  << "%\n";

        std::cout
            << "\nNUMERICAL VALIDATION VS FP64\n";

        bool passed = true;

        for (int f = 0; f < 7; ++f)
        {
            std::cout
                << std::left
                << std::setw(15)
                << names[f]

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

        std::cout << "\nValidated features: "
                  << windows * 7 << '\n';

        std::cout << "Overall validation: "
                  << (passed ? "PASS" : "FAIL")
                  << '\n';

        // Export timing data
        std::ofstream csv(
            "benchmark_warp_results.csv"
        );

        if (!csv)
            throw std::runtime_error(
                "Cannot create benchmark CSV"
            );

        csv << "iteration,fp32_ms,warp_ms\n";
        csv << std::setprecision(12);

        for (int i = 0; i < RUNS; ++i)
        {
            csv << i + 1 << ","
                << baseline_times[i] << ","
                << optimized_times[i] << '\n';
        }

        csv.close();

        // Export optimized features
        std::ofstream features(
            "gpu_warp_features.csv"
        );

        if (!features)
            throw std::runtime_error(
                "Cannot create feature CSV"
            );

        features
            << "window_id,mean,rms,stddev,peak,"
            << "crest_factor,kurtosis,energy\n";

        features << std::setprecision(12);

        for (int w = 0; w < windows; ++w)
        {
            auto f = feature_array(optimized[w]);

            features << w;

            for (double value : f)
                features << "," << value;

            features << '\n';
        }

        features.close();

        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));

        CUDA_CHECK(cudaFree(d_input));
        CUDA_CHECK(cudaFree(d_reference));
        CUDA_CHECK(cudaFree(d_baseline));
        CUDA_CHECK(cudaFree(d_optimized));

        std::cout
            << "\nSaved benchmark_warp_results.csv\n";

        std::cout
            << "Saved gpu_warp_features.csv\n";

        return passed ? 0 : 1;
    }
    catch (const std::exception& e)
    {
        std::cerr << "Error: "
                  << e.what() << '\n';

        return 1;
    }
}
