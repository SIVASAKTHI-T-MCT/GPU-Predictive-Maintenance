
#include <cuda_runtime.h>

#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <chrono>
#include <iomanip>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

constexpr int FEATURES = 33;
constexpr int CLASSES = 4;
constexpr int BLOCK_SIZE = 128;

constexpr int WARMUP = 10;
constexpr int RUNS = 100;

using Clock = std::chrono::steady_clock;

#define CUDA_CHECK(call)                              \
do {                                                  \
    cudaError_t error = (call);                       \
    if (error != cudaSuccess) {                       \
        std::cerr << cudaGetErrorString(error)        \
                  << " at line " << __LINE__ << '\n'; \
        std::exit(EXIT_FAILURE);                      \
    }                                                 \
} while (0)


// ======================================
// CONSTANT GPU MEMORY
// ======================================

__constant__ float c_weights[CLASSES * FEATURES];
__constant__ float c_bias[CLASSES];
__constant__ int32_t c_classes[CLASSES];


// ======================================
// BINARY FILE LOADER
// ======================================

template <typename T>
std::vector<T> load_binary(
    const std::string& path)
{
    std::ifstream file(
        path,
        std::ios::binary | std::ios::ate
    );

    if (!file)
        throw std::runtime_error(
            "Cannot open " + path
        );

    auto bytes = file.tellg();

    if (bytes <= 0 ||
        bytes % sizeof(T) != 0)
    {
        throw std::runtime_error(
            "Invalid binary file: " + path
        );
    }

    std::vector<T> data(
        bytes / sizeof(T)
    );

    file.seekg(0);

    file.read(
        reinterpret_cast<char*>(data.data()),
        bytes
    );

    if (!file)
        throw std::runtime_error(
            "Read failed: " + path
        );

    return data;
}


// ======================================
// CUDA INFERENCE KERNEL
// ======================================

__global__ void predict_gpu(
    const float* input,
    float* probabilities,
    int32_t* predictions,
    int windows)
{
    int index =
        blockIdx.x * blockDim.x
        + threadIdx.x;

    if (index >= windows)
        return;

    const float* x =
        input + index * FEATURES;

    float logits[CLASSES];

    // Linear classifier
    for (int c = 0; c < CLASSES; ++c)
    {
        float value = c_bias[c];

        for (int f = 0; f < FEATURES; ++f)
        {
            value = fmaf(
                c_weights[c * FEATURES + f],
                x[f],
                value
            );
        }

        logits[c] = value;
    }

    // Argmax and maximum logit
    int best = 0;

    for (int c = 1; c < CLASSES; ++c)
    {
        if (logits[c] > logits[best])
            best = c;
    }

    float maximum = logits[best];

    // Numerically stable softmax
    float sum = 0.0f;

    for (int c = 0; c < CLASSES; ++c)
    {
        logits[c] = expf(
            logits[c] - maximum
        );

        sum += logits[c];
    }

    for (int c = 0; c < CLASSES; ++c)
    {
        probabilities[
            index * CLASSES + c
        ] = logits[c] / sum;
    }

    predictions[index] = c_classes[best];
}


// ======================================
// CPU INFERENCE REFERENCE
// ======================================

void predict_cpu(
    const float* input,
    const float* weights,
    const float* bias,
    const int32_t* classes,
    float* probabilities,
    int32_t* predictions,
    int windows)
{
    for (int i = 0; i < windows; ++i)
    {
        const float* x =
            input + i * FEATURES;

        float logits[CLASSES];

        for (int c = 0; c < CLASSES; ++c)
        {
            float value = bias[c];

            for (int f = 0; f < FEATURES; ++f)
            {
                value = std::fma(
                    weights[c * FEATURES + f],
                    x[f],
                    value
                );
            }

            logits[c] = value;
        }

        int best = 0;

        for (int c = 1; c < CLASSES; ++c)
        {
            if (logits[c] > logits[best])
                best = c;
        }

        float maximum = logits[best];
        float sum = 0.0f;

        for (int c = 0; c < CLASSES; ++c)
        {
            logits[c] = std::exp(
                logits[c] - maximum
            );

            sum += logits[c];
        }

        for (int c = 0; c < CLASSES; ++c)
        {
            probabilities[
                i * CLASSES + c
            ] = logits[c] / sum;
        }

        predictions[i] = classes[best];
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


// ======================================
// MAIN PROGRAM
// ======================================

int main()
{
    try
    {
        CUDA_CHECK(cudaSetDevice(0));

        cudaDeviceProp prop;

        CUDA_CHECK(cudaGetDeviceProperties(
            &prop, 0
        ));

        auto weights = load_binary<float>(
            "models/lr_weights.bin"
        );

        auto bias = load_binary<float>(
            "models/lr_bias.bin"
        );

        auto classes = load_binary<int32_t>(
            "models/lr_classes.bin"
        );

        auto input = load_binary<float>(
            "models/test_features.bin"
        );

        auto expected = load_binary<int32_t>(
            "models/expected_predictions.bin"
        );

        auto expected_prob = load_binary<float>(
            "models/expected_probabilities.bin"
        );

        if (input.size() % FEATURES != 0)
            throw std::runtime_error(
                "Invalid input dimensions"
            );

        int windows = input.size() / FEATURES;

        if (weights.size() != CLASSES * FEATURES ||
            bias.size() != CLASSES ||
            classes.size() != CLASSES ||
            expected.size() != windows ||
            expected_prob.size() != windows * CLASSES)
        {
            throw std::runtime_error(
                "Model dimension mismatch"
            );
        }

        size_t input_bytes =
            input.size() * sizeof(float);

        size_t probability_bytes =
            windows * CLASSES * sizeof(float);

        size_t prediction_bytes =
            windows * sizeof(int32_t);

        // Upload model into constant memory
        CUDA_CHECK(cudaMemcpyToSymbol(
            c_weights,
            weights.data(),
            weights.size() * sizeof(float)
        ));

        CUDA_CHECK(cudaMemcpyToSymbol(
            c_bias,
            bias.data(),
            bias.size() * sizeof(float)
        ));

        CUDA_CHECK(cudaMemcpyToSymbol(
            c_classes,
            classes.data(),
            classes.size() * sizeof(int32_t)
        ));

        float* d_input = nullptr;
        float* d_probability = nullptr;

        int32_t* d_prediction = nullptr;

        CUDA_CHECK(cudaMalloc(
            &d_input, input_bytes
        ));

        CUDA_CHECK(cudaMalloc(
            &d_probability, probability_bytes
        ));

        CUDA_CHECK(cudaMalloc(
            &d_prediction, prediction_bytes
        ));

        CUDA_CHECK(cudaMemcpy(
            d_input,
            input.data(),
            input_bytes,
            cudaMemcpyHostToDevice
        ));

        std::vector<float>
            cpu_prob(windows * CLASSES);

        std::vector<float>
            gpu_prob(windows * CLASSES);

        std::vector<int32_t>
            cpu_pred(windows);

        std::vector<int32_t>
            gpu_pred(windows);

        int blocks =
            (windows + BLOCK_SIZE - 1)
            / BLOCK_SIZE;

        cudaEvent_t start, stop;

        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        std::vector<double> cpu_times;
        std::vector<double> gpu_times;
        std::vector<double> total_times;

        volatile double checksum = 0.0;

        // ==================================
        // CPU BENCHMARK
        // ==================================

        for (int i = 0; i < WARMUP + RUNS; ++i)
        {
            auto t1 = Clock::now();

            predict_cpu(
                input.data(),
                weights.data(),
                bias.data(),
                classes.data(),
                cpu_prob.data(),
                cpu_pred.data(),
                windows
            );

            auto t2 = Clock::now();

            if (i >= WARMUP)
            {
                cpu_times.push_back(
                    std::chrono::duration<
                        double, std::milli
                    >(t2 - t1).count()
                );
            }

            for (float value : cpu_prob)
                checksum += value;
        }

        // ==================================
        // GPU KERNEL BENCHMARK
        // ==================================

        for (int i = 0; i < WARMUP + RUNS; ++i)
        {
            CUDA_CHECK(cudaEventRecord(start));

            predict_gpu
                <<<blocks, BLOCK_SIZE>>>(
                    d_input,
                    d_probability,
                    d_prediction,
                    windows
                );

            CUDA_CHECK(cudaGetLastError());

            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));

            float ms = 0.0f;

            CUDA_CHECK(cudaEventElapsedTime(
                &ms, start, stop
            ));

            if (i >= WARMUP)
                gpu_times.push_back(ms);
        }

        // ==================================
        // TRANSFER-INCLUSIVE BENCHMARK
        // ==================================

        for (int i = 0; i < WARMUP + RUNS; ++i)
        {
            auto t1 = Clock::now();

            CUDA_CHECK(cudaMemcpy(
                d_input,
                input.data(),
                input_bytes,
                cudaMemcpyHostToDevice
            ));

            predict_gpu
                <<<blocks, BLOCK_SIZE>>>(
                    d_input,
                    d_probability,
                    d_prediction,
                    windows
                );

            CUDA_CHECK(cudaGetLastError());

            CUDA_CHECK(cudaMemcpy(
                gpu_prob.data(),
                d_probability,
                probability_bytes,
                cudaMemcpyDeviceToHost
            ));

            CUDA_CHECK(cudaMemcpy(
                gpu_pred.data(),
                d_prediction,
                prediction_bytes,
                cudaMemcpyDeviceToHost
            ));

            auto t2 = Clock::now();

            if (i >= WARMUP)
            {
                total_times.push_back(
                    std::chrono::duration<
                        double, std::milli
                    >(t2 - t1).count()
                );
            }
        }

        // ==================================
        // NUMERICAL VALIDATION
        // ==================================

        int cpu_matches = 0;
        int gpu_matches = 0;

        double max_cpu_gpu_error = 0.0;
        double max_python_error = 0.0;
        double max_cpu_python_error = 0.0;

        bool valid = true;

        for (int i = 0; i < windows; ++i)
        {
            cpu_matches +=
                cpu_pred[i] == expected[i];

            gpu_matches +=
                gpu_pred[i] == expected[i];

            double sum = 0.0;

            for (int c = 0; c < CLASSES; ++c)
            {
                size_t index = i * CLASSES + c;

                double p = gpu_prob[index];
                double q = cpu_prob[index];
                double reference = expected_prob[index];

                if (!std::isfinite(p) ||
                    !std::isfinite(q) ||
                    !std::isfinite(reference) ||
                    p < 0.0 || p > 1.0)
                {
                    valid = false;
                }

                max_cpu_gpu_error = std::max(
                    max_cpu_gpu_error,
                    std::fabs(p - q)
                );

                max_python_error = std::max(
                    max_python_error,
                    std::fabs(p - reference)
                );

                max_cpu_python_error = std::max(
                    max_cpu_python_error,
                    std::fabs(q - reference)
                );

                sum += p;
            }

            if (std::fabs(sum - 1.0) > 1e-6)
                valid = false;
        }

        bool passed =
            valid &&
            cpu_matches == windows &&
            gpu_matches == windows &&
            max_cpu_gpu_error <= 1e-4 &&
            max_python_error <= 1e-4 &&
            max_cpu_python_error <= 1e-4;

        double cpu_ms = median(cpu_times);
        double gpu_ms = median(gpu_times);
        double total_ms = median(total_times);

        std::cout << std::fixed
                  << std::setprecision(6);

        std::cout
            << "CUSTOM CUDA ML INFERENCE ENGINE\n";

        std::cout << "GPU: "
                  << prop.name << '\n';

        std::cout << "Windows: "
                  << windows << '\n';

        std::cout << "Input features: "
                  << FEATURES << '\n';

        std::cout << "Output classes: "
                  << CLASSES << '\n';

        std::cout << "CUDA blocks: "
                  << blocks << '\n';

        std::cout << "Threads per block: "
                  << BLOCK_SIZE << '\n';

        std::cout << "\nVALIDATION RESULTS\n";

        std::cout << "CPU prediction agreement: "
                  << cpu_matches << "/"
                  << windows << '\n';

        std::cout << "GPU prediction agreement: "
                  << gpu_matches << "/"
                  << windows << '\n';

        std::cout << std::scientific;

        std::cout << "CPU vs GPU probability error: "
                  << max_cpu_gpu_error << '\n';

        std::cout << "GPU vs Python probability error: "
                  << max_python_error << '\n';

        std::cout << "CPU vs Python probability error: "
                  << max_cpu_python_error << '\n';

        std::cout << "Overall validation: "
                  << (passed ? "PASS" : "FAIL")
                  << '\n';

        std::cout << std::fixed;

        std::cout << "\nPERFORMANCE RESULTS\n";

        std::cout << "CPU median: "
                  << cpu_ms << " ms\n";

        std::cout << "GPU kernel median: "
                  << gpu_ms << " ms\n";

        std::cout << "GPU total median: "
                  << total_ms << " ms\n";

        std::cout << "Kernel-only speedup: "
                  << cpu_ms / gpu_ms << "x\n";

        std::cout << "Transfer-inclusive speedup: "
                  << cpu_ms / total_ms << "x\n";

        // ==================================
        // EXPORT PREDICTIONS
        // ==================================

        std::ofstream csv(
            "cuda_inference_results.csv"
        );

        if (!csv)
            throw std::runtime_error(
                "Cannot create output CSV"
            );

        csv << "window_id,expected_label,"
            << "predicted_label,p_healthy,"
            << "p_inner,p_ball,p_outer\n";

        csv << std::setprecision(10);

        for (int i = 0; i < windows; ++i)
        {
            csv << i << ","
                << expected[i] << ","
                << gpu_pred[i];

            for (int c = 0; c < CLASSES; ++c)
            {
                csv << ","
                    << gpu_prob[i * CLASSES + c];
            }

            csv << '\n';
        }

        csv.close();

        std::ofstream timing(
            "inference_benchmark_results.csv"
        );

        if (!timing)
            throw std::runtime_error(
                "Cannot create timing CSV"
            );

        timing << "iteration,cpu_ms,"
               << "gpu_kernel_ms,gpu_total_ms\n";

        timing << std::setprecision(12);

        for (int i = 0; i < RUNS; ++i)
        {
            timing << i + 1 << ","
                   << cpu_times[i] << ","
                   << gpu_times[i] << ","
                   << total_times[i] << '\n';
        }

        timing.close();

        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));

        CUDA_CHECK(cudaFree(d_input));
        CUDA_CHECK(cudaFree(d_probability));
        CUDA_CHECK(cudaFree(d_prediction));

        std::cout
            << "\nSaved cuda_inference_results.csv\n";

        std::cout
            << "Saved inference_benchmark_results.csv\n";

        std::cout
            << "CUDA INFERENCE COMPLETE\n";

        return passed ? 0 : 1;
    }
    catch (const std::exception& e)
    {
        std::cerr << "Error: "
                  << e.what() << '\n';

        return 1;
    }
}
