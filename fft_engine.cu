
#define main original_gpu_main
#include "gpu_engine.cu"
#undef main

#include <cufft.h>
#include <algorithm>
#include <numeric>

constexpr int FFT_BINS = WINDOW_SIZE / 2 + 1;
constexpr int RUNS = 100;
constexpr int WARMUP = 10;

#define CUFFT_CHECK(call)                           \
do {                                                \
    cufftResult status = (call);                    \
    if (status != CUFFT_SUCCESS)                    \
    {                                               \
        std::cerr << "cuFFT error: "               \
                  << status                         \
                  << " at line " << __LINE__        \
                  << '\n';                          \
        std::exit(EXIT_FAILURE);                    \
    }                                               \
} while (0)


// Remove DC offset and apply Hann window
__global__ void prepare_fft(
    const float* input,
    float* output,
    const Features* features,
    int samples)
{
    int i = blockIdx.x * blockDim.x
          + threadIdx.x;

    if (i >= samples)
        return;

    int window = i / WINDOW_SIZE;
    int position = i % WINDOW_SIZE;

    float mean =
        static_cast<float>(
            features[window].mean
        );

    constexpr float PI = 3.14159265358979323846f;

    float hann = 0.5f * (
        1.0f - cosf(
            2.0f * PI * position /
            (WINDOW_SIZE - 1)
        )
    );

    output[i] = (input[i] - mean) * hann;
}


// Convert Fourier coefficients to
// one-sided amplitude spectrum
__global__ void calculate_amplitude(
    const cufftComplex* spectrum,
    float* amplitude,
    int coefficients)
{
    int i = blockIdx.x * blockDim.x
          + threadIdx.x;

    if (i >= coefficients)
        return;

    int bin = i % FFT_BINS;

    float re = spectrum[i].x;
    float im = spectrum[i].y;

    // Sum of symmetric Hann window weights
    float coherent_sum =
        (WINDOW_SIZE - 1) / 2.0f;

    float scale =
        (bin == 0 || bin == FFT_BINS - 1)
        ? 1.0f : 2.0f;

    amplitude[i] =
        scale * hypotf(re, im) / coherent_sum;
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


int main()
{
    CUDA_CHECK(cudaSetDevice(0));

    auto data = load_binary(
        "data/processed/vibration_windows.bin"
    );

    if (data.empty() ||
        data.size() % WINDOW_SIZE != 0)
    {
        std::cerr << "Invalid dataset\n";
        return 1;
    }

    int samples = data.size();
    int windows = samples / WINDOW_SIZE;

    int coefficients = windows * FFT_BINS;

    size_t input_bytes =
        samples * sizeof(float);

    size_t complex_bytes =
        coefficients * sizeof(cufftComplex);

    size_t amplitude_bytes =
        coefficients * sizeof(float);

    float* d_input = nullptr;
    float* d_windowed = nullptr;
    float* d_amplitude = nullptr;

    Features* d_features = nullptr;
    cufftComplex* d_spectrum = nullptr;

    // Create batched FFT plan
    cufftHandle plan;

    CUFFT_CHECK(cufftPlan1d(
        &plan,
        WINDOW_SIZE,
        CUFFT_R2C,
        windows
    ));

    CUDA_CHECK(cudaMalloc(
        &d_input, input_bytes
    ));

    CUDA_CHECK(cudaMalloc(
        &d_windowed, input_bytes
    ));

    CUDA_CHECK(cudaMalloc(
        &d_spectrum, complex_bytes
    ));

    CUDA_CHECK(cudaMalloc(
        &d_amplitude, amplitude_bytes
    ));

    CUDA_CHECK(cudaMalloc(
        &d_features,
        windows * sizeof(Features)
    ));

    CUDA_CHECK(cudaMemcpy(
        d_input,
        data.data(),
        input_bytes,
        cudaMemcpyHostToDevice
    ));

    // Obtain mean values using the
    // previously validated FP64 kernel
    extract_features_gpu
        <<<windows, THREADS>>>(
            d_input,
            d_features,
            windows
        );

    CUDA_CHECK(cudaGetLastError());

    // Prepare input signals
    prepare_fft
        <<<(samples + THREADS - 1) / THREADS,
           THREADS>>>(
            d_input,
            d_windowed,
            d_features,
            samples
        );

    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    std::vector<double> fft_times;

    // Benchmark batched FFT only
    for (int i = 0; i < WARMUP + RUNS; ++i)
    {
        CUDA_CHECK(cudaEventRecord(start));

        CUFFT_CHECK(cufftExecR2C(
            plan,
            d_windowed,
            d_spectrum
        ));

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float ms = 0.0f;

        CUDA_CHECK(cudaEventElapsedTime(
            &ms, start, stop
        ));

        if (i >= WARMUP)
            fft_times.push_back(ms);
    }

    // Calculate amplitude spectra
    calculate_amplitude
        <<<(coefficients + THREADS - 1) / THREADS,
           THREADS>>>(
            d_spectrum,
            d_amplitude,
            coefficients
        );

    CUDA_CHECK(cudaGetLastError());

    std::vector<float> amplitude(coefficients);

    CUDA_CHECK(cudaMemcpy(
        amplitude.data(),
        d_amplitude,
        amplitude_bytes,
        cudaMemcpyDeviceToHost
    ));

    // Export amplitude spectra as float32 binary
    std::ofstream output(
        "gpu_fft_amplitudes.bin",
        std::ios::binary
    );

    if (!output)
    {
        std::cerr << "Cannot create output\n";
        return 1;
    }

    output.write(
        reinterpret_cast<const char*>(
            amplitude.data()
        ),
        amplitude_bytes
    );

    output.close();

    if (!output)
    {
        std::cerr << "Binary write failed\n";
        return 1;
    }

    double fft_ms = median(fft_times);

    std::cout << std::fixed
              << std::setprecision(6);

    std::cout << "CUDA BATCHED FFT ENGINE\n";
    std::cout << "Windows: " << windows << '\n';
    std::cout << "FFT size: " << WINDOW_SIZE << '\n';
    std::cout << "Frequency bins: " << FFT_BINS << '\n';
    std::cout << "Total coefficients: "
              << coefficients << '\n';

    std::cout << "Median batched FFT time: "
              << fft_ms << " ms\n";

    std::cout << "FFTs per second: "
              << windows / (fft_ms / 1000.0)
              << '\n';

    std::cout << "Output bytes: "
              << amplitude_bytes << '\n';

    std::cout
        << "Saved gpu_fft_amplitudes.bin\n";

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUFFT_CHECK(cufftDestroy(plan));

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_windowed));
    CUDA_CHECK(cudaFree(d_spectrum));
    CUDA_CHECK(cudaFree(d_amplitude));
    CUDA_CHECK(cudaFree(d_features));

    std::cout << "FFT PROCESSING COMPLETE\n";

    return 0;
}
