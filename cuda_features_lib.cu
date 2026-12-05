
#define main original_gpu_main
#include "gpu_engine.cu"
#undef main

#include "warp_kernel.cuh"
#include <cufft.h>

constexpr int BINS = WINDOW_SIZE / 2 + 1;

static float* d_signal = nullptr;
static float* d_windowed = nullptr;
static float* d_amplitude = nullptr;

static Features* d_features = nullptr;
static cufftComplex* d_spectrum = nullptr;

static cufftHandle fft_plan;
static bool plan_ready = false;
static int capacity = 0;

#define CHECK_CUDA(call)                     \
do {                                         \
    cudaError_t status = (call);             \
    if (status != cudaSuccess)              \
        return static_cast<int>(status);    \
} while (0)

#define CHECK_FFT(call)                      \
do {                                         \
    cufftResult status = (call);            \
    if (status != CUFFT_SUCCESS)            \
        return 10000 + int(status);          \
} while (0)


// Remove DC offset and apply Hann window
__global__ void prepare_signal(
    const float* input,
    float* output,
    const Features* features,
    int samples)
{
    int i = blockIdx.x * blockDim.x
          + threadIdx.x;

    if (i >= samples)
        return;

    int w = i / WINDOW_SIZE;
    int position = i % WINDOW_SIZE;

    float mean = features[w].mean;

    constexpr float PI = 3.14159265358979323846f;

    float hann = 0.5f * (
        1.0f - cosf(
            2.0f * PI * position /
            (WINDOW_SIZE - 1)
        )
    );

    output[i] = (input[i] - mean) * hann;
}


// Convert complex FFT values to amplitudes
__global__ void spectrum_amplitude(
    const cufftComplex* spectrum,
    float* output,
    int count)
{
    int i = blockIdx.x * blockDim.x
          + threadIdx.x;

    if (i >= count)
        return;

    int bin = i % BINS;

    float factor =
        (bin == 0 || bin == BINS - 1)
        ? 1.0f : 2.0f;

    output[i] =
        factor * hypotf(
            spectrum[i].x,
            spectrum[i].y
        ) / ((WINDOW_SIZE - 1) / 2.0f);
}


// Release GPU resources
extern "C" int cuda_features_close()
{
    if (plan_ready)
        cufftDestroy(fft_plan);

    cudaFree(d_signal);
    cudaFree(d_windowed);
    cudaFree(d_amplitude);
    cudaFree(d_features);
    cudaFree(d_spectrum);

    d_signal = nullptr;
    d_windowed = nullptr;
    d_amplitude = nullptr;
    d_features = nullptr;
    d_spectrum = nullptr;

    capacity = 0;
    plan_ready = false;

    return 0;
}


// Allocate persistent buffers and FFT plan
extern "C" int cuda_features_init(int windows)
{
    if (windows <= 0 || capacity != 0)
        return -1;

    CHECK_CUDA(cudaSetDevice(0));

    size_t samples =
        size_t(windows) * WINDOW_SIZE;

    size_t coefficients =
        size_t(windows) * BINS;

    CHECK_CUDA(cudaMalloc(
        &d_signal,
        samples * sizeof(float)
    ));

    CHECK_CUDA(cudaMalloc(
        &d_windowed,
        samples * sizeof(float)
    ));

    CHECK_CUDA(cudaMalloc(
        &d_features,
        windows * sizeof(Features)
    ));

    CHECK_CUDA(cudaMalloc(
        &d_spectrum,
        coefficients * sizeof(cufftComplex)
    ));

    CHECK_CUDA(cudaMalloc(
        &d_amplitude,
        coefficients * sizeof(float)
    ));

    CHECK_FFT(cufftPlan1d(
        &fft_plan,
        WINDOW_SIZE,
        CUFFT_R2C,
        windows
    ));

    plan_ready = true;
    capacity = windows;

    return 0;
}


// Convert feature structure to float matrix
__global__ void pack_features(
    const Features* input,
    float* output,
    int windows)
{
    int i = blockIdx.x * blockDim.x
          + threadIdx.x;

    if (i >= windows)
        return;

    const Features& f = input[i];

    output[i * 7 + 0] = f.mean;
    output[i * 7 + 1] = f.rms;
    output[i * 7 + 2] = f.stddev;
    output[i * 7 + 3] = f.peak;
    output[i * 7 + 4] = f.crest_factor;
    output[i * 7 + 5] = f.kurtosis;
    output[i * 7 + 6] = f.energy;
}


// Execute statistical features and FFT
extern "C" int cuda_features_run(
    const float* signals,
    float* statistics,
    float* amplitudes,
    int windows)
{
    if (!plan_ready ||
        windows != capacity ||
        !signals ||
        !statistics ||
        !amplitudes)
        return -2;

    CHECK_CUDA(cudaSetDevice(0));

    int samples = windows * WINDOW_SIZE;
    int coefficients = windows * BINS;

    CHECK_CUDA(cudaMemcpy(
        d_signal,
        signals,
        samples * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    // Reuse validated warp reduction kernel
    extract_features_warp
        <<<windows, THREADS>>>(
            d_signal,
            d_features,
            windows
        );

    CHECK_CUDA(cudaGetLastError());

    prepare_signal
        <<<(samples + 255) / 256, 256>>>(
            d_signal,
            d_windowed,
            d_features,
            samples
        );

    CHECK_CUDA(cudaGetLastError());

    // Reuse FFT plan
    CHECK_FFT(cufftExecR2C(
        fft_plan,
        d_windowed,
        d_spectrum
    ));

    spectrum_amplitude
        <<<(coefficients + 255) / 256, 256>>>(
            d_spectrum,
            d_amplitude,
            coefficients
        );

    CHECK_CUDA(cudaGetLastError());

    // Reuse signal buffer for packed statistics
    pack_features
        <<<(windows + 255) / 256, 256>>>(
            d_features,
            d_signal,
            windows
        );

    CHECK_CUDA(cudaGetLastError());

    CHECK_CUDA(cudaMemcpy(
        statistics,
        d_signal,
        windows * 7 * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    CHECK_CUDA(cudaMemcpy(
        amplitudes,
        d_amplitude,
        coefficients * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    return 0;
}
