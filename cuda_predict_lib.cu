
#define main original_inference_main
#include "inference_engine.cu"
#undef main

// Persistent GPU buffers
static float* device_input = nullptr;
static float* device_prob = nullptr;
static int32_t* device_pred = nullptr;

static int capacity = 0;
static bool initialized = false;

// Return CUDA errors to Python instead
// of terminating the Python application.
#define LIB_CHECK(call)                       \
do {                                          \
    cudaError_t status = (call);              \
    if (status != cudaSuccess)                \
        return static_cast<int>(status);      \
} while (0)


// Release persistent resources
extern "C" int cuda_predict_close()
{
    cudaError_t a = cudaFree(device_input);
    cudaError_t b = cudaFree(device_prob);
    cudaError_t c = cudaFree(device_pred);

    device_input = nullptr;
    device_prob = nullptr;
    device_pred = nullptr;

    capacity = 0;
    initialized = false;

    if (a != cudaSuccess) return a;
    if (b != cudaSuccess) return b;

    return c;
}


// Initialize model and allocate GPU buffers
extern "C" int cuda_predict_init(
    const float* weights,
    const float* bias,
    const int32_t* classes,
    int max_windows)
{
    if (!weights || !bias || !classes ||
        max_windows <= 0)
        return -1;

    if (initialized)
        return -2;

    LIB_CHECK(cudaSetDevice(0));

    LIB_CHECK(cudaMemcpyToSymbol(
        c_weights,
        weights,
        CLASSES * FEATURES * sizeof(float)
    ));

    LIB_CHECK(cudaMemcpyToSymbol(
        c_bias,
        bias,
        CLASSES * sizeof(float)
    ));

    LIB_CHECK(cudaMemcpyToSymbol(
        c_classes,
        classes,
        CLASSES * sizeof(int32_t)
    ));

    cudaError_t status = cudaMalloc(
        &device_input,
        static_cast<size_t>(max_windows)
        * FEATURES * sizeof(float)
    );

    if (status == cudaSuccess)
        status = cudaMalloc(
            &device_prob,
            static_cast<size_t>(max_windows)
            * CLASSES * sizeof(float)
        );

    if (status == cudaSuccess)
        status = cudaMalloc(
            &device_pred,
            static_cast<size_t>(max_windows)
            * sizeof(int32_t)
        );

    if (status != cudaSuccess)
    {
        cuda_predict_close();
        return static_cast<int>(status);
    }

    capacity = max_windows;
    initialized = true;

    return 0;
}


// Execute inference using reusable buffers
extern "C" int cuda_predict_batch(
    const float* features,
    float* probabilities,
    int32_t* predictions,
    int windows)
{
    if (!initialized)
        return -3;

    if (!features || !probabilities ||
        !predictions ||
        windows <= 0 || windows > capacity)
        return -4;

    LIB_CHECK(cudaSetDevice(0));

    size_t input_bytes =
        static_cast<size_t>(windows)
        * FEATURES * sizeof(float);

    size_t prob_bytes =
        static_cast<size_t>(windows)
        * CLASSES * sizeof(float);

    size_t pred_bytes =
        static_cast<size_t>(windows)
        * sizeof(int32_t);

    LIB_CHECK(cudaMemcpy(
        device_input,
        features,
        input_bytes,
        cudaMemcpyHostToDevice
    ));

    int blocks =
        (windows + BLOCK_SIZE - 1)
        / BLOCK_SIZE;

    predict_gpu<<<blocks, BLOCK_SIZE>>>(
        device_input,
        device_prob,
        device_pred,
        windows
    );

    LIB_CHECK(cudaGetLastError());

    LIB_CHECK(cudaMemcpy(
        probabilities,
        device_prob,
        prob_bytes,
        cudaMemcpyDeviceToHost
    ));

    LIB_CHECK(cudaMemcpy(
        predictions,
        device_pred,
        pred_bytes,
        cudaMemcpyDeviceToHost
    ));

    return 0;
}


// Return readable CUDA error information
extern "C" const char* cuda_predict_error(int code)
{
    switch (code)
    {
        case -1: return "Invalid initialization arguments";
        case -2: return "Library already initialized";
        case -3: return "Library not initialized";
        case -4: return "Invalid batch arguments";
        default:
            return cudaGetErrorString(
                static_cast<cudaError_t>(code)
            );
    }
}
