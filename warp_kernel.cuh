#pragma once

constexpr int WARP_SIZE = 32;
constexpr int WARPS = THREADS / WARP_SIZE;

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
