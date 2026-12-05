#pragma once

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
