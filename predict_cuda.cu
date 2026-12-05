
#define main original_inference_main
#include "inference_engine.cu"
#undef main

int main(int argc, char** argv)
{
    if (argc != 4)
    {
        std::cerr
            << "Usage: ./predict_cuda "
            << "input.bin predictions.bin probabilities.bin\n";

        return 1;
    }

    try
    {
        CUDA_CHECK(cudaSetDevice(0));

        auto weights = load_binary<float>(
            "models/lr_weights.bin"
        );

        auto bias = load_binary<float>(
            "models/lr_bias.bin"
        );

        auto classes = load_binary<int32_t>(
            "models/lr_classes.bin"
        );

        auto input = load_binary<float>(argv[1]);

        if (weights.size() != CLASSES * FEATURES ||
            bias.size() != CLASSES ||
            classes.size() != CLASSES ||
            input.empty() ||
            input.size() % FEATURES != 0)
        {
            throw std::runtime_error(
                "Invalid model or input dimensions"
            );
        }

        for (float value : input)
        {
            if (!std::isfinite(value))
                throw std::runtime_error(
                    "Non-finite input feature"
                );
        }

        int windows = input.size() / FEATURES;

        size_t input_bytes =
            input.size() * sizeof(float);

        size_t probability_bytes =
            windows * CLASSES * sizeof(float);

        size_t prediction_bytes =
            windows * sizeof(int32_t);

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
        float* d_prob = nullptr;
        int32_t* d_pred = nullptr;

        CUDA_CHECK(cudaMalloc(
            &d_input, input_bytes
        ));

        CUDA_CHECK(cudaMalloc(
            &d_prob, probability_bytes
        ));

        CUDA_CHECK(cudaMalloc(
            &d_pred, prediction_bytes
        ));

        std::vector<float> probabilities(
            windows * CLASSES
        );

        std::vector<int32_t> predictions(windows);

        auto start = Clock::now();

        CUDA_CHECK(cudaMemcpy(
            d_input,
            input.data(),
            input_bytes,
            cudaMemcpyHostToDevice
        ));

        int blocks =
            (windows + BLOCK_SIZE - 1)
            / BLOCK_SIZE;

        predict_gpu<<<blocks, BLOCK_SIZE>>>(
            d_input,
            d_prob,
            d_pred,
            windows
        );

        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpy(
            probabilities.data(),
            d_prob,
            probability_bytes,
            cudaMemcpyDeviceToHost
        ));

        CUDA_CHECK(cudaMemcpy(
            predictions.data(),
            d_pred,
            prediction_bytes,
            cudaMemcpyDeviceToHost
        ));

        auto stop = Clock::now();

        double latency =
            std::chrono::duration<
                double, std::milli
            >(stop - start).count();

        for (int i = 0; i < windows; ++i)
        {
            double sum = 0.0;

            for (int c = 0; c < CLASSES; ++c)
            {
                float p = probabilities[
                    i * CLASSES + c
                ];

                if (!std::isfinite(p) ||
                    p < 0.0f || p > 1.0f)
                {
                    throw std::runtime_error(
                        "Invalid probability"
                    );
                }

                sum += p;
            }

            if (std::fabs(sum - 1.0) > 1e-6)
                throw std::runtime_error(
                    "Invalid probability sum"
                );
        }

        std::ofstream pred_file(
            argv[2], std::ios::binary
        );

        std::ofstream prob_file(
            argv[3], std::ios::binary
        );

        if (!pred_file || !prob_file)
            throw std::runtime_error(
                "Cannot create output files"
            );

        pred_file.write(
            reinterpret_cast<const char*>(
                predictions.data()
            ),
            prediction_bytes
        );

        prob_file.write(
            reinterpret_cast<const char*>(
                probabilities.data()
            ),
            probability_bytes
        );

        pred_file.close();
        prob_file.close();

        if (!pred_file || !prob_file)
            throw std::runtime_error(
                "Output write failed"
            );

        CUDA_CHECK(cudaFree(d_input));
        CUDA_CHECK(cudaFree(d_prob));
        CUDA_CHECK(cudaFree(d_pred));

        std::cout << std::fixed
                  << std::setprecision(6);

        std::cout << "Predicted windows: "
                  << windows << '\n';

        std::cout << "Inference + transfers: "
                  << latency << " ms\n";

        std::cout << "CUDA PREDICTION COMPLETE\n";

        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
