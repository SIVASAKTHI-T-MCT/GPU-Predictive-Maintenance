
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <stdexcept>
#include <limits>

constexpr size_t WINDOW_SIZE = 4096;

struct Features
{
    double mean;
    double rms;
    double stddev;
    double peak;
    double crest_factor;
    double kurtosis;
    double energy;
};


// Load binary float32 vibration data
std::vector<float> load_binary(
    const std::string& filename)
{
    std::ifstream file(
        filename,
        std::ios::binary | std::ios::ate
    );

    if (!file)
    {
        throw std::runtime_error(
            "Cannot open binary file"
        );
    }

    std::streamoff bytes = file.tellg();

    if (bytes <= 0 ||
        bytes % sizeof(float) != 0)
    {
        throw std::runtime_error(
            "Invalid binary file size"
        );
    }

    size_t count =
        static_cast<size_t>(bytes) / sizeof(float);

    std::vector<float> data(count);

    file.seekg(0, std::ios::beg);

    if (!file.read(
        reinterpret_cast<char*>(data.data()),
        static_cast<std::streamsize>(bytes)))
    {
        throw std::runtime_error(
            "Binary read failed"
        );
    }

    return data;
}


// Calculate features for one vibration window
Features extract_features(
    const float* signal,
    size_t n)
{
    double sum = 0.0;
    double sum_sq = 0.0;
    double peak = 0.0;

    // First pass: mean, RMS, peak and energy
    for (size_t i = 0; i < n; ++i)
    {
        double x = signal[i];

        sum += x;
        sum_sq += x * x;

        peak = std::max(
            peak, std::abs(x)
        );
    }

    double mean = sum / n;

    double rms = std::sqrt(sum_sq / n);

    double variance_sum = 0.0;
    double fourth_moment_sum = 0.0;

    // Second pass: variance and kurtosis
    for (size_t i = 0; i < n; ++i)
    {
        double difference =
            signal[i] - mean;

        double squared =
            difference * difference;

        variance_sum += squared;

        fourth_moment_sum +=
            squared * squared;
    }

    double variance = variance_sum / n;

    double stddev = std::sqrt(variance);

    double crest_factor =
        rms > 0.0 ? peak / rms : 0.0;

    double kurtosis =
        variance > 0.0
        ? (fourth_moment_sum / n) /
          (variance * variance)
        : 0.0;

    return {
        mean,
        rms,
        stddev,
        peak,
        crest_factor,
        kurtosis,
        sum_sq
    };
}


int main()
{
    try
    {
        static_assert(
            sizeof(float) == 4 &&
            std::numeric_limits<float>::is_iec559,
            "IEEE float32 required"
        );

        std::cout
            << "CPU SIGNAL PROCESSING ENGINE\n";

        auto data = load_binary(
            "data/processed/vibration_windows.bin"
        );

        if (data.size() % WINDOW_SIZE != 0)
        {
            throw std::runtime_error(
                "Incomplete vibration window"
            );
        }

        size_t num_windows =
            data.size() / WINDOW_SIZE;

        std::cout
            << "Total samples: "
            << data.size() << '\n';

        std::cout
            << "Total windows: "
            << num_windows << '\n';

        std::vector<Features> results(
            num_windows
        );

        // Start CPU computation timer
        auto start =
            std::chrono::steady_clock::now();

        for (size_t w = 0;
             w < num_windows; ++w)
        {
            const float* window =
                data.data() + w * WINDOW_SIZE;

            results[w] = extract_features(
                window,
                WINDOW_SIZE
            );
        }

        // Stop CPU computation timer
        auto end =
            std::chrono::steady_clock::now();

        double elapsed_ms =
            std::chrono::duration<double, std::milli>(
                end - start
            ).count();

        // Export extracted features
        std::ofstream output("cpu_features.csv");

        if (!output)
        {
            throw std::runtime_error(
                "Cannot create output CSV"
            );
        }

        output << std::setprecision(12);

        output
            << "window_id,mean,rms,stddev,"
            << "peak,crest_factor,kurtosis,energy\n";

        for (size_t i = 0;
             i < results.size(); ++i)
        {
            const Features& f = results[i];

            output
                << i << ","
                << f.mean << ","
                << f.rms << ","
                << f.stddev << ","
                << f.peak << ","
                << f.crest_factor << ","
                << f.kurtosis << ","
                << f.energy << "\n";
        }

        output.close();

        if (!output)
        {
            throw std::runtime_error(
                "CSV write failed"
            );
        }

        std::cout << std::fixed
                  << std::setprecision(6);

        std::cout
            << "\nFirst window features:\n";

        const Features& f = results[0];

        std::cout << "Mean: "
                  << f.mean << '\n';

        std::cout << "RMS: "
                  << f.rms << '\n';

        std::cout << "Standard deviation: "
                  << f.stddev << '\n';

        std::cout << "Peak: "
                  << f.peak << '\n';

        std::cout << "Crest factor: "
                  << f.crest_factor << '\n';

        std::cout << "Kurtosis: "
                  << f.kurtosis << '\n';

        std::cout << "Energy: "
                  << f.energy << '\n';

        std::cout
            << "\nCPU processing time: "
            << elapsed_ms << " ms\n";

        std::cout
            << "Features saved to cpu_features.csv\n";

        std::cout
            << "CPU PROCESSING COMPLETE\n";

        return 0;
    }

    catch (const std::exception& e)
    {
        std::cerr
            << "Error: " << e.what() << '\n';

        return 1;
    }
}
