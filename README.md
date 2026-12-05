# GPU Predictive Maintenance Engine

**Status:** Proposed engineering project — implementation not yet complete  
**Target:** GPU software / embedded AI portfolio | C++17, CUDA C++, Python  
**Development platform:** Ubuntu 22.04, RTX 3050 Laptop GPU (4 GB VRAM), Ryzen 5, 16 GB RAM

## 1. Problem and objective

Rotating machinery such as motors, pumps and conveyors can develop bearing defects that produce characteristic vibration patterns. A monitoring system must process many samples, extract meaningful features and identify abnormal conditions before an operator decides whether maintenance is required.

Build a reproducible GPU-accelerated bearing condition monitoring and fault diagnosis engine. It will replay actual laboratory vibration recordings, process windows of samples using CPU and CUDA implementations, classify bearing conditions using machine learning, and display the results along with measured latency and throughput.

The first release is **fault diagnosis, not remaining useful life (RUL) prediction**. Predicting time to failure requires run-to-failure data and separate validation; it is an optional extension. The project is a research/demo system, not a certified industrial safety system.

## 2. What the finished demonstration should do

1. Load labeled bearing vibration recordings and their metadata.
2. Replay the samples as a simulated sensor stream at the recorded sampling rate, or process them in offline batches.
3. Split the signal into windows; remove DC offset and extract time-domain and frequency-domain features.
4. Run custom CUDA kernels and batched FFTs on the RTX 3050.
5. Classify each window as healthy, inner-race fault, outer-race fault or rolling-element fault.
6. Display the waveform, frequency spectrum, prediction, model score, processing time and rolling history.
7. Compare GPU and CPU outputs, classification performance and end-to-end execution time.

## 3. Architecture

```mermaid
flowchart TD
 A[Real bearing dataset] --> B[Loader and metadata manifest]
 B --> C[Windowing and replay]
 C --> D[CPU reference DSP]
 C --> E[Custom CUDA DSP kernels]
 E --> F[cuFFT batched FFT]
 D --> G[Feature vectors]
 F --> G
 G --> H[Trained classifier]
 H --> I[Prediction and condition report]
 I --> J[Dashboard and CSV logs]
 D --> K[Correctness and benchmark comparison]
 F --> K
```

The CPU reference is the correctness oracle, not an intentionally slow implementation. Python handles data preparation, model training and visualization; C++/CUDA handles the performance-critical signal processing. Start with CPU model inference; GPU model inference is an optional separately measured extension. There is no requirement to force every operation onto the GPU.

## 4. Hardware and software

| Item | Requirement / choice |
|---|---|
| Laptop | Existing ASUS TUF A15, Ryzen 5, 16 GB RAM |
| GPU | RTX 3050 Laptop, 4 GB VRAM, compute capability 8.6 |
| OS | Native Ubuntu 22.04 recommended |
| Compiler | G++ 11.4, existing NVCC 13.2 |
| Driver | Existing 580.178.04; basic native sm_86 kernel already passed |
| Build | CMake 3.22, Git, VS Code |
| GPU libraries | CUDA Runtime, cuFFT; optional CUB |
| Python | NumPy, SciPy, pandas, scikit-learn, matplotlib; Streamlit for dashboard |
| Profiling | CUDA Events, Compute Sanitizer, Nsight Systems/Compute if available |

**Additional hardware cost: ₹0 for the initial software project.** No MCU, Jetson, pump or sensor is needed. Use bounded batches so 4 GB VRAM is sufficient; measure actual memory usage. Reserve several GB of disk space and check dataset download sizes before downloading.

Optional later hardware: STM32 Nucleo-F446RE or ESP32 for acquisition, an accelerometer with adequate sampling bandwidth for the chosen fault frequencies, a low-voltage motor test rig, and optional current/temperature sensors. Do not deliberately damage a spinning bearing or bypass guards. A low-rate ADXL345 setup may demonstrate vibration acquisition but is not equivalent to the 12 kHz laboratory data. Real-hardware transfer requires separate validation. A Jetson is optional for actual embedded deployment; laptop results do not establish Jetson latency or power consumption.

## 5. Datasets — download from the original providers

| Dataset | Use | Source |
|---|---|---|
| CWRU Bearing Data Center | Primary: four-class vibration diagnosis | https://engineering.case.edu/bearingdatacenter/download-data-file |
| Paderborn Bearing DataCenter | Later: vibration and motor-current fusion, robustness | https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter |
| NASA IMS Bearings | Optional: degradation trend / prognostics research | https://data.nasa.gov/dataset/ims-bearings |

### Start with CWRU only

Download the Normal Baseline Data and the 12k Drive End Bearing Fault Data. Select drive-end vibration channels at 12,000 samples/s; verify the normal recordings' sampling rate against their metadata. Use normal, inner-race, outer-race and ball/rolling-element fault recordings. Initially select a common fault size (e.g. 0.007 inch), a consistent outer-race fault position, and available recordings at several motor loads. Expand later to other severities and conditions.

The files are MATLAB `.mat` recordings. Use `scipy.io.loadmat` to inspect keys and select the drive-end channel, commonly named with a `DE_time` suffix. Record file name, channel, sampling rate, load, RPM (if supplied), defect size, class and recording/group ID. Do not assume every file has identical keys or sample rates. Keep the raw files unchanged and convert selected recordings to float32 arrays plus a CSV/JSON manifest. A simple binary float32 format is convenient for C++ ingestion; document byte order, length and channel layout.

CWRU contains laboratory bearing defects, not a representative fleet of industrial machines. Do not claim field reliability from this benchmark. Temperature is not required for this baseline; never invent temperature or current labels for CWRU. Paderborn provides measured current and vibration and is the better later multisensor extension. Check provider terms before redistributing data; keep large raw recordings out of Git and provide download instructions instead.

### Avoid data leakage

Split by original recording/run (and physical bearing identity where known) **before** creating overlapping windows. Never randomly split neighboring windows from one recording between train and test. Fit preprocessing scalers only on training data. Use grouped validation and a held-out load where feasible; ensure every evaluated class is represented. Report exactly which recordings belong to each split. If the available recordings share physical bearings, state this limitation; held-out load is not proof of generalization to unseen machines.

## 6. Signal processing and algorithm design

Start with 2,048 samples per window, hop 1,024, and 12 kHz sampling. A window spans 170.7 ms, a hop 85.3 ms, and FFT bin spacing is approximately 5.86 Hz. These are starting parameters, not proven optimal settings. Keep incomplete final windows out of the first implementation or explicitly document padding.

| Operation | Mathematics / implementation |
|---|---|
| DC removal | x'[i] = x[i] - mean(x) |
| RMS | sqrt(sum(x[i]^2)/N) |
| Standard deviation | sqrt(sum((x[i]-mean)^2)/N) |
| Peak and crest factor | max(abs(x)) and peak/RMS; guard zero denominator |
| Kurtosis | fourth central moment / variance squared; guard constant signals; specify Pearson convention |
| Hann window | 0.5*(1-cos(2*pi*i/(N-1))) |
| FFT | real-to-complex batched cuFFT; calculate magnitude/power with documented scaling |
| Frequency features | dominant non-DC frequency, selected band energies, spectral centroid |

Use raw and detrended signals deliberately: calculate raw mean separately, then use detrended windows for the initial vibration features. Use consistent CPU/GPU FFT normalization and frequency bands. Hann windowing reduces spectral leakage; do not treat raw FFT magnitudes as calibrated physical amplitude without appropriate scaling. Bearing characteristic frequencies can be added if bearing geometry and shaft speed are known.

### CUDA contribution (must be your own project's substantive work)

- Element-wise detrending/windowing and spectral magnitude kernels.
- Block-level parallel reductions for sum, sum of squares and maximum, with correct synchronization and bounds handling.
- Batched feature extraction, initially one or more blocks per window as appropriate.
- cuFFT batched real-to-complex transforms; reuse plans and device buffers.
- Compare a simple implementation with a measured optimized variant (e.g., shared-memory reduction or fused feature kernels).
- Later test pinned memory and asynchronous streams only if profiling shows transfer/overlap opportunities.

Do not write an FFT from scratch just to avoid libraries. The engineering value lies in custom kernels, correct integration, profiling and verified improvement.

## 7. Machine learning approach

1. Use the same feature definitions for CPU and GPU processing.
2. Train a simple standardized logistic regression as a baseline, then a Random Forest in scikit-learn.
3. Evaluate using grouped train/validation/test splits; compare macro-F1, per-class precision/recall, confusion matrix and balanced accuracy.
4. Save the model, preprocessing configuration, feature order, random seed and split manifest. Use only trusted local model artifacts.
5. Connect the trained model to the processing pipeline. For the initial demo, C++ can export feature CSV/binary and Python can perform inference; later integrate a persistent streaming interface.
6. Report classifier probabilities as model scores, not guaranteed calibrated confidence. Do not present a score as a percentage of remaining bearing life.

Optional: train a small 1D CNN, export ONNX, and evaluate TensorRT using a compatible stack. Compare against the feature-based model. This is an extension, not a requirement to finish the core project.

## 8. Implementation milestones (self-paced, no fixed days)

| Milestone | Build | Acceptance / evidence |
|---|---|---|
| M1 Data and CPU prototype | Download selected recordings, manifest, plot, CPU feature pipeline | Real waveform and spectrum; known synthetic sine tests pass |
| M2 CUDA pipeline | Native kernels, device buffers, batched cuFFT | CPU/GPU feature agreement; sanitizer checks |
| M3 Fault diagnosis | Grouped split, baseline classifier, trained model | Held-out metrics and confusion matrix, no leakage |
| M4 Optimization | Time CPU/GPU, profile, improve one bottleneck | Reproducible before/after benchmark and trace |
| M5 Application | Replay, prediction history, dashboard, logs | End-to-end demonstration on unseen held-out recording |
| M6 Release | README, tests, results, demo video, independent feature | Reproducible build/run instructions and honest limitations |

For the first independent feature, choose a meaningful one: a batched multi-channel feature kernel, a new spectral feature validated against SciPy, or a bounded streaming queue with measured latency. Design the logic yourself, use AI for review and error explanation. Do not repeat trivial gain/offset experiments.

## 9. Correctness and benchmarking plan

- Synthetic tests: constant input, zero signal, known-frequency sine, impulse, random signal with fixed seed; also non-multiple-of-block-size inputs and empty/short input handling.
- CPU/GPU comparisons: use absolute and relative tolerances appropriate to feature scale; start with `atol=1e-5, rtol=1e-4` for well-scaled FP32 features, investigate deviations, and document justified changes. Compare FFT bins and feature vectors, not just final labels.
- Test boundary cases, CUDA API return values, kernel launch errors, memory cleanup and out-of-bounds access with Compute Sanitizer.
- Benchmark batch sizes 1, 16, 64, 256, 1024 windows, increasing only when memory permits. A 1024 x 2048 float32 input is 8 MiB before intermediate buffers/FFT workspace.
- Compile optimized CPU and GPU builds; use equivalent algorithms and clearly disclose CPU thread count and FFT library. Warm up GPU, reuse allocations/plans, run repeated trials, exclude printing and plotting from compute timing.
- Use CUDA Events for GPU computation and a host monotonic clock for end-to-end time, including transfers and synchronization. Report median and p95, windows/s, memory usage and speedup = CPU time / GPU time. Separate first-run initialization from steady-state results.
- For the live replay demo, target sustained processing faster than incoming data and report backlog/drop rate and end-to-end latency. Large batches may increase latency. No guaranteed speedup or accuracy target is claimed before measurement.

Example benchmark schema:

```csv
batch_windows,window_samples,cpu_ms,gpu_compute_ms,gpu_total_ms,speedup,windows_per_sec,peak_vram_mib
```

## 10. Dashboard and final demonstration

A Streamlit dashboard is sufficient. Show a selected recording, raw waveform, FFT spectrum, feature values, predicted class, model score, true label (when known), prediction timeline, and CPU/GPU timing. Replay both healthy and fault recordings, including held-out data. Label replay as replay, not live physical acquisition. Use a CLI/CSV pipeline first so dashboard bugs do not block CUDA development.

## 11. Deliverables for GitHub and resume

- Working C++/CUDA source, Python data/training scripts and reproducible CMake build.
- Data acquisition instructions, manifest, split definitions and model configuration.
- CPU reference, custom CUDA kernels, cuFFT integration and automated correctness tests.
- Trained model or reproducible training instructions; confusion matrix and evaluation report.
- Benchmark CSV, plots, profiling evidence and before/after optimization explanation.
- Dashboard screenshots and a short demo video demonstrating actual outputs.
- Architecture diagram, build/run commands, hardware/software versions, limitations and attribution.
- One independently implemented feature and an explanation of design trade-offs.

Resume template (replace placeholders only after measuring):

> Developed a C++/CUDA bearing fault diagnosis engine using custom parallel reduction and batched cuFFT; achieved [measured throughput] and [measured end-to-end speedup] on an RTX 3050, with [held-out macro-F1] on grouped CWRU recordings.

Do not claim RUL prediction, real-time hardware deployment, or performance improvements that have not been demonstrated.

## 12. Getting started now

Keep one independent project folder. No common learning workspace or pre-created folder tree is required. Add files/directories only as needed.

```bash
cd ~/GPU-Predictive-Maintenance
# Check existing tools (do not reinstall working CUDA)
g++ --version
nvcc --version
nvidia-smi
cmake --version
python3 --version
# Set up a local Python environment
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy pandas scikit-learn matplotlib
```

If venv creation fails due to a missing Ubuntu package, install `python3-venv` using apt and retry. Record installed versions after setup. Download the CWRU files described above; the first implementation task is to inspect one healthy and one faulty recording and plot time-domain data and FFT spectra, then extend to all four classes. Do not jump into model training before understanding the recorded signals. Add Streamlit only when building the dashboard.

For simple standalone CUDA checks on this machine, use native architecture compilation (`nvcc -std=c++17 -gencode arch=compute_86,code=sm_86 ...`). Basic kernel execution was verified earlier, but cuFFT and other newer toolkit features still require runtime testing against the installed driver. Do not assume full toolkit compatibility from that check alone.

When publishing, ignore `.venv/`, build outputs, downloaded datasets, large model files and credentials. Create a separate GitHub repository for this project; commit meaningful working milestones rather than every edit. The README is a design specification today; update it with actual build/run commands and measured results as modules are completed.

## 13. AI-assisted development approach

Use the coursebook as a reference, not a prerequisite checklist. Build a functional module, run it, inspect its output, solve errors, learn the relevant concepts and continue. For each important kernel be able to explain indexing, memory ownership, synchronization and the CPU equivalent. Keep a short record of bugs, root causes and fixes in the repository or notebook.

Starter prompt for the first module:

> Help me implement M1 of this README on Ubuntu 22.04. Use CWRU real vibration recordings, not invented fault data. Start with a small Python loader and plots for one healthy and one fault recording, inspect actual MAT keys and metadata, and then build a reusable manifest and CPU feature reference. Give me file contents and terminal commands one functional module at a time, explain key decisions, and provide tests. When I send errors, diagnose the root cause instead of replacing the whole project. Do not invent benchmark or model results. We will move to C++/CUDA once the CPU reference is validated.
## 14.github push

git add .
git commit -m "Describe the completed feature"
git push

## References

- CWRU official downloads: https://engineering.case.edu/bearingdatacenter/download-data-file
- Paderborn official dataset: https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter
- NASA IMS: https://data.nasa.gov/dataset/ims-bearings
- NVIDIA CUDA documentation: https://docs.nvidia.com/cuda/index.html
- NVIDIA cuFFT documentation: https://docs.nvidia.com/cuda/cufft/

Use documentation matching installed toolkit/library versions. The dataset landing pages were checked during planning; individual files have not been downloaded or inspected and no implementation, training or benchmark has been run for this new project yet.
