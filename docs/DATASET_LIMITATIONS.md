# Dataset Methodology and Limitations

## Data Source

Case Western Reserve University Bearing Data Center

https://engineering.case.edu/bearingdatacenter/welcome

## Training Dataset

- 16 original recordings
- 450 non-overlapping vibration windows
- 4096 samples per window
- Four bearing conditions
- Motor loads: 0, 1, 2 and 3 HP
- Training defect diameter: 0.007 inch

## Sampling Frequency

Drive-end fault recordings are from the documented
12 kHz dataset.

Healthy baseline recordings 97-100 are treated as
48 kHz and resampled to 12 kHz using polyphase
resampling.

This assumption follows the dataset grouping used
by Smith and Randall (2015).

Conflicting sampling-frequency descriptions exist
in published literature. The original healthy
sampling frequency has not been conclusively
verified.

Acquisition-rate differences may introduce
class-dependent preprocessing artifacts.

## Development Evaluation

Leave-one-motor-load-out cross-validation was used.

Original recordings were kept separate between
training and validation folds.

Synthetic Gaussian noise and sensor gain
variations were used for robustness experiments.

These results do not establish generalization
to different physical bearing defects.

## Unseen Defect Size Evaluation

- 24 additional recordings
- 696 vibration windows
- Defect sizes: 0.014 and 0.021 inch
- Models frozen before evaluation
- No retraining performed
- No overlap with training recording IDs

### Random Forest

Accuracy: 61.49%
Macro F1: 60.38%
Recording-level accuracy: 66.67%
False healthy predictions: 0/696

### CUDA Logistic Regression

Accuracy: 54.74%
Macro F1: 56.27%
Recording-level accuracy: 54.17%
False healthy predictions: 6/696

CPU-CUDA prediction agreement: 100%

Maximum probability error: 1.543040e-06

## Limitations

- Limited number of independent recordings.
- Training uses only one physical defect size.
- Independent evaluation contains no healthy samples.
- Dataset-specific structural resonances may
  influence classification.
- Healthy source sampling frequency is uncertain.
- Synthetic noise does not represent every
  industrial disturbance.
- Model probabilities are not calibrated.
- No physical sensor deployment has been tested.
- Remaining useful life prediction is not implemented.

## Future Improvements

- Sampling-rate sensitivity analysis.
- Multi-defect-size training.
- Independent machine and bearing validation.
- Domain adaptation.
- Order-tracking and improved envelope features.
- Physical accelerometer integration.
- Remaining useful life estimation.
