# EEG brain activity classification

**How well does a classifier generalize to new patients when experts disagree?** I trained a PyTorch model on EEG spectrograms from the [HMS dataset](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/data). Experts disagreed on **51.76% of training windows**, so I kept all six vote proportions as training targets. A narrow majority and a unanimous vote for seizure carry different information.

**Held-out performance across 193 unseen patients** · The CNN–BiLSTM achieved 50.37% accuracy and 0.499 macro F1 across 10,680 windows. The strongest constant prediction reached 21.06% accuracy and 0.058 macro F1.

| Prediction rule | Window accuracy | Macro F1 |
|---|---:|---:|
| Always seizure · most frequent training class | 17.89% | 0.051 |
| Always GRDA · most frequent test class, identified in hindsight | 21.06% | 0.058 |
| **EfficientNet-B0 + bidirectional LSTM** | **50.37%** | **0.499** |

The training majority is the baseline available before evaluation. The GRDA row gives the best accuracy any single constant class could achieve on this split. Giving each patient equal total weight reduced model macro F1 to **0.457**.

[Study results](results/README.md) · [Data audit](01_data_exploration.ipynb) · [Preprocessing](02_preprocessing.ipynb) · [Training](03_model_training.ipynb) · [Evaluation](04_evaluation.ipynb)

## From spectrogram to prediction

I led the [collaborative project](https://github.com/Shrunga7/Capstone_EEG_Harmful-Brain-Activity-classification), designed the patient split and experimented with CNN–Transformer and CNN–LSTM architectures. In this independent follow-up, I audited the preprocessing pipeline, retrained two models and evaluated the effect of patient representation on the results.

**The alignment bug.** A centre crop cached by recording ID gave every annotation in a recording the same input. In the training set, 835 spectrogram IDs covered 23,091 windows with more than one consensus class per recording. On one recording, nine different offsets produced the same tensor.

**The correction.** I selected a ten-minute window at each annotation’s offset before resizing, kept the four regional frequency groups separate during resizing and cached the aligned inputs for reuse across epochs. The same nine annotations yielded nine distinct tensors. The first and last windows still overlapped by 560 seconds, so I kept every patient within one split.

| Stage | Design decision |
|---|---|
| Input | Combine four 32-row regional spectrograms into one 128 × 256 input. |
| EfficientNet-B0 | Extract a 320 × 4 × 8 feature map. Average over height to preserve eight ordered time steps. |
| Two-layer bidirectional LSTM | Process the sequence in both directions. The full window is available for offline classification. |
| Classifier | Average the sequence outputs and predict probabilities for seizure, LPD, GPD, LRDA, GRDA and Other. |

## Did class weighting help?

I trained on 85,440 windows from 1,563 patients and validated on 10,680 windows from 194 different patients. I compared unweighted KL divergence with soft-target cross-entropy (CE) weighted by the inverse of each class’s total normalized vote mass. Both runs used the same split and architecture.

![Validation KL and macro F1 over seven epochs. Both runs reached minimum validation KL at epoch four.](results/training.png)

I selected **epoch 4 of the unweighted model** because it best matched the expert vote distributions by validation KL. Macro F1 measures agreement with the consensus class and peaked later. I unfroze the CNN and restarted the optimizer at a lower learning rate in the same epoch, so the change at epoch 4 cannot be attributed to either decision alone.

| Validation weighting | Training objective | KL ↓ | Macro F1 ↑ | Accuracy |
|---|---|---:|---:|---:|
| Per window | Unweighted KL | **0.8522** | **0.5744** | **64.73%** |
| Per window | Weighted CE | 0.8875 | 0.5705 | 63.46% |
| Equal patient weight | Unweighted KL | **0.9769** | **0.5144** | **60.07%** |
| Equal patient weight | Weighted CE | 1.0736 | 0.5079 | 57.71% |

![Per-class validation F1 at epoch four comparing both training objectives under window and patient weighting](results/class-f1.png)

Weighting **doubled LRDA recall from 12.34% to 24.94%**. It also increased LRDA false positives from 187 to 355 and reduced F1 for LPD and Other. The difference in overall window-level macro F1 was only 0.0039.

## How well did the model generalize?

Only the selected checkpoint was evaluated on the held-out set of 10,680 windows. No patient, EEG recording or spectrogram ID crossed partitions. For patient-balanced scores, each window receives weight equal to the reciprocal of its patient’s window count. I pooled those weighted counts before computing F1.

| Test metric | Equal weight per window | Equal total weight per patient |
|---|---:|---:|
| KL divergence ↓ | 0.9401 | 0.9502 |
| Accuracy | 50.37% | 56.02% |
| Macro F1 | 0.4987 | 0.4568 |

![Validation versus held-out test F1 for each class, by window and by patient weighting](results/held-out-f1.png)

**Class mix changed.** GPD fell from 28.60% of validation windows to 4.84% of test windows. LRDA, a harder class for the model, rose from 7.36% to 18.89%. Holding validation recall fixed for each class and applying the test proportions moves accuracy from 64.73% to 54.86%. Observed test accuracy was 50.37%. This calculation describes how the mix affects accuracy without establishing a cause.

**Patient concentration changed the interpretation.** One patient contributed 1,439 of 1,901 test LPD windows. LPD F1 fell from 0.553 to 0.263 when patients received equal total weight. Across all classes, patient balancing raised accuracy but lowered macro F1.

![Test confusion matrices. Rows show consensus classes and columns show predicted classes under both weighting schemes.](results/held-out-confusion.png)

**A recurring error** was between lateralized and generalized rhythmic delta activity. Among 2,017 LRDA windows, the model predicted GRDA 550 times and correctly identified LRDA 475 times. The same error pattern appeared in validation.

## Limitations and next experiments

- The results cover one split and one run per training objective. Repeated patient-grouped validation and patient-level bootstrap intervals would help quantify uncertainty.
- The alignment check establishes that different offsets produce distinct inputs. A controlled comparison against centre cropping is needed to measure any performance gain.
- The model missed 677 of 1,911 consensus seizure windows. This retrospective experiment does not establish clinical suitability. A follow-up could test whether preserving spatial information improves LRDA discrimination.

**Proposed validation experiment** · The encoder averages the four feature-map rows before the LSTM. This may blur differences between lateralized and generalized activity. A row can mix information from multiple input regions, so the four rows cannot be assumed to correspond to four anatomical regions. Compare mean pooling with `features.flatten(1, 2).transpose(1, 2)`, which keeps eight time steps and increases the LSTM input from 320 to 1,280 features. Include a projected 320-feature variant to check sensitivity to model capacity. Track LRDA recall, LRDA-to-GRDA errors, macro F1 and KL on validation only. This experiment has not been run.

[Detailed results and historical comparison](results/README.md) · [Rebuild the figures](results/compare.py)

## Reproduce the analysis

Run `python -m pip install -r requirements.txt` followed by `python results/compare.py` to verify aggregate classification metrics and regenerate all five figures without raw EEG data or a GPU.

<details>
<summary>Data preparation, Colab training and checkpoint evaluation</summary>

### Run the data audit

1. Obtain the [HMS competition data](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/data) and place the original training metadata or the saved training partition at `data/train.csv`. For the saved split, place labelled `val.csv` and `test.csv` alongside `train.csv` in `data/`. Spectrogram files are unnecessary for this step.
2. In a Python 3.11 environment, run `python -m pip install -r requirements.txt` and `python -m jupyter lab` from the repository root.
3. Run [01 · Data exploration](01_data_exploration.ipynb). It preserves supplied folds. For the full unsplit metadata it verifies the cohort and restores the reported partition assignments from [folds.json](folds.json). Set `restore_folds = False` only for a new GroupKFold experiment. It writes local manifests for the supplied partitions under `artifacts/splits/` and compares consensus counts, raw votes and normalized vote mass on the training partition.
4. For [02 · Preprocessing](02_preprocessing.ipynb), place the selected training Parquet file in `data/train_spectrograms/`. The notebook defaults to the first training row and saves local tensors under `artifacts/cache/v1/`.

Copy the split CSVs from `artifacts/splits/` to your chosen Drive folder. Use the labelled test partition generated by Notebook 01 for held-out evaluation.

### Train in Colab

[Open Notebook 03 in Colab](https://colab.research.google.com/github/omotoyosi-odele/eeg-brain-activity-classification/blob/main/03_model_training.ipynb). For private repositories, you can also download [the notebook](03_model_training.ipynb) and upload it in Colab.

- **Check** runs one optimizer step. Select the saved training CSV and the first example file, `353733.parquet`, together. This CPU check passed locally with random initialization.
- **Full** uses a GPU and pretrained weights. Place `train.csv`, `val.csv` and their spectrogram folders under `MyDrive/HMS/`. Leave the test partition out. Allow about 12 GiB of local cache space plus room for dependencies. Rerun with the same settings to resume from a completed epoch.
- Use `LOSS = "kl"` and `LOSS = "weighted_ce"` for the two reported runs. Checkpoints and epoch metrics are written under `MyDrive/HMS/runs/`.

### Drive paths and the local cache

Set `DRIVE_FOLDER` to the folder containing the saved CSVs relative to My Drive. The default is `HMS`. Leave `SPECTROGRAM_FOLDER` empty to search under that folder, including nested directories and ZIP archives. If the recordings are elsewhere, enter their common folder relative to My Drive. Use original numeric Parquet filenames. Preprocessed NumPy arrays cannot restore omitted offsets.

The original training and validation partitions together require 9,984 spectrogram IDs on a fresh run. The notebook reports missing or ambiguous files before allocating the full cache. Colab stores the aligned tensors in `/content/eeg-cache` for the current runtime. Checkpoints persist in the chosen Drive folder under `runs/<run>/<objective>/`. Rebuild the cache after changing the source data.

### Evaluate a checkpoint

[Open Notebook 04 in Colab](https://colab.research.google.com/github/omotoyosi-odele/eeg-brain-activity-classification/blob/main/04_evaluation.ipynb). Match the training folder, run name and objective. The notebook verifies the training and validation metadata against the checkpoint before loading model weights. Compare validation KL, macro F1 and confusion matrices across runs. Once the model is selected, supply the labelled test partition and change `SPLIT` to `test` for the final evaluation.

The evaluation folder contains aggregate metrics, per-class scores and confusion matrices for both weighting schemes. Patient balancing gives each window weight 1 divided by the number of windows for that patient. No individual IDs are exported in the reports.

</details>
