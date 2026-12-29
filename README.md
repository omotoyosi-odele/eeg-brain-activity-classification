# EEG brain activity classification

How much information disappears when a panel of experts is reduced to a single label? A unanimous seizure vote and a narrow seizure majority can produce the same class label. This project keeps the vote distribution across six EEG patterns and explores how a CNN–BiLSTM can learn from it.

[Study results](results/README.md) · [Data audit](01_data_exploration.ipynb) · [Preprocessing](02_preprocessing.ipynb) · [Training](03_model_training.ipynb) · [Evaluation](04_evaluation.ipynb)

**Study design** · 106,800 labelled windows from 1,950 patients. The data split keeps each patient in one partition. In the training set, experts disagreed on 51.76% of windows. The model learns from the full distribution of votes, and the evaluation compares both distributional agreement and consensus classification.

## Held-out results

The selected EfficientNet-B0 and bidirectional LSTM classified **5,379 of 10,680 windows correctly** across 193 unseen patients. Macro F1 fell from 0.5744 on validation to 0.4987 on test.

| Test metric | Equal weight per window | Equal total weight per patient |
|---|---:|---:|
| KL divergence ↓ | 0.9401 | 0.9502 |
| Accuracy | 50.37% | 56.02% |
| Macro F1 | 0.4987 | 0.4568 |

![Validation versus held-out test F1 for each class, by window and by patient weighting](results/held-out-f1.png)

**Why did accuracy fall?** Applying test class proportions to the validation recalls moves accuracy from 64.73% to 54.86%. The observed test accuracy was 50.37%. This [breakdown and error analysis](results/README.md#held-out-evaluation) shows how the mix of patterns affects the headline score. One patient contributed 75.7% of the test LPD windows.

## Does weighting improve agreement with experts?

I trained an EfficientNet-B0 with a two-layer bidirectional LSTM on 85,440 spectrogram windows. Both runs learned from six-class expert vote distributions. The baseline minimizes KL divergence. The second run uses soft cross-entropy with inverse class weights derived from the summed training vote proportions.

**I selected the unweighted KL checkpoint at epoch 4** for held-out evaluation. It gave the lowest validation KL, the primary criterion for matching the expert distributions. Both runs used the same patient-disjoint split. Only the selected checkpoint was evaluated on test.

| Validation weighting | Training objective | KL ↓ | Macro F1 ↑ | Accuracy |
|---|---|---:|---:|---:|
| Per window | Unweighted KL | **0.8522** | **0.5744** | **64.73%** |
| Per window | Weighted CE | 0.8875 | 0.5705 | 63.46% |
| Equal patient weight | Unweighted KL | **0.9769** | **0.5144** | **60.07%** |
| Equal patient weight | Weighted CE | 1.0736 | 0.5079 | 57.71% |

![Per-class validation F1 at epoch four comparing both training objectives under window and patient weighting](results/class-f1.png)

**The aggregate scores hide a trade-off.** Weighting raised LRDA recall from 12.34% to 24.94% but reduced LPD and Other F1. GPD was the strongest class by window-level F1. Giving each of the 194 validation patients equal total weight moved seizure into first place for both models.

[Training curves, confusion matrices and reproducible validation analysis](results/README.md)

## Why alignment matters

The original preprocessing used a single centre crop for every label attached to a recording. In the training metadata, 835 spectrogram IDs span multiple consensus classes. On one audited recording, switching from that crop to offset-specific ten-minute contexts produced nine distinct tensors from nine annotations. The earliest and latest windows still share 560 seconds. A controlled comparison is needed to measure the impact on generalization.

## Run the data audit

1. Obtain the [HMS competition data](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/data) and place the original training metadata or the saved training partition at `data/train.csv`. For the saved split, place labelled `val.csv` and `test.csv` alongside `train.csv` in `data/`. Spectrogram files are unnecessary for this step.
2. In a Python 3.11 environment, run `python -m pip install -r requirements.txt` and `python -m jupyter lab` from the repository root.
3. Run [01 · Data exploration](01_data_exploration.ipynb). It preserves supplied folds. For the full unsplit metadata it verifies the cohort and restores the reported partition assignments from [folds.json](folds.json). Set `restore_folds = False` only for a new GroupKFold experiment. It writes local manifests for the supplied partitions under `artifacts/splits/` and compares consensus counts, raw votes and normalized vote mass on the training partition.
4. For [02 · Preprocessing](02_preprocessing.ipynb), place the selected training Parquet file in `data/train_spectrograms/`. The notebook defaults to the first training row and saves local tensors under `artifacts/cache/v1/`.

### Reproduce the figures without training

Run `python results/compare.py` from the repository root using the included aggregate reports. This checks the confusion matrices and recreates all five comparison figures without a GPU or raw EEG data. To train from scratch, copy the split CSVs from `artifacts/splits/` to your chosen Drive folder. Use the labelled test partition generated by Notebook 01 for held-out evaluation.

## Train in Colab

[Open Notebook 03 in Colab](https://colab.research.google.com/github/omotoyosi-odele/eeg-brain-activity-classification/blob/main/03_model_training.ipynb). For private repositories, you can also download [the notebook](03_model_training.ipynb) and upload it in Colab.

- **Check** runs one optimizer step. Select the saved training CSV and the first example file, `353733.parquet`, together. This CPU check passed locally with random initialization.
- **Full** uses a GPU and pretrained weights. Place `train.csv`, `val.csv` and their spectrogram folders under `MyDrive/HMS/`. Leave the test partition out. Allow about 12 GiB of local cache space plus room for dependencies. Rerun with the same settings to resume from a completed epoch.
- The initial objective is unweighted KL. Compare consensus cross-entropy and inverse-mass soft cross-entropy using separate runs. Checkpoints and epoch metrics are written under `MyDrive/HMS/runs/`.

### Drive paths and the local cache

Set `DRIVE_FOLDER` to the folder containing the saved CSVs relative to My Drive. The default is `HMS`. Leave `SPECTROGRAM_FOLDER` empty to search under that folder, including nested directories and ZIP archives. If the recordings are elsewhere, enter their common folder relative to My Drive. Use original numeric Parquet filenames. Preprocessed NumPy arrays cannot restore omitted offsets.

The original training and validation partitions together require 9,984 spectrogram IDs on a fresh run. The notebook reports missing or ambiguous files before allocating the full cache. Colab stores the aligned tensors in `/content/eeg-cache` for the current runtime. Checkpoints persist in the chosen Drive folder under `runs/<run>/<objective>/`. Rebuild the cache after changing the source data.

## Evaluate a checkpoint

[Open Notebook 04 in Colab](https://colab.research.google.com/github/omotoyosi-odele/eeg-brain-activity-classification/blob/main/04_evaluation.ipynb). Match the training folder, run name and objective. The notebook verifies the training and validation metadata against the checkpoint before loading model weights. Compare validation KL, macro F1 and confusion matrices across runs. Once the model is selected, supply the labelled test partition and change `SPLIT` to `test` for the final evaluation.

The evaluation folder contains aggregate metrics, per-class scores and confusion matrices for both weighting schemes. Patient balancing gives each window weight 1 divided by the number of windows for that patient. No individual IDs are exported in the reports.

## What the split revealed

The [partition audit](01_data_exploration.ipynb) found no shared patient or recording IDs across 106,800 windows. One patient contributed 65% of validation GPD windows. That concentration motivates checking how well the classifier performs across patients alongside its overall window-level scores.

## Modelling approach

| Stage | Question | Status |
|---|---|---|
| [02 · Preprocessing](02_preprocessing.ipynb) | How can overlapping windows be cached without losing alignment with their labels? | Applied to training and validation |
| [03 · Model training](03_model_training.ipynb) | How should the model learn from disagreement between annotators? | Two runs completed |
| [04 · Evaluation](04_evaluation.ipynb) | Which classes benefit from weighting, and which suffer? | Validation and held-out evaluation complete |

## Project history

This independent reconstruction draws on a [collaborative EEG project](https://github.com/Shrunga7/Capstone_EEG_Harmful-Brain-Activity-classification). I led the project, developed the patient split, experimented with CNN–Transformer models and the initial CNN–LSTM, and reviewed modelling decisions.

The [original experiments](https://github.com/Shrunga7/Capstone_EEG_Harmful-Brain-Activity-classification/tree/Hybrid_Models) include two Transformer variants, an initial LSTM and loss-function tuning. The reconstruction focuses on offline classification, where the complete input window is available for bidirectional processing. The dashboard and cloud deployment remain in the original project.
