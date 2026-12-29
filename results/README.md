# EEG model evaluation

## Held-out evaluation

The unweighted KL model from epoch 4 was selected using validation KL before test inference. The test set consists of 10,680 windows from 193 patients with no patient overlap with training or validation. Only this checkpoint was evaluated on test.

| Weighting | Split | KL ↓ | Accuracy | Macro F1 |
|---|---|---:|---:|---:|
| Window | Validation | 0.8522 | 64.73% | 0.5744 |
| Window | Test | 0.9401 | 50.37% | 0.4987 |
| Equal patient | Validation | 0.9769 | 60.07% | 0.5144 |
| Equal patient | Test | 0.9502 | 56.02% | 0.4568 |

KL compares predicted distributions with vote proportions. Accuracy and macro F1 use the highest-probability class and expert consensus. Each patient contributes equal total weight to the patient-balanced confusion matrix. Metrics are computed after pooling those counts.

### How much did the class mix matter?

GPD represented 28.60% of validation windows and 4.84% of test windows. LRDA rose from 7.36% to 18.89%. The model had substantially higher validation recall for GPD than LRDA.

Holding each validation class recall fixed and weighting by test class proportions gives **54.86%** accuracy. In this order of comparison, the class mix accounts arithmetically for 9.87 percentage points of the 14.36-point gap. Changes in class-specific recall account for the remaining 4.50 points, subject to rounding. This is a descriptive decomposition. Changing the reference split changes the allocation, and neither component identifies a cause.

![Validation and test F1 for each class under both evaluation schemes](held-out-f1.png)

| Test consensus | Windows | Precision | Recall | F1 | Patient-balanced F1 |
|---|---:|---:|---:|---:|---:|
| Seizure | 1,911 | 0.743 | 0.646 | 0.691 | 0.704 |
| LPD | 1,901 | 0.589 | 0.522 | 0.553 | 0.263 |
| GPD | 517 | 0.446 | 0.509 | 0.475 | 0.412 |
| LRDA | 2,017 | 0.357 | 0.235 | 0.284 | 0.232 |
| GRDA | 2,249 | 0.536 | 0.638 | 0.583 | 0.641 |
| Other | 2,085 | 0.358 | 0.470 | 0.406 | 0.488 |

### Error analysis

![Test confusion matrices normalized within each consensus class](held-out-confusion.png)

- **LPD** had the largest change when balancing patients. One patient contributed 1,439 of 1,901 LPD windows. The class share fell from 17.80% to 2.99% after balancing. Both precision and recall declined. Aggregate reports cannot isolate that patient's individual performance.
- **LRDA** was predicted as GRDA 550 times, more often than the 475 correct LRDA predictions. This error also appeared in validation.
- **Seizure** had the highest F1 under both weighting schemes, but the classifier missed 677 of 1,911 consensus seizure windows. These are retrospective window-level results, with overlapping contexts. They do not establish clinical suitability.

## Validation comparison

## Checkpoint selection

Both runs reached their minimum unweighted validation KL at epoch 4 and stopped at epoch 7. The CNN was unfrozen and the optimizer restarted at a lower learning rate for epoch 4. Training KL kept falling afterward while validation KL remained above its minimum. The simultaneous changes prevent isolating the effect of unfreezing.

![Validation KL and macro F1 across seven epochs](training.png)

The highest validation macro F1 occurred later in both runs (0.5840 at epoch 6 for KL and 0.5798 at epoch 7 for weighted CE). All scores below use the KL-selected checkpoints. A single run per objective cannot establish whether small differences persist across seeds.

## Where class weighting helped

| Consensus class | Windows | Window F1, KL | Window F1, weighted CE | Patient-balanced F1, KL | Patient-balanced F1, weighted CE |
|---|---:|---:|---:|---:|---:|
| Seizure | 1,906 | 0.725 | 0.725 | 0.710 | 0.708 |
| LPD | 1,418 | 0.611 | 0.547 | 0.472 | 0.447 |
| GPD | 3,055 | 0.805 | 0.832 | 0.493 | 0.507 |
| LRDA | 786 | 0.181 | 0.293 | 0.225 | 0.297 |
| GRDA | 2,046 | 0.685 | 0.655 | 0.700 | 0.663 |
| Other | 1,469 | 0.439 | 0.371 | 0.486 | 0.426 |

![Row-normalized validation confusion matrices for the two objectives](confusion.png)

**LRDA** had the largest F1 gain. Correct predictions rose from 97 to 196 of 786 windows. False positives also rose from 187 to 355. The most common error for both models was assigning LRDA to GRDA (413 and 355 windows respectively).

**LPD** received a higher training weight, yet its window recall fell from 49.72% to 44.01%. Weighting a class more heavily does not guarantee that it will be recognized more reliably.

## Why patient weighting matters

The [split audit](../01_data_exploration.ipynb) found that one person contributed 1,988 of 3,055 GPD windows. Giving every window weight 1 divided by its patient's window count changes the effective share of GPD from 28.60% to 4.52%. These scores come from pooling weighted counts before computing F1.

For the KL model, GPD precision fell from 83.82% to 42.97% and recall from 77.35% to 57.82%. Both the class mix and the influence of individual recordings changed. The aggregate reports cannot isolate the effect of that one patient. That would require predictions linked to patients and a leave-one-patient-out sensitivity analysis.

## Reproduce the figures

Run `python results/compare.py` from the repository root after installing the project requirements. The script reads [validation exports](validation/) and [test exports](test/), verifies precision, recall, F1 and accuracy from all six confusion matrices, and checks window-level metrics against the checkpoint histories. The KL values come from the exported probability-based evaluation. Class counts alone cannot reproduce them.

## Historical comparison

These earlier runs used a different preprocessing pipeline and are excluded from checkpoint selection.

The archived reports summarize 10,680 validation examples per run. Both report a macro F1 of 0.57 at two decimal places. The per-class changes tell a more useful story.

| Archived run | Accuracy | Macro F1 | LPD F1 | LRDA F1 | GRDA F1 |
|---|---:|---:|---:|---:|---:|
| [KL v2](https://github.com/Shrunga7/Capstone_EEG_Harmful-Brain-Activity-classification/blob/main/KL_report_CNN_LSTM_KLD_v2.png) | 0.63 | 0.57 | 0.42 | 0.30 | 0.73 |
| [Weighted KL v1](https://github.com/Shrunga7/Capstone_EEG_Harmful-Brain-Activity-classification/blob/main/KL_report_CNN_LSTM_weightedKL_v1.png) | 0.64 | 0.57 | 0.63 | 0.27 | 0.63 |

LPD F1 rose by 0.21 while GRDA F1 fell by 0.10. These historical runs motivate a controlled comparison with identical splits, initialization and checkpoint selection. The archived training notebook pairs a KL v2 name with a weighted loss implementation, so the report labels alone cannot establish which change caused the difference.
