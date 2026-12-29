# Validation results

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

Run `python results/compare.py` from the repository root after installing the project requirements. The script reads [aggregate Colab exports](validation/), verifies precision, recall, F1 and accuracy from all four confusion matrices, and checks window-level metrics against the checkpoint histories. The KL values come from the exported probability-based evaluation. Class counts alone cannot reproduce them.

## Historical comparison

These earlier runs used a different preprocessing pipeline and are excluded from checkpoint selection.

The archived reports summarize 10,680 validation examples per run. Both report a macro F1 of 0.57 at two decimal places. The per-class changes tell a more useful story.

| Archived run | Accuracy | Macro F1 | LPD F1 | LRDA F1 | GRDA F1 |
|---|---:|---:|---:|---:|---:|
| [KL v2](https://github.com/Shrunga7/Capstone_EEG_Harmful-Brain-Activity-classification/blob/main/KL_report_CNN_LSTM_KLD_v2.png) | 0.63 | 0.57 | 0.42 | 0.30 | 0.73 |
| [Weighted KL v1](https://github.com/Shrunga7/Capstone_EEG_Harmful-Brain-Activity-classification/blob/main/KL_report_CNN_LSTM_weightedKL_v1.png) | 0.64 | 0.57 | 0.63 | 0.27 | 0.63 |

LPD F1 rose by 0.21 while GRDA F1 fell by 0.10. These historical runs motivate a controlled comparison with identical splits, initialization and checkpoint selection. The archived training notebook pairs a KL v2 name with a weighted loss implementation, so the report labels alone cannot establish which change caused the difference.
