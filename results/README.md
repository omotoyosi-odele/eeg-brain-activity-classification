# What changed with weighting?

The archived reports summarize 10,680 validation examples per run. Both report a macro F1 of 0.57 at two decimal places. The per-class changes tell a more useful story.

| Archived run | Accuracy | Macro F1 | LPD F1 | LRDA F1 | GRDA F1 |
|---|---:|---:|---:|---:|---:|
| [KL v2](https://github.com/Shrunga7/Capstone_EEG_Harmful-Brain-Activity-classification/blob/main/KL_report_CNN_LSTM_KLD_v2.png) | 0.63 | 0.57 | 0.42 | 0.30 | 0.73 |
| [Weighted KL v1](https://github.com/Shrunga7/Capstone_EEG_Harmful-Brain-Activity-classification/blob/main/KL_report_CNN_LSTM_weightedKL_v1.png) | 0.64 | 0.57 | 0.63 | 0.27 | 0.63 |

LPD F1 rose by 0.21 while GRDA F1 fell by 0.10. These historical runs motivate a controlled comparison with identical splits, initialization and checkpoint selection. The archived training notebook pairs a KL v2 name with a weighted loss implementation, so the report labels alone cannot establish which change caused the difference.
