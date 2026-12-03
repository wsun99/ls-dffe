# Table 1: Quantitative comparison across benchmarks

Datasets: friedman_50d, superconductivity, ct_slice | seeds: [0, 1, 2, 3, 4] | mean ± std (sample std over seeds). ID and Extrap RMSE are normalized by sigma_ref (sd of the regime-A training targets) and AURC by sigma_ref^2, so both regimes share one scale per dataset. Latency excludes training.

| Dataset | Model | ID RMSE ↓ | ID R2 ↑ | AURC ↓ | Extrap RMSE ↓ | OOD AUROC ↑ | Latency (ms/q) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| friedman_50d | LS-DFFE (Ours) | 0.1156 ± 0.0130 | 0.9867 ± 0.0032 | 0.0079 ± 0.0016 | 0.7340 ± 0.0116 | 0.6874 ± 0.0276 | 0.0458 ± 0.0031 |
| friedman_50d | kNN Regressor | 0.4763 ± 0.0078 | 0.7770 ± 0.0109 | 0.2247 ± 0.0178 | 1.1499 ± 0.0063 | 0.5000 ± 0.0000 | 0.0100 ± 0.0001 |
| friedman_50d | HistGradientBoosting | 0.3201 ± 0.0072 | 0.8993 ± 0.0057 | 0.1036 ± 0.0065 | 0.8207 ± 0.0045 | 0.5000 ± 0.0000 | 0.0015 ± 0.0000 |
| friedman_50d | MC-Dropout MLP | 0.0763 ± 0.0027 | 0.9943 ± 0.0007 | 0.0036 ± 0.0001 | 0.3369 ± 0.0240 | 0.5745 ± 0.0246 | 0.1988 ± 0.0228 |
| friedman_50d | Gaussian Process | 0.1544 ± 0.0065 | 0.9765 ± 0.0021 | 0.0118 ± 0.0013 | 0.3653 ± 0.0020 | 0.7728 ± 0.0244 | 0.0453 ± 0.0044 |
| superconductivity | LS-DFFE (Ours) | 0.3422 ± 0.0059 | 0.8792 ± 0.0057 | 0.0535 ± 0.0033 | 1.1693 ± 0.0203 | 0.9087 ± 0.0057 | 0.0403 ± 0.0015 |
| superconductivity | kNN Regressor | 0.3572 ± 0.0084 | 0.8682 ± 0.0098 | 0.1198 ± 0.0127 | 1.2057 ± 0.0046 | 0.5000 ± 0.0000 | 0.0236 ± 0.0003 |
| superconductivity | HistGradientBoosting | 0.3232 ± 0.0060 | 0.8922 ± 0.0071 | 0.1021 ± 0.0118 | 1.1224 ± 0.0043 | 0.5000 ± 0.0000 | 0.0009 ± 0.0001 |
| superconductivity | MC-Dropout MLP | 0.3702 ± 0.0111 | 0.8584 ± 0.0119 | 0.0532 ± 0.0047 | 1.1497 ± 0.0361 | 0.9947 ± 0.0117 | 0.1618 ± 0.0106 |
| superconductivity | Gaussian Process | 0.4555 ± 0.0047 | 0.7860 ± 0.0101 | 0.3329 ± 0.0132 | 1.2113 ± 0.0046 | 0.9650 ± 0.0106 | 0.0479 ± 0.0057 |
| ct_slice | LS-DFFE (Ours) | 0.0497 ± 0.0234 | 0.9971 ± 0.0025 | 0.0007 ± 0.0012 | 1.8595 ± 0.0122 | 0.9593 ± 0.0164 | 0.0422 ± 0.0009 |
| ct_slice | kNN Regressor | 0.1863 ± 0.0304 | 0.9649 ± 0.0111 | 0.0321 ± 0.0137 | 1.6315 ± 0.0035 | 0.5000 ± 0.0000 | 0.0844 ± 0.0009 |
| ct_slice | HistGradientBoosting | 0.1578 ± 0.0126 | 0.9752 ± 0.0045 | 0.0248 ± 0.0035 | 1.9642 ± 0.0042 | 0.5000 ± 0.0000 | 0.0030 ± 0.0026 |
| ct_slice | MC-Dropout MLP | 0.0854 ± 0.0093 | 0.9927 ± 0.0016 | 0.0026 ± 0.0001 | 1.7841 ± 0.0232 | 0.9310 ± 0.0791 | 0.1635 ± 0.0068 |
| ct_slice | Gaussian Process | 0.2362 ± 0.0134 | 0.9446 ± 0.0070 | 0.0301 ± 0.0038 | 1.5869 ± 0.0034 | 0.8810 ± 0.1008 | 0.1240 ± 0.0036 |

## Errors in original target units

| Dataset | Model | ID RMSE (raw) ↓ | AURC (raw) ↓ | Extrap RMSE (raw) ↓ |
| :--- | :--- | :---: | :---: | :---: |
| friedman_50d | LS-DFFE (Ours) | 0.5628 ± 0.0641 | 0.1865 ± 0.0379 | 3.5732 ± 0.0722 |
| friedman_50d | kNN Regressor | 2.3186 ± 0.0346 | 5.3259 ± 0.4579 | 5.5972 ± 0.0000 |
| friedman_50d | HistGradientBoosting | 1.5580 ± 0.0332 | 2.4558 ± 0.1573 | 3.9949 ± 0.0000 |
| friedman_50d | MC-Dropout MLP | 0.3713 ± 0.0146 | 0.0856 ± 0.0022 | 1.6395 ± 0.1105 |
| friedman_50d | Gaussian Process | 0.7516 ± 0.0313 | 0.2783 ± 0.0291 | 1.7780 ± 0.0000 |
| superconductivity | LS-DFFE (Ours) | 11.5415 ± 0.1966 | 60.9104 ± 4.1313 | 39.4358 ± 0.8027 |
| superconductivity | kNN Regressor | 12.0480 ± 0.3050 | 136.1904 ± 14.1299 | 40.6593 ± 0.0000 |
| superconductivity | HistGradientBoosting | 10.9012 ± 0.2254 | 116.1409 ± 13.1105 | 37.8493 ± 0.0000 |
| superconductivity | MC-Dropout MLP | 12.4862 ± 0.3967 | 60.5760 ± 5.6565 | 38.7733 ± 1.2816 |
| superconductivity | Gaussian Process | 15.3614 ± 0.1795 | 378.5291 ± 14.0382 | 40.8485 ± 0.0000 |
| ct_slice | LS-DFFE (Ours) | 1.1062 ± 0.5221 | 0.3695 ± 0.5890 | 41.3605 ± 0.2937 |
| ct_slice | kNN Regressor | 4.1447 ± 0.6800 | 15.8841 ± 6.8311 | 36.2888 ± 0.0000 |
| ct_slice | HistGradientBoosting | 3.5109 ± 0.2861 | 12.2939 ± 1.7619 | 43.6892 ± 0.0000 |
| ct_slice | MC-Dropout MLP | 1.8997 ± 0.2110 | 1.2863 ± 0.0596 | 39.6826 ± 0.4363 |
| ct_slice | Gaussian Process | 5.2549 ± 0.3045 | 14.8718 ± 1.8839 | 35.2980 ± 0.0000 |
