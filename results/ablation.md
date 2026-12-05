# Ablation: LS-DFFE encoder and rule-base components (Sec. 4.4)

Datasets: superconductivity | seeds: [0, 1, 2, 3, 4] | mean ± std (sample std over seeds). ID and Extrap RMSE are normalized by sigma_ref (sd of the regime-A training targets) and AURC by sigma_ref^2, so both regimes share one scale per dataset. Latency excludes training.

| Dataset | Model | ID RMSE ↓ | ID R2 ↑ | AURC ↓ | Extrap RMSE ↓ | OOD AUROC ↑ | Latency (ms/q) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| superconductivity | Unsupervised AE (λ_sup=0, d=5) | 0.3667 ± 0.0076 | 0.8613 ± 0.0072 | 0.0579 ± 0.0053 | 1.2491 ± 0.0229 | 0.7388 ± 0.0518 | 0.0390 ± 0.0012 |
| superconductivity | Supervised probe (λ_sup=1, d=20) | 0.3424 ± 0.0058 | 0.8791 ± 0.0056 | 0.0535 ± 0.0033 | 1.1688 ± 0.0212 | 0.9087 ± 0.0057 | 0.0398 ± 0.0007 |
| superconductivity | No secant loss (λ_sec=0, d=20) | 0.3342 ± 0.0087 | 0.8849 ± 0.0037 | 0.0588 ± 0.0050 | 1.0970 ± 0.0162 | 0.9270 ± 0.0073 | 0.0405 ± 0.0019 |
| superconductivity | Dual closeness (b₂=1.5, d=20) | 0.3720 ± 0.0056 | 0.8573 ± 0.0061 | 0.0611 ± 0.0051 | 1.1855 ± 0.0351 | 0.9144 ± 0.0028 | 0.0401 ± 0.0008 |

## Errors in original target units

| Dataset | Model | ID RMSE (raw) ↓ | AURC (raw) ↓ | Extrap RMSE (raw) ↓ |
| :--- | :--- | :---: | :---: | :---: |
| superconductivity | Unsupervised AE (λ_sup=0, d=5) | 12.3660 ± 0.2515 | 65.8732 ± 6.2115 | 42.1252 ± 0.7743 |
| superconductivity | Supervised probe (λ_sup=1, d=20) | 11.5466 ± 0.1914 | 60.9105 ± 4.1313 | 39.4176 ± 0.8307 |
| superconductivity | No secant loss (λ_sec=0, d=20) | 11.2683 ± 0.2603 | 66.8675 ± 6.0435 | 36.9943 ± 0.5165 |
| superconductivity | Dual closeness (b₂=1.5, d=20) | 12.5447 ± 0.1799 | 69.5245 ± 6.2194 | 39.9818 ± 1.3195 |
