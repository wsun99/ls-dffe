# Ablation: LS-DFFE encoder and rule-base components (Sec. 4.4)

Datasets: superconductivity | seeds: [0, 1, 2, 3, 4] | mean ± std (sample std over seeds). ID and Extrap RMSE are normalized by sigma_ref (sd of the regime-A training targets) and AURC by sigma_ref^2, so both regimes share one scale per dataset. Latency excludes training.

| Dataset | Model | ID RMSE ↓ | ID R2 ↑ | AURC ↓ | Extrap RMSE ↓ | OOD AUROC ↑ | Latency (ms/q) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| superconductivity | Unsupervised AE (λ_sup=0, d=5) | 0.3672 ± 0.0081 | 0.8610 ± 0.0069 | 0.0579 ± 0.0053 | 1.2494 ± 0.0225 | 0.7388 ± 0.0518 | 0.0387 ± 0.0007 |
| superconductivity | Supervised probe (λ_sup=1, d=20) | 0.3422 ± 0.0059 | 0.8792 ± 0.0057 | 0.0535 ± 0.0033 | 1.1693 ± 0.0203 | 0.9087 ± 0.0057 | 0.0401 ± 0.0008 |
| superconductivity | No secant loss (λ_sec=0, d=20) | 0.3341 ± 0.0086 | 0.8850 ± 0.0036 | 0.0588 ± 0.0050 | 1.1029 ± 0.0171 | 0.9270 ± 0.0073 | 0.0402 ± 0.0011 |
| superconductivity | Dual closeness (b₂=1.5, d=20) | 0.3719 ± 0.0057 | 0.8574 ± 0.0062 | 0.0611 ± 0.0051 | 1.1863 ± 0.0347 | 0.9144 ± 0.0028 | 0.0411 ± 0.0009 |

## Errors in original target units

| Dataset | Model | ID RMSE (raw) ↓ | AURC (raw) ↓ | Extrap RMSE (raw) ↓ |
| :--- | :--- | :---: | :---: | :---: |
| superconductivity | Unsupervised AE (λ_sup=0, d=5) | 12.3830 ± 0.2636 | 65.8734 ± 6.2116 | 42.1349 ± 0.7600 |
| superconductivity | Supervised probe (λ_sup=1, d=20) | 11.5415 ± 0.1966 | 60.9104 ± 4.1313 | 39.4358 ± 0.8027 |
| superconductivity | No secant loss (λ_sec=0, d=20) | 11.2674 ± 0.2579 | 66.8676 ± 6.0431 | 37.1927 ± 0.5389 |
| superconductivity | Dual closeness (b₂=1.5, d=20) | 12.5409 ± 0.1835 | 69.5244 ± 6.2194 | 40.0083 ± 1.3066 |
