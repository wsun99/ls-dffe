"""
Encoder / rule-base ablation for LS-DFFE (paper Sec. 4.4).

Paper rows:
  * Unsupervised secant AE  (lambda_sup = 0, d = 5)
  * Supervised linear probe (lambda_sup = 1, d = 20)   <- full LS-DFFE
Extra rows isolating individual components:
  * No secant regularizer   (lambda_sec = 0, d = 20)
  * Dual closeness          (b_close_nbr = 1.5 -> w_ij = mu_close* . mu_close_nbr . mu_par)

The dual-closeness row only changes inference parameters, so it reuses the default encoder
checkpoint; the other variants have their own encoder configs and therefore their own checkpoints.

Usage:
  python train_encoder.py --ablation --datasets superconductivity   # Step 1 (optional; auto-trains otherwise)
  python ablation.py                                                # Step 2: superconductivity, seeds 0-4
  python ablation.py --datasets friedman_50d --seeds 0 1
"""
import argparse

from main import add_common_args, run_suite

ABLATION_SPECS = [
    ("Unsupervised AE (λ_sup=0, d=5)", "lsdffe", {"lambda_sup": 0.0, "latent_dim": 5}),
    ("Supervised probe (λ_sup=1, d=20)", "lsdffe", {"lambda_sup": 1.0, "latent_dim": 20}),
    ("No secant loss (λ_sec=0, d=20)", "lsdffe", {"lambda_sup": 1.0, "latent_dim": 20, "lambda_sec": 0.0}),
    ("Dual closeness (b₂=1.5, d=20)", "lsdffe", {"lambda_sup": 1.0, "latent_dim": 20, "b_close_nbr": 1.5}),
]


if __name__ == "__main__":
    ap = add_common_args(argparse.ArgumentParser(description="LS-DFFE ablation (paper Sec. 4.4), Step 2."),
                         default_datasets=["superconductivity"])
    args = ap.parse_args()
    run_suite(args.datasets, args.seeds, ABLATION_SPECS, args.out_dir, "ablation",
              title="Ablation: LS-DFFE encoder and rule-base components (Sec. 4.4)",
              ckpt_dir=args.ckpt_dir, encoder_mode=args.encoder_mode)
