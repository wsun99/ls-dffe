"""
LS-DFFE Step 1: secant-consistent encoder (paper Sec. 3.2) -- training, saving and loading.

A checkpoint stores everything Step 2 (inference, see ls_dffe.py) needs, so the two steps can run
independently:
  * the encoder configuration and weights,
  * the encoded latent case base z_i = f_theta(x_i) with its targets y_i,
  * a fingerprint of the training data, so Step 2 can verify it is paired with the right split.
"""
import dataclasses
import hashlib
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from common import compute_secant_loss

# Bump when the encoder architecture or training loop changes, so existing checkpoints are not reused.
ENCODER_VERSION = 1
CHECKPOINT_FORMAT = 2          # 2 adds "case_ids" (row ids of the case base)
READABLE_FORMATS = (1, 2)


class SecantAutoencoder(nn.Module):
    """
    Encoder-Decoder with a linear skip connection and a supervised linear
    readout head to align latent directions with target gradients.
    """
    def __init__(self, input_dim: int, latent_dim: int = 20, hidden_dim: int = 128):
        super().__init__()
        self.encoder_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim)
        )
        self.encoder_skip = nn.Linear(input_dim, latent_dim)

        self.decoder_net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, input_dim)
        )
        self.decoder_skip = nn.Linear(latent_dim, input_dim)

        # Supervised linear probe: encourages globally linear target gradients in latent space
        self.linear_head = nn.Linear(latent_dim, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder_net(x) + self.encoder_skip(x)

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        x_hat = self.decoder_net(z) + self.decoder_skip(z)
        y_lin = self.linear_head(z)
        return z, x_hat, y_lin


@dataclass(frozen=True)
class EncoderConfig:
    """Every hyperparameter that changes the trained encoder. Changing any of them requires retraining."""
    input_dim: int
    latent_dim: int = 20
    hidden_dim: int = 128
    lambda_rec: float = 0.25
    lambda_sup: float = 1.0
    lambda_sec: float = 0.5
    k_local: int = 8
    delta: float = 1e-6
    epochs: int = 80
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: Optional[int] = None

    def key(self) -> str:
        """Short stable hash identifying this configuration (used in checkpoint file names)."""
        payload = json.dumps({"version": ENCODER_VERSION, **asdict(self)}, sort_keys=True)
        return hashlib.sha1(payload.encode()).hexdigest()[:10]


ENCODER_FIELDS = {f.name for f in dataclasses.fields(EncoderConfig)}


def data_fingerprint(X: np.ndarray, y: np.ndarray) -> str:
    h = hashlib.sha1()
    h.update(np.ascontiguousarray(X, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(y, dtype=np.float32).tobytes())
    return h.hexdigest()[:16]


def encode_numpy(model: SecantAutoencoder, X: np.ndarray, device: str = "cpu") -> np.ndarray:
    model.eval()
    with torch.no_grad():
        z = model.encode(torch.tensor(X, dtype=torch.float32).to(device))
    return z.cpu().numpy().astype(np.float32)


def train_secant_encoder(X: np.ndarray, y: np.ndarray, config: EncoderConfig, device: str = "cpu") -> SecantAutoencoder:
    """Trains f_theta with L = l_rec*L_rec + l_sup*L_sup + l_sec*L_sec (paper Sec. 3.2)."""
    if config.seed is not None:
        torch.manual_seed(config.seed)
    model = SecantAutoencoder(config.input_dim, config.latent_dim, config.hidden_dim).to(device)

    X_tensor = torch.tensor(X.astype(np.float32), dtype=torch.float32)
    y_tensor = torch.tensor(y.reshape(-1, 1).astype(np.float32), dtype=torch.float32)
    loader = DataLoader(TensorDataset(X_tensor, y_tensor), batch_size=config.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    model.train()
    for _ in range(config.epochs):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()

            z, x_hat, y_lin = model(bx)
            loss_rec = F.mse_loss(x_hat, bx)
            loss_sup = F.mse_loss(y_lin, by)
            loss_sec = compute_secant_loss(z, by, k_local=min(config.k_local, bx.shape[0] - 2), delta=config.delta)

            loss = config.lambda_rec * loss_rec + config.lambda_sup * loss_sup + config.lambda_sec * loss_sec
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    return model


def save_encoder(path, model: SecantAutoencoder, config: EncoderConfig, X: np.ndarray, y: np.ndarray,
                 meta: Optional[dict] = None, device: str = "cpu", case_ids=None) -> Path:
    """
    Saves the encoder plus the encoded case base built from the training data (X, y).
    `case_ids` are the row ids of X (e.g. primary keys); explanations report them so every rule can be
    traced back to a real record. Defaults to 0..n-1.
    """
    path = Path(path)
    case_ids = np.arange(len(X)) if case_ids is None else np.asarray(case_ids)
    if case_ids.shape != (len(X),):
        raise ValueError(f"case_ids must have shape ({len(X)},), got {case_ids.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    z_raw = encode_numpy(model, X, device)
    torch.save({
        "format": CHECKPOINT_FORMAT,
        "encoder_version": ENCODER_VERSION,
        "config": asdict(config),
        "config_key": config.key(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "z_case_base": torch.from_numpy(z_raw),
        "y_case_base": torch.from_numpy(np.asarray(y, dtype=np.float32).reshape(-1)),
        "case_ids": torch.from_numpy(case_ids.astype(np.int64)),
        "train_fingerprint": data_fingerprint(X, y),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "meta": dict(meta or {}),
    }, path)
    return path


def add_case_ids(path, case_ids, X: np.ndarray, y: np.ndarray) -> bool:
    """
    Backfills row ids into a checkpoint written before they were stored (format 1), without retraining.
    (X, y) must be the encoder's training data; the stored fingerprint guarantees the ids line up with
    the stored case base. Returns True if the file was updated, False if it already had ids.
    """
    path = Path(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if "case_ids" in ckpt:
        return False
    if ckpt["train_fingerprint"] != data_fingerprint(X, y):
        raise ValueError(f"{path}: data does not match the checkpoint's training data; cannot attach ids")
    case_ids = np.asarray(case_ids)
    if case_ids.shape != (ckpt["z_case_base"].shape[0],):
        raise ValueError(f"{path}: expected {ckpt['z_case_base'].shape[0]} ids, got {case_ids.shape}")
    ckpt["case_ids"] = torch.from_numpy(case_ids.astype(np.int64))
    ckpt["format"] = CHECKPOINT_FORMAT
    torch.save(ckpt, path)
    return True


def load_encoder(path, device: str = "cpu"):
    """Returns (model, config, checkpoint dict). Safe to call with torch's weights_only loader."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=True)
    if ckpt.get("format") not in READABLE_FORMATS:
        raise ValueError(f"{path}: unsupported checkpoint format {ckpt.get('format')}")
    if ckpt.get("encoder_version") != ENCODER_VERSION:
        raise ValueError(f"{path}: encoder version {ckpt.get('encoder_version')} != current {ENCODER_VERSION}; retrain it")
    config = EncoderConfig(**ckpt["config"])
    model = SecantAutoencoder(config.input_dim, config.latent_dim, config.hidden_dim).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, config, ckpt
