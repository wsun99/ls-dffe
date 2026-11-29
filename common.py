import torch
import torch.nn.functional as F

def compute_secant_loss(z: torch.Tensor, y: torch.Tensor, k_local: int = 8, delta: float = 1e-6) -> torch.Tensor:
    """
    Computes L_sec over local neighborhoods within a mini-batch:
    Ensures directional slopes along latent secant vectors remain locally consistent.
    """
    batch_size = z.shape[0]
    if batch_size <= k_local + 1:
        return torch.tensor(0.0, device=z.device)

    # Pairwise latent distances: (B, B)
    dist_matrix = torch.cdist(z, z, p=2)
    # Get k_local nearest neighbors excluding self (index 0)
    _, nn_idx = torch.topk(dist_matrix, k=k_local + 1, largest=False)
    nn_idx = nn_idx[:, 1:]  # (B, k_local)

    # Anchor points z_i: (B, 1, d), Neighbors z_j: (B, k_local, d)
    z_i = z.unsqueeze(1)
    z_j = z[nn_idx]
    y_i = y.view(-1, 1)
    y_j = y[nn_idx].squeeze(-1)

    # Secant vectors v_ij = z_j - z_i: (B, k_local, d)
    v_ij = z_j - z_i
    v_norm = torch.norm(v_ij, dim=-1) + delta  # (B, k_local)
    slopes = (y_j - y_i) / v_norm              # (B, k_local)

    # Paper Eq. (L_sec): for anchor i, reference neighbor j (= nearest) and each other neighbor k,
    # penalize || s_ik - s_ij * cos(theta_ijk) ||^2
    v_0 = v_ij[:, 0:1, :]                      # (B, 1, d)
    norm_0 = v_norm[:, 0:1]                    # (B, 1)
    slope_0 = slopes[:, 0:1]                   # (B, 1)

    v_rest = v_ij[:, 1:, :]                    # (B, k_local-1, d)
    norm_rest = v_norm[:, 1:]                  # (B, k_local-1)
    slope_rest = slopes[:, 1:]                 # (B, k_local-1)

    cos_theta = torch.sum(v_0 * v_rest, dim=-1) / (norm_0 * norm_rest + delta)
    sec_loss = F.mse_loss(slope_rest, slope_0 * cos_theta)
    return sec_loss
