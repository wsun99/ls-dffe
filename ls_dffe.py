"""
LS-DFFE Step 2: case-based fuzzy inference over a trained latent encoder (paper Sec. 3.3-3.5).

Typical use (Step 1 = encode.py / train_encoder.py):
    dffe = LatentSpaceDFFE.from_checkpoint("checkpoints/.../A-<key>.pt", k_neighbors=12, b_close_query=1.5)
    y_hat, rho = dffe.predict(X_query)

All parameters of this class only affect inference, so they can be tuned without retraining the encoder.
"""
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

from encode import SecantAutoencoder, encode_numpy, load_encoder

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False


class LatentSpaceDFFE:
    """
    Latent-Space Dynamic Fuzzy-Reasoning-Based Function Estimator (LS-DFFE) inference engine.
    Holds a trained encoder, the latent case base, and the HNSW index; synthesizes rules per query.
    Inputs and targets are expected to be standardized by the caller (paper Sec. 3.1).
    """
    def __init__(
        self,
        encoder: SecantAutoencoder,
        k_neighbors: int = 12,
        m_active_rules: int = 15,
        a_parallel: float = 5.0,
        b_close_query: float = 1.5,
        b_close_nbr: float = 0.0,
        gamma_consensus: float = 2.0,
        normalize_latent: bool = True,
        hnsw_m: int = 32,
        hnsw_ef: int = 64,
        delta: float = 1e-6,
        device: str = "cpu"
    ):
        self.encoder = encoder.eval()
        self.K = k_neighbors
        self.M = m_active_rules
        self.a = a_parallel
        self.b1 = b_close_query  # query-to-anchor closeness decay (paper b)
        # Optional neighbor-to-anchor closeness decay. 0 (default) disables the term, giving the
        # single-closeness rule w_ij = mu_close*(i) * mu_par(i, j); ablations showed it performs better.
        self.b2 = b_close_nbr
        self.gamma = gamma_consensus
        self.normalize_latent = normalize_latent
        self.hnsw_m = hnsw_m
        self.hnsw_ef = hnsw_ef
        self.delta = delta
        self.device = device

        self.scaler_z = StandardScaler()
        self.index = None
        self.z_case_base = None
        self.y_case_base = None
        self.case_ids = None
        self.sigma_y = 1.0
        self.encoder_config = None
        self.checkpoint_meta = {}

    @classmethod
    def from_checkpoint(cls, path, expected_fingerprint: Optional[str] = None, device: str = "cpu",
                        case_ids=None, **inference_params):
        """
        Loads a Step-1 checkpoint (encoder + stored latent case base) and builds the index.
        If `expected_fingerprint` is given, it must match the data the encoder was trained on.
        Row ids stored in the checkpoint take precedence; `case_ids` is the fallback for older
        checkpoints that have none.
        """
        encoder, config, ckpt = load_encoder(path, device=device)
        if expected_fingerprint is not None and ckpt["train_fingerprint"] != expected_fingerprint:
            raise ValueError(f"{path}: encoder was trained on different data "
                             f"(fingerprint {ckpt['train_fingerprint']} != {expected_fingerprint})")
        dffe = cls(encoder, device=device, **inference_params)
        dffe.encoder_config = config
        dffe.checkpoint_meta = {"path": str(Path(path)), **ckpt.get("meta", {})}
        if "case_ids" in ckpt:
            case_ids = ckpt["case_ids"].numpy()
        dffe.set_case_base(ckpt["z_case_base"].numpy(), ckpt["y_case_base"].numpy(), case_ids)
        return dffe

    def build_case_base(self, X: np.ndarray, y: np.ndarray, case_ids=None):
        """Encodes (X, y) with the frozen encoder and uses it as the case base (e.g. new data, no retraining)."""
        self.set_case_base(encode_numpy(self.encoder, X, self.device), y, case_ids)
        return self

    def set_case_base(self, z_raw: np.ndarray, y: np.ndarray, case_ids=None):
        """
        Installs an already-encoded case base: optional latent standardization + HNSW index.
        `case_ids` are the cases' row ids (e.g. database keys), reported in explanations; default 0..n-1.
        """
        z_raw = np.asarray(z_raw, dtype=np.float32)
        self.y_case_base = np.asarray(y, dtype=np.float32).reshape(-1)
        self.case_ids = np.arange(len(z_raw)) if case_ids is None else np.asarray(case_ids)
        if self.case_ids.shape != (len(z_raw),) or len(self.y_case_base) != len(z_raw):
            raise ValueError("z_raw, y and case_ids must have the same length")
        # Global target std used by the consensus term C(x*) (paper Sec. 3.5)
        self.sigma_y = float(np.std(self.y_case_base))

        if self.normalize_latent:
            self.z_case_base = self.scaler_z.fit_transform(z_raw).astype(np.float32)
        else:
            self.z_case_base = z_raw

        if HAS_FAISS:
            self.index = faiss.IndexHNSWFlat(self.z_case_base.shape[1], self.hnsw_m)
            self.index.hnsw.efConstruction = self.hnsw_ef
            self.index.hnsw.efSearch = self.hnsw_ef
            self.index.add(self.z_case_base)
        else:
            self.index = NearestNeighbors(n_neighbors=self.K, metric="euclidean")
            self.index.fit(self.z_case_base)
        return self

    def _retrieve_neighbors(self, z_queries: np.ndarray):
        if HAS_FAISS:
            distances, indices = self.index.search(z_queries, self.K)
            return np.sqrt(np.maximum(distances, 0.0)), indices
        else:
            distances, indices = self.index.kneighbors(z_queries, n_neighbors=self.K)
            return distances, indices

    def predict(self, X_query: np.ndarray, return_explanations: bool = False):
        """
        Estimates targets, geometric reliability scores rho(x*), and optional rule audit trails.

        With return_explanations=True, each query gets a list of its active rules, strongest first:
          anchor_id / direction_id   row ids of the anchor case i and direction case j
          anchor_y / direction_y     their stored targets (same scale as the case base)
          anchor_distance            latent distance ||z* - z_i||
          mu_close_query, mu_close_nbr, mu_par, weight (w_ij), share (w_ij / sum of active weights)
          candidate_y                the rule consequent y~_ij;  the prediction is sum(share * candidate_y)
          mode                       interpolation (0 <= t <= 1) or extrapolation along z_i -> z_j
        """
        if self.index is None:
            raise RuntimeError("No case base: use from_checkpoint(), build_case_base() or set_case_base() first")
        z_raw = encode_numpy(self.encoder, X_query, self.device)

        z_queries = self.scaler_z.transform(z_raw).astype(np.float32) if self.normalize_latent else z_raw

        dists, nn_indices = self._retrieve_neighbors(z_queries)

        predictions = np.zeros(len(X_query), dtype=np.float32)
        reliabilities = np.zeros(len(X_query), dtype=np.float32)
        explanations = []

        for q_idx in range(len(X_query)):
            z_star = z_queries[q_idx]
            idx_k = nn_indices[q_idx]
            d_k = dists[q_idx]

            # Exact match (paper Sec. 3.3): average all stored cases with the same encoding (among the K
            # retrieved). Support is 1; consensus is scored like the rule consensus of Sec. 3.5, so
            # conflicting duplicates (same input, different targets) lower rho instead of claiming rho = 1.
            exact = d_k <= self.delta
            if exact[0]:
                y_match = self.y_case_base[idx_k[exact]]
                predictions[q_idx] = y_match.mean()
                reliabilities[q_idx] = float(np.exp(-self.gamma * y_match.std() / (self.sigma_y + self.delta)))
                if return_explanations:
                    explanations.append([{"mode": "exact_match", "anchor_id": int(self.case_ids[i]),
                                          "anchor_case_idx": int(i), "anchor_y": float(self.y_case_base[i]),
                                          "anchor_distance": float(d), "weight": 1.0, "share": 1.0 / exact.sum(),
                                          "candidate_y": float(self.y_case_base[i])}
                                         for i, d in zip(idx_k[exact], d_k[exact])])
                continue

            z_neighbors = self.z_case_base[idx_k]  # (K, d)
            y_neighbors = self.y_case_base[idx_k]  # (K,)

            # Local neighborhood scale d_bar_K
            d_bar_k = np.mean(np.linalg.norm(z_neighbors - z_neighbors[0], axis=1)) + self.delta

            # Query deviation vectors v_i* = z* - z_(i) for all i in 1..K
            v_i_star = z_star[None, :] - z_neighbors                 # (K, d)
            norm_v_i_star = np.linalg.norm(v_i_star, axis=1) + self.delta  # (K,)

            # 1. Query-to-anchor closeness: mu_close*(i) -> shape (K,)
            mu_close_query = np.exp(-self.b1 * (norm_v_i_star / d_bar_k))

            # Pairwise base neighbor vectors v_ij = z_(j) - z_(i): (K, K, d)
            v_ij = z_neighbors[None, :, :] - z_neighbors[:, None, :]
            norm_v_ij = np.linalg.norm(v_ij, axis=2) + self.delta    # (K, K)

            # 2. Optional neighbor-to-anchor closeness: mu_close_nbr(i, j) -> shape (K, K); all ones when b2 == 0
            mu_close_nbr = np.exp(-self.b2 * (norm_v_ij / d_bar_k)) if self.b2 > 0 else np.ones_like(norm_v_ij)

            # Dot product (v_i* . v_ij): (K, K)
            dot_prod = np.einsum("id,ijd->ij", v_i_star, v_ij)

            # Projection ratio r_ij, clamped to [-1.5, 2.5]; the consequent y~_ij = y_i + r_ij (y_j - y_i) is the
            # secant projection s_ij * (v_i* . v_ij) / ||v_ij|| with s_ij = (y_j - y_i) / ||v_ij|| (paper Sec. 3.4.1)
            proj_ratio = dot_prod / (norm_v_ij ** 2)
            proj_ratio_clamped = np.clip(proj_ratio, -1.5, 2.5)
            y_tilde_ij = y_neighbors[:, None] + (y_neighbors[None, :] - y_neighbors[:, None]) * proj_ratio_clamped

            # Parallelism membership mu_par(i, j): (K, K)
            cos_sim = np.abs(dot_prod) / (norm_v_i_star[:, None] * norm_v_ij + self.delta)
            cos_sim = np.clip(cos_sim, 0.0, 1.0)
            mu_par = np.exp(-self.a * (1.0 - cos_sim))

            # Firing strength (paper Sec. 3.4.3): w_ij = mu_close*(i) * mu_par(i, j)  [x mu_close_nbr if b2 > 0]
            w_ij = mu_close_query[:, None] * mu_close_nbr * mu_par
            np.fill_diagonal(w_ij, 0.0)

            # Suppress ill-conditioned short-baseline neighbor pairs (noisy secants)
            valid_baseline = norm_v_ij >= (0.25 * d_bar_k)
            w_ij = np.where(valid_baseline, w_ij, 0.0)

            # Prune to Top-M active rules
            flat_weights = w_ij.ravel()
            top_m_flat_idx = np.argpartition(flat_weights, -self.M)[-self.M:]
            top_m_flat_idx = top_m_flat_idx[np.argsort(flat_weights[top_m_flat_idx])[::-1]]

            active_w = flat_weights[top_m_flat_idx]
            active_y = y_tilde_ij.ravel()[top_m_flat_idx]

            # Defuzzification (paper Sec. 3.4.3): exact normalization, so y_hat is a convex combination of
            # the rule consequents (Proposition 1). No delta in the denominator: with a tiny total firing
            # strength (a query far from every stored case) a delta would shrink y_hat toward 0.
            w_total = float(np.sum(active_w, dtype=np.float64))
            if not w_total > 0.0:
                # Every firing strength underflowed to 0: no rule is supported. Fall back to the nearest
                # case's target and report rho = 0 (paper Sec. 3.5, degenerate case).
                predictions[q_idx] = y_neighbors[0]
                reliabilities[q_idx] = 0.0
                if return_explanations:
                    explanations.append([{"mode": "nearest_case", "anchor_id": int(self.case_ids[idx_k[0]]),
                                          "anchor_case_idx": int(idx_k[0]), "anchor_y": float(y_neighbors[0]),
                                          "anchor_distance": float(d_k[0]), "weight": 0.0, "share": 1.0,
                                          "candidate_y": float(y_neighbors[0])}])
                continue
            shares = active_w.astype(np.float64) / w_total
            y_hat = float(np.sum(shares * active_y))
            predictions[q_idx] = y_hat

            # Geometric Reliability Index rho(x*) = S(x*) * C(x*)  (paper Sec. 3.5)
            support_score = float(np.mean(active_w))
            weighted_sd = float(np.sqrt(np.sum(shares * (active_y - y_hat) ** 2)))
            consensus_score = float(np.exp(-self.gamma * weighted_sd / (self.sigma_y + self.delta)))
            reliabilities[q_idx] = support_score * consensus_score

            if return_explanations:
                i_indices, j_indices = np.unravel_index(top_m_flat_idx, w_ij.shape)
                rule_audit = []
                for r in range(len(top_m_flat_idx)):
                    i_loc, j_loc = i_indices[r], j_indices[r]
                    t_ij = float(proj_ratio_clamped[i_loc, j_loc])  # position of z* along z_i -> z_j, as used in y~_ij
                    mode = "interpolation" if 0.0 <= t_ij <= 1.0 else "extrapolation"
                    rule_audit.append({
                        "anchor_id": int(self.case_ids[idx_k[i_loc]]),
                        "direction_id": int(self.case_ids[idx_k[j_loc]]),
                        "anchor_case_idx": int(idx_k[i_loc]),
                        "direction_case_idx": int(idx_k[j_loc]),
                        "anchor_y": float(y_neighbors[i_loc]),
                        "direction_y": float(y_neighbors[j_loc]),
                        "anchor_distance": float(d_k[i_loc]),
                        "mode": mode,
                        "projection_t": t_ij,
                        "mu_close_query": float(mu_close_query[i_loc]),
                        "mu_close_nbr": float(mu_close_nbr[i_loc, j_loc]),
                        "mu_par": float(mu_par[i_loc, j_loc]),
                        "weight": float(active_w[r]),
                        "share": float(shares[r]),
                        "candidate_y": float(active_y[r])
                    })
                explanations.append(rule_audit)

        if return_explanations:
            return predictions, reliabilities, explanations
        return predictions, reliabilities
