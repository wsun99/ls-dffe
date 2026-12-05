"""
Numerical checks of the rule-system properties of paper Section 3.6 (proofs in Appendix C), run against
the actual LatentSpaceDFFE implementation. An identity "encoder" makes the inputs the latent codes, so the
case base and the queries can be constructed directly in the latent space.

Run:  python -m pytest tests/        or        python tests/test_rule_properties.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ls_dffe  # noqa: E402
from ls_dffe import LatentSpaceDFFE  # noqa: E402

A, B, K, M = 5.0, 1.5, 12, 15
TOL = 1e-4


class IdentityEncoder(torch.nn.Module):
    def encode(self, x):
        return x


def make_model(z, y, exact=False):
    """exact=True swaps HNSW for brute-force search (Proposition 4 assumes exact retrieval)."""
    m = LatentSpaceDFFE(IdentityEncoder(), k_neighbors=K, m_active_rules=M, a_parallel=A, b_close_query=B,
                        normalize_latent=False)  # as in the benchmark (main.lsdffe_configs)
    m.set_case_base(z, y)
    if exact and ls_dffe.HAS_FAISS:  # without FAISS the sklearn fallback is already exact
        m.index = ls_dffe.faiss.IndexFlatL2(m.z_case_base.shape[1])
        m.index.add(m.z_case_base)
    return m


def data(seed=0, n=600, d=5, linear=False):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, d)).astype(np.float32)
    if linear:
        beta = rng.normal(size=d)
        y = 0.3 + z @ beta
    else:
        y = np.sin(2 * z[:, 0]) + z[:, 1] ** 2 - 0.5 * z[:, 2] * z[:, 3] + 0.1 * rng.normal(size=n)
        beta = None
    near = (z[rng.choice(n, 200)] + 0.3 * rng.normal(size=(200, d))).astype(np.float32)
    far = (3.0 * rng.normal(size=(100, d))).astype(np.float32)   # partly outside the case base
    return z, y.astype(np.float32), np.vstack([near, far]), beta


def neighborhood(m, zq):
    d, idx = m._retrieve_neighbors(zq)
    zn = m.z_case_base[idx]                                          # (Q, K, d)
    d_bar = np.linalg.norm(zn - zn[:, :1], axis=2).mean(axis=1)    # (Q,)
    return d, idx, d_bar


def test_prop1_bounded_estimate():
    z, y, zq, _ = data()
    m = make_model(z, y)
    y_hat, rho, expl = m.predict(zq, return_explanations=True)
    _, idx, _ = neighborhood(m, zq)
    yn = m.y_case_base[idx]
    lo, hi = yn.min(1), yn.max(1)
    span = hi - lo
    assert np.all(y_hat >= lo - 1.5 * span - TOL) and np.all(y_hat <= hi + 1.5 * span + TOL)
    for q, rules in enumerate(expl):
        assert abs(sum(r["share"] for r in rules) - 1.0) < 1e-5          # convex combination
        for r in rules:
            assert lo[q] - 1.5 * span[q] - TOL <= r["candidate_y"] <= hi[q] + 1.5 * span[q] + TOL
            if 0.0 <= r["projection_t"] <= 1.0:
                assert lo[q] - TOL <= r["candidate_y"] <= hi[q] + TOL


def test_prop2_rule_error_under_linearity():
    z, y, zq, beta = data(seed=1, linear=True)
    m = make_model(z, y)
    y_hat, _, expl = m.predict(zq, return_explanations=True)
    _, _, d_bar = neighborhood(m, zq)
    f_star = 0.3 + zq.astype(np.float64) @ beta
    nb = np.linalg.norm(beta)
    checked = 0
    for q, rules in enumerate(expl):
        for r in rules:
            if not -1.5 < r["projection_t"] < 2.5 or r["weight"] <= 0:
                continue                                                  # clamped or inactive rule
            eps = nb * (d_bar[q] / B) * np.log(1 / r["mu_close_query"]) * np.sqrt(2 / A * np.log(1 / r["mu_par"]))
            assert abs(r["candidate_y"] - f_star[q]) <= eps * (1 + 1e-3) + TOL
            checked += 1
    assert checked > 1000


def test_prop3_support_decays_with_distance():
    z, y, zq, _ = data(seed=2)
    m = make_model(z, y)
    _, rho = m.predict(zq)
    d, _, d_bar = neighborhood(m, zq)
    assert np.all((rho >= 0) & (rho < 1))
    assert np.all(rho <= np.exp(-B * d[:, 0] / d_bar) * (1 + 1e-3) + 1e-7)


def test_prop4_similarity_invariance():
    z, y, zq, _ = data(seed=3)
    rng = np.random.default_rng(3)
    Q, _ = np.linalg.qr(rng.normal(size=(z.shape[1], z.shape[1])))
    c, u = 3.7, rng.normal(size=z.shape[1])
    T = lambda a: (c * a @ Q.T + u).astype(np.float32)
    y1, r1 = make_model(z, y, exact=True).predict(zq)
    y2, r2 = make_model(T(z), y, exact=True).predict(T(zq))
    assert np.allclose(y1, y2, atol=1e-4) and np.allclose(r1, r2, atol=1e-4)


def test_degenerate_cases():
    z, y, _, _ = data(seed=4)
    m = make_model(z, y)
    # exact match with a unique stored case: its own target, rho = 1
    y_hat, rho = m.predict(z[:5])
    assert np.allclose(y_hat, y[:5]) and np.allclose(rho, 1.0)
    # every firing strength underflows: nearest case's target, rho = 0
    far = np.full((1, z.shape[1]), 1e4, dtype=np.float32)
    y_hat, rho, expl = m.predict(far, return_explanations=True)
    _, idx, _ = neighborhood(m, far)
    assert rho[0] == 0.0 and y_hat[0] == m.y_case_base[idx[0, 0]] and expl[0][0]["mode"] == "nearest_case"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
