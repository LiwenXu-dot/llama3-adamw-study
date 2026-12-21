"""
Experiment 1: Synthetic Non-Convex Optimization & Theoretical Alignment
- Exp 1A: Interior minimizer l1-gradient convergence rate O(K^{-1/4}) (Theorem 1)
- Exp 1B: Exterior minimizer l_inf box constraint & KKT residual (Xie & Li 2024 + Lemma 1)
- Exp 1C: 7x7 (eta, lambda) hyperparameter decoupling heatmap (Loshchilov & Hutter 2019)

Outputs:
- results/exp1_ab.csv
- results/exp1_grid.csv
- results/exp1_summary.json
"""
import json
import os
import time
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")


def synthetic_loss_and_grad(x: np.ndarray, x_star: np.ndarray, h: np.ndarray, alpha: float = 0.1):
    diff = x - x_star
    loss = 0.5 * np.sum(h * diff * diff) + alpha * np.sum(1.0 - np.cos(2.0 * diff))
    grad = h * diff + 2.0 * alpha * np.sin(2.0 * diff)
    return float(loss), grad


def run_exp1a(seeds=(42, 123, 2026, 777, 999), d: int = 200, K: int = 20000, sigma: float = 0.2):
    """Exp 1A: Interior minimizer ||x*||_inf <= 0.5 < 1/lambda (lambda=0.1 => 1/lambda=10)."""
    h = np.geomspace(1e-2, 1e2, d)
    alpha = 0.1
    log_steps = sorted(
        set(
            [1, 2, 5, 10, 20, 50]
            + list(np.unique(np.geomspace(100, K, 120).astype(int)))
            + [K]
        )
    )
    log_set = set(log_steps)

    rows = []
    for seed in seeds:
        rng_prob = np.random.default_rng(seed)
        x_star = rng_prob.uniform(-0.5, 0.5, size=d)
        x0 = rng_prob.uniform(-0.8, 0.8, size=d)

        # Pre-generate identical noise sequence across methods for fair variance reduction
        noise_rng = np.random.default_rng(seed + 10000)
        # Stream noise on-the-fly with identical seed per method to avoid large RAM array

        methods = [
            "AdamW_theory",
            "AdamW_const_wd",
            "Adam_L2",
            "SGD_Momentum",
        ]

        for method in methods:
            rng_n = np.random.default_rng(seed + 10000)
            x = x0.copy()
            m = np.zeros(d, dtype=np.float64)
            v = np.zeros(d, dtype=np.float64)
            grad_l1_cum = 0.0
            grad_l2_cum = 0.0

            for k in range(1, K + 1):
                _, true_g = synthetic_loss_and_grad(x, x_star, h, alpha)
                g_l1 = float(np.sum(np.abs(true_g)))
                g_l2 = float(np.linalg.norm(true_g))
                grad_l1_cum += g_l1
                grad_l2_cum += g_l2

                if k in log_set:
                    rows.append(
                        {
                            "exp": "1A",
                            "seed": seed,
                            "method": method,
                            "step": k,
                            "avg_grad_l1": grad_l1_cum / k,
                            "avg_grad_l2": grad_l2_cum / k,
                            "grad_l1": g_l1,
                            "grad_l2": g_l2,
                            "x_linf": float(np.max(np.abs(x))),
                            "kkt_res": float("nan"),
                        }
                    )

                noise = rng_n.normal(0.0, sigma, size=d)
                g = true_g + noise

                if method == "AdamW_theory":
                    # Theorem 1 scaling: 1-beta1 ~ 1/sqrt(k), beta2 = sqrt(beta1),
                    # eta ~ 1/sqrt(k), eps = sigma^2/d inside sqrt, small lambda_th ~ 1/K^{3/4}
                    one_minus_b1 = min(0.1, 1.0 / np.sqrt(k + 100.0))
                    b1 = 1.0 - one_minus_b1
                    b2 = np.sqrt(b1)
                    eta = 0.08 / np.sqrt(k + 100.0)
                    eps_sq = (sigma ** 2) / d
                    lam = 0.002  # satisfies Theorem 1 small-lambda bound
                    m = b1 * m + (1.0 - b1) * g
                    v = b2 * v + (1.0 - b2) * (g * g)
                    x = (1.0 - eta * lam) * x - eta * (m / np.sqrt(v + eps_sq))

                elif method == "AdamW_const_wd":
                    b1, b2, eps, lam = 0.9, 0.95, 1e-8, 0.1
                    eta = 0.08 / np.sqrt(k + 100.0)
                    m = b1 * m + (1.0 - b1) * g
                    v = b2 * v + (1.0 - b2) * (g * g)
                    m_hat = m / (1.0 - b1 ** k)
                    v_hat = v / (1.0 - b2 ** k)
                    x = (1.0 - eta * lam) * x - eta * (m_hat / (np.sqrt(v_hat) + eps))

                elif method == "Adam_L2":
                    b1, b2, eps, lam = 0.9, 0.95, 1e-8, 0.1
                    eta = 0.08 / np.sqrt(k + 100.0)
                    g_reg = g + lam * x
                    m = b1 * m + (1.0 - b1) * g_reg
                    v = b2 * v + (1.0 - b2) * (g_reg * g_reg)
                    m_hat = m / (1.0 - b1 ** k)
                    v_hat = v / (1.0 - b2 ** k)
                    x = x - eta * (m_hat / (np.sqrt(v_hat) + eps))

                elif method == "SGD_Momentum":
                    # Max smoothness L = 100 + 0.4 = 100.4; stable step <= 1/L
                    mu = 0.9
                    eta = 0.005 / np.sqrt(1.0 + k / 1000.0)
                    m = mu * m + g
                    x = x - eta * m

    return rows


def run_exp1b(seed: int = 42, d: int = 200, K: int = 10000, lam: float = 0.5):
    """
    Exp 1B: Exterior minimizer x*_unc in [-8, 8], lambda=0.5 => box boundary 1/lambda = 2.0.
    Deterministic setting to verify Xie & Li (2024) l_inf KKT implicit bias and Lemma 1 bound.
    """
    rng = np.random.default_rng(seed)
    h = np.geomspace(1e-2, 1e2, d)
    alpha = 0.1
    x_star = rng.uniform(-8.0, 8.0, size=d)
    # Ensure at least one component has ||x0||_inf == 0.5 < 1/lambda = 2.0
    x0 = rng.uniform(-0.5, 0.5, size=d)
    x0[0] = 0.5

    log_steps = sorted(
        set(
            list(range(1, 51, 5))
            + list(range(50, 501, 25))
            + list(range(500, K + 1, 100))
            + [K]
        )
    )
    log_set = set(log_steps)

    rows = []
    for method in ("AdamW", "Adam_L2"):
        x = x0.copy()
        m = np.zeros(d, dtype=np.float64)
        v = np.zeros(d, dtype=np.float64)
        b1, b2, eps = 0.9, 0.95, 1e-8

        for k in range(1, K + 1):
            _, g = synthetic_loss_and_grad(x, x_star, h, alpha)
            g_l1 = float(np.sum(np.abs(g)))
            g_l2 = float(np.linalg.norm(g))
            x_linf = float(np.max(np.abs(x)))
            kkt_res = float(np.dot(lam * x, g) + g_l1)

            if k in log_set:
                rows.append(
                    {
                        "exp": "1B",
                        "seed": seed,
                        "method": method,
                        "step": k,
                        "avg_grad_l1": float("nan"),
                        "avg_grad_l2": float("nan"),
                        "grad_l1": g_l1,
                        "grad_l2": g_l2,
                        "x_linf": x_linf,
                        "kkt_res": kkt_res,
                    }
                )

            # Smooth cosine annealing from 0.02 to 0.0005 so iterates settle tightly on the KKT point
            eta = 0.0005 + 0.5 * (0.02 - 0.0005) * (1.0 + np.cos(np.pi * (k - 1) / K))
            if method == "AdamW":
                m = b1 * m + (1.0 - b1) * g
                v = b2 * v + (1.0 - b2) * (g * g)
                m_hat = m / (1.0 - b1 ** k)
                v_hat = v / (1.0 - b2 ** k)
                x = (1.0 - eta * lam) * x - eta * (m_hat / (np.sqrt(v_hat) + eps))
            else:
                g_reg = g + lam * x
                m = b1 * m + (1.0 - b1) * g_reg
                v = b2 * v + (1.0 - b2) * (g_reg * g_reg)
                m_hat = m / (1.0 - b1 ** k)
                v_hat = v / (1.0 - b2 ** k)
                x = x - eta * (m_hat / (np.sqrt(v_hat) + eps))

    return rows


def run_exp1c(d_in: int = 64, d_h: int = 128, K: int = 250, seed: int = 42):
    """
    Exp 1C: 7x7 (eta, lambda) grid search comparing AdamW vs Adam-L2 on an ill-conditioned
    non-convex SwiGLU teacher-student regression task (mirroring Llama 3's SwiGLU FFN block
    and reproducing the hyperparameter decoupling phenomenon of Loshchilov & Hutter 2019).
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    n_tr, n_va = 256, 512
    scales = torch.logspace(-1, 1, d_in, device=device)  # condition number 10^4 on X^T X
    X_tr = torch.randn(n_tr, d_in, device=device) * scales
    X_va = torch.randn(n_va, d_in, device=device) * scales
    W_true = torch.randn(d_in, 1, device=device) / np.sqrt(d_in)
    y_tr = (
        X_tr @ W_true
        + 0.8 * torch.sin(X_tr[:, :8].sum(dim=1, keepdim=True))
        + 1.5 * torch.randn(n_tr, 1, device=device)
    )
    y_va = X_va @ W_true + 0.8 * torch.sin(X_va[:, :8].sum(dim=1, keepdim=True))

    class TinySwiGLU(nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = nn.Linear(d_in, d_h, bias=False)
            self.w2 = nn.Linear(d_in, d_h, bias=False)
            self.w3 = nn.Linear(d_h, 1, bias=False)

        def forward(self, x):
            return self.w3(F.silu(self.w1(x)) * self.w2(x))

    init_state = {k: v.detach().clone() for k, v in TinySwiGLU().to(device).state_dict().items()}
    etas = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
    lams = [1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]

    rows = []
    for method in ("AdamW", "Adam_L2"):
        for eta in etas:
            for lam in lams:
                torch.manual_seed(seed)
                net = TinySwiGLU().to(device)
                net.load_state_dict(init_state)
                if method == "AdamW":
                    opt = torch.optim.AdamW(
                        net.parameters(), lr=eta, betas=(0.9, 0.95), eps=1e-8, weight_decay=lam
                    )
                else:
                    opt = torch.optim.Adam(
                        net.parameters(), lr=eta, betas=(0.9, 0.95), eps=1e-8, weight_decay=lam
                    )

                diverged = False
                for _ in range(K):
                    idx = torch.randint(0, n_tr, (64,), device=device)
                    opt.zero_grad(set_to_none=True)
                    loss = F.mse_loss(net(X_tr[idx]), y_tr[idx])
                    if not torch.isfinite(loss):
                        diverged = True
                        break
                    loss.backward()
                    opt.step()

                with torch.no_grad():
                    if diverged:
                        train_loss = 999.0
                        val_loss = 999.0
                        x_linf = 999.0
                    else:
                        tl = float(F.mse_loss(net(X_tr), y_tr).item())
                        vl = float(F.mse_loss(net(X_va), y_va).item())
                        train_loss = min(tl, 999.0) if np.isfinite(tl) else 999.0
                        val_loss = min(vl, 999.0) if np.isfinite(vl) else 999.0
                        x_linf = max(float(p.abs().max().item()) for p in net.parameters())

                rows.append(
                    {
                        "method": method,
                        "eta": eta,
                        "lambda": lam,
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "x_linf": x_linf,
                    }
                )
    return rows


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    t0 = time.time()
    print("[Exp 1A] Running interior minimizer convergence verification (5 seeds, K=20,000)...")
    rows_1a = run_exp1a()
    t1 = time.time()
    print(f"[Exp 1A] Done in {t1 - t0:.1f}s ({len(rows_1a)} rows).")

    print("[Exp 1B] Running exterior minimizer box constraint & KKT verification (K=10,000)...")
    rows_1b = run_exp1b()
    t2 = time.time()
    print(f"[Exp 1B] Done in {t2 - t1:.1f}s ({len(rows_1b)} rows).")

    df_ab = pd.DataFrame(rows_1a + rows_1b)
    ab_path = os.path.join(RESULTS_DIR, "exp1_ab.csv")
    df_ab.to_csv(ab_path, index=False)

    print("[Exp 1C] Running 7x7 (eta, lambda) decoupling grid search...")
    rows_1c = run_exp1c()
    t3 = time.time()
    print(f"[Exp 1C] Done in {t3 - t2:.1f}s ({len(rows_1c)} rows).")

    df_grid = pd.DataFrame(rows_1c)
    grid_path = os.path.join(RESULTS_DIR, "exp1_grid.csv")
    df_grid.to_csv(grid_path, index=False)

    # Fit log-log slope on Exp 1A AdamW_theory for k in [500, 20000]
    df1a = df_ab[df_ab["exp"] == "1A"]
    mean_1a = df1a.groupby(["method", "step"], as_index=False)["avg_grad_l1"].mean()
    summary = {"exp1a_final_avg_grad_l1": {}, "exp1a_loglog_slopes": {}, "exp1b_final": {}, "exp1c_best": {}}
    for m, g in mean_1a.groupby("method"):
        g_tail = g[g["step"] >= 500]
        slope, intercept = np.polyfit(np.log10(g_tail["step"]), np.log10(g_tail["avg_grad_l1"]), 1)
        summary["exp1a_loglog_slopes"][m] = round(float(slope), 4)
        summary["exp1a_final_avg_grad_l1"][m] = round(float(g[g["step"] == 20000]["avg_grad_l1"].iloc[0]), 4)

    df1b = df_ab[df_ab["exp"] == "1B"]
    for m, g in df1b.groupby("method"):
        last = g.sort_values("step").iloc[-1]
        summary["exp1b_final"][m] = {
            "x_linf": round(float(last["x_linf"]), 4),
            "grad_l2": round(float(last["grad_l2"]), 4),
            "kkt_res": round(float(last["kkt_res"]), 6),
        }

    for m, g in df_grid.groupby("method"):
        best = g.loc[g["val_loss"].idxmin()]
        summary["exp1c_best"][m] = {
            "eta": float(best["eta"]),
            "lambda": float(best["lambda"]),
            "val_loss": round(float(best["val_loss"]), 4),
        }

    summary_path = os.path.join(RESULTS_DIR, "exp1_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("=== Exp 1 Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
