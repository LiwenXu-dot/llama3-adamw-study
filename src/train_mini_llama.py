"""
Mini-Llama 3 Training & Diagnostic Script for RTX 3060 Laptop (6 GB VRAM).
Covers:
- Smoke test (100 steps)
- Exp 2: Main 4-optimizer comparison (AdamW, Adam-L2, SGD+M, Muon+AdamW) + diagnostics
- Exp 3A: Weight decay scan lambda in {0, 0.01, 0.1, 0.5}
- Exp 3B: beta2 in {0.95, 0.999} normal & controlled 25x gradient spike recovery
- Exp 3C: All-parameter decay & constant LR (no warmup/cosine) ablations

Supports --resume (auto-skip completed CSV runs) and thermal cooldown between runs.
"""
import argparse
import csv
import json
import math
import os
import random
import time
import numpy as np
import torch

from data_utils import prepare_wikitext2_bpe, TokenStreamDataset
from model_mini_llama import MiniLlama3, MiniLlamaConfig, save_model_spec
from optimizers import build_optimizer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr_multiplier(step: int, total_steps: int, warmup_steps: int, schedule: str) -> float:
    if schedule == "constant":
        return 1.0
    if step <= warmup_steps:
        return float(step) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    # Cosine decay to 10% of peak LR
    return 0.1 + 0.45 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate_full_validation(model: MiniLlama3, val_ds: TokenStreamDataset, batch_size: int, device: torch.device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for x, y in val_ds.iter_eval_batches(batch_size=batch_size, device=device):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, loss = model(x, y)
        ntok = y.numel()
        total_loss += float(loss.item()) * ntok
        total_tokens += ntok
    model.train()
    mean_loss = total_loss / max(1, total_tokens)
    ppl = math.exp(min(mean_loss, 20.0))
    return mean_loss, ppl


def compute_diagnostics(
    model: MiniLlama3,
    train_ds: TokenStreamDataset,
    device: torch.device,
    eval_batches: int = 32,
    batch_size: int = 16,
):
    """
    Compute theoretical diagnostics mirroring Li, Dong & Lin (2025):
    - Layer-wise weight l_inf norms (L1/L3/L6 attn.wq & mlp.w_down) + global decay l_inf
    - RMSNorm mean gain
    - Full-batch-approximated true gradient l1 norm, l2 norm, and ratio ||g||_1 / (sqrt(d)*||g||_2)
    """
    diag = {}
    # Layer-wise weight l_inf
    for layer_idx, label in [(0, "L1"), (2, "L3"), (5, "L6")]:
        layer = model.layers[layer_idx]
        diag[f"linf_{label}_wq"] = float(layer.attn.wq.weight.detach().abs().max().item())
        diag[f"linf_{label}_wdown"] = float(layer.mlp.w_down.weight.detach().abs().max().item())

    global_decay_linf = 0.0
    norm_means = []
    for name, p in model.named_parameters():
        if "norm" in name:
            norm_means.append(float(p.detach().mean().item()))
        elif "tok_embeddings" not in name and p.ndim >= 2:
            val = float(p.detach().abs().max().item())
            if val > global_decay_linf:
                global_decay_linf = val
    diag["linf_global_decay"] = global_decay_linf
    diag["rmsnorm_mean"] = float(np.mean(norm_means)) if norm_means else 1.0

    # Accumulate gradient over eval_batches contiguous training blocks to approximate nabla f(x_k)
    model.zero_grad(set_to_none=True)
    was_training = model.training
    model.eval()
    count = 0
    for x, y in train_ds.iter_eval_batches(batch_size=batch_size, device=device, max_blocks=eval_batches * batch_size):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, loss = model(x, y)
        (loss / eval_batches).backward()
        count += 1
        if count >= eval_batches:
            break

    grad_l1 = 0.0
    grad_l2_sq = 0.0
    total_d = 0
    for p in model.parameters():
        if p.grad is not None:
            g = p.grad.detach().float()
            grad_l1 += float(g.abs().sum().item())
            grad_l2_sq += float(g.pow(2).sum().item())
            total_d += p.numel()
    model.zero_grad(set_to_none=True)
    if was_training:
        model.train()

    grad_l2 = math.sqrt(max(grad_l2_sq, 1e-30))
    ratio = grad_l1 / (math.sqrt(total_d) * grad_l2)
    diag["grad_l1"] = grad_l1
    diag["grad_l2"] = grad_l2
    diag["grad_ratio_l1_sqrtd_l2"] = ratio
    return diag


@torch.no_grad()
def inspect_adamw_state(optimizer, lr: float):
    """Return mean(v_k) and mean effective step size lr / (sqrt(v_hat_k) + eps) across AdamW params."""
    v_sum = 0.0
    eff_sum = 0.0
    count = 0
    for group in optimizer.param_groups:
        eps = group.get("eps", 1e-8)
        beta2 = group.get("betas", (0.9, 0.95))[1]
        for p in group["params"]:
            st = optimizer.state.get(p, None)
            if st is None or "exp_avg_sq" not in st:
                continue
            v = st["exp_avg_sq"]
            t = st["step"]
            t_val = float(t.item()) if torch.is_tensor(t) else float(t)
            bc2 = 1.0 - (beta2 ** max(1.0, t_val))
            v_hat = v / bc2
            v_sum += float(v.mean().item()) * p.numel()
            eff_sum += float((lr / (v_hat.sqrt() + eps)).mean().item()) * p.numel()
            count += p.numel()
    if count == 0:
        return 0.0, 0.0
    return v_sum / count, eff_sum / count


def is_run_completed(csv_path: str, expected_steps: int) -> bool:
    if not os.path.exists(csv_path):
        return False
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return False
        last_step = int(float(rows[-1]["step"]))
        return last_step >= expected_steps
    except Exception:
        return False


def train_single_run(
    run_id: str,
    main_csv: str,
    diag_csv: str = None,
    spike_csv: str = None,
    optimizer_name: str = "adamw",
    seed: int = 42,
    lr: float = 6e-4,
    muon_lr: float = 0.02,
    weight_decay: float = 0.1,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-8,
    momentum: float = 0.9,
    all_param_decay: bool = False,
    lr_schedule: str = "warmup_cosine",
    total_steps: int = 2000,
    warmup_steps: int = 100,
    micro_batch_size: int = 16,
    grad_accum_steps: int = 4,
    grad_clip: float = 1.0,
    eval_every: int = 50,
    spike_step: int = -1,
    spike_mult: float = 25.0,
    resume: bool = True,
):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if resume and is_run_completed(main_csv, total_steps):
        print(f"[SKIP] {run_id} already completed -> {main_csv}")
        return

    meta = prepare_wikitext2_bpe(8192)
    train_ds = TokenStreamDataset(meta["splits"]["train"]["path"], seq_len=256)
    val_ds = TokenStreamDataset(meta["splits"]["validation"]["path"], seq_len=256)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_all_seeds(seed)
    data_rng = np.random.default_rng(seed + 999)

    cfg = MiniLlamaConfig()
    model = MiniLlama3(cfg).to(device)
    optimizer = build_optimizer(
        model,
        name=optimizer_name,
        lr=lr,
        weight_decay=weight_decay,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        momentum=momentum,
        muon_lr=muon_lr,
        all_param_decay=all_param_decay,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()

    main_fields = [
        "step",
        "lr",
        "train_loss",
        "val_loss",
        "val_ppl",
        "grad_norm_l2",
        "step_time_ms",
        "peak_mem_gb",
        "rmsnorm_mean",
        "linf_global_decay",
    ]
    diag_fields = [
        "step",
        "linf_L1_wq",
        "linf_L1_wdown",
        "linf_L3_wq",
        "linf_L3_wdown",
        "linf_L6_wq",
        "linf_L6_wdown",
        "linf_global_decay",
        "rmsnorm_mean",
        "grad_l1",
        "grad_l2",
        "grad_ratio_l1_sqrtd_l2",
    ]
    spike_fields = ["step", "lr", "train_loss", "grad_norm_l2", "mean_v", "mean_eff_step", "val_ppl"]

    main_rows = []
    diag_rows = []
    spike_rows = []

    # Step 0 evaluation
    val_loss0, val_ppl0 = evaluate_full_validation(model, val_ds, batch_size=32, device=device)
    if diag_csv is not None:
        d0 = compute_diagnostics(model, train_ds, device=device)
        d0["step"] = 0
        diag_rows.append(d0)
        rms0 = d0["rmsnorm_mean"]
        linf0 = d0["linf_global_decay"]
    else:
        rms0 = float(np.mean([p.detach().mean().item() for n, p in model.named_parameters() if "norm" in n]))
        linf0 = max(
            float(p.detach().abs().max().item())
            for n, p in model.named_parameters()
            if "norm" not in n and "tok_embeddings" not in n and p.ndim >= 2
        )

    main_rows.append(
        {
            "step": 0,
            "lr": 0.0,
            "train_loss": val_loss0,
            "val_loss": val_loss0,
            "val_ppl": val_ppl0,
            "grad_norm_l2": 0.0,
            "step_time_ms": 0.0,
            "peak_mem_gb": 0.0,
            "rmsnorm_mean": rms0,
            "linf_global_decay": linf0,
        }
    )

    print(
        f"[START] {run_id} | opt={optimizer_name} seed={seed} lr={lr} wd={weight_decay} "
        f"b2={beta2} sched={lr_schedule} steps={total_steps} | init val_ppl={val_ppl0:.2f}"
    )

    t_run_start = time.time()
    step_times = []
    train_loss_ema = val_loss0

    for step in range(1, total_steps + 1):
        t_step = time.perf_counter()
        mult = get_lr_multiplier(step, total_steps, warmup_steps, lr_schedule)
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * mult
        cur_lr = optimizer.param_groups[0]["lr"]

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(grad_accum_steps):
            x, y = train_ds.sample_batch(micro_batch_size, data_rng, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, loss = model(x, y)
            accum_loss += float(loss.item()) / grad_accum_steps
            (loss / grad_accum_steps).backward()

        # Controlled gradient spike injection for Exp 3B
        if spike_step > 0 and step == spike_step:
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(spike_mult)

        # In spike experiment at exact spike step, relax clip so the spike genuinely enters v_k
        if spike_step > 0 and step == spike_step:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1e6).item())
        elif grad_clip > 0:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item())
        else:
            grad_norm = float(
                math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in model.parameters() if p.grad is not None))
            )

        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t_step) * 1000.0
        step_times.append(dt_ms)
        train_loss_ema = 0.9 * train_loss_ema + 0.1 * accum_loss if step > 1 else accum_loss

        # Dense spike window logging (steps 550..900)
        if spike_csv is not None and 550 <= step <= 900:
            mean_v, mean_eff = inspect_adamw_state(optimizer, cur_lr)
            vppl = float("nan")
            if step % 10 == 0 or (spike_step > 0 and spike_step <= step <= spike_step + 10):
                _, vppl = evaluate_full_validation(model, val_ds, batch_size=32, device=device)
            spike_rows.append(
                {
                    "step": step,
                    "lr": cur_lr,
                    "train_loss": accum_loss,
                    "grad_norm_l2": grad_norm,
                    "mean_v": mean_v,
                    "mean_eff_step": mean_eff,
                    "val_ppl": vppl,
                }
            )

        if step % eval_every == 0 or step == total_steps:
            val_loss, val_ppl = evaluate_full_validation(model, val_ds, batch_size=32, device=device)
            peak_gb = (
                torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
            )
            avg_ms = float(np.mean(step_times[-eval_every:]))

            if diag_csv is not None:
                d_row = compute_diagnostics(model, train_ds, device=device)
                d_row["step"] = step
                diag_rows.append(d_row)
                rms_mean = d_row["rmsnorm_mean"]
                linf_max = d_row["linf_global_decay"]
            else:
                rms_mean = float(
                    np.mean([p.detach().mean().item() for n, p in model.named_parameters() if "norm" in n])
                )
                linf_max = max(
                    float(p.detach().abs().max().item())
                    for n, p in model.named_parameters()
                    if "norm" not in n and "tok_embeddings" not in n and p.ndim >= 2
                )

            main_rows.append(
                {
                    "step": step,
                    "lr": cur_lr,
                    "train_loss": accum_loss,
                    "val_loss": val_loss,
                    "val_ppl": val_ppl,
                    "grad_norm_l2": grad_norm,
                    "step_time_ms": avg_ms,
                    "peak_mem_gb": peak_gb,
                    "rmsnorm_mean": rms_mean,
                    "linf_global_decay": linf_max,
                }
            )

            # Flush progressively to CSV so progress is preserved on interruption
            with open(main_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=main_fields)
                w.writeheader()
                w.writerows(main_rows)
            if diag_csv is not None:
                with open(diag_csv, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=diag_fields)
                    w.writeheader()
                    w.writerows(diag_rows)
            if spike_csv is not None and spike_rows:
                with open(spike_csv, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=spike_fields)
                    w.writeheader()
                    w.writerows(spike_rows)

            if step % (eval_every * 4) == 0 or step == total_steps:
                elapsed = time.time() - t_run_start
                print(
                    f"  [{run_id}] step {step:4d}/{total_steps} | train={accum_loss:.4f} "
                    f"val_ppl={val_ppl:.2f} | {avg_ms:.1f} ms/step | peak={peak_gb:.2f} GB | {elapsed:.0f}s"
                )

    elapsed_total = time.time() - t_run_start
    best_ppl = min(r["val_ppl"] for r in main_rows)
    print(f"[DONE] {run_id} | best_val_ppl={best_ppl:.2f} | total_time={elapsed_total:.1f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=[
            "smoke",
            "pilot_scan",
            "exp2_main",
            "exp2_adaml2_tuned",
            "exp3_wd",
            "exp3_spike",
            "exp3_ablation",
            "single",
        ],
    )
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--cooldown", type=int, default=15)
    # Optional single-run overrides
    parser.add_argument("--optimizer", type=str, default="adamw")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--muon-lr", type=float, default=0.02)
    parser.add_argument("--wd", type=float, default=0.1)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--sgdm-lr", type=float, default=0.1)
    args = parser.parse_args()

    save_model_spec(os.path.join(RESULTS_DIR, "model_spec.json"))

    def cool():
        if args.cooldown > 0:
            time.sleep(args.cooldown)

    if args.mode == "smoke":
        train_single_run(
            run_id="smoke_adamw",
            main_csv=os.path.join(RESULTS_DIR, "smoke_test.csv"),
            diag_csv=os.path.join(RESULTS_DIR, "smoke_diag.csv"),
            optimizer_name="adamw",
            seed=42,
            total_steps=100,
            warmup_steps=20,
            eval_every=25,
            resume=False,
        )
        return

    if args.mode == "pilot_scan":
        # Single-seed fast scan for SGD+Momentum lr in {0.03, 0.1, 0.3} and Muon lr in {0.01, 0.02, 0.05}
        for s_lr in (0.03, 0.1, 0.3):
            train_single_run(
                run_id=f"pilot_sgdm_lr{s_lr}",
                main_csv=os.path.join(RESULTS_DIR, f"pilot_sgdm_lr{s_lr}.csv"),
                optimizer_name="sgdm",
                seed=42,
                lr=s_lr,
                total_steps=600,
                warmup_steps=50,
                eval_every=100,
                resume=args.resume,
            )
        for m_lr in (0.01, 0.02, 0.05):
            train_single_run(
                run_id=f"pilot_muon_lr{m_lr}",
                main_csv=os.path.join(RESULTS_DIR, f"pilot_muon_lr{m_lr}.csv"),
                optimizer_name="muon_adamw",
                seed=42,
                lr=6e-4,
                muon_lr=m_lr,
                total_steps=600,
                warmup_steps=50,
                eval_every=100,
                resume=args.resume,
            )
        return

    if args.mode == "exp2_main":
        seeds = (42, 123, 2026)
        configs = [
            ("adamw", dict(optimizer_name="adamw", lr=6e-4, weight_decay=0.1, beta2=0.95)),
            ("adam_l2", dict(optimizer_name="adam_l2", lr=6e-4, weight_decay=0.1, beta2=0.95)),
            ("sgdm", dict(optimizer_name="sgdm", lr=args.sgdm_lr, weight_decay=1e-4, momentum=0.9)),
            (
                "muon_adamw",
                dict(optimizer_name="muon_adamw", lr=6e-4, muon_lr=args.muon_lr, weight_decay=0.1, beta2=0.95),
            ),
        ]
        for tag, cfg in configs:
            for seed in seeds:
                # Log full diagnostics for seed=42 of every optimizer (and all seeds for AdamW)
                diag_path = (
                    os.path.join(RESULTS_DIR, f"exp2_diag_{tag}_seed{seed}.csv")
                    if (seed == 42 or tag == "adamw")
                    else None
                )
                train_single_run(
                    run_id=f"exp2_{tag}_s{seed}",
                    main_csv=os.path.join(RESULTS_DIR, f"exp2_main_{tag}_seed{seed}.csv"),
                    diag_csv=diag_path,
                    seed=seed,
                    total_steps=2000,
                    warmup_steps=100,
                    eval_every=50,
                    resume=args.resume,
                    **cfg,
                )
                cool()
        return

    if args.mode == "exp2_adaml2_tuned":
        # Fair tuned comparison for Adam-L2:
        # 1) Scan lambda_L2 in {1e-4, 1e-3, 1e-2} on seed=42 (full 2,000 steps)
        # 2) Pick best lambda_L2* by Best Val PPL, copy seed=42 logs, and complete seeds {123, 2026}
        import shutil
        import pandas as pd

        scan_wds = [(1e-4, "1e-4"), (1e-3, "1e-3"), (1e-2, "1e-2")]
        scan_summary = {}
        best_wd = None
        best_tag = None
        best_ppl = float("inf")

        for wd_val, wd_tag in scan_wds:
            m_csv = os.path.join(RESULTS_DIR, f"exp2_adaml2_scan_wd{wd_tag}_seed42.csv")
            d_csv = os.path.join(RESULTS_DIR, f"exp2_adaml2_scan_diag_wd{wd_tag}_seed42.csv")
            train_single_run(
                run_id=f"exp2_adaml2_scan_{wd_tag}",
                main_csv=m_csv,
                diag_csv=d_csv,
                optimizer_name="adam_l2",
                seed=42,
                lr=6e-4,
                weight_decay=wd_val,
                beta2=0.95,
                total_steps=2000,
                warmup_steps=100,
                eval_every=50,
                resume=args.resume,
            )
            df = pd.read_csv(m_csv)
            bppl = float(df["val_ppl"].min())
            bstep = int(df.loc[df["val_ppl"].idxmin(), "step"])
            floss = float(df.iloc[-1]["train_loss"])
            fppl = float(df.iloc[-1]["val_ppl"])
            scan_summary[wd_tag] = {
                "lambda_l2": wd_val,
                "best_val_ppl": round(bppl, 4),
                "best_step": bstep,
                "final_val_ppl": round(fppl, 4),
                "final_train_loss": round(floss, 4),
            }
            if bppl < best_ppl:
                best_ppl = bppl
                best_wd = wd_val
                best_tag = wd_tag
            cool()

        scan_meta = {
            "best_lambda_l2": best_wd,
            "best_tag": best_tag,
            "best_seed42_val_ppl": round(best_ppl, 4),
            "scan_results": scan_summary,
        }
        with open(os.path.join(RESULTS_DIR, "exp2_adaml2_scan_summary.json"), "w", encoding="utf-8") as f:
            json.dump(scan_meta, f, indent=2, ensure_ascii=False)
        print("=== Adam-L2 Scan Summary ===")
        print(json.dumps(scan_meta, indent=2, ensure_ascii=False))

        # Copy winning seed=42 logs into canonical exp2_main_adam_l2_tuned_seed42.csv
        shutil.copyfile(
            os.path.join(RESULTS_DIR, f"exp2_adaml2_scan_wd{best_tag}_seed42.csv"),
            os.path.join(RESULTS_DIR, "exp2_main_adam_l2_tuned_seed42.csv"),
        )
        shutil.copyfile(
            os.path.join(RESULTS_DIR, f"exp2_adaml2_scan_diag_wd{best_tag}_seed42.csv"),
            os.path.join(RESULTS_DIR, "exp2_diag_adam_l2_tuned_seed42.csv"),
        )

        # Complete seeds 123 and 2026 at winning lambda_L2*
        for seed in (123, 2026):
            train_single_run(
                run_id=f"exp2_adam_l2_tuned_s{seed}",
                main_csv=os.path.join(RESULTS_DIR, f"exp2_main_adam_l2_tuned_seed{seed}.csv"),
                optimizer_name="adam_l2",
                seed=seed,
                lr=6e-4,
                weight_decay=best_wd,
                beta2=0.95,
                total_steps=2000,
                warmup_steps=100,
                eval_every=50,
                resume=args.resume,
            )
            cool()
        return

    if args.mode == "exp3_wd":
        # Reuse exp2_main_adamw_seed42.csv for wd=0.1; run {0.0, 0.01, 0.5}
        for wd in (0.0, 0.01, 0.5):
            wd_tag = str(wd).replace(".", "p")
            train_single_run(
                run_id=f"exp3_wd_{wd_tag}",
                main_csv=os.path.join(RESULTS_DIR, f"exp3_wd_{wd_tag}_seed42.csv"),
                optimizer_name="adamw",
                seed=42,
                lr=6e-4,
                weight_decay=wd,
                beta2=0.95,
                total_steps=2000,
                warmup_steps=100,
                eval_every=50,
                resume=args.resume,
            )
            cool()
        return

    if args.mode == "exp3_spike":
        # Normal beta2=0.999 baseline + controlled 25x spike at step 600 for beta2=0.95 and 0.999
        train_single_run(
            run_id="exp3_beta2_0p999_normal",
            main_csv=os.path.join(RESULTS_DIR, "exp3_ablation_beta2_0p999_seed42.csv"),
            optimizer_name="adamw",
            seed=42,
            lr=6e-4,
            weight_decay=0.1,
            beta2=0.999,
            total_steps=2000,
            warmup_steps=100,
            eval_every=50,
            resume=args.resume,
        )
        cool()
        for b2 in (0.95, 0.999):
            b2_tag = str(b2).replace(".", "p")
            train_single_run(
                run_id=f"exp3_spike_b2_{b2_tag}",
                main_csv=os.path.join(RESULTS_DIR, f"exp3_ablation_spike_b2_{b2_tag}_seed42.csv"),
                spike_csv=os.path.join(RESULTS_DIR, f"exp3_spike_trace_b2_{b2_tag}_seed42.csv"),
                optimizer_name="adamw",
                seed=42,
                lr=6e-4,
                weight_decay=0.1,
                beta2=b2,
                total_steps=1000,
                warmup_steps=100,
                eval_every=50,
                spike_step=600,
                spike_mult=25.0,
                resume=args.resume,
            )
            cool()
        return

    if args.mode == "exp3_ablation":
        # All-param decay + Constant LR (no warmup/cosine)
        train_single_run(
            run_id="exp3_all_param_decay",
            main_csv=os.path.join(RESULTS_DIR, "exp3_ablation_all_decay_seed42.csv"),
            optimizer_name="adamw",
            seed=42,
            lr=6e-4,
            weight_decay=0.1,
            beta2=0.95,
            all_param_decay=True,
            total_steps=2000,
            warmup_steps=100,
            eval_every=50,
            resume=args.resume,
        )
        cool()
        train_single_run(
            run_id="exp3_const_lr",
            main_csv=os.path.join(RESULTS_DIR, "exp3_ablation_const_lr_seed42.csv"),
            optimizer_name="adamw",
            seed=42,
            lr=6e-4,
            weight_decay=0.1,
            beta2=0.95,
            lr_schedule="constant",
            total_steps=2000,
            warmup_steps=0,
            eval_every=50,
            resume=args.resume,
        )
        cool()
        return


if __name__ == "__main__":
    main()
