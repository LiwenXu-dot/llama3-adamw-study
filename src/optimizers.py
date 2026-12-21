"""
Optimizer builders for Mini-Llama 3 experiments:
- AdamW (decoupled weight decay on 2D linear matrices; optional all-param decay ablation)
- Adam-L2 (coupled L2 regularization added to gradients before 1st/2nd moment updates)
- SGD + Momentum
- Muon + AdamW (Newton-Schulz orthogonalized Nesterov updates for hidden 2D matrices,
  AdamW for Embedding, RMSNorm, and LM-Head)
"""
import math
import torch
from torch.optim import Optimizer


def partition_parameters(model: torch.nn.Module, all_param_decay: bool = False):
    """
    Partition parameters into:
    - hidden_2d: 2D weight matrices inside Transformer blocks (Attention + SwiGLU)
    - lm_head: output projection weight
    - embedding: token embedding weight
    - norm: 1D RMSNorm gain parameters
    For standard Llama 3 AdamW: decay = hidden_2d + lm_head (all 2D linear weights),
    no_decay = embedding + norm.
    """
    hidden_2d, lm_head, embedding, norm = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "tok_embeddings" in name:
            embedding.append(p)
        elif "lm_head" in name:
            lm_head.append(p)
        elif "norm" in name or p.ndim < 2:
            norm.append(p)
        else:
            hidden_2d.append(p)

    if all_param_decay:
        decay = hidden_2d + lm_head + embedding + norm
        no_decay = []
    else:
        decay = hidden_2d + lm_head
        no_decay = embedding + norm

    return {
        "hidden_2d": hidden_2d,
        "lm_head": lm_head,
        "embedding": embedding,
        "norm": norm,
        "decay": decay,
        "no_decay": no_decay,
    }


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """
    Quintic Newton-Schulz iteration to approximate the polar factor U V^T of matrix G.
    Follows Keller Jordan (2024) Muon specification.
    """
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class MuonAdamWHybrid(Optimizer):
    """
    Hybrid optimizer:
    - param_groups with group['is_muon'] == True: Nesterov momentum (mu=0.95) +
      5-step Newton-Schulz orthogonalization + RMS-aligned scaling + decoupled weight decay.
    - param_groups with group['is_muon'] == False: standard bias-corrected AdamW.
    """

    def __init__(
        self,
        hidden_2d_params,
        adamw_decay_params,
        adamw_nodecay_params,
        muon_lr: float = 0.02,
        muon_momentum: float = 0.95,
        muon_wd: float = 0.1,
        ns_steps: int = 5,
        adamw_lr: float = 6e-4,
        betas=(0.9, 0.95),
        eps: float = 1e-8,
        adamw_wd: float = 0.1,
    ):
        param_groups = [
            {
                "params": list(hidden_2d_params),
                "lr": muon_lr,
                "base_lr": muon_lr,
                "momentum": muon_momentum,
                "weight_decay": muon_wd,
                "ns_steps": ns_steps,
                "is_muon": True,
            },
            {
                "params": list(adamw_decay_params),
                "lr": adamw_lr,
                "base_lr": adamw_lr,
                "betas": betas,
                "eps": eps,
                "weight_decay": adamw_wd,
                "is_muon": False,
            },
            {
                "params": list(adamw_nodecay_params),
                "lr": adamw_lr,
                "base_lr": adamw_lr,
                "betas": betas,
                "eps": eps,
                "weight_decay": 0.0,
                "is_muon": False,
            },
        ]
        # Filter out empty groups
        param_groups = [g for g in param_groups if len(g["params"]) > 0]
        super().__init__(param_groups, defaults={})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            if group["is_muon"]:
                mu = group["momentum"]
                ns_steps = group["ns_steps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buf = state["momentum_buffer"]
                    buf.mul_(mu).add_(g)
                    # Nesterov lookahead
                    g_nesterov = g.add(buf, alpha=mu)
                    orth = zeropower_via_newtonschulz5(g_nesterov, steps=ns_steps)
                    # Aspect-ratio scaling following Jordan et al. (2024) Muon
                    scale = math.sqrt(max(1.0, p.size(0) / p.size(1)))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr * scale)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    t = state["step"]
                    m, v = state["exp_avg"], state["exp_avg_sq"]
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** t
                    bc2 = 1.0 - beta2 ** t
                    denom = (v / bc2).sqrt().add_(eps)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(m / bc1, denom, value=-lr)
        return loss


def build_optimizer(
    model: torch.nn.Module,
    name: str,
    lr: float = 6e-4,
    weight_decay: float = 0.1,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-8,
    momentum: float = 0.9,
    muon_lr: float = 0.02,
    all_param_decay: bool = False,
):
    parts = partition_parameters(model, all_param_decay=all_param_decay)

    if name == "adamw":
        groups = []
        if parts["decay"]:
            groups.append({"params": parts["decay"], "weight_decay": weight_decay, "base_lr": lr})
        if parts["no_decay"]:
            groups.append({"params": parts["no_decay"], "weight_decay": 0.0, "base_lr": lr})
        return torch.optim.AdamW(groups, lr=lr, betas=(beta1, beta2), eps=eps)

    if name == "adam_l2":
        # PyTorch torch.optim.Adam couples weight_decay directly into grad: g <- g + wd * p
        groups = []
        if parts["decay"]:
            groups.append({"params": parts["decay"], "weight_decay": weight_decay, "base_lr": lr})
        if parts["no_decay"]:
            groups.append({"params": parts["no_decay"], "weight_decay": 0.0, "base_lr": lr})
        return torch.optim.Adam(groups, lr=lr, betas=(beta1, beta2), eps=eps)

    if name == "sgdm":
        groups = [
            {"params": parts["decay"], "weight_decay": 1e-4, "base_lr": lr},
            {"params": parts["no_decay"], "weight_decay": 0.0, "base_lr": lr},
        ]
        return torch.optim.SGD(groups, lr=lr, momentum=momentum)

    if name == "muon_adamw":
        return MuonAdamWHybrid(
            hidden_2d_params=parts["hidden_2d"],
            adamw_decay_params=parts["lm_head"],
            adamw_nodecay_params=parts["embedding"] + parts["norm"],
            muon_lr=muon_lr,
            muon_momentum=0.95,
            muon_wd=weight_decay,
            ns_steps=5,
            adamw_lr=lr,
            betas=(beta1, beta2),
            eps=eps,
            adamw_wd=weight_decay,
        )

    raise ValueError(f"Unknown optimizer: {name}")
