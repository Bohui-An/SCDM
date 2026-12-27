#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import csv
import math
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt


# ============================================================
# Basic utilities
# ============================================================

def set_seed(seed: int = 0):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def load_linear_txt(data_path: str) -> np.ndarray:
    """
    Load physical data.

    Expected file format:
        column 1: trial id
        column 2: time/order
        column 3-5: physical state variables

    This script uses columns (2, 3, 4) in zero-based indexing,
    corresponding to the last three state variables.
    """
    arr = np.loadtxt(data_path, comments="%", usecols=(2, 3, 4)).astype(np.float32)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected Nx3 from {data_path}, got shape {arr.shape}")
    return arr


class StateDataset(Dataset):
    def __init__(self, data: torch.Tensor):
        self.data = data

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx]


def split_sequence_states(raw: np.ndarray, val_ratio: float = 0.2):
    n = len(raw)
    n_val = max(1, int(round(n * val_ratio)))
    idx = np.arange(n)
    val_idx = idx[-n_val:]
    train_idx = idx[:-n_val]
    return train_idx, val_idx


# ============================================================
# utilities
# ============================================================

def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(
        ((x / timesteps) + s) / (1 + s) * math.pi * 0.5
    ) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    beta = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(beta, 1e-5, 0.999)


def q_sample(x0: torch.Tensor, t: torch.Tensor, alpha_hat: torch.Tensor):
    a_hat = alpha_hat[t].unsqueeze(1)
    eps = torch.randn_like(x0)
    x_t = a_hat.sqrt() * x0 + (1.0 - a_hat).sqrt() * eps
    return x_t, eps


@torch.no_grad()
def sample_ddpm(net, n, x_dim, device, T, alpha, alpha_hat, beta):
    x = torch.randn(n, x_dim, device=device)
    net.eval()

    for t in reversed(range(T)):
        tv = torch.full((x.shape[0],), t, dtype=torch.long, device=device)
        eps_hat = net(x, tv)

        beta_t = beta[t]
        alpha_t = alpha[t]
        a_hat_t = alpha_hat[t]

        mean = (1.0 / alpha_t.sqrt()) * (
            x - ((1.0 - alpha_t) / (1.0 - a_hat_t).sqrt()) * eps_hat
        )

        z = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
        x = mean + beta_t.sqrt() * z

    return x.cpu()


# ============================================================
# Metrics
# ============================================================

def eval_metrics_plain(true_norm: np.ndarray, pred_norm: np.ndarray):
    true_norm = np.asarray(true_norm)
    pred_norm = np.asarray(pred_norm)

    n = min(len(true_norm), len(pred_norm))
    true_norm = true_norm[:n]
    pred_norm = pred_norm[:n]

    r_true = np.linalg.norm(true_norm, axis=1)
    r_pred = np.linalg.norm(pred_norm, axis=1)

    r_mae = float(np.mean(np.abs(r_true - r_pred)))

    c_true = true_norm.mean(axis=0)
    c_pred = pred_norm.mean(axis=0)
    ce_pct = float(np.linalg.norm(c_true - c_pred) * 100.0)

    vfe_pct = float(
        100.0 * (np.mean(r_pred ** 2) - np.mean(r_true ** 2))
        / (np.mean(r_true ** 2) + 1e-12)
    )

    return r_mae, ce_pct, vfe_pct


# ============================================================
# Time embedding
# ============================================================

class FourierTimeEmbed(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        half_dim = dim // 2
        freqs = torch.exp(
            -torch.log(torch.tensor(1e4)) * torch.arange(half_dim) / max(half_dim, 1)
        )
        self.register_buffer("freqs", freqs)
        self.proj = nn.Linear(dim, dim)

    def forward(self, t):
        t = t.float().unsqueeze(1)
        x = t * self.freqs[None, :]
        x = torch.cat([x.sin(), x.cos()], dim=-1)
        return self.proj(x)


# ============================================================
# Learnable subspace
# ============================================================

class LearnableSubspace(nn.Module):
    """
    Learnable subspace U in R^{D x u}.
    """
    def __init__(self, lift_dim: int, subspace_dim: int):
        super().__init__()

        if not (1 <= subspace_dim <= lift_dim):
            raise ValueError(
                f"subspace_dim must be in [1, lift_dim], "
                f"got subspace_dim={subspace_dim}, lift_dim={lift_dim}"
            )

        self.lift_dim = int(lift_dim)
        self.subspace_dim = int(subspace_dim)

        u_raw = torch.empty(self.lift_dim, self.subspace_dim)
        nn.init.xavier_uniform_(u_raw)
        self.U_raw = nn.Parameter(u_raw)

    def orthonormal_U(self) -> torch.Tensor:
        q, _ = torch.linalg.qr(self.U_raw, mode="reduced")
        return q

    @property
    def actual_rank(self):
        return self.subspace_dim


# ============================================================
# SCDM
# ============================================================

class SCDM(nn.Module):
    """
    SCDM with structure-aware compression.

    Pipeline:
        x_t -> X_t = phi(x_t),              X_t in R^{B x D}
        Z_t = U^T X_t,                     Z_t in R^{u x B}
        Z_tilde = C_Z(Z_t),                 compression
        eps_hat = eps_theta(Z_tilde, t)

    The denoising network directly receives Z_tilde in R^{B x u}.
    """
    def __init__(
        self,
        x_dim=3,
        lift_dim=64,
        subspace_dim=8,
        hidden=1024,
        temb_dim=64,
        kappa=1.0,
        eps_tol=1.0,
    ):
        super().__init__()

        self.x_dim = int(x_dim)
        self.lift_dim = int(lift_dim)
        self.subspace_dim = int(subspace_dim)
        self.kappa = float(kappa)
        self.eps_tol = float(eps_tol)

        self.mapping = nn.Sequential(
            nn.Linear(self.x_dim, self.lift_dim),
            nn.GELU(),
            nn.Linear(self.lift_dim, self.lift_dim),
        )

        self.subspace = LearnableSubspace(
            lift_dim=self.lift_dim,
            subspace_dim=self.subspace_dim,
        )

        self.temb = FourierTimeEmbed(dim=temb_dim)

        self.noise_head = nn.Sequential(
            nn.Linear(self.subspace_dim + temb_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.x_dim),
        )

    def projected_compress(self, X_batch: torch.Tensor, return_all: bool = False):
        """
        Single-step projected-space compression.

        Input:
            X_batch: [B, D]
            U:       [D, u]

        Projection:
            Z = U^T X, shape [u, B]

        Compression:
            Z_tilde
            =
            (1 - kappa * lambda) Z
            +
            kappa * lambda^2 Z softmax(Z^T Z)

        where:
            lambda = u / (B * eps_tol^2)

        Output:
            Z_tilde: [B, u]
        """
        U = self.subspace.orthonormal_U()
        X_col = X_batch.T

        _, n = X_col.shape
        u = U.shape[1]

        coeff_scale = u / (n * (self.eps_tol ** 2) + 1e-12)

        Z = U.T @ X_col

        sim = Z.T @ Z
        attn = F.softmax(sim, dim=-1)

        Z_next = (
            (1.0 - self.kappa * coeff_scale) * Z
            + self.kappa * (coeff_scale ** 2) * (Z @ attn)
        )

        Z_tilde = Z_next.T

        if return_all:
            out = {
                "U": U,
                "Z_tilde": Z_tilde,
                "step_infos": [
                    {
                        "Z": Z,
                        "Z_next": Z_next,
                        "sim": sim,
                        "attn": attn,
                        "Z_energy": (Z ** 2).mean(),
                        "Z_next_energy": (Z_next ** 2).mean(),
                        "attn_entropy": (
                            -((attn + 1e-12).log() * attn)
                        ).sum(dim=-1).mean(),
                        "coeff_scale": coeff_scale,
                        "step": 1,
                    }
                ],
            }
            return Z_tilde, out

        return Z_tilde

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, return_all: bool = False):
        X_t = self.mapping(x_t)

        Z_tilde, comp_info = self.projected_compress(X_t, return_all=True)

        te = self.temb(t)
        h = torch.cat([Z_tilde, te], dim=1)

        eps_hat = self.noise_head(h)

        if return_all:
            comp_info["X_t"] = X_t
            return eps_hat, comp_info

        return eps_hat

    @property
    def actual_rank(self):
        return self.subspace.actual_rank


# ============================================================
# EMA
# ============================================================

def update_ema(net, ema_net, decay=0.995):
    with torch.no_grad():
        for p, q in zip(net.parameters(), ema_net.parameters()):
            q.data.mul_(decay).add_(p.data, alpha=1 - decay)


# ============================================================
# Plotting
# ============================================================

def plot_train_curve(train_csv: str, save_path: str):
    data = np.genfromtxt(
        train_csv,
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8",
    )
    epoch = data["epoch"]
    loss = data["loss"]

    plt.figure(figsize=(7, 5))
    plt.plot(epoch, loss, linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Train loss")
    plt.title("Training loss curve")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_original_generated_scatter_like_crate(
    original_data: np.ndarray,
    generated_data: np.ndarray,
    save_path: str,
    dim_x: int = 0,
    dim_y: int = 1,
    x_label: str = None,
    y_label: str = None,
    title: str = None,
    original_label: str = "Original",
    generated_label: str = "Generated",
    max_points: int = None,
    alpha_gen: float = 0.7,
):
    original_data = np.asarray(original_data)
    generated_data = np.asarray(generated_data)

    if original_data.ndim != 2 or generated_data.ndim != 2:
        raise ValueError("original_data and generated_data must be 2D arrays.")

    if original_data.shape[1] <= max(dim_x, dim_y) or generated_data.shape[1] <= max(dim_x, dim_y):
        raise ValueError(f"Requested dims ({dim_x}, {dim_y}) exceed data dimension.")

    if max_points is not None and len(original_data) > max_points:
        idx_o = np.random.choice(len(original_data), size=max_points, replace=False)
        original_plot = original_data[idx_o]
    else:
        original_plot = original_data

    if max_points is not None and len(generated_data) > max_points:
        idx_g = np.random.choice(len(generated_data), size=max_points, replace=False)
        generated_plot = generated_data[idx_g]
    else:
        generated_plot = generated_data

    plt.figure(figsize=(6, 6))
    plt.scatter(
        original_plot[:, dim_x],
        original_plot[:, dim_y],
        s=10,
        label=original_label,
    )
    plt.scatter(
        generated_plot[:, dim_x],
        generated_plot[:, dim_y],
        s=10,
        label=generated_label,
        alpha=alpha_gen,
    )

    if x_label is not None:
        plt.xlabel(x_label)
    if y_label is not None:
        plt.ylabel(y_label)
    if title is not None:
        plt.title(title)

    plt.axis("equal")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


# ============================================================
# SCDM statistics
# ============================================================

@torch.no_grad()
def collect_scdm_stats(model, data_tensor, device, batch_size=256):
    loader = DataLoader(StateDataset(data_tensor), batch_size=batch_size, shuffle=False)
    model.eval()

    z_energies = []
    z_next_energies = []
    attn_entropies = []

    for x0 in loader:
        x0 = x0.to(device)
        t = torch.zeros(x0.shape[0], dtype=torch.long, device=device)

        _, info = model(x0, t, return_all=True)

        if len(info["step_infos"]) > 0:
            last_info = info["step_infos"][-1]

            z_energies.append(last_info["Z_energy"].detach().cpu().item())
            z_next_energies.append(last_info["Z_next_energy"].detach().cpu().item())
            attn_entropies.append(last_info["attn_entropy"].detach().cpu().item())

    stats = {
        "avg_Z_energy": float(np.mean(z_energies)) if len(z_energies) > 0 else 0.0,
        "avg_Z_next_energy": float(np.mean(z_next_energies)) if len(z_next_energies) > 0 else 0.0,
        "avg_attn_entropy": float(np.mean(attn_entropies)) if len(attn_entropies) > 0 else 0.0,
    }

    return stats


# ============================================================
# Arguments
# ============================================================

def parse_args():
    p = argparse.ArgumentParser("SCDM-DDPM on 3D physical data")

    p.add_argument("--data", type=str, default="real_linear_a.txt")
    p.add_argument("--save_dir", type=str, default="runs_scdm_single_step")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--epochs", type=int, default=3000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--ema_decay", type=float, default=0.995)
    p.add_argument("--log_every", type=int, default=100)

    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--n_gen_eval", type=int, default=1000)

    p.add_argument("--lift_dim", type=int, default=64)
    p.add_argument("--subspace_dim", type=int, default=8)
    p.add_argument("--kappa", type=float, default=1.0)
    p.add_argument("--eps_tol", type=float, default=1.0)

    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--temb_dim", type=int, default=64)

    return p.parse_args()


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    args.device = args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"

    set_seed(args.seed)
    ensure_dir(args.save_dir)

    ckpt_dir = os.path.join(args.save_dir, "checkpoints")
    log_dir = os.path.join(args.save_dir, "logs")
    fig_dir = os.path.join(args.save_dir, "figures")
    sample_dir = os.path.join(args.save_dir, "samples")

    ensure_dir(ckpt_dir)
    ensure_dir(log_dir)
    ensure_dir(fig_dir)
    ensure_dir(sample_dir)

    raw = load_linear_txt(args.data)
    train_idx, val_idx = split_sequence_states(raw, val_ratio=0.2)

    raw_tr = torch.from_numpy(raw[train_idx])
    raw_va = torch.from_numpy(raw[val_idx])

    mu = raw_tr.mean(0, keepdim=True)
    std = raw_tr.std(0, keepdim=True) + 1e-8

    data_tr = (raw_tr - mu) / std
    data_va = (raw_va - mu) / std

    train_loader = DataLoader(
        StateDataset(data_tr),
        batch_size=args.batch,
        shuffle=True,
        drop_last=True,
    )

    beta = cosine_beta_schedule(args.T).to(args.device)
    alpha = 1.0 - beta
    alpha_hat = torch.cumprod(alpha, dim=0)

    model = SCDM(
        x_dim=3,
        lift_dim=args.lift_dim,
        subspace_dim=args.subspace_dim,
        hidden=args.hidden,
        temb_dim=args.temb_dim,
        kappa=args.kappa,
        eps_tol=args.eps_tol,
    ).to(args.device)

    ema_model = SCDM(
        x_dim=3,
        lift_dim=args.lift_dim,
        subspace_dim=args.subspace_dim,
        hidden=args.hidden,
        temb_dim=args.temb_dim,
        kappa=args.kappa,
        eps_tol=args.eps_tol,
    ).to(args.device)

    actual_rank = int(model.actual_rank)

    print("==> Training single-step SCDM-DDPM on 3D physical data...")
    print(
        f"    lift_dim={args.lift_dim}, "
        f"subspace_dim={args.subspace_dim}, "
        f"T={args.T}, "
        f"kappa={args.kappa}, "
        f"device={args.device}"
    )
    print("    Mode: x_t -> X_t -> Z_t=U^T X_t -> Z_tilde -> eps_theta(Z_tilde,t)")

    ema_model.load_state_dict(model.state_dict())

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.wd,
    )

    train_log_csv = os.path.join(log_dir, "train_log.csv")
    with open(train_log_csv, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "loss"])

    best_loss = float("inf")
    best_ckpt = os.path.join(ckpt_dir, "best_model.pt")

    for epoch in range(1, args.epochs + 1):
        model.train()
        last_loss = None

        for x0 in train_loader:
            x0 = x0.to(args.device)

            t_scalar = torch.randint(0, args.T, (1,), device=args.device)
            t = t_scalar.repeat(x0.shape[0])

            x_t, eps = q_sample(x0, t, alpha_hat)
            eps_hat = model(x_t, t)

            loss = F.mse_loss(eps_hat, eps)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            update_ema(model, ema_model, decay=args.ema_decay)

            last_loss = float(loss.item())

        with open(train_log_csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, last_loss])

        if last_loss is not None and last_loss < best_loss:
            best_loss = last_loss
            torch.save(
                {
                    "model": ema_model.state_dict(),
                    "best_loss": best_loss,
                    "args": vars(args),
                    "actual_rank": actual_rank,
                    "mode": "single_step_scdm",
                },
                best_ckpt,
            )

        if epoch % args.log_every == 0 or epoch == 1 or epoch == args.epochs:
            print(f"[Epoch {epoch:4d}] loss = {last_loss:.6e}")

    print(f"[Train] best loss = {best_loss:.6e}")
    print(f"[Train] best checkpoint = {best_ckpt}")

    ckpt = torch.load(best_ckpt, map_location=args.device)
    ema_model.load_state_dict(ckpt["model"])
    ema_model.eval()

    scdm_stats = collect_scdm_stats(
        model=ema_model,
        data_tensor=data_va,
        device=args.device,
        batch_size=256,
    )

    print("[SCDM stats]")
    for k, v in scdm_stats.items():
        print(f"  {k} = {v:.6f}")

    plot_train_curve(
        train_log_csv,
        os.path.join(fig_dir, "train_loss_curve.jpg"),
    )

    gen_vis = sample_ddpm(
        ema_model,
        n=1000,
        x_dim=3,
        device=args.device,
        T=args.T,
        alpha=alpha,
        alpha_hat=alpha_hat,
        beta=beta,
    ).numpy()

    gen_big = sample_ddpm(
        ema_model,
        n=args.n_gen_eval,
        x_dim=3,
        device=args.device,
        T=args.T,
        alpha=alpha,
        alpha_hat=alpha_hat,
        beta=beta,
    ).numpy()

    gen_vis_raw = gen_vis * std.numpy() + mu.numpy()
    gen_big_raw = gen_big * std.numpy() + mu.numpy()

    np.save(os.path.join(sample_dir, "generated_samples_vis_norm.npy"), gen_vis)
    np.save(os.path.join(sample_dir, "generated_samples_eval_norm.npy"), gen_big)
    np.save(os.path.join(sample_dir, "generated_samples_vis_raw.npy"), gen_vis_raw)
    np.save(os.path.join(sample_dir, "generated_samples_eval_raw.npy"), gen_big_raw)

    real_all_norm = ((raw - mu.numpy()) / std.numpy()).astype(np.float32)

    title = (
        f"Single-step SCDM-DDPM, "
        f"lift_dim={args.lift_dim}, "
        f"subspace_dim={args.subspace_dim}"
    )

    plot_original_generated_scatter_like_crate(
        original_data=real_all_norm,
        generated_data=gen_vis,
        save_path=os.path.join(fig_dir, f"scdm_lift_{args.lift_dim}_scatter_x_a_norm.jpg"),
        dim_x=0,
        dim_y=1,
        x_label="x",
        y_label="a",
        title=title,
    )

    plot_original_generated_scatter_like_crate(
        original_data=real_all_norm,
        generated_data=gen_vis,
        save_path=os.path.join(fig_dir, f"scdm_lift_{args.lift_dim}_scatter_x_v_norm.jpg"),
        dim_x=0,
        dim_y=2,
        x_label="x",
        y_label="v",
        title=title,
    )

    plot_original_generated_scatter_like_crate(
        original_data=real_all_norm,
        generated_data=gen_vis,
        save_path=os.path.join(fig_dir, f"scdm_lift_{args.lift_dim}_scatter_a_v_norm.jpg"),
        dim_x=1,
        dim_y=2,
        x_label="a",
        y_label="v",
        title=title,
    )

    r_mae_plain, ce_pct_plain, vfe_pct_plain = eval_metrics_plain(real_all_norm, gen_big)

    print(
        f"[All-norm] mode=single_step_scdm, "
        f"lift_dim={args.lift_dim}, "
        f"subspace_dim={args.subspace_dim}, "
        f"rank_used={actual_rank}"
    )
    print(
        f"[All-norm] R_MAE={r_mae_plain:.6e} | "
        f"MDN%CE={ce_pct_plain:.2f}% | "
        f"%VFE={vfe_pct_plain:+.2f}%"
    )

    quality_score_plain = float(
        r_mae_plain + abs(ce_pct_plain) / 100.0 + abs(vfe_pct_plain) / 100.0
    )

    metrics_path = os.path.join(args.save_dir, "metrics.csv")

    with open(metrics_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "mode",
                "lift_dim",
                "subspace_dim",
                "rank_used",
                "T",
                "best_loss",
                "R_MAE_plain",
                "MDN_CE_plain_pct",
                "VFE_plain_pct",
                "quality_score_plain",
                "avg_Z_energy",
                "avg_Z_next_energy",
                "avg_attn_entropy",
            ]
        )
        w.writerow(
            [
                "single_step_scdm",
                args.lift_dim,
                args.subspace_dim,
                actual_rank,
                args.T,
                round(best_loss, 8),
                round(r_mae_plain, 8),
                round(ce_pct_plain, 8),
                round(vfe_pct_plain, 8),
                round(quality_score_plain, 8),
                round(scdm_stats["avg_Z_energy"], 8),
                round(scdm_stats["avg_Z_next_energy"], 8),
                round(scdm_stats["avg_attn_entropy"], 8),
            ]
        )

    summary = {
        "mode": "single_step_scdm",
        "lift_dim": args.lift_dim,
        "subspace_dim": args.subspace_dim,
        "rank_used": actual_rank,
        "T": args.T,
        "kappa": args.kappa,
        "eps_tol": args.eps_tol,
        "best_loss": best_loss,
        "R_MAE_plain": r_mae_plain,
        "MDN_CE_plain_pct": ce_pct_plain,
        "VFE_plain_pct": vfe_pct_plain,
        "quality_score_plain": quality_score_plain,
        **scdm_stats,
    }

    with open(os.path.join(log_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    with open(os.path.join(log_dir, "summary.txt"), "w", encoding="utf-8") as f:
        for k, v in summary.items():
            f.write(f"{k}={v}\n")

    print(f"All results saved under: {args.save_dir}")


if __name__ == "__main__":
    main()