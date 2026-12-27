#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


plt.rcParams.update({
    "font.size": 15,
    "axes.titlesize": 18,
    "axes.labelsize": 18,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 15,
})


# ============================================================
# Basic utilities
# ============================================================

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def set_seed(seed: int = 0):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pearson_corr(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    x = x - x.mean()
    y = y - y.mean()

    denom = np.sqrt((x * x).sum()) * np.sqrt((y * y).sum()) + eps
    return float((x * y).sum() / denom)


def rmse_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2) + eps

    return float(1.0 - ss_res / ss_tot)


def fit_linear_ls(y: np.ndarray, X: np.ndarray):
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_pred = X @ beta
    return beta, y_pred, rmse_np(y, y_pred), r2_score_np(y, y_pred)


def get_formula_label(name: str) -> str:
    mapping = {
        "x": r"$x$",
        "a": r"$a$",
        "v": r"$v$",
        "x_plus_v": r"$x+v$",
        "x_minus_v": r"$x-v$",
        "x_plus_a": r"$x+a$",
        "a_plus_v": r"$a+v$",
        "x_sq": r"$x^2$",
        "a_sq": r"$a^2$",
        "v_sq": r"$v^2$",
        "xv": r"$xv$",
        "xa": r"$xa$",
        "av": r"$av$",
        "energy_like": r"$x^2+v^2$",
        "energy_xav": r"$x^2+a^2+v^2$",
        "sin_x": r"$\sin(x)$",
        "state_eq_like": r"$\phi_{\mathrm{state}}$",
        "energy_eq_like": r"$\phi_{\mathrm{energy}}$",
    }
    return mapping.get(name, name)


# ============================================================
# Data
# ============================================================

def load_linear_a_txt(data_path: str):
    """
    Load real_linear_a-style data.

    Expected columns:
        col0: trial id
        col1: time / order
        col2: x
        col3: a
        col4: v

    Returned state order:
        [x, a, v]
    """
    arr = np.loadtxt(data_path, comments="%").astype(np.float32)

    if arr.ndim != 2 or arr.shape[1] < 5:
        raise ValueError(f"Expected at least 5 columns from {data_path}, got {arr.shape}")

    return {
        "trial": arr[:, 0].astype(np.int64),
        "order": arr[:, 1].astype(np.int64),
        "xav": arr[:, 2:5].astype(np.float32),
    }


class StateDataset(Dataset):
    def __init__(self, data: torch.Tensor):
        self.data = data

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx]


# ============================================================
# Model: single-step projected SCDM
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


class SCDM(nn.Module):
    """
    Single-step projected SCDM.

    Pipeline:
        x_t -> X_t = phi(x_t)
        Z_t = U^T X_t
        Z_tilde = C_Z(Z_t)
        eps_hat = eps_theta(Z_tilde, t)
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
# Formula bank for RLA / LA
# ============================================================

def fit_a_from_xv(x: np.ndarray, v: np.ndarray, a: np.ndarray):
    rows = []

    X = np.column_stack([x, np.ones_like(x)])
    beta, pred, rmse, r2 = fit_linear_ls(a, X)
    rows.append({
        "formula_name": "a_approx_x",
        "c1": beta[0],
        "c2": np.nan,
        "c0": beta[1],
        "rmse": rmse,
        "r2": r2,
        "corr_pred_vs_a": pearson_corr(pred, a),
    })

    X = np.column_stack([x, v, np.ones_like(x)])
    beta, pred, rmse, r2 = fit_linear_ls(a, X)
    rows.append({
        "formula_name": "a_approx_x_v",
        "c1": beta[0],
        "c2": beta[1],
        "c0": beta[2],
        "rmse": rmse,
        "r2": r2,
        "corr_pred_vs_a": pearson_corr(pred, a),
    })

    X = np.column_stack([np.sin(x), v, np.ones_like(x)])
    beta, pred, rmse, r2 = fit_linear_ls(a, X)
    rows.append({
        "formula_name": "a_approx_sin_x_v",
        "c1": beta[0],
        "c2": beta[1],
        "c0": beta[2],
        "rmse": rmse,
        "r2": r2,
        "corr_pred_vs_a": pearson_corr(pred, a),
    })

    return pd.DataFrame(rows)


def fit_energy_forms_rla(x_raw: np.ndarray):
    x = x_raw[:, 0].astype(np.float64)
    a = x_raw[:, 1].astype(np.float64)
    v = x_raw[:, 2].astype(np.float64)

    E_ref = x ** 2 + v ** 2

    rows = []

    X = np.column_stack([x ** 2, v ** 2, np.ones_like(x)])
    beta, pred, rmse, r2 = fit_linear_ls(E_ref, X)
    rows.append({
        "formula_name": "E_approx_x2_v2",
        "d1": beta[0],
        "d2": beta[1],
        "d3": np.nan,
        "d0": beta[2],
        "rmse": rmse,
        "r2": r2,
        "corr_pred_vs_E": pearson_corr(pred, E_ref),
    })

    X = np.column_stack([x ** 2, a ** 2, v ** 2, np.ones_like(x)])
    beta, pred, rmse, r2 = fit_linear_ls(E_ref, X)
    rows.append({
        "formula_name": "E_approx_x2_a2_v2",
        "d1": beta[0],
        "d2": beta[1],
        "d3": beta[2],
        "d0": beta[3],
        "rmse": rmse,
        "r2": r2,
        "corr_pred_vs_E": pearson_corr(pred, E_ref),
    })

    return pd.DataFrame(rows), E_ref


def build_formula_bank_rla(x_raw: np.ndarray):
    """
    Build candidate physical quantities for RLA / LA.

    x_raw: [N, 3], columns = x, a, v
    """
    x = x_raw[:, 0].astype(np.float64)
    a = x_raw[:, 1].astype(np.float64)
    v = x_raw[:, 2].astype(np.float64)

    formulas = {
        "x": x,
        "a": a,
        "v": v,
        "x_plus_v": x + v,
        "x_minus_v": x - v,
        "x_plus_a": x + a,
        "a_plus_v": a + v,
        "x_sq": x ** 2,
        "a_sq": a ** 2,
        "v_sq": v ** 2,
        "xv": x * v,
        "xa": x * a,
        "av": a * v,
        "energy_like": x ** 2 + v ** 2,
        "energy_xav": x ** 2 + a ** 2 + v ** 2,
        "sin_x": np.sin(x),
    }

    df_motion = fit_a_from_xv(x, v, a)
    best_motion = df_motion.sort_values("r2", ascending=False).iloc[0]

    if best_motion["formula_name"] == "a_approx_x":
        phi_state = best_motion["c1"] * x + best_motion["c0"]
    elif best_motion["formula_name"] == "a_approx_x_v":
        phi_state = (
            best_motion["c1"] * x
            + best_motion["c2"] * v
            + best_motion["c0"]
        )
    else:
        phi_state = (
            best_motion["c1"] * np.sin(x)
            + best_motion["c2"] * v
            + best_motion["c0"]
        )

    formulas["state_eq_like"] = phi_state

    df_energy, _ = fit_energy_forms_rla(x_raw)
    best_energy = df_energy.sort_values("r2", ascending=False).iloc[0]

    if best_energy["formula_name"] == "E_approx_x2_v2":
        phi_energy = (
            best_energy["d1"] * (x ** 2)
            + best_energy["d2"] * (v ** 2)
            + best_energy["d0"]
        )
    else:
        phi_energy = (
            best_energy["d1"] * (x ** 2)
            + best_energy["d2"] * (a ** 2)
            + best_energy["d3"] * (v ** 2)
            + best_energy["d0"]
        )

    formulas["energy_eq_like"] = phi_energy

    return formulas


# ============================================================
# Collect projected responses
# ============================================================

@torch.no_grad()
def collect_projected_responses(model, data_tensor, raw_tensor, device, batch_size=256):
    loader = DataLoader(StateDataset(data_tensor), batch_size=batch_size, shuffle=False)
    model.eval()

    Z_all = []
    x_raw_all = []

    for batch_idx, x0 in enumerate(loader):
        x0 = x0.to(device)
        t = torch.zeros(x0.shape[0], dtype=torch.long, device=device)

        _, info = model(x0, t, return_all=True)

        Z = info["step_infos"][0]["Z"].detach().cpu()  # [u, B]
        Z_all.append(Z)

        start = batch_idx * batch_size
        end = start + x0.shape[0]
        x_raw_all.append(raw_tensor[start:end].detach().cpu())

    Z_all = torch.cat(Z_all, dim=1).T.numpy()       # [N, u]
    x_raw_all = torch.cat(x_raw_all, dim=0).numpy() # [N, 3]

    return Z_all, x_raw_all


# ============================================================
# Plotting
# ============================================================

def plot_heatmap(
    mat,
    save_path,
    title="",
    xlabel="",
    ylabel="",
    xticks=None,
    yticks=None,
    cmap="coolwarm",
    vmin=-1.0,
    vmax=1.0,
    mark_last_n_cols=0,
    figsize=(8.5, 6),
):
    plt.figure(figsize=figsize)

    im = plt.imshow(mat, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    cbar = plt.colorbar(im)
    cbar.ax.tick_params(labelsize=15)

    plt.title(title, fontsize=18)
    plt.xlabel(xlabel, fontsize=18)
    plt.ylabel(ylabel, fontsize=18)

    if xticks is not None:
        plt.xticks(range(len(xticks)), xticks, rotation=45, ha="right", fontsize=15)
    else:
        plt.xticks(fontsize=15)

    if yticks is not None:
        plt.yticks(range(len(yticks)), yticks, fontsize=15)
    else:
        plt.yticks(fontsize=15)

    if mark_last_n_cols > 0:
        boundary = mat.shape[1] - mark_last_n_cols - 0.5
        plt.axvline(boundary, color="k", linestyle="--", linewidth=1.2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_scatter(x, y, save_path, xlabel="", ylabel="", title=""):
    plt.figure(figsize=(5.8, 4.8))

    plt.scatter(x, y, s=12, alpha=0.7)

    plt.xlabel(xlabel, fontsize=18)
    plt.ylabel(ylabel, fontsize=18)
    plt.title(title, fontsize=18)

    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def reorder_corr_matrix(corr_mat, row_names, col_names, pinned_cols=None):
    if pinned_cols is None:
        pinned_cols = []

    row_score = np.max(np.abs(corr_mat), axis=1)
    row_order = np.argsort(-row_score)

    pinned_idx = [col_names.index(c) for c in pinned_cols if c in col_names]
    free_idx = [j for j in range(len(col_names)) if j not in pinned_idx]

    if len(free_idx) > 0:
        free_score = np.max(np.abs(corr_mat[:, free_idx]), axis=0)
        free_order_local = np.argsort(-free_score)
        free_order = [free_idx[i] for i in free_order_local]
    else:
        free_order = []

    col_order = free_order + pinned_idx

    corr_sorted = corr_mat[row_order][:, col_order]
    row_names_sorted = [row_names[i] for i in row_order]
    col_names_sorted = [col_names[j] for j in col_order]

    return corr_sorted, row_names_sorted, col_names_sorted


def save_best_formula_scatter(
    corr_df: pd.DataFrame,
    Z: np.ndarray,
    formulas: dict,
    target_name: str,
    target_label: str,
    save_path: str,
):
    df_target = corr_df[corr_df["target"] == target_name].sort_values(
        "abs_corr",
        ascending=False,
    )

    if len(df_target) == 0:
        print(f"[Warning] target not found: {target_name}")
        return

    best = df_target.iloc[0]

    feat_idx = int(best["feature_idx"])
    corr_val = float(best["pearson_corr"])

    feat = Z[:, feat_idx - 1]
    target_value = formulas[target_name]

    plot_scatter(
        x=target_value,
        y=feat,
        save_path=save_path,
        xlabel=target_label,
        ylabel=rf"projected response $d_{{{feat_idx}}}$",
        title=rf"corr = {corr_val:.3f}",
    )


# ============================================================
# Analysis
# ============================================================

def analyze_linear_a(Z: np.ndarray, x_raw: np.ndarray, out_dir: str):
    fig_dir = os.path.join(out_dir, "figures")
    formula_dir = os.path.join(fig_dir, "formula_scatter")

    ensure_dir(fig_dir)
    ensure_dir(formula_dir)

    formulas = build_formula_bank_rla(x_raw)
    formula_names = list(formulas.keys())

    corr_mat = np.zeros((Z.shape[1], len(formula_names)), dtype=np.float64)
    row_names = []

    rows = []

    for j in range(Z.shape[1]):
        feat = Z[:, j]
        row_name = rf"$d_{{{j+1}}}$"
        row_names.append(row_name)

        for k, fname in enumerate(formula_names):
            target_val = formulas[fname]
            corr = pearson_corr(feat, target_val)

            corr_mat[j, k] = corr

            rows.append({
                "feature_idx": j + 1,
                "target": fname,
                "pearson_corr": corr,
                "abs_corr": abs(corr),
            })

    corr_df = pd.DataFrame(rows)

    pinned_cols = ["state_eq_like", "energy_eq_like"]

    corr_sorted, row_names_sorted, formula_names_sorted = reorder_corr_matrix(
        corr_mat,
        row_names,
        formula_names,
        pinned_cols=pinned_cols,
    )

    formula_labels_sorted = [get_formula_label(x) for x in formula_names_sorted]

    plot_heatmap(
        corr_sorted,
        save_path=os.path.join(fig_dir, "layer_1_feature_formula_corr.png"),
        title=r"Corr($U^\top X_t$, physical quantities)",
        xlabel=r"physical quantities",
        ylabel=r"projected dimensions of $U^\top X_t$",
        xticks=formula_labels_sorted,
        yticks=row_names_sorted,
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        mark_last_n_cols=len(pinned_cols),
        figsize=(8.5, 6),
    )

    save_best_formula_scatter(
        corr_df=corr_df,
        Z=Z,
        formulas=formulas,
        target_name="state_eq_like",
        target_label=r"$\phi_{\mathrm{state}}$",
        save_path=os.path.join(formula_dir, "best_feature_vs_state_eq.png"),
    )

    save_best_formula_scatter(
        corr_df=corr_df,
        Z=Z,
        formulas=formulas,
        target_name="energy_eq_like",
        target_label=r"$\phi_{\mathrm{energy}}$",
        save_path=os.path.join(formula_dir, "best_feature_vs_energy_eq.png"),
    )

    save_best_formula_scatter(
        corr_df=corr_df,
        Z=Z,
        formulas=formulas,
        target_name="a",
        target_label=r"$a$",
        save_path=os.path.join(formula_dir, "best_feature_vs_a.png"),
    )

    save_best_formula_scatter(
        corr_df=corr_df,
        Z=Z,
        formulas=formulas,
        target_name="energy_like",
        target_label=r"$x^2+v^2$",
        save_path=os.path.join(formula_dir, "best_feature_vs_energy_like.png"),
    )

    print("[Saved figures]")
    print(os.path.join(fig_dir, "layer_1_feature_formula_corr.png"))
    print(os.path.join(formula_dir, "best_feature_vs_state_eq.png"))
    print(os.path.join(formula_dir, "best_feature_vs_energy_eq.png"))
    print(os.path.join(formula_dir, "best_feature_vs_a.png"))
    print(os.path.join(formula_dir, "best_feature_vs_energy_like.png"))


# ============================================================
# Arguments
# ============================================================

def parse_args():
    p = argparse.ArgumentParser("Simplified interpretability analysis for single-step projected SCDM")

    p.add_argument(
        "--data",
        type=str,
        default="real_linear_a.txt",
        help="Path to real_linear_a.txt",
    )

    p.add_argument(
        "--ckpt",
        type=str,
        default="runs_scdm_single_step/checkpoints/best_model.pt",
        help="Path to best_model.pt",
    )

    p.add_argument(
        "--out_dir",
        type=str,
        default="interp_single_step_scdm",
    )

    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )

    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)

    return p.parse_args()


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    set_seed(args.seed)
    ensure_dir(args.out_dir)

    args.device = args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"

    if not os.path.isfile(args.data):
        raise FileNotFoundError(f"Data file not found: {args.data}")

    if not os.path.isfile(args.ckpt):
        raise FileNotFoundError(f"Checkpoint file not found: {args.ckpt}")

    la_dict = load_linear_a_txt(args.data)
    raw = la_dict["xav"]

    raw_t = torch.from_numpy(raw)

    mu = raw_t.mean(0, keepdim=True)
    std = raw_t.std(0, keepdim=True) + 1e-8
    data_all = (raw_t - mu) / std

    ckpt = torch.load(args.ckpt, map_location=args.device)
    ckpt_args = ckpt["args"]

    model = SCDM(
        x_dim=3,
        lift_dim=ckpt_args["lift_dim"],
        subspace_dim=ckpt_args["subspace_dim"],
        hidden=ckpt_args["hidden"],
        temb_dim=ckpt_args["temb_dim"],
        kappa=ckpt_args["kappa"],
        eps_tol=ckpt_args["eps_tol"],
    ).to(args.device)

    model.load_state_dict(ckpt["model"])
    model.eval()

    print("Loaded checkpoint args:")
    print(json.dumps(ckpt_args, indent=2, ensure_ascii=False))
    print(f"actual_rank = {model.actual_rank}")

    Z, x_raw = collect_projected_responses(
        model=model,
        data_tensor=data_all,
        raw_tensor=raw_t,
        device=args.device,
        batch_size=args.batch_size,
    )

    analyze_linear_a(
        Z=Z,
        x_raw=x_raw,
        out_dir=args.out_dir,
    )

    print(f"Done. Results saved to: {args.out_dir}")


if __name__ == "__main__":
    main()