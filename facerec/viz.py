"""Visualizations: identity grid, eigenfaces, confusion matrix, recognition montage."""

from __future__ import annotations

from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _norm(a: np.ndarray) -> np.ndarray:
    a = a - a.min()
    return a / (a.max() + 1e-9)


def plot_identity_grid(X, y, names: List[str], path: str, per_id: int = 4) -> None:
    ids = sorted(np.unique(y))[:10]
    fig, axes = plt.subplots(len(ids), per_id, figsize=(per_id * 1.1, len(ids) * 1.1))
    for r, pid in enumerate(ids):
        idx = np.where(y == pid)[0][:per_id]
        for c in range(per_id):
            ax = axes[r, c]
            ax.imshow(X[idx[c]], cmap="gray"); ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(names[pid], fontsize=8)
    fig.suptitle("Enrolled identities (synthetic)", fontweight="bold")
    fig.tight_layout(); fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)


def plot_eigenfaces(recognizer, path: str, k: int = 8) -> None:
    mean = recognizer.mean_face()
    eig = recognizer.eigenfaces(k)
    fig, axes = plt.subplots(1, k + 1, figsize=((k + 1) * 1.3, 1.7))
    axes[0].imshow(mean, cmap="gray"); axes[0].set_title("mean", fontsize=9)
    axes[0].set_xticks([]); axes[0].set_yticks([])
    for i in range(k):
        axes[i + 1].imshow(_norm(eig[i]), cmap="gray")
        axes[i + 1].set_title(f"PC{i+1}", fontsize=9)
        axes[i + 1].set_xticks([]); axes[i + 1].set_yticks([])
    fig.suptitle("Eigenfaces (mean + top principal components)", fontweight="bold")
    fig.tight_layout(); fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)


def plot_confusion(cm: np.ndarray, names: List[str], path: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Recognition confusion matrix", fontweight="bold", loc="left")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)


def plot_distance_hist(genuine: np.ndarray, impostor: np.ndarray, threshold: float, path: str) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.hist(genuine, bins=25, alpha=0.7, color="#12a668", label="genuine (enrolled)")
    ax.hist(impostor, bins=25, alpha=0.7, color="#d64545", label="impostor (not enrolled)")
    ax.axvline(threshold, color="#161a26", linestyle="--", linewidth=1.5,
               label=f"threshold = {threshold:.0f}")
    ax.set_xlabel("nearest-neighbour distance (eigenspace)"); ax.set_ylabel("count")
    ax.set_title("Open-set separation", fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)


def plot_recognition_montage(system, queries: List[np.ndarray], truths: List[str], path: str) -> None:
    n = len(queries)
    fig, axes = plt.subplots(1, n, figsize=(n * 1.7, 2.3))
    if n == 1:
        axes = [axes]
    for ax, q, truth in zip(axes, queries, truths):
        res = system.identify(q)
        ax.imshow(q, cmap="gray"); ax.set_xticks([]); ax.set_yticks([])
        ok = (res.name == truth) or (not res.matched and truth == "NOT IN DATABASE")
        color = "#12a668" if ok else "#d64545"
        ax.set_title(f"→ {res.name}\n(d={res.distance:.1f})", fontsize=8, color=color)
    fig.suptitle("Recognition results (green = correct)", fontweight="bold")
    fig.tight_layout(); fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)
