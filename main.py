"""
演示：Shepp-Logan + 平行束 Radon + 泊松噪声 + PyTorch MLEM 重建。

运行方式（在 ``ct_mlem_torch`` 目录下）::

    python main.py

若从上级目录调用 ``python ct_mlem_torch/main.py``，需保证本文件所在目录在
``sys.path`` 中；下面在导入同级模块前已自动插入。

Tensor 形状总览
----------------
1. ``phantom_gt``: ``(1, 1, H, W)`` — 原始 Shepp-Logan（可负）。
2. ``mask``: ``(1, 1, H, W)`` — 圆形支撑。
3. ``mu_true``: ``(1, 1, H, W)`` — 平移到正域后的“发射”真值。
4. ``y_bar``: ``(1, n_angles, n_det)`` — 无噪期望 ``A mu_true``。
5. ``y``: ``(1, n_angles, n_det)`` — ``Poisson(y_bar)`` 观测。
6. ``sens``: ``(1, 1, H, W)`` — ``A^T 1``。
7. ``mu_hat`` (迭代中): ``(1, 1, H, W)`` — 重建。
"""

from __future__ import annotations

import math
import os
import sys

import matplotlib

matplotlib.use("Agg")

# 允许 ``python path/to/main.py`` 方式运行仍能导入同级模块
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import matplotlib.pyplot as plt
import torch

from mlem import mlem_iterate
from phantom import circular_support_mask, shepp_logan_phantom_torch, to_positive_emission
from projector import ParallelBeamProjector


def set_seed(seed: int = 0) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    print(f"device = {device}, dtype = {dtype}")

    # --- 几何与尺寸 ---
    image_size = 256
    n_angles = 180
    angles_deg = torch.linspace(0.0, 180.0 - 180.0 / n_angles, n_angles)

    set_seed(0)

    # --- 1) 真值图像 ---
    phantom_gt = shepp_logan_phantom_torch(
        image_size, device=device, dtype=dtype, use_skimage=True
    )
    mask = circular_support_mask(image_size, image_size, device=device, dtype=dtype)
    phantom_gt = phantom_gt * mask

    # 发射型 MLEM：将真值平移到严格正域
    mu_true = to_positive_emission(phantom_gt, floor=1e-2) * mask

    projector = ParallelBeamProjector(image_size, angles_deg=angles_deg).to(device)

    # --- 2) 无噪 sinogram 与泊松观测（全程 torch）---
    # y_bar = A mu_true，**形状** (1, n_angles, n_det)
    y_bar = projector.forward_project(mu_true)
    total_mean = y_bar.sum()
    target_mean = torch.tensor(5.0e5, device=device, dtype=dtype)
    scale = (target_mean / (total_mean + 1e-9)).clamp(min=1e-6)
    y_bar = y_bar * scale

    # torch.poisson 需要非负浮点期望；加极小偏置避免全零 bin
    y_bar_safe = torch.clamp(y_bar, min=1e-6)
    y = torch.poisson(y_bar_safe)

    print(
        "Shapes: "
        f"mu_true {tuple(mu_true.shape)}, "
        f"y_bar {tuple(y_bar.shape)}, "
        f"y {tuple(y.shape)}, "
        f"n_angles={projector.n_angles}, n_det={projector.n_det}"
    )

    # --- 3) MLEM ---
    n_iters = 60
    loglik_ax_list: list[float] = []
    rms_list: list[float] = []

    sens = projector.sensitivity(1, device=device, dtype=dtype)
    print(f"sensitivity A^T 1: shape={tuple(sens.shape)}, min={float(sens.min()):.3e}, max={float(sens.max()):.3e}")

    # 初值：常数图像（也可用 sens 归一化）
    sum_y = y.sum()
    sum_s = sens.sum().clamp_min(1e-9)
    mu = (sum_y / sum_s).expand_as(sens).clone()

    # 每 10 次迭代留一张图：10, 20, ..., 60 → 6 张
    snap_iters = [j for j in range(10, n_iters + 1, 10)]
    n_snaps = len(snap_iters)
    ncols = 3
    nrows = int(math.ceil(n_snaps / ncols)) if n_snaps else 1
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows))
    axes = axes.ravel() if n_snaps > 1 else [axes]

    snap_idx = 0
    for step in mlem_iterate(
        y,
        projector,
        n_iters=n_iters,
        mu_init=mu,
        eps=1e-9,
        sens=sens,
    ):
        # 对数似然：sum y log(A mu^{k+1}) - A mu^{k+1}，与 step.mu 一致
        ll = step.poisson_log_likelihood
        loglik_ax_list.append(float(ll.item()))

        err = (step.mu - mu_true) * mask
        rms = float(torch.sqrt((err**2).sum() / (mask.sum() + 1e-9)).item())
        rms_list.append(rms)

        if step.iteration == 1 or step.iteration % 10 == 0 or step.iteration == n_iters:
            print(
                f"iter {step.iteration:3d} | "
                f"log-likelihood(y log Aμ - Aμ) = {ll.item():.3e} | "
                f"RMSE(masked vs mu_true) = {rms:.3e}"
            )
        if step.iteration in snap_iters and snap_idx < len(axes):
            ax = axes[snap_idx]
            ax.imshow(
                step.mu.squeeze().detach().cpu().numpy(),
                cmap="gray",
                vmin=float(mu_true.min().cpu()),
                vmax=float(mu_true.max().cpu()),
            )
            ax.set_title(f"MLEM iter {step.iteration}")
            ax.axis("off")
            snap_idx += 1

    mu_final = step.mu

    for j in range(snap_idx, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    out_dir = os.path.join(os.path.dirname(__file__), "outputs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "mlem_progress.png")
    plt.savefig(out_path, dpi=150)
    print(f"saved: {out_path}")

    # --- 4) 汇总图：真值 / 观测 / 重建 / 曲线 ---
    fig2, ax2 = plt.subplots(2, 2, figsize=(9, 8))
    gt_np = (mu_true * mask).squeeze().detach().cpu().numpy()
    rec_np = (mu_final * mask).squeeze().detach().cpu().numpy()
    sino_np = y.squeeze().detach().cpu().numpy()

    im0 = ax2[0, 0].imshow(gt_np, cmap="gray")
    ax2[0, 0].set_title("Ground truth (positive emission, masked)")
    ax2[0, 0].axis("off")
    fig2.colorbar(im0, ax=ax2[0, 0], fraction=0.046)

    im1 = ax2[0, 1].imshow(sino_np.T, cmap="gray", aspect="auto")
    ax2[0, 1].set_title("Noisy sinogram y (transpose for display)")
    ax2[0, 1].set_xlabel("angle index")
    ax2[0, 1].set_ylabel("detector bin")
    fig2.colorbar(im1, ax=ax2[0, 1], fraction=0.046)

    im2 = ax2[1, 0].imshow(rec_np, cmap="gray")
    ax2[1, 0].set_title(f"MLEM reconstruction ({n_iters} iters)")
    ax2[1, 0].axis("off")
    fig2.colorbar(im2, ax=ax2[1, 0], fraction=0.046)

    it_axis = list(range(1, n_iters + 1))
    ax2[1, 1].plot(it_axis, loglik_ax_list, label="Poisson log-lik (y log Aμ - Aμ)")
    ax2[1, 1].set_xlabel("iteration")
    ax2[1, 1].set_ylabel("value")
    ax2[1, 1].grid(True, alpha=0.3)
    ax2[1, 1].legend(loc="best")

    ax_twin = ax2[1, 1].twinx()
    ax_twin.plot(it_axis, rms_list, color="tab:red", alpha=0.7, label="RMSE vs mu_true")
    ax_twin.set_ylabel("RMSE", color="tab:red")
    ax_twin.legend(loc="upper right")

    plt.tight_layout()
    out_path2 = os.path.join(out_dir, "mlem_summary.png")
    plt.savefig(out_path2, dpi=150)
    print(f"saved: {out_path2}")

    plt.show()


if __name__ == "__main__":
    main()
