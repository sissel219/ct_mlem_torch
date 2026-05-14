"""
MLEM（发射型泊松统计，离散算子 A 为 ParallelBeamProjector）。

迭代（逐元素）::

    sens = A^T 1
    Ax = A mu^k
    mu^{k+1} = mu^k * ( A^T( y / (Ax + eps) ) / (sens + eps) )

与常见写法 ``mu^{k+1} = mu^k / (A^T 1) * A^T(y / (A mu^k))`` 等价。

Tensor 形状
-----------
- ``mu``, ``sens``: ``(B, 1, H, W)``
- ``y``, ``Ax``: ``(B, n_angles, n_det)``
- ``ratio``: ``(B, n_angles, n_det)``
- ``bp``: ``(B, 1, H, W)``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator

import torch

from projector import ParallelBeamProjector


@dataclass
class MLEMStep:
    iteration: int
    mu: torch.Tensor
    ax: torch.Tensor  # A mu，与当前 mu 同步（迭代末尾前向）
    poisson_log_likelihood: torch.Tensor


def poisson_log_likelihood(y: torch.Tensor, lam: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    """
    标量 ``sum( y * log(lam + eps) - lam )``（忽略与 ``y!`` 相关的常数项）。

    y, lam: 任意相同形状，非负。
    """
    le = torch.log(lam + eps)
    return (y * le - lam).sum()


def mlem_iterate(
    y: torch.Tensor,
    projector: ParallelBeamProjector,
    *,
    n_iters: int,
    mu_init: torch.Tensor | None = None,
    eps: float = 1e-9,
    sens: torch.Tensor | None = None,
) -> Iterator[MLEMStep]:
    """
    生成每次迭代状态（惰性迭代器，便于 ``main`` 打印与可视化）。

    y: ``(B, n_angles, n_det)``
    """
    if y.dim() != 3:
        raise ValueError("y must be (B, n_angles, n_det)")
    b = y.shape[0]
    device, dtype = y.device, y.dtype
    h = w = projector.image_size

    if sens is None:
        sens = projector.sensitivity(b, device=device, dtype=dtype)
    else:
        if sens.shape != (b, 1, h, w):
            raise ValueError("sens shape mismatch")

    if mu_init is None:
        # 与总量匹配的平滑初值
        sum_y = y.sum(dim=(1, 2), keepdim=True).view(b, 1, 1, 1)
        sum_s = sens.sum(dim=(1, 2, 3), keepdim=True).clamp_min(eps)
        mu = (sum_y / sum_s).expand(b, 1, h, w).clone()
    else:
        mu = mu_init.clone()

    for it in range(1, n_iters + 1):
        # ax = A mu^k，用于比值 y / (A mu^k)；**形状** (B, n_angles, n_det)
        ax = projector.forward_project(mu)
        ratio = y / (ax + eps)
        bp = projector.back_project(ratio)
        mu = mu * (bp / (sens + eps))
        mu = torch.clamp(mu, min=0.0)
        # 与当前 mu^{k+1} 一致：用 A mu^{k+1} 评估泊松对数似然（多一次前向）
        ax_after = projector.forward_project(mu)
        ll = poisson_log_likelihood(y, ax_after, eps=eps)
        yield MLEMStep(
            iteration=it,
            mu=mu.detach(),
            ax=ax_after.detach(),
            poisson_log_likelihood=ll.detach(),
        )


def mlem_reconstruct(
    y: torch.Tensor,
    projector: ParallelBeamProjector,
    *,
    n_iters: int,
    mu_init: torch.Tensor | None = None,
    eps: float = 1e-9,
    callback: Callable[[MLEMStep], None] | None = None,
) -> tuple[torch.Tensor, list[float]]:
    """
    运行 ``n_iters`` 次 MLEM，返回 ``(mu_final, loglik_trace)``。
    """
    sens = projector.sensitivity(y.shape[0], device=y.device, dtype=y.dtype)
    ll_list: list[float] = []
    mu_last = None
    for step in mlem_iterate(
        y,
        projector,
        n_iters=n_iters,
        mu_init=mu_init,
        eps=eps,
        sens=sens,
    ):
        mu_last = step.mu
        ll_list.append(float(step.poisson_log_likelihood.item()))
        if callback is not None:
            callback(step)
    assert mu_last is not None
    return mu_last, ll_list
