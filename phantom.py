"""
Shepp-Logan 模体生成（仅用于数据准备，可调用 skimage）。

Tensor 形状约定
----------------
- 输出 ``phantom``: ``(1, 1, H, W)``，float32/float64，与 device 一致。
- 内部若从 skimage 读取，会先得到 NumPy ``(H0, W0)``，再用 ``torch.from_numpy``
  转成 Tensor，之后 **仅使用 torch** 做 resize 与归一化。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def shepp_logan_phantom_torch(
    size: int,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    use_skimage: bool = True,
) -> torch.Tensor:
    """
    生成 2D Shepp-Logan 模体。

    Parameters
    ----------
    size : int
        目标边长 ``H = W = size``。
    device, dtype :
        输出 Tensor 所在设备与类型。

    Returns
    -------
    torch.Tensor
        **形状** ``(1, 1, size, size)`` — 改良 Shepp-Logan（与 skimage 一致），
        数值含负值；MLEM 前会在 ``main`` 中平移到严格正域以适配泊松发射模型。

    形状流水线（use_skimage=True）
    ------------------------------
    1. skimage ``(400, 400)`` ndarray
    2. ``torch.from_numpy`` → ``(400, 400)``
    3. ``unsqueeze(0).unsqueeze(0)`` → ``(1, 1, 400, 400)``
    4. ``interpolate`` → ``(1, 1, size, size)``
    """
    dev = torch.device(device)

    if use_skimage:
        from skimage.data import shepp_logan_phantom  # type: ignore

        p_np = shepp_logan_phantom()
        p = torch.from_numpy(p_np).to(device=dev, dtype=dtype)
        # (H0, W0) -> (1, 1, H0, W0)
        p = p.unsqueeze(0).unsqueeze(0)
    else:
        # 极简占位：均匀圆盘（无 skimage 时仍可跑通流程）
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, size, device=dev, dtype=dtype),
            torch.linspace(-1.0, 1.0, size, device=dev, dtype=dtype),
            indexing="ij",
        )
        p = ((xx**2 + yy**2) <= 0.9**2).to(dtype).unsqueeze(0).unsqueeze(0)

    if p.shape[-1] != size or p.shape[-2] != size:
        # (1,1,H0,W0) -> (1,1,size,size)
        p = F.interpolate(p, size=(size, size), mode="bilinear", align_corners=False)

    return p


def circular_support_mask(
    height: int,
    width: int,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    单位圆内为 1，外为 0（与常见 Radon 圆形重建域一致）。

    Returns
    -------
    torch.Tensor
        **形状** ``(1, 1, height, width)``。
    """
    dev = torch.device(device)
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, height, device=dev, dtype=dtype),
        torch.linspace(-1.0, 1.0, width, device=dev, dtype=dtype),
        indexing="ij",
    )
    m = (xx * xx + yy * yy <= 1.0).to(dtype)
    return m.unsqueeze(0).unsqueeze(0)


def to_positive_emission(
    mu_att: torch.Tensor,
    *,
    floor: float = 1e-2,
) -> torch.Tensor:
    """
    将可能含负值的模体平移到正域，便于泊松采样 ``Poisson(A mu)``。

    Parameters
    ----------
    mu_att : torch.Tensor
        **形状** ``(B, 1, H, W)`` 或 ``(1, 1, H, W)``。

    Returns
    -------
    torch.Tensor
        与 ``mu_att`` 同形状，元素满足 ``>= floor``。
    """
    m = mu_att.min()
    return mu_att - m + float(floor)
