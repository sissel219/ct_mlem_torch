"""
平行束 Radon 前向投影与反投影（纯 PyTorch，可 GPU）。

几何约定（与实现一致）
----------------------
- 图像 ``x``：**形状** ``(B, 1, H, W)``，行对应 y、列对应 x。
- 对每个角度 ``theta``（度，逆时针）：先将图像绕中心旋转 ``theta``，
  再沿 **行方向（y）** 把每 **列** 上像素求和，得到长度 ``W`` 的一维投影。
  等价于：射线与 y 轴平行，探测器沿 x 轴排布。
- Sinogram：**形状** ``(B, n_angles, n_det)``，其中 ``n_det = W``（与 skimage 常用
  对角线长度不同，为教学自洽的离散近似）。

前向与反投影为离散伴随对（rotate–sum / smear–rotate），用于 MLEM 时与
``y / (A x)`` 公式一致。

Tensor 形状小结
---------------
| 变量        | 形状                      |
|-------------|---------------------------|
| x (输入)    | ``(B, 1, H, W)``          |
| sino (输出) | ``(B, n_angles, n_det)``  |
| n_det       | ``= W``                   |
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F


def _deg2rad(x: torch.Tensor | float) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x)
    return x * (math.pi / 180.0)


def rotate_image(
    x: torch.Tensor,
    angle_deg: torch.Tensor | float,
) -> torch.Tensor:
    """
    对 batch 图像绕中心逆时针旋转 ``angle_deg``（度）。

    x: ``(N, C, H, W)``
    返回: 同形状。

    内部 ``affine_grid`` 的 2×3 矩阵将 **输出** 归一化坐标映射到 **输入**，
    从而实现输出图 = 输入图逆时针旋转。
    """
    if x.dim() != 4:
        raise ValueError("x must be (N, C, H, W)")
    n, c, h, w = x.shape
    device, dtype = x.device, x.dtype
    ang = torch.as_tensor(angle_deg, device=device, dtype=dtype)
    if ang.dim() == 0:
        ang = ang.view(1).expand(n)
    elif ang.shape[0] == 1 and n > 1:
        ang = ang.expand(n)
    cos_t = torch.cos(_deg2rad(ang))
    sin_t = torch.sin(_deg2rad(ang))
    # 输出像素 (xo,yo) 采样自输入 (xi,yi) = R(-theta) (xo,yo)  => 逆时针旋转输出
    theta = torch.zeros(n, 2, 3, device=device, dtype=dtype)
    theta[:, 0, 0] = cos_t
    theta[:, 0, 1] = sin_t
    theta[:, 1, 0] = -sin_t
    theta[:, 1, 1] = cos_t
    grid = F.affine_grid(theta, (n, c, h, w), align_corners=False)
    return F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")


class ParallelBeamProjector(torch.nn.Module):
    """
    平行束：离散旋转 + 列方向射线积分（沿行求和）及其伴随（列复制 + 反向旋转）。
    """

    def __init__(
        self,
        image_size: int,
        angles_deg: Sequence[float] | torch.Tensor,
    ) -> None:
        super().__init__()
        if image_size <= 0:
            raise ValueError("image_size must be positive")
        self.image_size = int(image_size)
        if isinstance(angles_deg, torch.Tensor):
            buf = angles_deg.detach().float().view(-1).clone()
        else:
            buf = torch.tensor(list(angles_deg), dtype=torch.float32)
        self.register_buffer("angles_deg", buf, persistent=False)

    @property
    def n_angles(self) -> int:
        return int(self.angles_deg.numel())

    @property
    def n_det(self) -> int:
        """探测器 bin 数 = 图像宽度 W。"""
        return self.image_size

    def forward_project(self, x: torch.Tensor) -> torch.Tensor:
        """
        A x

        x: ``(B, 1, H, W)`` 且 ``H == W == image_size``
        返回: ``(B, n_angles, n_det)``
        """
        if x.dim() != 4 or x.shape[1] != 1:
            raise ValueError("x must be (B, 1, H, W)")
        b, _, h, w = x.shape
        if h != self.image_size or w != self.image_size:
            raise ValueError(f"expected spatial ({self.image_size},{self.image_size}), got {(h, w)}")

        device, dtype = x.device, x.dtype
        out = torch.empty(b, self.n_angles, self.n_det, device=device, dtype=dtype)
        for k, ang in enumerate(self.angles_deg.to(device=device, dtype=dtype)):
            xr = rotate_image(x, ang)
            # (B,1,H,W) -> sum along rows (y) -> (B, W)
            proj = xr.sum(dim=2, keepdim=False).squeeze(1)
            out[:, k, :] = proj
        return out

    def back_project(self, sino: torch.Tensor) -> torch.Tensor:
        """
        A^T y

        sino: ``(B, n_angles, n_det)``
        返回: ``(B, 1, H, W)``
        """
        if sino.dim() != 3:
            raise ValueError("sino must be (B, n_angles, n_det)")
        b, na, nd = sino.shape
        if na != self.n_angles or nd != self.n_det:
            raise ValueError(
                f"sino spatial mismatch: got {(na, nd)}, expect {(self.n_angles, self.n_det)}"
            )
        device, dtype = sino.device, sino.dtype
        acc = torch.zeros(b, 1, self.image_size, self.image_size, device=device, dtype=dtype)
        h = self.image_size
        for k, ang in enumerate(self.angles_deg.to(device=device, dtype=dtype)):
            p = sino[:, k, :]  # (B, W)
            layer = p.unsqueeze(1).unsqueeze(1).expand(b, 1, h, nd)
            acc = acc + rotate_image(layer, -ang)
        return acc

    def sensitivity(self, batch_size: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """
        A^T 1，**形状** ``(B, 1, H, W)``。
        """
        ones = torch.ones(batch_size, self.n_angles, self.n_det, device=device, dtype=dtype)
        return self.back_project(ones)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """别名：``forward_project``。"""
        return self.forward_project(x)
