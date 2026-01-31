import torch
import torch.nn.functional as F


def _gaussian_kernel_2d(win_size: int = 11, sigma: float = 1.5, device: str = "cpu") -> torch.Tensor:
    ax = torch.arange(win_size, device=device).float() - win_size // 2
    ga = torch.exp(-(ax**2) / (2 * sigma**2))
    ga = ga / ga.sum()
    kernel = ga[:, None] @ ga[None, :]
    return kernel


@torch.no_grad()
def ssim_torch(
    img1: torch.Tensor,
    img2: torch.Tensor,
    data_range: float = 2.0,
    win_size: int = 11,
    sigma: float = 1.5,
    K1: float = 0.01,
    K2: float = 0.03,
) -> float:
    """
    SSIM for single-channel images.

    Args:
        img1, img2: torch tensors [1,1,H,W] in ~[-1,1]
        data_range: dynamic range of values (default 2.0 for [-1,1])
    """
    device = img1.device
    kernel = _gaussian_kernel_2d(win_size, sigma, device=device).view(1, 1, win_size, win_size)
    pad = win_size // 2

    mu1 = F.conv2d(img1, kernel, padding=pad)
    mu2 = F.conv2d(img2, kernel, padding=pad)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu12 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, kernel, padding=pad) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, kernel, padding=pad) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, kernel, padding=pad) - mu12

    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2

    ssim_map = ((2 * mu12 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2) + 1e-12
    )
    return float(ssim_map.mean().item())
