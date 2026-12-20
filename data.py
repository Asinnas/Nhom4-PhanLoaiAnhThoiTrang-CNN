"""Nạp dữ liệu Fashion-MNIST, chia train/validation/test, data augmentation và nạp batch.

Chạy riêng file này để xem thống kê dữ liệu và vẽ ảnh mẫu, ảnh augmentation:
    python data.py
"""
import contextlib
import io

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets

from config import CLASSES_VI, DATA_DIR, DEVICE, N_VAL, SEED


def load_data():
    """Trả về dict gồm X_train, y_train, X_val, y_val, X_test, y_test, mean, std.

    Ảnh là tensor float trong [0, 1], kích thước (N, 1, 28, 28).
    """
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        # Lần đầu chạy sẽ tải ~30 MB về thư mục data/ (ẩn log tiến trình tải)
        train_raw = datasets.FashionMNIST(DATA_DIR, train=True, download=True)
        test_raw = datasets.FashionMNIST(DATA_DIR, train=False, download=True)

    X_full = train_raw.data.float().div(255).unsqueeze(1)
    y_full = train_raw.targets
    X_test = test_raw.data.float().div(255).unsqueeze(1)
    y_test = test_raw.targets

    # Chia train / validation (cố định seed để tái lập kết quả)
    perm = torch.randperm(len(X_full), generator=torch.Generator().manual_seed(SEED))
    X_val, y_val = X_full[perm[:N_VAL]], y_full[perm[:N_VAL]]
    X_train, y_train = X_full[perm[N_VAL:]], y_full[perm[N_VAL:]]

    # Thống kê chuẩn hoá tính trên tập train
    mean, std = X_train.mean().item(), X_train.std().item()
    return dict(X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val,
                X_test=X_test, y_test=y_test, mean=mean, std=std)


def augment_batch(x, max_rot_deg=10.0, max_shift=0.1, p_flip=0.5):
    """Xoay ±10°, dịch ±10%, lật ngang ngẫu nhiên.

    x: (N, 1, 28, 28), giá trị trong [0, 1]; nền đen nên phần trống được điền 0.
    """
    n = x.size(0)
    angle = (torch.rand(n) * 2 - 1) * max_rot_deg * np.pi / 180
    tx = (torch.rand(n) * 2 - 1) * max_shift * 2   # toạ độ affine_grid nằm trong [-1, 1]
    ty = (torch.rand(n) * 2 - 1) * max_shift * 2
    flip = torch.where(torch.rand(n) < p_flip, -1.0, 1.0)
    cos, sin = torch.cos(angle), torch.sin(angle)
    theta = torch.stack([
        torch.stack([cos * flip, -sin, tx], dim=1),
        torch.stack([sin * flip, cos, ty], dim=1),
    ], dim=1)                                        # (N, 2, 3)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)


def iterate_batches(X, y, batch_size, mean, std, shuffle=False, augment=False):
    """Sinh từng batch đã chuẩn hoá (và augment nếu cần), đưa lên DEVICE."""
    idx = torch.randperm(len(X)) if shuffle else torch.arange(len(X))
    for i in range(0, len(X), batch_size):
        b = idx[i:i + batch_size]
        xb, yb = X[b], y[b]
        if augment:
            xb = augment_batch(xb)
        xb = ((xb - mean) / std).to(DEVICE, memory_format=torch.channels_last)
        yield xb, yb.to(DEVICE)


def main():
    from config import save_fig, set_seed, setup_plot
    setup_plot()
    import matplotlib.pyplot as plt

    set_seed()
    d = load_data()
    X_train, y_train = d["X_train"], d["y_train"]
    print(f"Train: {tuple(X_train.shape)} | Val: {tuple(d['X_val'].shape)} | "
          f"Test: {tuple(d['X_test'].shape)}")
    print(f"Mean = {d['mean']:.4f}, Std = {d['std']:.4f}")

    # Phân bố số mẫu theo lớp
    fig, ax = plt.subplots(figsize=(10, 3))
    counts = torch.bincount(y_train, minlength=10).numpy()
    ax.bar(CLASSES_VI, counts, color="steelblue")
    ax.set_title("Số ảnh mỗi lớp trong tập train (dữ liệu cân bằng)")
    plt.xticks(rotation=30)
    save_fig(fig, "1_phan_bo_lop.png")

    # Ảnh mẫu của 10 lớp
    fig, axes = plt.subplots(3, 10, figsize=(14, 4.6))
    for c in range(10):
        idx = torch.where(y_train == c)[0][:3]
        for r, i in enumerate(idx):
            axes[r, c].imshow(X_train[i, 0], cmap="gray")
            axes[r, c].axis("off")
        axes[0, c].set_title(CLASSES_VI[c], fontsize=9)
    fig.suptitle("Ảnh mẫu của 10 lớp")
    fig.tight_layout()
    save_fig(fig, "2_anh_mau.png")

    # Minh hoạ augmentation: hàng đầu là ảnh gốc, các hàng sau là ảnh đã augment
    samples = X_train[:8]
    fig, axes = plt.subplots(4, 8, figsize=(12, 6))
    for r in range(4):
        imgs = samples if r == 0 else augment_batch(samples)
        for c in range(8):
            axes[r, c].imshow(imgs[c, 0], cmap="gray")
            axes[r, c].axis("off")
        axes[r, 0].set_title("Gốc" if r == 0 else f"Augment {r}", fontsize=9, loc="left")
    fig.tight_layout()
    save_fig(fig, "3_augmentation.png")


if __name__ == "__main__":
    main()
