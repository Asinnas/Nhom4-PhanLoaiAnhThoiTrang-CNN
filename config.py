"""Cấu hình chung cho toàn bộ project (Nhóm 4, IT6094)."""
import random
from pathlib import Path

import numpy as np
import torch

SEED = 42
EPOCHS = 10          # số epoch cho mỗi mô hình
BATCH_SIZE = 128
LR = 1e-3
N_VAL = 6000         # số ảnh tách từ tập train làm tập validation

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"          # biểu đồ, bảng kết quả, log
RESULTS_FILE = OUTPUT_DIR / "ket_qua.pt"
BEST_WEIGHTS = MODEL_DIR / "best_fashion_cnn.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
CLASSES_VI = ["Áo thun", "Quần dài", "Áo len", "Váy", "Áo khoác",
              "Dép sandal", "Áo sơ mi", "Giày thể thao", "Túi xách", "Bốt cổ ngắn"]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def setup_plot():
    """Dùng backend không cần cửa sổ: biểu đồ được lưu thành file PNG trong outputs/."""
    import matplotlib
    matplotlib.use("Agg")
    import seaborn as sns
    sns.set_theme(style="whitegrid")
    OUTPUT_DIR.mkdir(exist_ok=True)


def save_fig(fig, name):
    path = OUTPUT_DIR / name
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"  -> đã lưu {path.relative_to(ROOT)}")
