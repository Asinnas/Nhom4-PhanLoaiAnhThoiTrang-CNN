"""Demo phân loại ảnh thời trang bằng CNN (Nhóm 4, IT6094).

Chạy:  python demo_app.py   rồi mở http://127.0.0.1:7860
"""
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

ROOT = Path(__file__).parent
WEIGHTS = ROOT / "models" / "best_fashion_cnn.pt"
EXAMPLES = ROOT / "demo_examples"
MEAN, STD = 0.2858, 0.3529          # thống kê của tập train (mục 2 trong notebook)
CLASSES_VI = ["Áo thun", "Quần dài", "Áo len", "Váy", "Áo khoác",
              "Dép sandal", "Áo sơ mi", "Giày thể thao", "Túi xách", "Bốt cổ ngắn"]


# ----------------------------------------------------------- mô hình (giống notebook)
def conv_bn_relu(c_in, c_out, use_bn):
    layers = [nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=not use_bn)]
    if use_bn:
        layers.append(nn.BatchNorm2d(c_out))
    layers.append(nn.ReLU(inplace=True))
    return layers


class FashionCNN(nn.Module):
    def __init__(self, use_bn=True, dropout=0.0):
        super().__init__()
        self.features = nn.Sequential(
            *conv_bn_relu(1, 32, use_bn),
            nn.MaxPool2d(2), nn.Dropout(dropout / 2),
            *conv_bn_relu(32, 64, use_bn), *conv_bn_relu(64, 64, use_bn),
            nn.MaxPool2d(2), nn.Dropout(dropout / 2),
        )
        head = [nn.Flatten(), nn.Linear(64 * 7 * 7, 128, bias=not use_bn)]
        if use_bn:
            head.append(nn.BatchNorm1d(128))
        head += [nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(128, 10)]
        self.classifier = nn.Sequential(*head)

    def forward(self, x):
        return self.classifier(self.features(x))


model = FashionCNN(use_bn=True)
model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
model.eval()


@torch.no_grad()
def predict_28x28(arr):
    """arr: mảng 28x28 giá trị [0,1], vật thể sáng trên nền đen (giống Fashion-MNIST)."""
    x = (torch.tensor(arr, dtype=torch.float32)[None, None] - MEAN) / STD
    probs = F.softmax(model(x), dim=1)[0].numpy()
    return {CLASSES_VI[i]: float(p) for i, p in enumerate(probs)}


def big(arr):
    """Phóng to ảnh 28x28 để hiển thị rõ."""
    return Image.fromarray((arr * 255).astype(np.uint8)).resize((280, 280), Image.NEAREST)


# ----------------------------------------------------------- ảnh tự chụp / tải lên
def preprocess_photo(img: Image.Image):
    """Đưa ảnh bất kỳ về dạng giống Fashion-MNIST: ảnh xám, vật thể sáng trên nền đen,
    vật thể nằm giữa, kích thước 28x28."""
    g = ImageOps.exif_transpose(img).convert("L")
    g.thumbnail((400, 400))
    a = np.asarray(g, dtype=np.float32) / 255.0
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    if border.mean() > 0.5:                      # nền sáng -> đảo màu cho nền thành đen
        a = 1.0 - a
        border = 1.0 - border
    a = np.clip(a - np.median(border), 0, None)  # trừ nền
    if a.max() > 0:
        a = a / a.max()
    ys, xs = np.where(a > 0.05)                  # cắt sát vật thể
    if len(ys):
        a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = a.shape
    side = max(h, w)                             # khung vuông, cạnh dài nhất của vật = 28 px
                                                 # (Fashion-MNIST cũng chuẩn hoá như vậy)
    canvas = np.zeros((side, side), dtype=np.float32)
    canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = a
    small = Image.fromarray((canvas * 255).astype(np.uint8)).resize((28, 28), Image.LANCZOS)
    return np.asarray(small, dtype=np.float32) / 255.0


def classify_upload(img):
    if img is None:
        return None, None, ""
    arr = preprocess_photo(img)
    probs = predict_28x28(arr)
    top = max(probs, key=probs.get)
    return big(arr), probs, f"### Mô hình dự đoán: **{top}** ({probs[top]:.1%})"


# ----------------------------------------------------------- ảnh từ tập test
_test = {}


def load_test():
    if not _test:
        from torchvision import datasets
        ds = datasets.FashionMNIST(ROOT / "data", train=False, download=True)
        _test["x"] = ds.data.numpy().astype(np.float32) / 255.0
        _test["y"] = ds.targets.numpy()
    return _test["x"], _test["y"]


def random_test(only_wrong):
    X, Y = load_test()
    rng = np.random.default_rng()
    for _ in range(2000):
        i = int(rng.integers(len(X)))
        probs = predict_28x28(X[i])
        top = max(probs, key=probs.get)
        if not only_wrong or top != CLASSES_VI[Y[i]]:
            break
    ok = top == CLASSES_VI[Y[i]]
    verdict = "✅ ĐÚNG" if ok else "❌ SAI"
    md = (f"### Ảnh test số {i}\n"
          f"- Nhãn thật: **{CLASSES_VI[Y[i]]}**\n"
          f"- Mô hình dự đoán: **{top}** ({probs[top]:.1%})\n"
          f"- Kết quả: **{verdict}**")
    return big(X[i]), probs, md


# ----------------------------------------------------------- giao diện
with gr.Blocks(title="Phân loại ảnh thời trang – Nhóm 4") as demo:
    gr.Markdown(
        "# Phân loại ảnh thời trang bằng CNN\n"
        "Nhóm 4 · Trí tuệ nhân tạo (IT6094) · Mô hình CNN + BatchNorm tự xây dựng, "
        "huấn luyện trên Fashion-MNIST (test accuracy 92,90%).")
    with gr.Tab("Ảnh trong tập test"):
        with gr.Row():
            with gr.Column(scale=1):
                only_wrong = gr.Checkbox(label="Chỉ lấy ảnh mô hình đoán sai")
                btn = gr.Button("🎲 Lấy ảnh ngẫu nhiên", variant="primary")
                img_t = gr.Image(label="Ảnh đầu vào (28×28, đã phóng to)", height=300)
            with gr.Column(scale=1):
                md_t = gr.Markdown()
                lab_t = gr.Label(label="Xác suất từng lớp", num_top_classes=5)
        btn.click(random_test, only_wrong, [img_t, lab_t, md_t])
    with gr.Tab("Tải ảnh của bạn"):
        gr.Markdown("Tải ảnh một món đồ (nên chụp **một món, nền trơn**). Ảnh được chuyển "
                    "thành ảnh xám 28×28, nền đen giống dữ liệu huấn luyện trước khi đưa vào mô hình.\n\n"
                    "⚠️ **Lưu ý:** mô hình chỉ học từ ảnh Fashion-MNIST nên dễ đoán sai với ảnh chụp **cả đôi giày**, "
                    "ảnh **có người mặc**, đồ mặc trên ma-nơ-canh, chụp nghiêng hoặc nền phức tạp. "
                    "Với giày dép, hãy chụp **một chiếc nhìn ngang**.")
        with gr.Row():
            with gr.Column(scale=1):
                img_in = gr.Image(type="pil", label="Ảnh tải lên", height=300)
                ex = sorted(EXAMPLES.glob("*.jpg")) if EXAMPLES.exists() else []
                if ex:
                    gr.Examples([[str(p)] for p in ex], inputs=img_in, label="Ảnh mẫu")
            with gr.Column(scale=1):
                img_pre = gr.Image(label="Ảnh sau tiền xử lý (đầu vào thực của mô hình)", height=300)
                md_u = gr.Markdown()
                lab_u = gr.Label(label="Xác suất từng lớp", num_top_classes=5)
        img_in.change(classify_upload, img_in, [img_pre, lab_u, md_u])

if __name__ == "__main__":
    import os
    demo.launch(inbrowser=os.environ.get("NO_BROWSER") is None)
