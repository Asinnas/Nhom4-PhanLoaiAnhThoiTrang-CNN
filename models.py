"""Kiến trúc mô hình: MLP (mốc so sánh) và FashionCNN do nhóm tự xây dựng.

Chạy riêng để in kiến trúc và số tham số:
    python models.py
"""
import torch.nn as nn


class MLP(nn.Module):
    """Duỗi ảnh thành vector 784 chiều -> 512 -> 256 -> 10."""

    def __init__(self, hidden=(512, 256), dropout=0.2):
        super().__init__()
        layers, d = [nn.Flatten()], 28 * 28
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 10))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def conv_bn_relu(c_in, c_out, use_bn):
    layers = [nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=not use_bn)]
    if use_bn:
        layers.append(nn.BatchNorm2d(c_out))
    layers.append(nn.ReLU(inplace=True))
    return layers


class FashionCNN(nn.Module):
    """Conv32 -> pool -> Conv64 -> Conv64 -> pool -> FC128 -> FC10.

    use_bn: có dùng Batch Normalization hay không; dropout: tỉ lệ dropout ở bộ phân loại
    (khối tích chập dùng một nửa tỉ lệ này).
    """

    def __init__(self, use_bn=True, dropout=0.0):
        super().__init__()
        self.features = nn.Sequential(
            *conv_bn_relu(1, 32, use_bn),
            nn.MaxPool2d(2), nn.Dropout(dropout / 2),          # 32 x 14 x 14
            *conv_bn_relu(32, 64, use_bn), *conv_bn_relu(64, 64, use_bn),
            nn.MaxPool2d(2), nn.Dropout(dropout / 2),          # 64 x 7 x 7
        )
        head = [nn.Flatten(), nn.Linear(64 * 7 * 7, 128, bias=not use_bn)]
        if use_bn:
            head.append(nn.BatchNorm1d(128))
        head += [nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(128, 10)]
        self.classifier = nn.Sequential(*head)

    def forward(self, x):
        return self.classifier(self.features(x))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# 5 mô hình thí nghiệm: tên -> (hàm tạo mô hình, có augmentation hay không).
# Mỗi mô hình chỉ thêm đúng một kỹ thuật so với mô hình trước (ablation study).
EXPERIMENTS = {
    "MLP":                      (lambda: MLP(dropout=0.2), False),
    "CNN cơ bản":               (lambda: FashionCNN(use_bn=False, dropout=0.0), False),
    "CNN + BN":                 (lambda: FashionCNN(use_bn=True, dropout=0.0), False),
    "CNN + BN + Dropout":       (lambda: FashionCNN(use_bn=True, dropout=0.4), False),
    "CNN + BN + Dropout + Aug": (lambda: FashionCNN(use_bn=True, dropout=0.4), True),
}


if __name__ == "__main__":
    print(FashionCNN(use_bn=True, dropout=0.4))
    print(f"\nSố tham số MLP: {count_params(MLP()):,}")
    print(f"Số tham số CNN: {count_params(FashionCNN()):,}")
