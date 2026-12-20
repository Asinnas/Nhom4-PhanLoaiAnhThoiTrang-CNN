"""Phân tích mô hình tốt nhất: báo cáo từng lớp, confusion matrix, ảnh đoán sai, feature map.

Cần chạy train.py trước (để có outputs/ket_qua.pt và models/best_fashion_cnn.pt):
    python evaluate.py
"""
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix

import config
from config import CLASSES_VI, DEVICE
from data import load_data
from models import EXPERIMENTS


def main():
    if not config.RESULTS_FILE.exists():
        raise SystemExit("Chưa có outputs/ket_qua.pt. Hãy chạy: python train.py")
    config.setup_plot()
    import matplotlib.pyplot as plt
    import seaborn as sns

    res = torch.load(config.RESULTS_FILE, weights_only=False)
    d = load_data()
    X_test, y_test = d["X_test"], d["y_test"]
    best_name = res["best_name"]
    best = res["models"][best_name]

    # 1. Báo cáo precision / recall / F1 theo từng lớp
    print(f"Mô hình được chọn theo validation: {best_name} | test acc = {best['test_acc']:.4f}\n")
    print(classification_report(y_test, best["test_pred"], target_names=CLASSES_VI, digits=4))

    # 2. Confusion matrix (chuẩn hoá theo hàng: tỉ lệ % của mỗi lớp thật), so sánh MLP và mô hình tốt nhất
    fig, axes = plt.subplots(1, 2, figsize=(19, 7.5))
    for ax, name in zip(axes, ["MLP", best_name]):
        r = res["models"][name]
        cm = confusion_matrix(y_test, r["test_pred"], normalize="true") * 100
        sns.heatmap(cm, annot=True, fmt=".1f", cmap="Blues", ax=ax, cbar=False,
                    xticklabels=CLASSES_VI, yticklabels=CLASSES_VI, vmax=100)
        ax.set(title=f"{name} (test acc {r['test_acc']:.2%})",
               xlabel="Lớp dự đoán", ylabel="Lớp thật")
        ax.tick_params(axis="x", rotation=40)
    fig.tight_layout()
    config.save_fig(fig, "6_confusion_matrix.png")

    # 3. Những cặp lớp bị nhầm nhiều nhất và độ chính xác theo lớp
    cm_counts = confusion_matrix(y_test, best["test_pred"])
    pairs = [(cm_counts[i, j], CLASSES_VI[i], CLASSES_VI[j])
             for i in range(10) for j in range(10) if i != j]
    top_pairs = pd.DataFrame(sorted(pairs, reverse=True)[:8],
                             columns=["Số ảnh nhầm", "Lớp thật", "Bị đoán là"])
    per_class_acc = pd.Series(cm_counts.diagonal() / cm_counts.sum(1), index=CLASSES_VI)
    print("\nCác cặp lớp bị nhầm nhiều nhất:")
    print(top_pairs.to_string(index=False))
    print("\nĐộ chính xác theo lớp (từ thấp đến cao):")
    print((per_class_acc.sort_values() * 100).round(2).to_string())

    # 4. Ảnh bị phân loại sai (ưu tiên ảnh mô hình đoán sai với độ tự tin cao)
    probs, pred = best["test_probs"], best["test_pred"]
    wrong_all = torch.where(pred != y_test)[0]
    conf = probs[wrong_all].max(1).values
    wrong = wrong_all[conf.argsort(descending=True)][:24]
    fig, axes = plt.subplots(3, 8, figsize=(16, 7))
    for ax, i in zip(axes.flat, wrong):
        p = probs[i]
        ax.imshow(X_test[i, 0], cmap="gray")
        ax.set_title(f"Thật: {CLASSES_VI[y_test[i]]}\nĐoán: {CLASSES_VI[p.argmax()]} ({p.max():.0%})",
                     fontsize=8, color="crimson")
        ax.axis("off")
    fig.suptitle(f"Ảnh dự đoán sai, mô hình {best_name} (tổng {len(wrong_all)} ảnh sai / 10.000)")
    fig.tight_layout()
    config.save_fig(fig, "7_anh_doan_sai.png")

    # 5. Trực quan hoá feature map của lớp tích chập thứ nhất
    model = EXPERIMENTS[best_name][0]().to(DEVICE)
    model.load_state_dict(torch.load(config.BEST_WEIGHTS, map_location=DEVICE))
    model.eval()
    img = X_test[0:1]
    x = ((img - res["mean"]) / res["std"]).to(DEVICE)
    with torch.no_grad():
        n_first = 3 if isinstance(model.features[1], nn.BatchNorm2d) else 2   # conv (+BN) + ReLU
        fmap = model.features[:n_first](x)[0].cpu()
    fig, axes = plt.subplots(2, 9, figsize=(15, 3.8))
    axes[0, 0].imshow(img[0, 0], cmap="gray")
    axes[0, 0].set_title(f"Ảnh gốc\n({CLASSES_VI[y_test[0]]})", fontsize=9)
    for k, ax in enumerate(axes.flat):
        ax.axis("off")
        if 0 < k < 18 and k - 1 < fmap.shape[0]:
            ax.imshow(fmap[k - 1], cmap="viridis")
            ax.set_title(f"Kênh {k - 1}", fontsize=8)
    fig.suptitle("17 feature map đầu tiên của lớp tích chập thứ nhất")
    fig.tight_layout()
    config.save_fig(fig, "8_feature_map.png")

    # 6. Kết luận
    mlp_acc, best_acc = res["models"]["MLP"]["test_acc"], best["test_acc"]
    print("\nKẾT LUẬN")
    print(f"- MLP đạt {mlp_acc:.2%}; mô hình chọn theo validation ({best_name}) đạt {best_acc:.2%} "
          f"trên tập test, tức giảm {(1 - (1 - best_acc) / (1 - mlp_acc)):.0%} số lỗi so với MLP.")
    print(f"- Lớp khó nhất: {per_class_acc.idxmin()} ({per_class_acc.min():.1%}); "
          f"cặp nhầm nhiều nhất: {top_pairs.iloc[0, 1]} → {top_pairs.iloc[0, 2]} "
          f"({top_pairs.iloc[0, 0]} ảnh).")


if __name__ == "__main__":
    main()
