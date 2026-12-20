"""Huấn luyện 5 mô hình, so sánh kết quả và lưu mô hình tốt nhất.

Chạy:
    python train.py            # 10 epoch mỗi mô hình (~30 phút trên CPU 8 luồng)
    python train.py --quick    # 2 epoch, để thử nhanh code

Kết quả:
    models/best_fashion_cnn.pt    trọng số mô hình có val accuracy cao nhất (dùng cho app demo)
    outputs/ket_qua.pt            lịch sử huấn luyện và dự đoán trên tập test (cho evaluate.py)
    outputs/bang_ket_qua.csv      bảng tổng hợp 5 mô hình
    outputs/*.png                 đường cong học, độ chính xác trên tập test
"""
import argparse
import copy
import time

import pandas as pd
import torch
import torch.nn.functional as F

import config
from config import BATCH_SIZE, DEVICE, LR, set_seed
from data import iterate_batches, load_data
from models import EXPERIMENTS, count_params


def run_epoch(model, X, y, mean, std, optimizer=None, augment=False):
    """Có optimizer thì huấn luyện một epoch, không có thì chỉ đánh giá."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for xb, yb in iterate_batches(X, y, BATCH_SIZE if training else 1000, mean, std,
                                      shuffle=training, augment=augment):
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            n += len(yb)
    return total_loss / n, correct / n


@torch.no_grad()
def predict(model, X, mean, std):
    """Trả về xác suất của 10 lớp cho mỗi ảnh, tensor (N, 10)."""
    model.eval()
    dummy = torch.zeros(len(X), dtype=torch.long)
    probs = [F.softmax(model(xb), dim=1).cpu()
             for xb, _ in iterate_batches(X, dummy, 1000, mean, std)]
    return torch.cat(probs)


def fit(name, model, d, epochs, lr=LR, augment=False):
    """Huấn luyện, sau đó khôi phục trọng số của epoch có val accuracy cao nhất."""
    # channels_last: bố trí bộ nhớ giúp phép tích chập trên CPU nhanh hơn khoảng 30%
    model = model.to(DEVICE, memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history, best_acc, best_state = [], 0.0, None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, d["X_train"], d["y_train"], d["mean"], d["std"],
                                    optimizer, augment)
        va_loss, va_acc = run_epoch(model, d["X_val"], d["y_val"], d["mean"], d["std"])
        scheduler.step()
        history.append(dict(epoch=ep, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=va_loss, val_acc=va_acc))
        if va_acc > best_acc:   # giữ trọng số tốt nhất trên validation
            best_acc, best_state = va_acc, copy.deepcopy(model.state_dict())
        print(f"[{name}] epoch {ep:2d}/{epochs} | train loss {tr_loss:.4f} acc {tr_acc:.4f} "
              f"| val loss {va_loss:.4f} acc {va_acc:.4f} | {time.time() - t0:.0f}s", flush=True)
    model.load_state_dict(best_state)
    return dict(model=model, history=pd.DataFrame(history), best_val_acc=best_acc,
                train_time=time.time() - t0, params=count_params(model))


def plot_results(results):
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    colors = sns.color_palette("tab10", len(results))
    for (name, r), col in zip(results.items(), colors):
        h = r["history"]
        axes[0].plot(h.epoch, h.val_acc, marker="o", ms=3, color=col, label=name)
        axes[1].plot(h.epoch, h.train_loss, "--", color=col, alpha=0.7)
        axes[1].plot(h.epoch, h.val_loss, color=col, label=name)
        axes[2].plot(h.epoch, h.train_acc - h.val_acc, marker="o", ms=3, color=col, label=name)
    axes[0].set(title="Validation accuracy", xlabel="Epoch")
    axes[1].set(title="Loss (nét đứt: train, nét liền: val)", xlabel="Epoch")
    axes[2].set(title="Train acc − Val acc (mức overfitting)", xlabel="Epoch")
    axes[2].axhline(0, color="gray", lw=0.8)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    config.save_fig(fig, "4_duong_cong_hoc.png")

    fig, ax = plt.subplots(figsize=(9, 3.5))
    accs = [r["test_acc"] * 100 for r in results.values()]
    bars = ax.barh(list(results), accs, color=colors)
    ax.bar_label(bars, fmt="%.2f%%", padding=3)
    ax.set_xlim(min(accs) - 2, 100)
    ax.invert_yaxis()
    ax.set_title("Độ chính xác trên tập test")
    fig.tight_layout()
    config.save_fig(fig, "5_test_accuracy.png")


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện 5 mô hình phân loại Fashion-MNIST")
    parser.add_argument("--quick", action="store_true", help="chỉ chạy 2 epoch để thử nhanh code")
    parser.add_argument("--epochs", type=int, default=None, help="số epoch (mặc định 10)")
    args = parser.parse_args()
    epochs = args.epochs or (2 if args.quick else config.EPOCHS)

    config.setup_plot()
    config.MODEL_DIR.mkdir(exist_ok=True)
    set_seed()
    print(f"PyTorch {torch.__version__} | thiết bị: {DEVICE} | "
          f"số luồng CPU: {torch.get_num_threads()} | {epochs} epoch")

    d = load_data()
    print(f"Train: {tuple(d['X_train'].shape)} | Val: {tuple(d['X_val'].shape)} | "
          f"Test: {tuple(d['X_test'].shape)}")
    print(f"Mean = {d['mean']:.4f}, Std = {d['std']:.4f}\n")

    # 1. Huấn luyện 5 mô hình với cùng điều kiện
    results = {}
    for name, (make_model, use_aug) in EXPERIMENTS.items():
        set_seed()                       # cùng khởi tạo và thứ tự batch cho mọi mô hình
        results[name] = fit(name, make_model(), d, epochs, augment=use_aug)
        print()

    # 2. Đánh giá trên tập test và lập bảng tổng hợp
    rows = []
    for name, r in results.items():
        r["test_probs"] = predict(r["model"], d["X_test"], d["mean"], d["std"])
        r["test_pred"] = r["test_probs"].argmax(1)
        r["test_acc"] = (r["test_pred"] == d["y_test"]).float().mean().item()
        h = r["history"]
        rows.append({
            "Mô hình": name,
            "Số tham số": r["params"],
            "Train acc (epoch cuối)": h.train_acc.iloc[-1],
            "Best val acc": r["best_val_acc"],
            "Test acc": r["test_acc"],
            "Khoảng cách train − val": h.train_acc.iloc[-1] - h.val_acc.iloc[-1],
            "Thời gian (s)": round(r["train_time"]),
        })
    summary = pd.DataFrame(rows).set_index("Mô hình")
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.float_format", "{:.4f}".format):
        print("BẢNG TỔNG HỢP (đánh giá trên tập test)\n", summary, "\n")
    summary.to_csv(config.OUTPUT_DIR / "bang_ket_qua.csv", encoding="utf-8-sig")

    # 3. Tác dụng riêng của từng kỹ thuật (so sánh từng cặp mô hình liền nhau)
    steps = [
        ("CNN so với MLP (tích chập thay cho fully-connected)", "MLP", "CNN cơ bản"),
        ("Thêm Batch Normalization", "CNN cơ bản", "CNN + BN"),
        ("Thêm Dropout", "CNN + BN", "CNN + BN + Dropout"),
        ("Thêm Data Augmentation", "CNN + BN + Dropout", "CNN + BN + Dropout + Aug"),
    ]
    print("TÁC DỤNG RIÊNG CỦA TỪNG KỸ THUẬT")
    for desc, a, b in steps:
        d_acc = (results[b]["test_acc"] - results[a]["test_acc"]) * 100
        gap_a = summary.loc[a, "Khoảng cách train − val"] * 100
        gap_b = summary.loc[b, "Khoảng cách train − val"] * 100
        print(f"{desc:55s}: test acc {d_acc:+.2f} điểm % | overfitting gap {gap_a:.2f} → {gap_b:.2f}")
    print()

    plot_results(results)

    # 4. Lưu mô hình có val accuracy cao nhất (chọn theo validation, không theo test)
    best_name = max(results, key=lambda n: results[n]["best_val_acc"])
    torch.save(results[best_name]["model"].state_dict(), config.BEST_WEIGHTS)
    print(f"\nMô hình tốt nhất theo validation: {best_name} | "
          f"test acc = {results[best_name]['test_acc']:.4f}")
    print(f"Đã lưu trọng số vào {config.BEST_WEIGHTS.relative_to(config.ROOT)}")

    # 5. Lưu kết quả để evaluate.py phân tích mà không cần huấn luyện lại
    torch.save({
        "best_name": best_name,
        "mean": d["mean"], "std": d["std"],
        "summary": summary,
        "models": {n: dict(history=r["history"], best_val_acc=r["best_val_acc"],
                           test_acc=r["test_acc"], test_probs=r["test_probs"],
                           test_pred=r["test_pred"]) for n, r in results.items()},
    }, config.RESULTS_FILE)
    print(f"Đã lưu kết quả vào {config.RESULTS_FILE.relative_to(config.ROOT)}")
    print("Bước tiếp theo: python evaluate.py")


if __name__ == "__main__":
    main()
