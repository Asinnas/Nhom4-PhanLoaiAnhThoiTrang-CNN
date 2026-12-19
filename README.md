# Phân loại ảnh thời trang bằng CNN

Project học phần **Trí tuệ nhân tạo (IT6094)**, Trường CNTT&TT, Đại học Công nghiệp Hà Nội. **Nhóm 4**, đề tài số 9.

| Thành viên | Mã SV |
|---|---|
| Nguyễn Vĩnh San | 2024607141 |
| Vũ Quang Quân | 2024606809 |
| Đỗ Đình Thi | 2024605215 |
| Nguyễn Đức Huy | 2024609406 |
| Bùi Ngọc Phát | 2024609170 |

## Nội dung

Toàn bộ code, biểu đồ và nhận xét nằm trong notebook [`Nhom4_PhanLoaiAnhThoiTrang_CNN.ipynb`](Nhom4_PhanLoaiAnhThoiTrang_CNN.ipynb). Notebook đã chạy sẵn, mở trên GitHub là xem được kết quả.

Yêu cầu của đề tài và phần tương ứng trong notebook:

| Yêu cầu | Mục |
|---|---|
| Xây dựng CNN từ đầu | 5 |
| So sánh với MLP | 6, 7 |
| Augmentation, dropout, batch normalization | 3, 5, 7.3 |
| Phân tích confusion matrix | 8 |

Ngoài ra còn có phần trực quan hoá feature map (mục 9).

## Dữ liệu

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (Zalando Research): 70.000 ảnh xám 28×28, 10 lớp. Notebook tự tải dữ liệu (~30 MB) qua `torchvision` vào thư mục `data/` ở lần chạy đầu.

Chia dữ liệu: 54.000 ảnh train, 6.000 ảnh validation (tách từ tập train), 10.000 ảnh test.

## Kết quả

10 epoch, Adam (lr 1e-3) với cosine schedule, batch 128, seed 42, chạy trên CPU:

| Mô hình | Số tham số | Val acc | Test acc |
|---|---|---|---|
| MLP | 536K | 89,60% | 89,54% |
| CNN cơ bản | 459K | 92,77% | 92,73% |
| CNN + BatchNorm | 459K | 93,80% | 92,90% |
| CNN + BatchNorm + Dropout | 459K | 93,32% | **93,42%** |
| CNN + BatchNorm + Dropout + Augmentation | 459K | 90,92% | 90,27% |

Mô hình được chọn theo validation là **CNN + BatchNorm** (test 92,90%), dùng cho phân tích lỗi và app demo. Mô hình có test acc cao nhất là CNN + BatchNorm + Dropout (93,42%).

Tóm tắt:
- CNN tốt hơn MLP khoảng 3–4 điểm % dù có ít tham số hơn.
- BatchNorm giúp hội tụ nhanh hơn. Dropout giảm overfitting rõ nhất (khoảng cách train − val giảm từ 6,3% xuống 1,2%).
- Augmentation chưa phát huy tác dụng sau 10 epoch (mô hình còn underfit); cần huấn luyện lâu hơn và thí nghiệm đối chứng không dùng dropout để xác định nguyên nhân.
- Lớp khó nhất là *Áo sơ mi* (recall ~77%), hay bị nhầm với áo thun, áo len, áo khoác.

## Cách chạy

```bash
pip install -r requirements.txt
jupyter notebook Nhom4_PhanLoaiAnhThoiTrang_CNN.ipynb
```

Chạy toàn bộ notebook mất khoảng 30 phút trên CPU 8 luồng (vài phút nếu có GPU). Đặt `QUICK = True` ở ô cấu hình đầu tiên để chạy thử nhanh với 2 epoch.

## App demo

```bash
python demo_app.py
```

App web (Gradio) mở tại http://127.0.0.1:7860, dùng trọng số đã huấn luyện sẵn trong `models/best_fashion_cnn.pt`, không cần chạy notebook trước. App có 2 tab:

- **Ảnh trong tập test:** lấy ngẫu nhiên một ảnh (có thể chọn chỉ lấy ảnh mô hình đoán sai), so nhãn thật với dự đoán.
- **Tải ảnh của bạn:** tải ảnh một món đồ chụp trên nền trơn. App chuyển ảnh về ảnh xám 28×28 nền đen rồi phân loại. Thư mục `demo_examples/` có sẵn 10 ảnh mẫu là ảnh chụp hiện vật thời trang thật (mỗi lớp một ảnh), lấy từ Wikimedia Commons; nguồn và giấy phép ghi trong `demo_examples/NGUON_ANH.md`.

**Hạn chế:** mô hình chỉ học từ ảnh Fashion-MNIST (một món đồ, đặt thẳng, nền trơn; giày dép luôn là một chiếc nhìn ngang). Khi thử 70 ảnh chụp hiện vật thật trên Commons, mô hình chỉ đoán đúng 13 ảnh (khoảng 19%). Cả 20 ảnh chụp nguyên đôi giày, dép hoặc bốt đều sai, phần lớn bị đoán là túi xách. Quần áo mặc trên ma-nơ-canh, gấp lại hoặc chụp nghiêng cũng hay bị nhầm, và ảnh có người mặc hoặc nền phức tạp càng kém tin cậy. Vì vậy 10 ảnh mẫu là ảnh đã chọn lọc: quần áo trải phẳng hoặc đặt thẳng, ảnh giày dép được cắt lấy một chiếc.

## Tài liệu nộp

- `BaoCao_BTL_Nhom4_PhanLoaiAnhThoiTrang_CNN.docx` / `.pdf`: báo cáo bài tập lớn
- `Slide_Nhom4_PhanLoaiAnhThoiTrang_CNN.pptx`: slide thuyết trình (có lời thoại trong phần Notes)
- `KichBan_Video_Nhom4.md`: kịch bản video và phân công

## Tài liệu tham khảo

- PyTorch, [Training a Classifier (CIFAR-10 tutorial)](https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html)
- Zhang et al., [Dive into Deep Learning, chương Convolutional Neural Networks](https://d2l.ai/chapter_convolutional-neural-networks/index.html)
- [PyTorch examples](https://github.com/pytorch/examples)
- Xiao, Rasul, Vollgraf (2017), *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*, arXiv:1708.07747
