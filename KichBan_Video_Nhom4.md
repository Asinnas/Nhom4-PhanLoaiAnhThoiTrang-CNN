# Kịch bản video thuyết trình – Nhóm 04

**Đề tài:** Phân loại ảnh thời trang bằng CNN  
**Tổng thời lượng:** khoảng 6,5 phút (yêu cầu 5–7 phút)  
**Slide:** `Slide_Nhom4_PhanLoaiAnhThoiTrang_CNN.pptx`, 11 trang. Lời thoại của từng người cũng có trong phần Notes dưới mỗi slide.

## Phân công

| Phần (theo yêu cầu của cô) | Người nói | Slide | Thời gian |
|---|---|---|---|
| Mở đầu + Bài toán, đầu vào, đầu ra | Nguyễn Vĩnh San | 1–2 | 0:00 – 1:00 |
| Dữ liệu + Phương pháp thực nghiệm | Vũ Quang Quân | 3–4 | 1:00 – 2:10 |
| Mô hình CNN + Kết quả tổng | Đỗ Đình Thi | 5–6 | 2:10 – 3:30 |
| Phân tích kết quả, confusion matrix | Nguyễn Đức Huy | 7–8 | 3:30 – 5:00 |
| Demo + Kết luận, hướng phát triển | Bùi Ngọc Phát | 9–11 | 5:00 – 6:30 |

## Lời thoại

### 1. Nguyễn Vĩnh San (slide 1–2, ~1 phút)

**Slide 1:** Chào cô và các bạn. Nhóm 04 xin trình bày đề tài *Phân loại ảnh thời trang bằng mạng nơ-ron tích chập CNN*. Nhóm gồm 5 thành viên: San, Quân, Thi, Huy và Phát. Bài trình bày gồm 4 phần: bài toán, phương pháp, kết quả và demo, cuối cùng là kết luận.

**Slide 2:** Bài toán của nhóm là phân loại ảnh thời trang.
- **Đầu vào** là một ảnh xám 28×28 điểm ảnh chụp một món đồ.
- **Đầu ra** là một trong 10 loại sản phẩm, như áo thun, quần dài, giày thể thao, kèm xác suất của từng lớp.

Theo yêu cầu đề tài, nhóm phải:
- tự xây dựng CNN từ đầu;
- so sánh với mạng MLP;
- dùng augmentation, dropout và batch normalization;
- phân tích confusion matrix.

### 2. Vũ Quang Quân (slide 3–4, ~1 phút 10 giây)

**Slide 3:** Nhóm dùng bộ dữ liệu Fashion-MNIST của Zalando: 70 nghìn ảnh xám 28×28, chia đều cho 10 lớp. Nhóm tách 6 nghìn ảnh từ tập huấn luyện làm tập validation để chọn mô hình. 10 nghìn ảnh test chỉ dùng một lần để đánh giá cuối cùng. Một số lớp như áo thun, áo sơ mi, áo len, áo khoác trông rất giống nhau, đây là phần khó nhất của bài toán.

**Slide 4:** Để đánh giá công bằng, nhóm huấn luyện 5 mô hình.
- Mô hình đầu là MLP, dùng làm mốc so sánh.
- Từ mô hình 2 trở đi là CNN. Mỗi mô hình chỉ thêm đúng một kỹ thuật so với mô hình trước: batch normalization, rồi dropout, rồi data augmentation.
- Tất cả dùng chung Adam, 10 epoch, cùng seed. Vì vậy chênh lệch giữa hai mô hình liền nhau chính là tác dụng của kỹ thuật vừa thêm.

Cách làm này gọi là ablation study.

### 3. Đỗ Đình Thi (slide 5–6, ~1 phút 20 giây)

**Slide 5:** Đây là kiến trúc CNN do nhóm tự xây dựng.
- **Khối thứ nhất:** một lớp tích chập 32 bộ lọc và max pooling, ảnh giảm từ 28 xuống 14.
- **Khối thứ hai:** hai lớp tích chập 64 bộ lọc và max pooling, ảnh giảm xuống 7×7.
- **Bộ phân loại:** lớp kết nối đầy đủ 128 nơ-ron và lớp đầu ra 10 nơ-ron.

Tích chập dùng chung bộ lọc trên toàn ảnh, nên học được các đặc trưng cục bộ như cổ áo hay đế giày. Batch normalization giúp hội tụ nhanh, dropout giúp chống học thuộc. Mô hình có 459 nghìn tham số, ít hơn MLP (536 nghìn), nên so sánh là công bằng.

**Slide 6:** Đây là kết quả trên 10 nghìn ảnh test.
- MLP đạt 89,54%.
- Chỉ cần chuyển sang CNN, độ chính xác tăng lên 92,73%.
- Mô hình có kết quả test cao nhất là CNN có batch normalization và dropout, đạt **93,42%**. So với MLP, số ảnh bị phân loại sai giảm khoảng 37%, từ 1.046 xuống 658 ảnh.
- Tuy nhiên, để tập test không ảnh hưởng đến việc chọn mô hình, nhóm chọn mô hình theo tập validation: đó là **CNN + BN**, đạt 92,90% trên tập test. Mô hình này được dùng để phân tích lỗi và chạy demo.

### 4. Nguyễn Đức Huy (slide 7–8, ~1 phút 30 giây)

**Slide 7:** Nhờ huấn luyện từng bước, nhóm đo được tác dụng riêng của từng kỹ thuật.
- **Tích chập** mang lại cải thiện lớn nhất, hơn 3 điểm phần trăm.
- **Batch normalization** chủ yếu giúp hội tụ nhanh: ngay epoch đầu đã đạt 90,4%. Nhưng mô hình có BN lại học thuộc tập train, validation loss nhích lên.
- **Dropout** khắc phục điều đó, giảm khoảng cách giữa train và validation từ 6,3% xuống 1,2%.
- Mức tăng accuracy của BN và dropout khá nhỏ, lại mới đo một lần chạy, nên nhóm dựa vào đường cong học để kết luận.
- **Augmentation** làm kết quả giảm: sau 10 epoch mô hình vẫn còn underfit. Nguyên nhân có thể là augmentation cộng với dropout làm việc huấn luyện quá khó so với số epoch ít, nhưng giả thuyết này chưa được kiểm chứng.

**Slide 8:** Đây là confusion matrix của mô hình CNN + BN (mô hình chọn theo validation) trên tập test: mỗi hàng là lớp thật, mỗi cột là lớp dự đoán.
- Các lớp có hình dạng đặc trưng như quần dài, túi xách, dép sandal đạt khoảng 98%.
- Lỗi tập trung ở nhóm áo phần thân trên. Áo sơ mi là lớp khó nhất, chỉ đúng 76,6%, hay bị nhầm sang áo thun, áo khoác, áo len. Ở ảnh xám 28×28, các loại áo này chỉ khác nhau ở cổ áo hay hàng cúc.
- Nhóm cũng phát hiện một số ảnh bị gán nhãn sai ngay trong bộ dữ liệu.

### 5. Bùi Ngọc Phát (slide 9–11, ~1 phút 30 giây)

**Slide 9, rồi chuyển sang quay màn hình app:** Sau đây là phần demo. Nhóm xây dựng một ứng dụng web bằng Gradio, dùng mô hình CNN + BN đã chọn ở trên.
1. Tab **"Ảnh trong tập test"**: bấm *Lấy ảnh ngẫu nhiên* 2–3 lần, đọc nhãn thật, dự đoán và kết quả ĐÚNG/SAI.
2. Tick ô **"Chỉ lấy ảnh mô hình đoán sai"** rồi bấm 1–2 lần, chỉ ra rằng mô hình chủ yếu nhầm giữa các loại áo.
3. Tab **"Tải ảnh của bạn"**: bấm một ảnh mẫu, ví dụ áo sơ mi. Ảnh được chuyển thành ảnh xám 28×28 nền đen giống dữ liệu huấn luyện, và mô hình nhận ra áo sơ mi với xác suất khoảng 97%.
4. (Không bắt buộc) Tải lên một ảnh tự chụp: một món đồ, nền trơn sáng màu.
5. Nói rõ hạn chế: ảnh mẫu là ảnh đã chọn lọc. Khi thử 70 ảnh đồ thật, mô hình chỉ đúng khoảng 19%; ảnh chụp cả đôi giày thường bị đoán là túi xách, vì Fashion-MNIST chỉ có ảnh một chiếc giày nhìn ngang.

**Slide 10:** Tóm lại, nhóm đã tự xây dựng mô hình CNN đạt từ 92,90% đến 93,42% trên tập test, cao hơn MLP hơn 3 điểm phần trăm dù ít tham số hơn. Nhóm đã đo được tác dụng riêng của từng kỹ thuật, phân tích lỗi bằng confusion matrix và xây dựng ứng dụng demo. Hạn chế là thời gian huấn luyện còn ngắn, và mô hình chưa dùng được cho ảnh chụp thực tế: trên 70 ảnh đồ thật chỉ đúng khoảng 19%. Hướng phát triển:
- huấn luyện lâu hơn;
- thử thêm augmentation;
- dùng mạng sâu hơn như ResNet;
- dùng Grad-CAM để giải thích mô hình;
- mở rộng sang ảnh sản phẩm thật.

**Slide 11:** Phần trình bày của nhóm 04 đến đây là hết. Mã nguồn và notebook đầy đủ có trên GitHub của nhóm. Cảm ơn cô và các bạn đã lắng nghe.

## Hướng dẫn quay

**Chuẩn bị demo** (làm trước khi quay, máy đã cài Python):
```powershell
pip install -r requirements.txt
```
```powershell
python demo_app.py
```
Trình duyệt sẽ tự mở http://127.0.0.1:7860. Lần chạy đầu, app tự tải Fashion-MNIST (khoảng 30 MB) vào thư mục `data/`, vì vậy nên chạy thử một lần trước khi quay.

**Cách quay đơn giản nhất:**
- Mỗi người tự quay phần của mình, bằng PowerPoint (*Record → Record from Beginning/Current Slide*, có webcam) hoặc OBS, Zoom.
- Phát quay thêm đoạn màn hình app demo, khoảng 40–60 giây.
- Ghép các đoạn theo thứ tự trên bằng CapCut hoặc Clipchamp (có sẵn trên Windows 11), xuất MP4 1080p.

**Lưu ý:**
- Nói chậm, rõ.
- Mỗi người giữ đúng thời lượng để tổng không quá 7 phút.
- Kiểm tra âm thanh trước khi quay.

**Nộp bài:** trong thư mục `nhom04` trên Drive của cô, gồm:
- file Word báo cáo;
- file slide;
- video.
