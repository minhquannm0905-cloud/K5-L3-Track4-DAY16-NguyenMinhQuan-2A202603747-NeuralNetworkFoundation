# Báo cáo Day 16 · Buổi 1 Track 4 (1 trang)

**Mã số:** 2A202603747   **Seed (in từ set_student):** 942077628 (phiên 351b05ab)

## 0. Kết quả
Accuracy val của bản nộp **91,09%** (train 100%) · Số lần chạy trong `runs.csv`: **52**

Ghi chú minh bạch:

- A: dự đoán nhập nhầm `0.4` (ý là 40%). A chạy 2 lần (sau khi khởi động lại máy), hai lần trùng khớp → bằng chứng tái lập.
- Một số lượt chạy trùng (C, F-lr, H, M, X…) do tôi chạy lại hoặc thử nhiều giá trị dưới cùng một mã. Nhiều lượt không ghi lý do dự đoán nên phần giải thích trước thí nghiệm chưa đầy đủ; khi phân tích tôi dựa vào cấu hình và kết quả đã lưu, không xem các lượt trùng là bằng chứng độc lập.
- 4 lượt `final` đầu ra 89,82% vì ô final thiếu `BEST =` nên chạy lại cấu hình C; `save_submission` từ chối. Lượt `final` thứ 5 đúng cấu hình, 91,09%.

## 1. Vì sao bản khởi điểm (thí nghiệm A) học kém?

- **Loss bước 0** = 3,77 ≈ ln 43 = 3,76 → mạng mới khởi tạo dự đoán gần đều cho 43 lớp, chưa tự tin sai vào một lớp nào; điều này loại trừ lỗi hiển nhiên ở số lớp/hàm loss và khởi tạo quá lớn hoặc đầu ra bão hoà.
- **Overfit một batch (16 ảnh, 200 bước):** A còn loss 1,81; có chuẩn hoá về 0,015 (0,15 ngay ở bước 50). Cùng code, cùng lr → code huấn luyện vẫn hoạt động; nút thắt là tốc độ tối ưu do thang đo đầu vào chưa phù hợp.
- **Thống kê đặc trưng:** HOG trung bình mỗi cột 0,019…0,318, std 0,047…0,205; màu trung bình 0,267…0,390, std 0,186…0,275 → các cột đều dương, không được căn giữa và có thang khác nhau; cần chuẩn hoá từng cột về mean 0, std 1.
- **B so với A:** val 43,77% → 88,27% chỉ nhờ chuẩn hoá → xác nhận thang đo đầu vào là nguyên nhân chính làm A học chậm, không phải thiếu khả năng biểu diễn của mạng.
- **Vì sao mean/std chỉ tính trên train:** để val/test không rò rỉ thông tin vào quá trình huấn luyện và vẫn là phép đánh giá độc lập.

## 2. Bảng thí nghiệm (mỗi lần chỉ đổi một thứ)
| Mã | Lượt tham chiếu | Tham số thay đổi | Dự đoán val (%) | Kết quả val (%) | Hiện tượng | Vì sao |
|---|---|---|---|---|---|---|
| A | Khởi điểm | – | 40 (nhập nhầm 0.4) | 43,77 (train 52,6) | underfit | Đầu vào chưa chuẩn hoá làm SGD lr 0,01 học quá chậm trong 10 epoch. |
| B | A | normalize=True | 70 | 88,27 (train 97,7) | học tốt, gradient ổn | Căn giữa và đồng nhất thang giúp tối ưu nhanh hơn rất nhiều. |
| C | B | momentum 0.9 | 91 | 90,70 (train 100) | hội tụ tốt nhất trong hai mức momentum | Momentum tích luỹ hướng giảm ổn định và vượt các đoạn zig-zag. |
| C | B | momentum 0.5 | 91 | 89,82 (train 99,3) | học ổn nhưng kém 0,88 điểm | Tích luỹ quán tính yếu hơn 0,9 nên tiến chậm hơn trong cùng 10 epoch. |
| D | C (mom 0.5) | lr 1e-4 | 88 | 28,89 | underfit nặng | Bước cập nhật quá nhỏ, gần như chưa tối ưu đủ. |
| D | C (mom 0.5) | lr 1e-3 | 85 | 65,92 | underfit | Lr vẫn quá nhỏ cho ngân sách 10 epoch. |
| D | C (mom 0.5) | lr 0.1 | 90 | 90,54 | hội tụ tốt | Bước học lớn vừa đủ, tăng tốc mà chưa mất ổn định. |
| D | C (mom 0.5) | lr 0.5 | 90 | 84,01 (val loss 0,85→10,1; gradient tăng 0,85→3,13) | bắt đầu phân kỳ (không phải overfit: train loss cũng tăng 0,069→0,867) | Lr quá lớn với batch 128, mỗi bước vượt qua đáy rồi bật xa hơn nên cả train loss lẫn val loss đều tăng. |
| E | C | adam | 90 | 87,70 (val loss 1,27→9,94) | mất ổn định do lr quá lớn | Train loss dao động chứ không giảm đều về 0, val loss tăng từ epoch 2: mô hình tự tin sai. Giữ lr 0,01 của SGD là quá lớn cho Adam; optimizer chưa được dò lr riêng. |
| E | C | adamw | 87 | 87,70 (trùng hệt adam) | mất ổn định do lr quá lớn | Weight decay bằng 0 nên AdamW tương đương Adam; cùng seed cho kết quả trùng. |
| E | C | rmsprop | 84 | 84,63 (val loss 8,7→40) | gần phân kỳ, gradient lớn | Lr của SGD quá lớn cho RMSProp; gradient lớn nhất 115 (theo diagnose) và val loss tăng tới 40 dù acc còn 84,6%: mô hình rất tự tin khi sai. |
| F | C | batch 16 / 32 / 64 | 76 / 81 / 81 | 90,70 / 90,52 / 90,31 | ổn, khác biệt nhỏ | Batch nhỏ có nhiều lần cập nhật hơn mỗi epoch. Chênh lệch giữa 16/32/64 (≤ 0,4 điểm) nằm trong nhiễu seed (0,85) nên chưa kết luận được batch nào tốt hơn. |
| F | C | batch 256 / 1024 | 87 / 80 | 88,35 / 71,06 | giảm dần đến underfit | Cùng lr/epoch nhưng batch lớn có quá ít bước cập nhật; lr chưa tăng theo batch. |
| F-lr | F (batch 1024) | lr 0.1 | 88 | 89,79 | phục hồi hội tụ | Tăng lr bù số bước cập nhật ít của batch lớn. |
| F-lr | F (batch 1024) | lr 0.5 | 88 | **91,09** | tốt nhất, ổn định | Batch lớn làm gradient ít nhiễu nên chịu được lr lớn; bước hiệu dụng đủ nhanh. |
| G | C | hidden (64,) | 50 | 89,43 | ổn, không khác rõ so với 128 | Mạng nhỏ một nửa vẫn đạt 89,43% (so với 89,82%); chênh 0,39 nằm trong nhiễu seed, nên dung lượng không phải yếu tố giới hạn. |
| G | C | hidden (512, 256) | 85 | 90,39 | ổn, lợi ích chưa rõ | Hơn (128,) 0,57 điểm, nhỏ hơn nhiễu seed 0,85, nhưng chậm gấp ~4 lần; chưa đủ bằng chứng mạng rộng hơn tốt hơn. |
| G | C | hidden (1024, 512, 256) (~2,5 tr tham số, vượt giới hạn) | 87 | 88,42 | tối ưu kém, không tổng quát hơn | Mạng quá lớn/sâu khó tối ưu trong 10 epoch và vượt giới hạn tham số. |
| H | G (1024, 512, 256) | epochs 30 / 50 | 88 / 95 | 90,16 / 90,26 (val loss đáy 0,356 ở epoch 15 → 0,401 ở epoch 50) | bắt đầu overfit sau khoảng epoch 15 | Train tiếp chỉ làm train đạt 100%; val loss tăng và val accuracy gần như bão hoà. |
| M | C | 6×256 relu | 75 | 31,45 | underfit/tối ưu mạng sâu kém | Tín hiệu qua nhiều lớp với khởi tạo mặc định co lại; 10 epoch không đủ học mạng sâu. |
| M | C | 6×256 tanh | 50 | 77,11 | chưa hội tụ, khoảng cách train–val lớn | Tanh truyền gradient tốt hơn sigmoid (tanh'(0) = 1) nhưng mạng sâu vẫn học chậm; val loss còn giảm đến epoch 10 nên chưa overfit, dù train–val lệch 13,2 điểm. |
| M | C | 6×256 sigmoid | 75 | 5,43 (gradient lớp đầu/cuối ≈ 5·10⁻⁵) | không học được, gradient biến mất | Đạo hàm sigmoid bị nhân qua 6 lớp, làm lớp đầu gần như đứng yên. |
| I | C | dropout 0.4 / 0.5 | 81 / 88 | 90,28 / 89,95 | regularization nhẹ, lợi ích nhỏ | Dropout làm train loss tăng (0,088→0,20–0,25), mạng khó học thuộc hơn. Chênh 0,4 với 0,5 (0,33) và với C (0,46) đều nằm trong nhiễu seed. |
| J | C | weight decay 1e-4 / 5e-4 / 1e-3 | 70 / 89 / 91 | 89,82 / 89,79 / 89,74 | gần như không cải thiện | C chưa overfit nghiêm trọng; tăng phạt L2 chỉ làm giảm nhẹ khả năng khớp. |
| X | C | weight decay 1e-2 | 91 | 90,03 | regularization mạnh, thay đổi nhỏ | Giảm train xuống 99%; mức tăng val 0,21 nhỏ hơn nhiễu seed nên chưa đủ kết luận tốt hơn. |
| K | C | cosine / onecycle | 87 / 86 | 88,04 / 90,41 | cosine kém, onecycle tốt | Cosine giảm lr quá sớm trong 10 epoch; onecycle tăng rồi hạ lr nên vừa khám phá vừa tinh chỉnh. |
| L | C | input_noise 0.1 | 82 | 89,69 | gần như không tác dụng | Nhiễu 0,1 quá nhỏ so với đặc trưng đã chuẩn hoá (std = 1): train loss (0,089) và val gần như giống hệt C. |

### 2b. Ba hình đã chọn để trình chiếu
1. **Hình 1 (underfit, lượt A):** tôi thấy train 52,6% và val 43,77%, hai đường còn thấp và gradient vẫn ổn; vì đầu vào chưa chuẩn hoá làm SGD học chậm; sửa bằng chuẩn hoá từng đặc trưng như B.
2. **Hình 2 (overfit, lượt H 50 epoch):** tôi thấy train đạt 100% nhưng val chỉ 90,26%, val loss đạt đáy 0,356 ở epoch 15 rồi tăng lên 0,401; vì huấn luyện tiếp sau khi val đã bão hoà; sửa bằng early stopping khoảng epoch 15–30 hoặc giảm dung lượng mạng.
3. **Hình 3 (gradient biến mất, lượt M sigmoid):** tôi thấy val 5,43%, loss gần như đứng yên và gradient lớp đầu/lớp cuối chỉ khoảng 5·10⁻⁵; vì đạo hàm sigmoid nhỏ bị nhân qua 6 lớp; sửa bằng ReLU/tanh với khởi tạo He/Xavier, BatchNorm hoặc residual connection.

## 3. Cấu hình cuối
`hidden (128,)` · relu · SGD · momentum 0.5 · **lr 0.5** · **batch 1024** · 10 epoch · normalize · dropout 0 · weight decay 0 · không scheduler · seed_offset 0

| Thành phần | Lý do chọn |
|---|---|
| normalize | Tăng val từ 43,77% lên 88,27% và giúp overfit-one-batch đạt loss 0,015. |
| SGD + momentum 0.5 | Gradient ổn, đơn giản và đã được kiểm chứng; khi ghép với batch/lr đã dò cho kết quả cao nhất. |
| batch 1024 + lr 0.5 | Lr lớn bù số update ít của batch lớn; cặp này đạt val cao nhất 91,09%. |
| hidden (128,) | Đủ dung lượng, nhanh và tổng quát tốt; mạng lớn hơn không cải thiện rõ và có thể vượt giới hạn. |
| 10 epoch, không dropout/weight decay | H cho thấy train lâu bắt đầu overfit; trên mốc C, dropout/weight decay chỉ thay đổi trong nhiễu seed. Chưa kiểm chứng chúng trên cấu hình cuối (batch 1024, lr 0,5). |

**3 lần chạy tốt nhất:** final / F-lr (batch 1024, lr 0.5) 91,09 · C momentum 0.9 90,70 · F batch 16 90,70 → điểm chung: đều chuẩn hoá đầu vào, dùng SGD có momentum, gradient ổn và có bước cập nhật hiệu quả đủ lớn.
**3 lần chạy tệ nhất:** M sigmoid 6 lớp 5,43 · D lr 1e-4 28,89 · M relu 6 lớp 31,45 → điểm chung: đều không tối ưu được trong 10 epoch do gradient/bước cập nhật không tới được các tham số hiệu quả, chứ không phải do train–val overfit thông thường.

## 4. Điều tôi KHÔNG chắc
- Nhiễu theo seed: đã chạy ô xổ số seed với C; val dao động **89,82–90,67%**, chênh **0,85 điểm**. Vì vậy các chênh lệch vài phần mười điểm chưa đủ để kết luận cấu hình nào tốt hơn.
- Giới hạn của val: 91,09% trên val không bảo đảm bằng test do sai số lấy mẫu, lệch phân phối và việc dùng cùng val để chọn qua 52 lượt có thể gây overfit vào val; test không nhãn mới là đánh giá cuối.
- Điều chưa thử: dropout/weight decay trên chính cấu hình cuối, dò learning rate riêng cho Adam/AdamW/RMSProp, early stopping theo val loss, label smoothing và chạy nhiều seed cho hai cấu hình dẫn đầu.

## 5. Nếu có thêm 30 phút, tôi sẽ thử gì và dự đoán kết quả

- Thử: giữ cấu hình cuối, đổi riêng `lr` từ 0,5 xuống 0,4 và chạy 3 seed · Dự đoán: trung bình khoảng **91,2%** · Vì: 0,5 đã tốt nhất nhưng khá sát vùng lr lớn; 0,4 có thể giữ tốc độ của batch 1024 đồng thời giảm dao động, còn nhiều seed giúp phân biệt cải thiện thật với biên nhiễu 0,85 điểm.
