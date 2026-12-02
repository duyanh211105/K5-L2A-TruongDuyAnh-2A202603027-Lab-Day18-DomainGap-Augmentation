# Báo cáo Day 18

Mã số: 2A202603027
Link fork GitHub: https://github.com/duyanh211105/K5-L2A-TruongDuyAnh-2A202603027-Lab-Day18-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab · GPU T4 (CUDA device 0)

## 1. Dữ liệu và rà nhãn

Kết quả rà nhãn hai tập ảnh thật từ lệnh `python scripts/lab.py labels` (xem ảnh tổng hợp ở `results/test_labels.jpg` và `results/train_labels.jpg`):
- Tập `test_real` (24 ảnh): sau khi rà có **101 `car`, 24 `person`** — so với nhãn gán sẵn của YOLO26x: **giữ nguyên 119, chỉnh 5, thêm 1, xóa 19**.
- Tập `real_train` (30 ảnh): sau khi rà có **133 `car`, 13 `person`** — so với nhãn gán sẵn: **giữ nguyên 144, chỉnh 0, thêm 2, xóa 33**.

Các lỗi phổ biến nhất của nhãn gán sẵn YOLO26x gồm:
- Gán nhầm **phần taplo/nắp capo xe gắn camera** ở đáy ảnh thành `car` (xóa 28 box trong `real_train` và 2 box ở `r019.jpg`, `r030.jpg`).
- Gán nhầm **người đang đi xe đạp** thành `person` trái quy tắc bài lab (xóa 8 trường hợp trong `test_real` như ở `r011.jpg`, `r018.jpg`, `r029.jpg`, `r031.jpg`, `r033.jpg`, `r034.jpg`).
- Gán nhầm biển báo/bụi cây thành `car` (như biển hiệu ở góc phải `r031.jpg` và bụi cây ở `r024.jpg`, `r077.jpg`), box trùng lặp (`r028.jpg`, `r032.jpg`) và bỏ sót 2 người đi bộ ở vỉa hè/vạch sang đường bên phải của `r058.jpg`.

Một trường hợp khó quyết định là hai người sang đường ở `r024.jpg`: phần đầu bị làm mờ che mặt nên box gán sẵn bị cắt thấp ngang cổ; mình đã kéo sát cạnh trên lên bao trọn phần đầu bị làm mờ vì đó vẫn là phần cơ thể nhìn thấy được. Ngoài ra ở `r021.jpg` (vùng tối bên phải cột đèn) có bóng người rất mờ gần như lẫn vào nền tối nên mình không gán để tránh tạo nhãn nhiễu.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 66.5

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 39.8 | 61.5 | 18.0 | 80.5 |
| synth_only | 30.9 | 40.0 | 21.8 | 97.4 |

Mô hình `synth_only` đạt tới **97.4 AP50** trên `test_synth` nhưng tụt xuống chỉ còn **30.9 AP50** trên `test_real`, tạo ra **domain gap 66.5 điểm AP50** (recall chỉ còn 26.4%). Đáng chú ý là dù tổng AP50 thấp hơn `real_only`, `synth_only` vẫn nhỉnh hơn ở lớp `person` (21.8 so với 18.0) do tập `real_train` chỉ có 13 mẫu người trong khi 448 ảnh CARLA đều chứa người.

Quan sát `results/synth_only_misses.jpg`, ở ảnh `r028.jpg` mô hình bỏ sót toàn bộ 14 vật thể gồm cả chiếc bán tải trắng rất lớn ở góc phải và người đang sang đường; ở `r015.jpg` bỏ sót xe bán tải chạy phía trước, hai xe đỗ sát lề phải và cả 3 người đi bộ bên trái; ở `r011.jpg` bỏ sót xe tải Penske và 3 người đi bộ. Nguyên nhân đến từ khác biệt lớn giữa hai miền dữ liệu: ảnh CARLA có bề mặt 3D phẳng, đường rộng thoáng, ánh sáng đều và có tới 50% ảnh đêm/mưa cùng 25% ảnh sương mù, trong khi ảnh đường thật Udacity toàn bộ là ban ngày trời quang nhưng ngược sáng gắt, có phản chiếu kính lái, nhiều xe đỗ san sát bị che khuất một phần và người đi bộ nhỏ trong bóng râm.

## 3. Quá trình thử nghiệm

Dựa trên thống kê `data/synth.csv` (448 ảnh mô phỏng gồm 224 ảnh đêm, 224 ảnh mưa, 112 ảnh sương mù và chỉ có 112 ảnh ban ngày trời quang), mình thiết kế 6 thử nghiệm tuần tự thay đổi từng yếu tố rồi kết hợp:

1. **`thu1_mix200` (30 thật + 200 synth chưa lọc, 400 bước, imgsz 480, freeze 10):**
   - *Giả thuyết:* Trộn thêm 200 ảnh mô phỏng vào 30 ảnh thật sẽ bổ sung mạnh mẫu `person` và tăng AP50 thật so với `real_only`.
   - *Kết quả:* AP50 thật tăng mạnh từ **39.8 lên 50.6 (+10.8)**; `car` tăng 61.5 → 68.4 và `person` tăng 18.0 → 32.7.
   - *Quyết định:* Giữ hướng trộn dữ liệu, bước tiếp theo thử lọc bỏ ảnh đêm/mưa/sương và cân bằng lại tỉ lệ ảnh thật.

2. **`thu2_mix100_loc` (lặp thật 3 lần = 90 + 100 synth lọc `night=0, rain=0, fog=0`, 400 bước):**
   - *Giả thuyết:* Loại ảnh thời tiết xấu không khớp `test_real` và giảm synth từ 200 xuống 100 kết hợp lặp ảnh thật 3 lần sẽ giảm domain gap.
   - *Kết quả:* AP50 `car` tăng lên **70.2** (+1.8 so với `thu1`), nhưng AP50 `person` giảm từ 32.7 xuống **21.1** kéo tổng AP50 còn **45.7**. Nguyên nhân là việc lặp 30 ảnh thật (chỉ có 13 người) 3 lần làm mô hình bị overfit mạnh trên số ít mẫu người thật.
   - *Quyết định:* Giữ tập trộn đã lọc thời tiết (vì `car` cải thiện tốt) và bật augmentation đơn giản để chống overfit ảnh thật.

3. **`thu3_aug_don_gian` (giữ dữ liệu `thu2`, bật riêng augmentation đơn giản: `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.4`, `translate=0.1`, `scale=0.4`):**
   - *Giả thuyết:* Biến đổi hình học và màu sắc cơ bản giúp giảm overfit khi lặp ảnh thật và tăng khả năng khái quát hóa ánh sáng.
   - *Kết quả:* AP50 thật tăng vọt từ **45.7 lên 51.4 (+5.7)**, trong đó `person` tăng mạnh từ 21.1 lên **34.6**. Soát `results/thu3_aug_don_gian_batch.jpg` cho thấy ảnh lật/thu phóng giữ đúng vị trí box.
   - *Quyết định:* Giữ toàn bộ augmentation đơn giản và thử thêm augmentation nâng cao ghép ảnh.

4. **`thu4_aug_mosaic` (thêm `mosaic=0.8`, `mixup=0.1` lên cấu hình `thu3`):**
   - *Giả thuyết:* Ghép bối cảnh thật–mô phỏng bằng `mosaic` và `mixup` giúp mô hình học ngữ cảnh đa tỉ lệ và vật thể bị che khuất tốt hơn.
   - *Kết quả:* AP50 thật tăng tiếp lên **56.8 (+5.4 so với `thu3`, +17.0 so với `real_only`)** với `car` 71.3 và `person` 42.4. Soát `results/thu4_aug_mosaic_batch.jpg` thấy các khung ghép `r052.jpg`, `r060.jpg`, `r061.jpg` giữ box ôm sát vật thể, không bị méo hay mất nhãn.
   - *Quyết định:* Thử thêm augmentation offline đổi phong cách và dán vật thể nhỏ.

5. **`thu5_offline_style_paste` (thêm `offline`: `copies=1`, `apply_to="synth"`, `style="fda"`, `paste_car=2`, `paste_person=2`, `brightness=0.15`, `contrast=0.15`, 600 bước):**
   - *Giả thuyết:* Dùng FDA mượn phổ màu ảnh thật và dán thêm xe/người cỡ nhỏ lên ảnh mô phỏng sẽ thu hẹp thêm domain gap màu sắc.
   - *Kết quả:* AP50 thật đạt **53.5** (thấp hơn `thu4` 3.3 điểm, dù recall tăng lên 60.8%). Soát `results/thu5_offline_style_paste_augmented.jpg` chỉ ra nguyên nhân rõ ràng: phép biến đổi `fda` kết hợp chỉnh sáng/tương phản tạo ra các quầng loang màu xanh–vàng bất tự nhiên trên nền trời và mặt đường ở ảnh CARLA, đồng thời một số xe dán thêm nằm sát bánh xe buýt dễ gây nhiễu ranh giới.
   - *Quyết định:* Bỏ `brightness`/`contrast` offline để giảm nhiễu màu, tận dụng tối đa 112 ảnh ban ngày trời quang, lặp ảnh thật 4 lần, tăng độ phân giải lên `imgsz=640`, tăng lên 800 bước và mở khóa toàn bộ backbone (`freeze=0`) để mạng học đặc trưng ảnh thật sâu hơn.

6. **`thu6_final_640` (120 thật + 112 synth lọc + 112 bản sao offline FDA/paste, online `thu4`, 800 bước, `imgsz=640`, `freeze=0`):**
   - *Giả thuyết:* Độ phân giải 640 và mở khóa backbone (`freeze=0`) cùng 800 bước sẽ giúp phát hiện chính xác hơn các xe ở xa và người đi bộ nhỏ.
   - *Kết quả:* Đạt kết quả cao nhất **60.2 AP50 thật** (**+20.4 điểm** so với `real_only`), với `car` **76.9**, `person` **43.5**, Recall **66.4%**. Soát `results/thu6_final_640_batch.jpg` và `results/thu6_final_640_misses.jpg` cho thấy phần lớn xe và người ở `r015.jpg`, `r020.jpg` đã được phát hiện đúng; các lỗi bỏ sót còn lại chủ yếu là xe bị cắt sát mép ảnh (`r028.jpg`, `r015.jpg`) và người mặc đồ tối đứng trong bóng râm (`r026.jpg`).

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 39.8 | 61.5 | 18.0 | 53.6 | 69.8 | 80.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 30.9 | 40.0 | 21.8 | 26.4 | 75.0 | 97.4 |
| thu6_final_640 | 120+112+112 | 800 | 640 | 0 | 60.2 | 76.9 | 43.5 | 66.4 | 70.3 | 99.0 |
| thu4_aug_mosaic | 90+100+0 | 400 | 480 | 10 | 56.8 | 71.3 | 42.4 | 59.2 | 74.0 | 100.0 |
| thu5_offline_style_paste | 90+100+100 | 600 | 480 | 10 | 53.5 | 68.8 | 38.3 | 60.8 | 74.5 | 100.0 |
| thu3_aug_don_gian | 90+100+0 | 400 | 480 | 10 | 51.4 | 68.2 | 34.6 | 56.0 | 70.0 | 100.0 |
| thu1_mix200 | 30+200+0 | 400 | 480 | 10 | 50.6 | 68.4 | 32.7 | 52.8 | 75.9 | 99.8 |
| thu2_mix100_loc | 90+100+0 | 400 | 480 | 10 | 45.7 | 70.2 | 21.1 | 56.8 | 74.0 | 99.6 |

**Cấu hình đã chọn:** `thu6_final_640`, đạt **60.2 điểm AP50** trên 24 ảnh thật, cải thiện **+20.4 điểm AP50** so với baseline `real_only` (39.8) và **+29.3 điểm** so với `synth_only` (30.9). Trong đó `car` tăng +15.4 điểm (61.5 → 76.9) và `person` tăng +25.5 điểm (18.0 → 43.5). Các yếu tố đóng góp rõ nhất là trộn ảnh mô phỏng ban ngày trời quang với ảnh thật, kết hợp augmentation hình học/HSV + `mosaic`/`mixup`, tăng `imgsz` lên 640 và mở khóa backbone (`freeze=0`).

**Giới hạn của bằng chứng:** Toàn bộ 6 cấu hình đều được so sánh và lựa chọn trên cùng một tập `test_real` rất nhỏ (chỉ 24 ảnh với 101 `car` và 24 `person`) và chạy với một `seed=0` cố định. Vì vậy con số cải thiện +20.4 điểm có thể mang một phần dao động ngẫu nhiên hoặc overfit gián tiếp vào tập so cấu hình này (chẳng hạn `thu6_final_640` có thể không giữ nguyên toàn bộ mức chênh lệch khi chấm trên tập ảnh thật độc lập của Coach, đặc biệt ở các điều kiện thời tiết/ánh sáng khác ban ngày trời quang).
