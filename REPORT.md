# Báo cáo Day 18

Mã số: 2A202603289
Link fork GitHub: https://github.com/datpro-sudo/K5-L2-DAY18-NguyenTienDat-2A202603289-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân (Windows) · GPU NVIDIA GeForce RTX 3050 Laptop GPU (4GB VRAM, CUDA:0)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả chạy lệnh `python scripts/lab.py labels` trên hai tập ảnh thật sau khi rà thủ công như sau:
- Tập `test_real` (24 ảnh): gồm `102 car` và `24 person`; so với nhãn gán sẵn của YOLO26x có **giữ nguyên 115, chỉnh 7, thêm 4, xóa 21** box.
- Tập `real_train` (30 ảnh): gồm `134 car` và `13 person`; so với nhãn gán sẵn có **giữ nguyên 139, chỉnh 4, thêm 4, xóa 34** box.

Qua việc kiểm tra từng ảnh một, ba dạng lỗi phổ biến nhất của nhãn tự động từ YOLO26x là:
1. **Gán thừa mũi xe gắn camera (ego-car hood):** Ở nhiều ảnh đường thật như `r047.jpg`, `r054.jpg` và `r056.jpg`, phần nắp capo và bóng phản chiếu kính lái ở mép dưới khung hình (`y = 268..300`) bị gán nhầm thành 1–2 box `car` chồng lên nhau; tôi đã xóa toàn bộ các box này để tránh làm nhiễu mô hình.
2. **Bỏ sót vật thể nhỏ ở xa và gán sai đối tượng loại trừ:** Một số người đi bộ nhỏ ở xa trên vỉa hè bị bỏ sót (ví dụ hai người đi bộ ở xa phía bên phải ảnh `r027.jpg` tại tọa độ `(385, 150, 393, 179)` và `(394, 150, 402, 179)` đã được vẽ bổ sung), đồng thời các trường hợp người điều khiển xe hai bánh hoặc vật quá nhỏ dưới `12×12` pixel đã được loại bỏ theo đúng quy tắc.
3. **Box lệch biên phần nhìn thấy:** Một số xe bị che khuất một phần có khung bao chưa sát thân xe thực tế nhìn thấy được và đã được kéo khít lại (như xe `(3, 163, 50, 190)` trong `r027.jpg`).

**Trường hợp khó quyết định:** Trong ảnh `r027.jpg`, có một box `car` gán sẵn nằm dính sát mép trái tại tọa độ `(0, 170, 7, 196)` với chiều rộng chỉ `7` pixel, cao `26` pixel (diện tích `182` px², vừa nhỉnh hơn ngưỡng lọc tự động `144` px² của công cụ). Vì hơn 85% thân xe đã nằm ngoài rìa khung hình, dải hẹp `7` pixel còn lại không đủ đặc trưng hình thái của ô tô nếu quan sát độc lập và còn chồng lấn nhẹ vào mép xe kế bên `(3, 163, 50, 190)`. Tôi quyết định **xóa** các mẩu xe bị cắt cụt sát biên có bề ngang quá mảnh không rõ bộ phận đặc trưng và áp dụng nhất quán tiêu chí này trên cả hai tập `test_real` và `real_train`.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 65.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 46.1 | 63.9 | 28.3 | 85.0 |
| synth_only | 31.9 | 42.7 | 21.0 | 97.0 |

Mô hình `synth_only` (chỉ huấn luyện trên 448 ảnh CARLA) đạt hiệu năng rất cao trên tập kiểm tra cùng miền mô phỏng (`AP50 synth = 97.0`, Recall `93.8%`), nhưng khi đánh giá trên 24 ảnh đường thật thì `AP50 thật` sụt giảm mạnh xuống chỉ còn `31.9`, tạo ra khoảng cách miền (**domain gap**) rất lớn là `97.0 - 31.9 = 65.1` điểm AP50. Đáng chú ý, `Precision` trên ảnh thật của `synth_only` vẫn khá cao (`79.5%`) nhưng `Recall` rơi xuống chỉ còn `27.8%` (bỏ sót tới `91/126` vật thể thật, chỉ phát hiện được `30/102 car` và `5/24 person`). Trong khi đó, `real_only` đạt `46.1` AP50 nhưng bị mất cân bằng nghiêm trọng giữa hai lớp (`car` đạt `63.9` còn `person` chỉ đạt `28.3`) do tập `real_train` chỉ có vỏn vẹn `13` nhãn `person` so với `134` nhãn `car`.

Quan sát tệp `results/synth_only_misses.jpg`, các ảnh như `r028.jpg` (bỏ sót 14/15 vật thể, bao gồm cả người đi bộ và hàng xe dọc hai bên đường) và `r011.jpg` (bỏ sót 8/9 vật thể, gồm các người đi bộ nhỏ ở xa tại `(235, 147, 243, 171)`, `(262, 146, 270, 172)` và các ô tô đỗ nối đuôi) xuất hiện dày đặc khung đỏ. Nguyên nhân cốt lõi đến từ sự khác biệt giữa hai miền dữ liệu: ảnh mô phỏng CARLA có bề mặt sơn xe và trang phục 3D sạch đồng nhất, nguồn sáng đều hoặc tối/mưa nhân tạo, mật độ vật thể thưa (chỉ 1–2 vật tách rời giữa lòng đường rộng); ngược lại, ảnh camera hành trình thực tế có dải tương phản gắt giữa nắng chói và bóng râm tán cây rậm rạp, lóa kính lái, nhiễu cảm biến và các dãy xe đỗ che khuất nhau liên tiếp ở khoảng cách xa dọc đường chân trời, khiến đặc trưng học thuần từ CARLA không kích hoạt đủ ngưỡng tin cậy trên ảnh thật.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

**Cách chọn lọc dữ liệu mô phỏng (synthetic filtering):**
Phân tích `data/synth.csv` và duyệt trực quan trên `offline/synth.html` cho thấy trong 448 ảnh CARLA có 224 ảnh ban đêm (`night=1`) đi kèm mưa hoặc sương mù dày đặc rất khác bối cảnh ban ngày của ảnh thật. Ngoài ra, ngay trong nhóm ảnh ban ngày vẫn tồn tại các ảnh lỗi nhãn tự động từ simulator như `mix-s-04-0023` (box `car` ôm trọn nắp capo xe gắn camera ở đáy ảnh) hay `m045`, `m085`, `train-s-03-0011` (vật thể bị tường/dốc che khuất chỉ lộ khe mảnh vài pixel). Do đó, tôi loại bỏ thủ công 13 ảnh lỗi qua `experiments/synth_exclude.txt` kết hợp lọc điều kiện `"night": 0` (còn 211 ảnh ngày sạch) và thử nghiệm thêm `"rain": 0` (lọc 90 ảnh nắng ráo gần miền ảnh thật nhất), lần lượt khảo sát các mức số lượng synthetic `200`, `100`, `90` và `60` ảnh.

**Chuỗi 7 lượt thử nghiệm có kiểm soát (mỗi bước kiểm chứng một giả thuyết):**

1. **`thu1` (`real=1`, `synth.count=200`, `night=0`, `exclude`):**
   - *Giả thuyết:* Bổ sung 200 ảnh CARLA ban ngày đã lọc sạch nhãn lỗi (mỗi ảnh đều có `person`) sẽ bù đắp sự thiếu hụt mẫu `person` của `real_only` và nâng AP50 thật.
   - *Kết quả:* AP50 thật tăng từ `46.1` lên `47.6` (lớp `person` tăng từ `28.3` lên `31.5`), nhưng `Recall` giảm từ `56.3%` xuống `48.4%` vì 200 ảnh mô phỏng chiếm tới 87% tập huấn luyện, kéo phân bố đặc trưng lệch về CARLA.
   - *Quyết định tiếp theo:* Giảm một nửa số ảnh synthetic để cân bằng lại tỷ trọng hai miền.

2. **`thu2` (`real=1`, `synth.count=100`, giữ nguyên các tham số khác của `thu1`):**
   - *Giả thuyết:* Giảm `synth.count` từ `200` xuống `100` giúp giảm lấn át miền mô phỏng nhưng vẫn giữ đủ mẫu `person` đa dạng.
   - *Kết quả:* AP50 thật nhảy vọt từ `47.6` lên `50.3` (`car` đạt `68.6`, `person` đạt `32.1`, `Recall` phục hồi lên `54.0%`).
   - *Quyết định tiếp theo:* Giữ nền dữ liệu `thu2` và thử nghiệm riêng nhóm augmentation đơn giản để đo tác động độc lập.

3. **`thu3` (Bật riêng augmentation đơn giản trên nền `thu2`):**
   - *Giả thuyết:* Áp dụng các phép biến đổi đơn giản lúc train (`fliplr: 0.5`, `hsv_h: 0.015`, `hsv_s: 0.5`, `hsv_v: 0.4`, `translate: 0.1`, `scale: 0.5`) giúp mô hình bền vững hơn với thay đổi hướng xe, độ sáng nắng/râm và kích thước vật ở xa.
   - *Kết quả:* AP50 thật tăng mạnh lên `54.0` (+3.7 điểm so với `thu2`), trong đó `car` đạt `71.5`, `person` tăng lên `36.6` và `Recall` đạt `57.1%`. Kiểm tra `results/thu3_batch.jpg` thấy vật thể sau biến đổi màu và thu phóng vẫn rõ nét, khung bao chính xác.
   - *Quyết định tiếp theo:* Thử nghiệm augmentation nâng cao (chuyển đổi phong cách màu + dán vật thể + ghép ảnh mosaic).

4. **`thu4` (Augmentation nâng cao: `style: "fda"`, `paste_person: 4`, `paste_car: 2`, `mosaic: 0.5`, `iterations: 600`):**
   - *Giả thuyết:* Dùng Fourier Domain Adaptation (`fda`) chuyển phổ màu tần số thấp từ ảnh thật sang ảnh train kết hợp dán thêm vật thể nhỏ và `mosaic` sẽ thu hẹp khoảng cách màu sắc và tăng khả năng bắt vật nhỏ.
   - *Kết quả:* `Recall` tăng vọt lên `60.3%` và `car` nhích lên `71.9`, nhưng AP50 chung giảm nhẹ xuống `53.2` do `person` lùi về `34.5`. Khi mở soát trực tiếp `results/thu4_augmented.jpg` và `results/thu4_batch.jpg` (ví dụ ô `train-s-04-0068_c1.jpg`, `m060_c1.jpg`), tôi phát hiện `style: "fda"` tạo ra quầng sáng trắng-xanh chói lóa ngay giữa khung hình làm mờ nhòe người đi bộ ở trung tâm; đồng thời việc kết hợp `scale: 0.5` với `mosaic: 0.5` ở độ phân giải `imgsz: 480` thu nhỏ người đi bộ quá mức.
   - *Quyết định tiếp theo:* Tắt `fda`, lọc thêm `"rain": 0` để chỉ lấy ảnh CARLA nắng ráo, tăng lặp ảnh thật (`real: 3`), chỉ dán `paste_person/car` trực tiếp lên nền đường thật (`apply_to: "real"`), giảm nhẹ `scale: 0.3` / `mosaic: 0.3` và nâng độ phân giải lên `imgsz: 640`.

5. **`thu5` (`real=3`, `synth=90` nắng ráo, `offline` dán vật thể trên nền `real`, `imgsz=640`, `iterations=800`):**
   - *Giả thuyết:* Dán mẫu `person` và `car` lên chính nền nhựa đường và bóng cây thật (không dùng `fda`) kết hợp tăng độ phân giải `640` sẽ giúp đầu phát hiện học đúng ngữ cảnh đường thật và nhận diện vật nhỏ ở xa tốt hơn hẳn.
   - *Kết quả:* AP50 thật bứt phá lên `59.9` (+6.7 điểm so với `thu4`), `car` đạt `75.7`, `person` vọt từ `34.5` lên `44.1` và `Recall` đạt `65.9%`. Kiểm tra `results/thu5_augmented.jpg` và `results/thu5_batch.jpg` cho thấy ảnh hoàn toàn hết quầng chói, người đi bộ được dán đúng phối cảnh đường chân trời cạnh vạch kẻ đường, hộp giới hạn (`0` và `1`) bám sát vật thể.
   - *Quyết định tiếp theo:* Kiểm chứng xem mở khóa thêm các tầng đặc trưng vật nhỏ trong backbone (`freeze: 4` thay vì `freeze: 10`) có cải thiện thêm hay không.

6. **`thu6` (Giữ nguyên `thu5`, giảm `freeze` từ `10` xuống `4`):**
   - *Giả thuyết:* Mở khóa tầng đặc trưng P3/P4 (layer 4–9) có thể giúp mạng tinh chỉnh bộ lọc cho vật thể nhỏ ở độ phân giải `640`.
   - *Kết quả:* `AP50 synth` đạt tuyệt đối `100.0`, nhưng `AP50 thật` sụt mạnh từ `59.9` xuống `46.8` (riêng `person` tụt từ `44.1` xuống `22.0`). Điều này chứng minh rằng khi mở khóa backbone, các tầng tích chập sớm nhanh chóng *overfit* vào bề mặt đồ họa 3D sắc cạnh của mẫu người mô phỏng CARLA (vốn chiếm đa số mẫu `person` cả trong ảnh synth lẫn vật thể dán) và làm hỏng đặc trưng người thật học sẵn từ COCO.
   - *Quyết định tiếp theo:* Khôi phục `freeze: 10` để bảo vệ đặc trưng tổng quát của backbone, tăng tỷ trọng ảnh thật lên `real: 4`, giảm `synth` xuống `60`, đồng thời thêm `blur: 0.7` và nén `jpeg: 20` trong `offline` để làm mềm biên sắc nét của vật thể dán.

7. **`thu7` (`real=4`, `synth=60` nắng ráo, `freeze=10`, dán vật thể trên nền `real` kèm `blur: 0.7, jpeg: 20`, `mosaic: 0.5`, `imgsz=640`):**
   - *Giả thuyết:* Giữ đóng băng backbone (`freeze: 10`), ưu tiên tỷ trọng nền ảnh thật và làm mờ nhẹ biên cắt dán sẽ ngăn đầu mạng dựa vào cạnh đồ họa sắc nét, qua đó tối đa hóa khả năng chuyển giao sang ảnh thật.
   - *Kết quả:* Đạt đỉnh **AP50 thật = `62.2`** (`car` vọt lên `78.9`, `person` đạt `45.6`, `Recall` tăng lên `69.8%`, `AP50 synth` vẫn giữ `99.9`). Quan sát `results/thu7_augmented.jpg` và `results/thu7_batch.jpg` (như các ô `r059.jpg`, `r060.jpg`, `r046.jpg`) xác nhận các mẫu người đi bộ dán qua vạch sang đường hòa quyện tự nhiên về độ nét với nền ảnh thật và mọi bounding box sau phép ghép mosaic đều khớp chính xác với phần nhìn thấy của vật thể.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 46.1 | 63.9 | 28.3 | 56.3 | 75.5 | 85.0 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 31.9 | 42.7 | 21.0 | 27.8 | 79.5 | 97.0 |
| thu7 | 120+60+60 | 800 | 640 | 10 | 62.2 | 78.9 | 45.6 | 69.8 | 72.1 | 99.9 |
| thu5 | 90+90+60 | 800 | 640 | 10 | 59.9 | 75.7 | 44.1 | 65.9 | 74.8 | 99.9 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 54.0 | 71.5 | 36.6 | 57.1 | 74.2 | 100.0 |
| thu4 | 30+100+130 | 600 | 480 | 10 | 53.2 | 71.9 | 34.5 | 60.3 | 73.8 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 50.3 | 68.6 | 32.1 | 54.0 | 75.6 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 47.6 | 63.8 | 31.5 | 48.4 | 73.5 | 99.8 |
| thu6 | 90+90+60 | 800 | 640 | 4 | 46.8 | 71.6 | 22.0 | 59.5 | 71.4 | 100.0 |

**Cấu hình được chọn:** Tôi chọn cấu hình **`thu7`** (`experiments/thu7.json`) làm cấu hình cuối cùng vì đạt điểm cao nhất và cân bằng nhất trên cả hai lớp đối tượng cũng như trên cả hai miền dữ liệu. So với mốc chuẩn `real_only` (`46.1` AP50), **`thu7` đạt `62.2` AP50 thật — cải thiện `+16.1` điểm AP50**, trong đó lớp `car` tăng **`+15.0` điểm** (`63.9 → 78.9`), lớp `person` tăng **`+17.3` điểm** (`28.3 → 45.6`) và `Recall` tăng **`+13.5` điểm phần trăm** (`56.3% → 69.8%`). Kết quả này khẳng định ba yếu tố then chốt để thu hẹp domain gap khi dữ liệu thật ít là: (1) lọc sạch điều kiện thời tiết/ánh sáng và nhãn lỗi của dữ liệu mô phỏng thay vì trộn ồ ạt, (2) đóng băng phần backbone tiền huấn luyện (`freeze=10`) để tránh học vẹt kết cấu đồ họa 3D, và (3) kết hợp dán vật thể đã làm mềm biên lên nền ảnh thật cùng độ phân giải `imgsz=640`.

**Giới hạn của bằng chứng khi chọn cấu hình trên cùng 24 ảnh thật:**
Việc sử dụng lặp đi lặp lại cùng một tập `test_real` chỉ gồm 24 ảnh (tổng cộng 126 vật thể, đặc biệt chỉ có 24 mẫu `person` và cùng một tuyến đường ban ngày nắng ráo) để vừa quan sát lỗi vừa ra quyết định chọn siêu tham số qua 7 lượt thử nghiệm tiềm ẩn hai giới hạn quan trọng:
1. **Thiên lệch lựa chọn (selection bias / adaptive overfitting):** Mặc dù không dùng ảnh `test_real` để huấn luyện trực tiếp, các quyết định thiết kế như lọc bỏ ảnh mưa/đêm hay chọn tỷ lệ `real/synth` đều được phản hồi gián tiếp qua điểm số trên tập 24 ảnh này, nên mức tăng `+16.1` điểm có thể lạc quan hơn mức cải thiện thực tế khi gặp điều kiện thời tiết chiều tối, trời mưa hoặc góc máy khác.
2. **Phương sai mẫu lớn trên tập đánh giá nhỏ:** Với chỉ 24 khung bao chuẩn của lớp `person`, việc bắt thêm hoặc trượt chỉ 2–3 cá thể ở ngưỡng IoU 0.5 đã làm AP50 của lớp `person` biến động vài điểm và có thể thay đổi khi đổi `seed` huấn luyện; vì vậy, cần kiểm chứng thêm trên một tập chấm độc lập hoàn toàn (held-out private test set) để đánh giá khách quan khả năng tổng quát hóa.
