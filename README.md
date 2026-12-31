# SpeedVision AI — Ước lượng vận tốc phương tiện giao thông từ một camera cố định

> **Đồ án cuối kỳ môn Trí tuệ Nhân tạo** — **Nhóm 4** (Lớp 22DT4 / 22DT5)  
> **Trường Đại học Bách khoa – Đại học Đà Nẵng** · **Khoa Điện tử - Trí tuệ nhân tạo**  
> **Giảng viên hướng dẫn:** TS. Đào Duy Tuấn

---

## 1. Giới thiệu nhanh

Dự án xây dựng một hệ thống hoàn chỉnh giúp **nhận diện phương tiện giao thông** (xe máy, ô tô, xe buýt, xe tải, xe đạp), **theo dõi mã định danh xuyên khung hình** và **ước lượng vận tốc (km/h)** chỉ từ video của **một camera cố định đặt trên cao** (như cầu vượt bộ hành).

Hệ thống hoạt động theo 4 bước rõ ràng:
1. **Phát hiện phương tiện (YOLO11n):** Mô hình được tinh chỉnh (*fine-tune*) từ trọng số COCO trên bộ dữ liệu góc nhìn trên cao **VisDrone2019-DET** để bắt tốt xe máy nhỏ ở xa.
2. **Theo dõi đa đối tượng (ByteTrack):** Gán cho mỗi xe một mã ID ổn định xuyên suốt các khung hình, hạn chế đứt quỹ đạo khi xe chạy sát nhau.
3. **Chống méo phối cảnh (Homography 4 điểm):** Chiếu điểm tiếp xúc bánh xe (*bottom-center* của hộp bao) từ tọa độ pixel sang tọa độ mét thực trên mặt phẳng đường.
4. **Tính vận tốc mượt & Hiển thị trên Web:** Tính vận tốc theo cửa sổ trượt 0,5 giây, lọc trung vị 5 mẫu, cảnh báo xe vượt ngưỡng và trực quan hóa bằng giao diện Web có kéo thả vùng đo ROI.

---

## 2. Kết quả thực nghiệm nổi bật

| Hạng mục đánh giá | Kết quả đạt được |
| :--- | :--- |
| **YOLO11n trên tập kiểm định VisDrone2019-DET** (548 ảnh, 21.238 hộp bao, 5 lớp) | Precision **54,7%** · Recall **40,1%** · mAP50 **41,2%** · mAP50–95 **24,8%** |
| **Nhận diện xe máy (`motor` — cần quan tâm nhất)** | Precision **52,9%** · Recall **41,0%** · AP50 **40,8%** |
| **Tốc độ xử lý YOLO11n + ByteTrack** (chuỗi giao lộ 275 khung hình) | GPU GTX 1650 SUPER: **76,1 FPS** (30,1 FPS trọn luồng xuất video) · CPU Ryzen 3 3100: **18,7 FPS** |
| **Thực nghiệm mở rộng trên 13 video thực tế tại Việt Nam** | 9 clip TTNT + 4 clip Cầu Nguyễn Tri Phương: **2.443 mã ID** và **69.343 quan sát** có vận tốc |

![Diễn biến Precision, Recall và mAP qua 128 epoch](report_visdrone/validation_metrics_by_epoch.png)

---

## 3. Tính năng của ứng dụng Web (`SpeedVision AI`)

- **Kéo thả 4 đỉnh vùng đo ROI (A – B – C – D) trực tiếp trên khung hình** bằng chuột, hiển thị lưới phối cảnh và tự kiểm tra tứ giác lồi theo thời gian thực.
- **Hai chế độ xử lý linh hoạt:**
  - *Phân tích nhanh theo ROI mới (2–5 giây):* Tái sử dụng kết quả ByteTrack để tính lại Homography và vận tốc ngay khi thay đổi vùng đo.
  - *Chạy Full AI Pipeline:* Tải lên bất kỳ video `.mp4`/`.mov` nào để chạy trọn luồng `YOLO11n → ByteTrack → Homography → Video H.264 + CSV`.
- **Bảng điều khiển thống kê trực quan:** 5 thẻ KPI, biểu đồ phân bố vận tốc, cơ cấu 5 loại xe, cảnh báo vượt ngưỡng tốc độ (đổi khung đỏ), bảng lọc theo từng `Track ID` và xuất tệp **MP4 / CSV**.
- **Tab Đánh giá Mô hình AI:** Xem trực tiếp kết quả huấn luyện 128 epoch, ma trận nhầm lẫn và benchmark GPU/CPU ngay trên trình duyệt.

![Giao diện kéo thả 4 đỉnh ROI trên SpeedVision AI](docs/web_studio_roi.png)

![Bảng điều khiển thống kê vận tốc và video phủ nhãn](docs/web_dashboard_results.png)

---

## 4. Hướng dẫn cài đặt và chạy nhanh

### Cách 1: Chạy trực tiếp bằng Python (Khuyến nghị)

```bash
# 1. Tạo và kích hoạt môi trường ảo
python3 -m venv .venv
source .venv/bin/activate

# 2. Cài đặt thư viện (máy không có GPU rời có thể cài PyTorch bản CPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. Khởi động ứng dụng Web
uvicorn web.server:app --host 0.0.0.0 --port 8000
```

Mở trình duyệt và truy cập: **`http://localhost:8000`**

### Cách 2: Chạy bằng Docker Compose

```bash
docker compose up -d --build
```

Kiểm tra trạng thái dịch vụ tại `http://localhost:8000/health/ready`.

### Chạy kiểm thử tự động

```bash
pytest -q
```

### Chạy từng bước qua dòng lệnh (CLI)

```bash
# Bước 1: Phát hiện & theo dõi phương tiện, xuất tracks.csv
python -m src.detector_tracker input_video.mp4 runs/traffic/weights/best.pt outputs/tracks.csv --device cpu

# Bước 2: Chọn 4 điểm mốc mặt đường và lưu calibration.json
python -m src.calibrate frame.jpg outputs/calibration.json --meters 0 0 3.5 0 3.5 16 0 16

# Bước 3: Tính vận tốc và xuất video phủ nhãn + speeds.csv
python -m src.road_speed input_video.mp4 outputs/tracks.csv outputs/calibration.json outputs/
```

---

## 5. Cấu trúc thư mục chính

```text
tri-tue-nhan-tao-project/
├── runs/traffic/weights/best.pt   # Trọng số YOLO11n đã fine-tune (5,21 MB)
├── report_visdrone/               # Biểu đồ huấn luyện, kết quả validation & benchmark
├── configs/                       # Cấu hình vùng đo ROI mặc định
├── src/
│   ├── train.py                   # Chuẩn hóa VisDrone2019-DET và huấn luyện YOLO11n
│   ├── camera_io.py               # Đọc video kèm dấu thời gian gốc (PTS)
│   ├── detector_tracker.py        # Nhận diện YOLO11n + theo dõi ByteTrack
│   ├── calibrate.py               # Công cụ chọn 4 điểm mốc và tính Homography
│   ├── road_speed.py              # Chiếu tọa độ mét, cửa sổ trượt 0,5s & lọc trung vị
│   ├── overlay.py                 # Vẽ hộp bao, nhãn không chồng lấn & cảnh báo tốc độ
│   ├── analytics.py               # Tổng hợp KPI, phân bố tốc độ & bảng Track ID
│   └── evaluate_speed.py          # Tính MAE, RMSE, Bias với dữ liệu đối chứng thực địa
├── web/
│   ├── server.py                  # Backend FastAPI (REST API, xử lý nền, xuất H.264/CSV)
│   └── static/                    # Giao diện HTML5 Canvas kéo thả ROI & Dashboard
├── tests/
│   └── test_speed_math.py         # Kiểm thử đơn vị toán học & API
├── Dockerfile & docker-compose.yml
└── README.md
```

---

## 6. Thành viên thực hiện (Nhóm 4)

| STT | Họ và tên | MSSV | Lớp | Tỷ lệ đóng góp |
| :-: | :--- | :-: | :-: | :-: |
| 1 | Bùi Đoàn Anh Khoa | 106220178 | 22DT5 | **40%** |
| 2 | Lê Hữu Phước | 106220147 | 22DT4 | **33%** |
| 3 | Nguyễn Văn Quốc | 106220188 | 22DT5 | **27%** |
