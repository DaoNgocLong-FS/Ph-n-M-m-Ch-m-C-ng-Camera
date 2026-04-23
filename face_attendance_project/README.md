# Face Attendance MVP

Hệ thống chấm công nhận diện khuôn mặt bằng:
- MediaPipe / InsightFace để phát hiện và nhận diện
- FAISS để so khớp embedding
- SQLite để lưu nhân sự và lịch sử chấm công

## 1. Cài đặt

Tạo môi trường ảo và cài thư viện:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## 2. Đăng ký nhân sự

Chạy:

```bash
python enroll.py --emp-code NV001 --name "Nguyen Van A"
```

- Mở camera lên
- Đưa mặt vào khung hình
- Nhấn `SPACE` nhiều lần để lấy mẫu
- Đủ số mẫu thì chương trình tự lưu

## 3. Chạy chấm công

```bash
python app.py
```

Nếu dùng IP camera RTSP:

```bash
python app.py --camera "rtsp://user:pass@ip:554/stream"
```

## 4. Dữ liệu lưu ở đâu

- `attendance.db`: SQLite database
- Bảng `employees`: lưu nhân sự + embedding
- Bảng `attendance_logs`: lưu lịch sử chấm công

## 5. Lưu ý quan trọng

- `MATCH_THRESHOLD` trong `config.py` cần tinh chỉnh theo camera thật
- Nên thêm liveness detection để chống ảnh/video giả
- Nên dùng môi trường có ánh sáng ổn định để tăng độ chính xác
