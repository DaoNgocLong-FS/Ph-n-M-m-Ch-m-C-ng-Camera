# config.py
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "attendance.db"

# Camera
CAMERA_SOURCE = 0  # đổi thành RTSP url nếu dùng IP Camera
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Face recognition
EMBEDDING_DIM = 512
MATCH_THRESHOLD = 0.45   # cần calibrate theo dữ liệu thật
MIN_FACE_SIZE = 80       # bỏ qua mặt quá nhỏ

# Attendance rules
COOLDOWN_SECONDS = 60    # tránh ghi nhiều lần liên tiếp
