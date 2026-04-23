# app.py
import argparse
from datetime import datetime, timedelta

import cv2

from config import CAMERA_SOURCE, COOLDOWN_SECONDS, FRAME_HEIGHT, FRAME_WIDTH
from db import get_all_employees, get_latest_log_time, init_db, log_attendance
from face_engine import FaceEngine


def parse_iso_time(s: str):
    return datetime.fromisoformat(s)


def can_log(emp_code: str) -> bool:
    latest = get_latest_log_time(emp_code)
    if not latest:
        return True
    last_time = parse_iso_time(latest)
    return datetime.now() - last_time >= timedelta(seconds=COOLDOWN_SECONDS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", default=str(CAMERA_SOURCE))
    parser.add_argument("--log-duplicate", action="store_true",
                        help="Cho phép ghi nhiều lần liên tiếp (không khuyến nghị)")
    args = parser.parse_args()

    init_db()
    engine = FaceEngine()
    employees = get_all_employees()
    engine.build_index(employees)

    cam_src = int(args.camera) if str(args.camera).isdigit() else args.camera
    cap = cv2.VideoCapture(cam_src)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print("Không mở được camera.")
        return

    print("Bắt đầu chấm công. Nhấn ESC để thoát.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Không đọc được frame.")
            break

        faces = engine.detect_faces(frame)

        for face in faces:
            emb = engine.get_embedding_from_face(face)
            if emb is None:
                continue

            match = engine.recognize(emb)
            if match is None:
                label = "Unknown"
                score = 0.0
            else:
                label = f"{match.emp_code} - {match.full_name}"
                score = match.score

                if args.log_duplicate or can_log(match.emp_code):
                    log_attendance(match.emp_code, match.full_name, score, "check_in")

            engine.draw_face(frame, face, label, score)

        cv2.putText(frame, "Press ESC to exit",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        cv2.imshow("Face Attendance", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
