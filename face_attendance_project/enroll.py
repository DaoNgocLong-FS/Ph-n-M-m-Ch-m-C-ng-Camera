# enroll.py
import argparse
import time

import cv2
import numpy as np

from config import CAMERA_SOURCE, FRAME_HEIGHT, FRAME_WIDTH
from db import init_db, save_employee
from face_engine import FaceEngine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--emp-code", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--camera", default=str(CAMERA_SOURCE))
    parser.add_argument("--samples", type=int, default=15)
    args = parser.parse_args()

    init_db()
    engine = FaceEngine()

    cam_src = int(args.camera) if str(args.camera).isdigit() else args.camera
    cap = cv2.VideoCapture(cam_src)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print("Không mở được camera.")
        return

    collected = []
    print("Nhấn SPACE để bắt mẫu, ESC để thoát.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Không đọc được frame.")
            break

        faces = engine.detect_faces(frame)
        for face in faces:
            x1, y1, x2, y2 = map(int, face.bbox)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        cv2.putText(frame, f"Collected: {len(collected)}/{args.samples}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        cv2.imshow("Enroll", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == 27:  # ESC
            break

        if key == 32:  # SPACE
            if len(faces) == 0:
                print("Không thấy mặt.")
                continue

            face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            emb = engine.get_embedding_from_face(face)
            if emb is None:
                print("Không lấy được embedding.")
                continue

            collected.append(emb.reshape(-1))
            print(f"Đã lấy mẫu {len(collected)}/{args.samples}")

            time.sleep(0.2)

            if len(collected) >= args.samples:
                avg_emb = np.mean(np.vstack(collected), axis=0).astype(np.float32)
                # normalize
                avg_emb = avg_emb.reshape(1, -1)
                avg_emb = avg_emb / (np.linalg.norm(avg_emb) + 1e-9)
                avg_emb = avg_emb.reshape(-1)

                save_employee(args.emp_code, args.name, avg_emb)
                print(f"Đã lưu nhân sự: {args.emp_code} - {args.name}")
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
