# face_engine.py
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import faiss
import numpy as np
from insightface.app import FaceAnalysis

from config import EMBEDDING_DIM, MATCH_THRESHOLD


@dataclass
class MatchResult:
    emp_code: str
    full_name: str
    score: float
    index: int


class FaceEngine:
    def __init__(self):
        # InsightFace will do detection + alignment + recognition support
        self.app = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"]
        )
        self.app.prepare(ctx_id=0, det_size=(640, 640))

        self.index = faiss.IndexFlatIP(EMBEDDING_DIM)  # cosine on normalized vectors
        self.meta: List[Tuple[str, str]] = []  # (emp_code, full_name)

    @staticmethod
    def _normalize(vec: np.ndarray) -> np.ndarray:
        vec = vec.astype(np.float32).reshape(1, -1)
        faiss.normalize_L2(vec)
        return vec

    def build_index(self, employees: List[Tuple[str, str, np.ndarray]]):
        self.index.reset()
        self.meta = []

        if not employees:
            return

        embeddings = []
        for emp_code, full_name, emb in employees:
            if emb.shape[0] != EMBEDDING_DIM:
                continue
            embeddings.append(emb.astype(np.float32))
            self.meta.append((emp_code, full_name))

        if not embeddings:
            return

        mat = np.vstack(embeddings).astype(np.float32)
        faiss.normalize_L2(mat)
        self.index.add(mat)

    def detect_faces(self, frame_bgr: np.ndarray):
        return self.app.get(frame_bgr)

    def get_embedding_from_face(self, face) -> Optional[np.ndarray]:
        emb = getattr(face, "normed_embedding", None)
        if emb is None:
            emb = getattr(face, "embedding", None)
        if emb is None:
            return None

        emb = np.asarray(emb, dtype=np.float32)
        if emb.shape[0] != EMBEDDING_DIM:
            return None
        return self._normalize(emb)

    def recognize(self, embedding: np.ndarray) -> Optional[MatchResult]:
        if self.index.ntotal == 0:
            return None

        D, I = self.index.search(embedding.astype(np.float32), 1)
        score = float(D[0][0])
        idx = int(I[0][0])

        if idx < 0 or score < MATCH_THRESHOLD:
            return None

        emp_code, full_name = self.meta[idx]
        return MatchResult(emp_code=emp_code, full_name=full_name, score=score, index=idx)

    @staticmethod
    def draw_face(frame: np.ndarray, face, label: str, score: float):
        x1, y1, x2, y2 = map(int, face.bbox)
        color = (0, 255, 0) if score >= MATCH_THRESHOLD else (0, 0, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{label} ({score:.2f})"
        cv2.putText(frame, text, (x1, max(30, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
