# db.py
import sqlite3
from datetime import datetime
from typing import List, Optional, Tuple

import numpy as np

from config import DB_PATH


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS employees (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        emp_code TEXT UNIQUE NOT NULL,
        full_name TEXT NOT NULL,
        embedding BLOB NOT NULL,
        created_at TEXT NOT NULL
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS attendance_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        emp_code TEXT NOT NULL,
        full_name TEXT NOT NULL,
        score REAL NOT NULL,
        event_type TEXT NOT NULL,
        captured_at TEXT NOT NULL
    )
    """)

    conn.commit()
    conn.close()


def save_employee(emp_code: str, full_name: str, embedding: np.ndarray):
    conn = get_conn()
    cur = conn.cursor()
    emb = embedding.astype(np.float32).tobytes()
    cur.execute("""
        INSERT OR REPLACE INTO employees(emp_code, full_name, embedding, created_at)
        VALUES (?, ?, ?, ?)
    """, (emp_code, full_name, emb, datetime.now().isoformat(timespec="seconds")))
    conn.commit()
    conn.close()


def get_all_employees() -> List[Tuple[str, str, np.ndarray]]:
    conn = get_conn()
    cur = conn.cursor()
    rows = cur.execute("""
        SELECT emp_code, full_name, embedding
        FROM employees
        ORDER BY id ASC
    """).fetchall()
    conn.close()

    result = []
    for row in rows:
        emb = np.frombuffer(row["embedding"], dtype=np.float32)
        result.append((row["emp_code"], row["full_name"], emb))
    return result


def log_attendance(emp_code: str, full_name: str, score: float, event_type: str = "check_in"):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO attendance_logs(emp_code, full_name, score, event_type, captured_at)
        VALUES (?, ?, ?, ?, ?)
    """, (emp_code, full_name, float(score), event_type, datetime.now().isoformat(timespec="seconds")))
    conn.commit()
    conn.close()


def get_latest_log_time(emp_code: str) -> Optional[str]:
    conn = get_conn()
    cur = conn.cursor()
    row = cur.execute("""
        SELECT captured_at
        FROM attendance_logs
        WHERE emp_code = ?
        ORDER BY id DESC
        LIMIT 1
    """, (emp_code,)).fetchone()
    conn.close()
    return row["captured_at"] if row else None
