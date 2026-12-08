"""
Database_Module.py
โมดูลจัดการฐานข้อมูลและบันทึกประวัติ

จัดการการเชื่อมต่อกับฐานข้อมูล (SQLite) เพื่อบันทึกประวัติเหตุการณ์
(Event Logs) และข้อมูลการตั้งค่าระบบ พร้อมส่งออกรายงานผ่านไลบรารี Pandas
(รหัสเหตุการณ์, วันเวลา, ชื่อตำแหน่งกล้อง, Confidence Score, Snapshot Path
ตามที่ระบุไว้ในหัวข้อ 4.6.3 ของรายงาน)
"""
import logging
import os
import sqlite3

import pandas as pd

logger = logging.getLogger("EFD.Database")

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    camera_name TEXT NOT NULL,
    confidence REAL,
    bbar REAL,
    velocity REAL,
    snapshot_path TEXT,
    status TEXT DEFAULT 'ยังไม่ได้รับการช่วยเหลือ'
);
"""


class DatabaseConnectionError(RuntimeError):
    """Database Connection Error (per section 5.4.2 / 6.4 error catalogue)."""


class DatabaseModule:
    def __init__(self, db_path="./data/events.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        try:
            self.conn = sqlite3.connect(db_path, check_same_thread=False)
            self.conn.execute(SCHEMA)
            self.conn.commit()
        except sqlite3.Error as e:
            raise DatabaseConnectionError(
                f"[CRITICAL] Database Connection Error: could not open/initialize '{db_path}': {e}"
            ) from e
        logger.info(f"Database ready at {db_path}")

    def log_event(self, event):
        """event: a Decision_Alert_Module.FallEvent."""
        try:
            self.conn.execute(
                "INSERT INTO events (timestamp, camera_name, confidence, bbar, velocity, snapshot_path, status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (event.timestamp, event.camera_name, event.confidence, event.bbar,
                 event.velocity, event.snapshot_path, event.status),
            )
            self.conn.commit()
        except sqlite3.Error as e:
            logger.error(f"Database Connection Error while logging event: {e}")

    def update_status(self, event_id, status):
        self.conn.execute("UPDATE events SET status = ? WHERE event_id = ?", (status, event_id))
        self.conn.commit()

    def fetch_all(self):
        return pd.read_sql_query("SELECT * FROM events ORDER BY event_id DESC", self.conn)

    def export_csv(self, path="./reports/incident_log.csv"):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        df = self.fetch_all()
        df.to_csv(path, index=False, encoding="utf-8-sig")
        logger.info(f"Exported {len(df)} events to {path}")
        return path

    def close(self):
        self.conn.close()
