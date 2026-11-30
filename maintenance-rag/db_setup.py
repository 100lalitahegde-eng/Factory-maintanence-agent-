"""SQLite storage for simulated telemetry and reviewed work-order drafts."""
import sqlite3
from contextlib import closing
from pathlib import Path

DB_PATH = Path(__file__).with_name("maintenance.sqlite3")


def init_db(path=DB_PATH):
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS sensor_readings (
            machine_id TEXT PRIMARY KEY, product_type TEXT NOT NULL,
            air_temp_k REAL NOT NULL, process_temp_k REAL NOT NULL,
            rpm INTEGER NOT NULL, torque_nm REAL NOT NULL, tool_wear_min INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS work_orders (
            id INTEGER PRIMARY KEY, machine_id TEXT NOT NULL REFERENCES sensor_readings(machine_id),
            action TEXT NOT NULL
        );
        """)
        conn.executemany("INSERT OR IGNORE INTO sensor_readings VALUES (?, ?, ?, ?, ?, ?, ?)", [
            ("CNC-01", "M", 298.0, 308.0, 1500, 40.0, 50),
            ("CNC-02", "L", 299.0, 310.0, 1320, 45.0, 120),
            ("CNC-03", "H", 300.0, 310.0, 1410, 56.2, 215),
        ])
