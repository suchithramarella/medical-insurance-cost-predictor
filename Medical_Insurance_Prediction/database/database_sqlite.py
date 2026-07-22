"""
database/database_sqlite.py
----------------------------
SQLite version of the database layer - a drop-in replacement for
database.py when you don't want to install/configure a MySQL server.

Same class name and same method signatures as database.py, so app.py
can import either one without changing any other code.

No setup required: the .db file is created automatically on first run
in the project's database/ folder.
"""

import os
import sqlite3
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "insurance_history.db")

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS prediction_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    age INTEGER NOT NULL,
    gender TEXT NOT NULL,
    bmi REAL NOT NULL,
    children INTEGER NOT NULL,
    smoker TEXT NOT NULL,
    region TEXT NOT NULL,
    predicted_cost REAL NOT NULL,
    prediction_date TEXT NOT NULL
)
"""


class InsuranceDatabase:
    """Same interface as the MySQL InsuranceDatabase, backed by SQLite."""

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._ensure_table()

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_table(self):
        conn = self._connect()
        conn.execute(CREATE_TABLE_SQL)
        conn.commit()
        conn.close()

    def insert_prediction(self, name, age, gender, bmi, children, smoker, region, predicted_cost) -> int:
        conn = self._connect()
        cursor = conn.execute(
            """
            INSERT INTO prediction_history
            (name, age, gender, bmi, children, smoker, region, predicted_cost, prediction_date)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (name, age, gender, bmi, children, smoker, region, predicted_cost, datetime.now().isoformat(sep=" ", timespec="seconds")),
        )
        conn.commit()
        new_id = cursor.lastrowid
        conn.close()
        return new_id

    def fetch_all(self, search_term: str = None) -> list:
        conn = self._connect()
        if search_term:
            rows = conn.execute(
                "SELECT * FROM prediction_history WHERE name LIKE ? ORDER BY prediction_date DESC",
                (f"%{search_term}%",),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM prediction_history ORDER BY prediction_date DESC"
            ).fetchall()
        conn.close()
        return [dict(row) for row in rows]

    def delete_record(self, record_id: int) -> bool:
        conn = self._connect()
        cursor = conn.execute("DELETE FROM prediction_history WHERE id = ?", (record_id,))
        conn.commit()
        affected = cursor.rowcount
        conn.close()
        return affected > 0


if __name__ == "__main__":
    # Quick smoke test
    db = InsuranceDatabase()
    new_id = db.insert_prediction("Test User", 30, "male", 25.5, 1, "no", "southeast", 5000.00)
    print(f"Inserted record id={new_id}")
    print(db.fetch_all())
