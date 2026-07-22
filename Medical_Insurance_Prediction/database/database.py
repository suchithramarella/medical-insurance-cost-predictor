"""
database/database.py
---------------------
MySQL access layer for the Medical Insurance Prediction System.

Wraps all SQL in an InsuranceDatabase class so app.py never writes raw
SQL directly (separation of concerns, easier to unit test / swap DBs later).

Requires a running MySQL server. Configure credentials via environment
variables (recommended) or by editing DEFAULT_CONFIG below:

    export DB_HOST=localhost
    export DB_USER=root
    export DB_PASSWORD=yourpassword
    export DB_NAME=insurance_prediction
"""

import os
from datetime import datetime

import mysql.connector
from mysql.connector import Error

DEFAULT_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "user": os.getenv("DB_USER", "root"),
    "password": os.getenv("DB_PASSWORD", ""),
    "database": os.getenv("DB_NAME", "insurance_prediction"),
}

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS prediction_history (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(100),
    age INT NOT NULL,
    gender VARCHAR(10) NOT NULL,
    bmi FLOAT NOT NULL,
    children INT NOT NULL,
    smoker VARCHAR(5) NOT NULL,
    region VARCHAR(20) NOT NULL,
    predicted_cost FLOAT NOT NULL,
    prediction_date DATETIME NOT NULL
)
"""


class InsuranceDatabase:
    """Handles all MySQL operations for prediction_history."""

    def __init__(self, config: dict = None):
        self.config = config or DEFAULT_CONFIG
        self._ensure_database_and_table()

    def _connect(self, include_db: bool = True):
        cfg = dict(self.config)
        if not include_db:
            cfg.pop("database", None)
        return mysql.connector.connect(**cfg)

    def _ensure_database_and_table(self):
        """Creates the database (if missing) and the prediction_history table."""
        try:
            conn = self._connect(include_db=False)
            cursor = conn.cursor()
            cursor.execute(f"CREATE DATABASE IF NOT EXISTS {self.config['database']}")
            cursor.close()
            conn.close()

            conn = self._connect(include_db=True)
            cursor = conn.cursor()
            cursor.execute(CREATE_TABLE_SQL)
            conn.commit()
            cursor.close()
            conn.close()
        except Error as e:
            raise ConnectionError(
                f"Could not connect to / initialize MySQL: {e}\n"
                f"Check that MySQL is running and credentials are correct."
            )

    def insert_prediction(self, name, age, gender, bmi, children, smoker, region, predicted_cost) -> int:
        """Stores a new prediction record. Returns the new row's id."""
        conn = self._connect()
        cursor = conn.cursor()
        query = """
            INSERT INTO prediction_history
            (name, age, gender, bmi, children, smoker, region, predicted_cost, prediction_date)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        values = (name, age, gender, bmi, children, smoker, region, predicted_cost, datetime.now())
        cursor.execute(query, values)
        conn.commit()
        new_id = cursor.lastrowid
        cursor.close()
        conn.close()
        return new_id

    def fetch_all(self, search_term: str = None) -> list:
        """Returns all prediction records, optionally filtered by name (LIKE search)."""
        conn = self._connect()
        cursor = conn.cursor(dictionary=True)
        if search_term:
            cursor.execute(
                "SELECT * FROM prediction_history WHERE name LIKE %s ORDER BY prediction_date DESC",
                (f"%{search_term}%",),
            )
        else:
            cursor.execute("SELECT * FROM prediction_history ORDER BY prediction_date DESC")
        rows = cursor.fetchall()
        cursor.close()
        conn.close()
        return rows

    def delete_record(self, record_id: int) -> bool:
        """Deletes a single prediction record by id. Returns True if a row was removed."""
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM prediction_history WHERE id = %s", (record_id,))
        conn.commit()
        affected = cursor.rowcount
        cursor.close()
        conn.close()
        return affected > 0
