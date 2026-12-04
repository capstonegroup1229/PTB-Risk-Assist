"""Patient history stored in a local SQLite database (one file in the user's app-data folder)."""
import json
import sqlite3
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS assessments (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at   TEXT NOT NULL,
    patient_id   TEXT NOT NULL,
    notes        TEXT,
    ga_sample    REAL,
    source       TEXT,
    risk_score   REAL NOT NULL,
    probability  REAL NOT NULL,
    high_risk    INTEGER NOT NULL,
    top_drivers  TEXT,
    values_json  TEXT NOT NULL
)"""

COLUMNS = ["id", "created_at", "patient_id", "notes", "ga_sample", "source", "risk_score", "probability",
           "high_risk", "top_drivers", "values_json"]


class HistoryStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(self.path)
        self.con.execute(SCHEMA)
        self.con.commit()

    def add(self, patient_id, values, risk_score, probability, high_risk, top_drivers="", notes="", ga_sample=None,
            source="manual"):
        cur = self.con.execute(
            "INSERT INTO assessments (created_at, patient_id, notes, ga_sample, source, risk_score, probability, high_risk,"
            " top_drivers, values_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), patient_id or "unnamed", notes, ga_sample, source,
             float(risk_score), float(probability), int(high_risk), top_drivers, json.dumps([float(v) for v in values])))
        self.con.commit()
        return cur.lastrowid

    def list(self, search=""):
        q = "SELECT * FROM assessments"
        args = ()
        if search:
            q += " WHERE patient_id LIKE ? OR notes LIKE ? OR top_drivers LIKE ?"
            args = (f"%{search}%",) * 3
        rows = self.con.execute(q + " ORDER BY id DESC", args).fetchall()
        return [dict(zip(COLUMNS, r)) for r in rows]

    def get(self, rec_id):
        r = self.con.execute("SELECT * FROM assessments WHERE id = ?", (rec_id,)).fetchone()
        if r is None:
            return None
        rec = dict(zip(COLUMNS, r))
        rec["values"] = json.loads(rec["values_json"])
        return rec

    def delete(self, rec_id):
        self.con.execute("DELETE FROM assessments WHERE id = ?", (rec_id,))
        self.con.commit()

    def count(self):
        return self.con.execute("SELECT COUNT(*) FROM assessments").fetchone()[0]
