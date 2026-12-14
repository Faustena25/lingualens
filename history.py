import sqlite3, json
from flask import Blueprint, jsonify

DB = "lingualens.db"
bp = Blueprint("history", __name__)

def db():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    return c

def init_history():
    with db() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS history(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            source_type TEXT,   -- youtube | csv | comment
            source TEXT,        -- URL / filename / comment text
            total INTEGER,
            summary TEXT,       -- JSON label counts
            results TEXT        -- JSON list of per-comment results
        )""")

def save_history(source_type, source, results):
    """results = list of dicts: {"text","label","confidence",...}"""
    counts = {}
    for r in results:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    with db() as c:
        c.execute(
            "INSERT INTO history(source_type,source,total,summary,results) VALUES(?,?,?,?,?)",
            (source_type, source, len(results),
             json.dumps(counts), json.dumps(results, ensure_ascii=False)))

@bp.get("/history")
def list_history():
    with db() as c:
        rows = c.execute(
            "SELECT id,created_at,source_type,source,total,summary "
            "FROM history ORDER BY id DESC").fetchall()
    return jsonify([dict(r) | {"summary": json.loads(r["summary"])} for r in rows])

@bp.get("/history/<int:hid>")
def get_history(hid):
    with db() as c:
        r = c.execute("SELECT * FROM history WHERE id=?", (hid,)).fetchone()
    if not r:
        return jsonify(error="not found"), 404
    return jsonify(dict(r) | {"summary": json.loads(r["summary"]),
                              "results": json.loads(r["results"])})

@bp.delete("/history/<int:hid>")
def delete_history(hid):
    with db() as c:
        c.execute("DELETE FROM history WHERE id=?", (hid,))
    return jsonify(ok=True)