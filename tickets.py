"""Consent-based SQLite handoff for the demonstration."""
import json
import os
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

from runtime import hosted, storage_dir


STATUSES = ("Pending review", "Under review", "Additional information required", "Verified", "Resolved")


def enabled():
    return os.getenv("PARTLENS_ENABLE_TICKETS") == "1"


def database():
    directory = storage_dir()
    if hosted() and not (os.getenv("PARTLENS_DATA_DIR") or os.getenv("RAILWAY_VOLUME_MOUNT_PATH")):
        raise OSError("Persistent storage is required for hosted tickets.")
    directory.mkdir(parents=True, exist_ok=True)
    return directory / "tickets.sqlite3"


def connect(path):
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("""
        CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY, request_id TEXT UNIQUE NOT NULL, created_at TEXT NOT NULL,
            name TEXT NOT NULL, email TEXT NOT NULL, details TEXT NOT NULL,
            consent INTEGER NOT NULL, photo_consent INTEGER NOT NULL, photo BLOB,
            status TEXT NOT NULL, staff_notes TEXT NOT NULL DEFAULT ''
        )
    """)
    return connection


def save_ticket(path, *, request_id, name, email, details, consent, photo_consent=False, photo=None):
    name, email = name.strip(), email.strip()
    if not consent:
        raise ValueError("Please confirm that you want to share the enquiry with a specialist.")
    if not 1 <= len(name) <= 100 or not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email) or len(email) > 254:
        raise ValueError("Enter a name and a valid email address.")
    with closing(connect(path)) as db, db:
        db.execute("""
            INSERT INTO tickets (request_id, created_at, name, email, details, consent, photo_consent, photo, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(request_id) DO NOTHING
        """, (request_id, datetime.now(timezone.utc).isoformat(), name, email,
              json.dumps(details, ensure_ascii=False), True, photo_consent,
              photo if photo_consent else None, STATUSES[0]))
        ticket_id = db.execute("SELECT id FROM tickets WHERE request_id=?", (request_id,)).fetchone()["id"]
    return f"PL-{ticket_id:04d}"


def list_tickets(path, status=None):
    with closing(connect(path)) as db:
        query = "SELECT id, created_at, status FROM tickets"
        return [dict(row) for row in db.execute(
            query + (" WHERE status=? " if status else " ") + "ORDER BY id DESC", (status,) if status else ()
        )]


def load_ticket(path, ticket_id):
    with closing(connect(path)) as db:
        return dict(db.execute("SELECT * FROM tickets WHERE id=?", (ticket_id,)).fetchone())


def update_ticket(path, ticket_id, status, notes):
    if status not in STATUSES:
        raise ValueError("Invalid ticket status.")
    with closing(connect(path)) as db, db:
        db.execute("UPDATE tickets SET status=?, staff_notes=? WHERE id=?", (status, notes, ticket_id))
