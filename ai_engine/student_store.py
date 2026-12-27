
import sqlite3
import json
import numpy as np

from pathlib import Path
from contextlib import closing


DB_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "students.db"
)


def initialize_database():

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(DB_PATH)) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS students (
                roll_number TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                embeddings TEXT NOT NULL
            )
        """)

        conn.commit()


def register_student(roll_number, name, embeddings):

    initialize_database()

    embedding_data = json.dumps([
        embedding.tolist()
        for embedding in embeddings
    ])

    with closing(sqlite3.connect(DB_PATH)) as conn:

        conn.execute("""
            INSERT INTO students
            (roll_number, name, embeddings)
            VALUES (?, ?, ?)
        """, (roll_number, name, embedding_data))

        conn.commit()


def load_students():

    initialize_database()

    with closing(sqlite3.connect(DB_PATH)) as conn:

        rows = conn.execute("""
            SELECT roll_number, name, embeddings
            FROM students
        """).fetchall()

    students = []

    for roll_number, name, embeddings in rows:

        students.append({
            "roll_number": roll_number,
            "name": name,
            "embeddings": [
                np.array(e, dtype=np.float32)
                for e in json.loads(embeddings)
            ]
        })

    return students
