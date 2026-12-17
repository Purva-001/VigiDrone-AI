"""Initialize the VigiDrone AI SQLite database.

Usage (from the VigiDrone-AI folder):

    python -m database
"""

from __future__ import annotations

import logging

from database.db import connection_scope, initialize_database, table_names

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    db_file = initialize_database()
    with connection_scope(db_path=db_file) as conn:
        names = table_names(conn)
    print(f"VigiDrone AI database ready: {db_file}")
    print("Tables:", ", ".join(names))
