"""Uvicorn entry point for the prediction API.

Run with:
    python app.py
or:
    uvicorn app.main:app --reload
"""

from __future__ import annotations

import uvicorn

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
