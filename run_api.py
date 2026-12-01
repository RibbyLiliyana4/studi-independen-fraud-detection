"""Launcher FastAPI lokal (127.0.0.1:8000) dengan ssl_stub."""

import ssl_stub  # noqa: F401 - injeksi dummy ssl sebelum uvicorn diimpor
import uvicorn


if __name__ == "__main__":
    uvicorn.run("api.main:app", host="127.0.0.1", port=8000)
