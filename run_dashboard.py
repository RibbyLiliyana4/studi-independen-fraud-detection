"""Launcher Streamlit lokal (localhost:8501) dengan ssl_stub."""

import sys
import ssl_stub  # noqa: F401 - injeksi dummy ssl sebelum streamlit diimpor
from streamlit.web import cli as stcli


if __name__ == "__main__":
    sys.argv = [
        "streamlit",
        "run",
        "dashboard/app.py",
        "--server.port=8501",
        "--browser.gatherUsageStats=false",
    ]
    sys.exit(stcli.main())
