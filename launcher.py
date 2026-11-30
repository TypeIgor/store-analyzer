# -*- coding: utf-8 -*-
import sys
import os
from streamlit.web import cli as stcli


def main():
    # locate app.py next to the executable
    if getattr(sys, "frozen", False):
        base = sys._MEIPASS
    else:
        base = os.path.dirname(os.path.abspath(__file__))

    # Streamlit looks for .streamlit/config.toml (theme) in the current folder
    os.chdir(base)
    app_path = os.path.join(base, "app.py")
    sys.argv = [
        "streamlit", "run", app_path,
        "--server.headless=true",
        "--server.port=8501",
        "--browser.gatherUsageStats=false",
    ]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
