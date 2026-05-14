#!/usr/bin/env python
"""
Wrapper script to run Streamlit with proper path handling
This avoids conflicts between local 'validators' module and pip 'validators' package
"""

import sys
import subprocess
from pathlib import Path
import socket

# Get the project root directory
project_root = Path(__file__).parent.absolute()


def find_available_port(start_port=8501, attempts=20):
    for port in range(start_port, start_port + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError(f"No available port found from {start_port} to {start_port + attempts - 1}")

# Run streamlit from the parent directory to avoid import conflicts
if __name__ == "__main__":
    import os
    os.chdir(project_root)
    port = find_available_port()
    
    # Run streamlit
    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        str(project_root / "frontend" / "streamlit_app.py"),
        "--server.port", str(port),
        "--logger.level=warning"
    ])
