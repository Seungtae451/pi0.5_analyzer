#!/usr/bin/env bash
# Start Pi0.5 Analyzer on http://127.0.0.1:7880/ (extra args pass through, e.g. --port 7881 --no-browser).
# The GUI itself needs only Python 3.8+ (standard library). Analysis runs with your openpi virtualenv.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH PYTHONHOME   # ROS / conda would leak foreign packages
PY="${PYTHON:-python3}"
exec "$PY" -m pi05_analyzer.app "$@"
