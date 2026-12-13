#!/usr/bin/env bash
# Checks that an openpi folder can be used by the analyzer:  bash scripts/check_openpi.sh ~/openpi
set -uo pipefail
OP="${1:?usage: bash scripts/check_openpi.sh <openpi folder>}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-$OP/.venv/bin/python}"
echo "openpi : $OP"; echo "python : $PY"
[ -d "$OP/src/openpi" ] || { echo "FAIL: $OP/src/openpi 가 없습니다"; exit 1; }
[ -x "$PY" ] || { echo "FAIL: $PY 가 없습니다 (openpi 폴더에서 uv sync 를 했는지 확인)"; exit 1; }
cd "$OP" && unset PYTHONPATH PYTHONHOME && JAX_PLATFORMS=cpu "$PY" "$HERE/pi05_analyzer/workers/info.py" | sed 's/^JSON //' | "$PY" -c '
import json,sys; d=json.load(sys.stdin); c=d["configs"]
n=sum(x["pi05"] for x in c); print("OK: config", len(c), "개, pi0.5", n, "개")' || { echo "FAIL: openpi import 실패"; exit 1; }
"$PY" -c "import jax; print('jax', jax.__version__, jax.devices())" 2>/dev/null | tail -1
