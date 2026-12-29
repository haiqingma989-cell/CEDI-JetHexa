#!/usr/bin/env bash
# Create isolated Gazebo instances for one training or evaluation command.
set -euo pipefail
project="$(cd "$(dirname "$0")" && pwd)"
cache="$project/.build"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export IGN_LOG_PATH="$cache/ign-logs" XDG_CACHE_HOME="$cache/xdg-cache" TMPDIR="$cache/tmp"
mkdir -p "$TMPDIR" "$IGN_LOG_PATH" "$XDG_CACHE_HOME"
if [[ ! -f "$cache/fault_lab.sdf" || ! -f "$cache/build/libjethexa_fault_backend.so" || ! -f "$cache/jethexa.urdf" ]]; then
  echo "Build the simulation assets with build.sh first." >&2
  exit 1
fi

if [[ $# -eq 0 ]]; then
  echo "Usage: bash run.sh train|evaluate [arguments]" >&2
  exit 2
fi
ports="${GAZEBO_TRAIN_PORTS:-9910,9911,9912}"
IFS=, read -r -a port_list <<< "$ports"
scratch="$(mktemp -d "$cache/tmp/rl-worlds-XXXXXXXX")"
workers=()
stop_worlds() {
  for worker in "${workers[@]}"; do
    if kill -0 -- "-$worker" 2>/dev/null; then kill -TERM -- "-$worker" 2>/dev/null || true; fi
  done
  wait || true
}
trap stop_worlds EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
python3 -B "$project/straight/lane.py" "$cache/fault_lab.sdf" "$scratch/straight.sdf"
source_world="$scratch/straight.sdf"
for port in "${port_list[@]}"; do
  [[ "$port" =~ ^[1-9][0-9]{3,4}$ ]] && ((port <= 65535)) || { echo "Invalid port $port" >&2; exit 2; }
  if ss -H -lun "sport = :$port" | grep -q .; then
    echo "UDP $port is already in use. Select free GAZEBO_TRAIN_PORTS." >&2
    exit 1
  fi
  python3 -B - "$source_world" "$scratch/$port.sdf" "$port" <<'PY'
import sys
import xml.etree.ElementTree as ET
source, output, port = sys.argv[1:]
tree = ET.parse(source)
node = tree.find('.//plugin[@name="FaultSystem"]/port')
if node is None:
    raise ValueError("FaultSystem port missing from world")
node.text = port
tree.write(output, encoding="utf-8")
PY
  IGN_PARTITION="cedi_rl_${port}_$$" setsid ign gazebo -s -r -v 2 "$scratch/$port.sdf" > "$scratch/$port.log" 2>&1 &
  workers+=("$!")
done
for port in "${port_list[@]}"; do
  for _ in {1..80}; do
    if grep -q "FAULT_BACKEND_READY port=$port " "$scratch/$port.log"; then break; fi
    sleep .25
  done
  if ! grep -q "FAULT_BACKEND_READY port=$port " "$scratch/$port.log"; then
    cat "$scratch/$port.log" >&2
    exit 1
  fi
done
cd "$project"
python3 -B straight/curriculum_rl/train.py "$@" --ports "$ports" --urdf "$cache/jethexa.urdf" \
    --calibration weights/calibration.json --base-policy weights/policy.json --output .build/run \
    --seed 1203 --duration 20 --updates-per-stage 4 --episodes-per-update 6 --eval-levels 80,70,60,50,40,30,20
