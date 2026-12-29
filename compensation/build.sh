#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${JETHEXA_DESCRIPTION:?Set JETHEXA_DESCRIPTION to the vendor jethexa_description folder}"
: "${RF2O_SNAPSHOT:?Set RF2O_SNAPSHOT to the matching RF2O source folder}"
test -f "$JETHEXA_DESCRIPTION/urdf/JetHexa.urdf"
test -f "$RF2O_SNAPSHOT/rf2o.CLaserOdometry2DNode.cpp"
mkdir -p .build/tmp
export TMPDIR="$PWD/.build/tmp"
cmake -S backend -B .build/build -DCMAKE_BUILD_TYPE=Release
cmake --build .build/build -j 4
cmake -S validation/rf2o -B .build/tmp/build_rf2o -DCMAKE_BUILD_TYPE=Release -DRF2O_SNAPSHOT="$(realpath "$RF2O_SNAPSHOT")"
cmake --build .build/tmp/build_rf2o -j 2
g++ -O2 validation/madgwick_replay.cc -I/opt/ros/humble/include -L/opt/ros/humble/lib -Wl,-rpath,/opt/ros/humble/lib -limu_filter_madgwick -o .build/tmp/imu_filter_replay
python3 -B backend/prepare_world.py --vendor "$(realpath "$JETHEXA_DESCRIPTION")"
