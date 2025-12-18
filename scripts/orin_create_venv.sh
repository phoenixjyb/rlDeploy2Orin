#!/usr/bin/env bash
set -euo pipefail

# Create a venv suitable for ROS2+Python nodes on Jetson Orin.
#
# Notes:
# - We use --system-site-packages so the venv can import ROS2 Python packages
#   (rclpy, message packages) from /opt/ros/humble.
# - Install deps via pip inside the venv.
#
# Usage:
#   cd rlDeploy2Orin
#   ./scripts/orin_create_venv.sh

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"

if [[ ! -d "${VENV_DIR}" ]]; then
  "${PYTHON_BIN}" -m venv --system-site-packages "${VENV_DIR}"
fi

"${VENV_DIR}/bin/python" -m pip install --upgrade pip setuptools wheel

# Core deps (ROS2 comes from system packages)
"${VENV_DIR}/bin/pip" install -r requirements.txt

echo "OK: venv ready at ${VENV_DIR}"
echo "Next: source /opt/ros/humble/setup.bash && ${VENV_DIR}/bin/python ros2_nodes/recomo_rl_policy_node.py"

