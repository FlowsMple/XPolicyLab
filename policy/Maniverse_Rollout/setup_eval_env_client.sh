#!/bin/bash
set -euo pipefail

bench_name=${1}
task_name=${2}
ckpt_name=${3}
env_cfg_type=${4}
action_type=${5}
seed=${6}
env_gpu_id=${7}
eval_env_conda_env=${8}
additional_info=${9}
policy_server_port=${10}
policy_server_ip=${11:-"localhost"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"

# Resolve BENCH_ROOT (wedojo checkout):
# 1. Explicit BENCH_ROOT / WEDOJO_ROOT env var
# 2. wedojo_link.json written by wedojo/scripts/adapt_xpolicylab.sh
# 3. Legacy parent-of-XPolicyLab fallback
if [[ -n "${BENCH_ROOT:-}" ]]; then
    BENCH_ROOT="$(cd "${BENCH_ROOT}" && pwd)"
elif [[ -n "${WEDOJO_ROOT:-}" ]]; then
    BENCH_ROOT="$(cd "${WEDOJO_ROOT}" && pwd)"
elif [[ -f "${SCRIPT_DIR}/wedojo_link.json" ]]; then
    BENCH_ROOT="$(python3 -c 'import json, sys; d=json.load(open(sys.argv[1])); print(d.get("wedojo_root",""))' "${SCRIPT_DIR}/wedojo_link.json" 2>/dev/null || true)"
fi
if [[ -z "${BENCH_ROOT:-}" ]]; then
    BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
fi

XPL_PARENT="$(dirname "${XPL_ROOT}")"
export PYTHONPATH="${XPL_PARENT}:${XPL_ROOT}:${BENCH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"

echo "[CLIENT] policy=${policy_name}, task=${task_name}, server=${policy_server_ip}:${policy_server_port}"

bash "${UTILS_DIR}/setup_env_client.sh" \
    "${UTILS_DIR}" \
    "${yaml_file}" \
    "${eval_env_conda_env}" \
    "${policy_server_port}" \
    "${bench_name}" \
    "${task_name}" \
    "${env_cfg_type}" \
    "${policy_name}" \
    "${additional_info}" \
    "${BENCH_ROOT}" \
    "${seed}" \
    "${env_gpu_id}" \
    "${policy_server_ip}"
