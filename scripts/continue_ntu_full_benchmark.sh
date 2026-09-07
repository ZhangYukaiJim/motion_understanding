#!/usr/bin/env bash

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output_root="${OUTPUT_ROOT:-/data/yzhanghe/ntu_rgbd_60_full_benchmark}"
run_dir="${RUN_DIR:-${output_root}/logs/gpu1-$(date +%Y%m%d-%H%M%S)}"
config_path="${CONFIG_PATH:-configs/eval/ntu_rgbd_full_benchmark.yaml}"
prepare_shards="${PREPARE_SHARDS:-4}"
inference_shards=1
base_url="http://127.0.0.1:11434"
status_path="${output_root}/logs/pipeline.status"

# CUDA uses logical device 0 after masking; EGL keeps its physical device index.
export CUDA_VISIBLE_DEVICES=1
export EGL_DEVICE_ID=1
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
mkdir -p "${run_dir}"
cd "${repo_root}"
exec 9>"${output_root}/logs/pipeline.lock"
flock -n 9 || { printf 'Another NTU pipeline owns the lock\n' >&2; exit 1; }

runner=(uv run --extra preprocessing python data_preprocessing/scripts/run_ntu_rgbd_demo.py
  --config "${config_path}")
children=()
cleanup() {
  for pid in "${children[@]}"; do
    pkill -TERM -P "${pid}" 2>/dev/null || true
    kill -TERM "${pid}" 2>/dev/null || true
  done
}
trap cleanup EXIT
trap 'printf "pipeline_failed; logs=%s\n" "${run_dir}" > "${status_path}"' ERR

wait_stage() {
  local stage="$1"
  local count="$2"
  local running code
  while true; do
    running=false
    for pid in "${children[@]}"; do
      if kill -0 "${pid}" 2>/dev/null; then running=true; fi
    done
    if [[ "${running}" == false ]]; then break; fi
    if [[ "${stage}" == prepare ]]; then
      printf 'preparing remaining MHR meshes on GPU 1; inference order=mesh_only,draction; logs=%s\n' \
        "${run_dir}" > "${status_path}"
    else
      "${runner[@]}" --stage benchmark > "${run_dir}/progress.log" 2>&1
      printf 'inferring %s on GPU 1; current metrics: benchmark/summary.json; logs=%s\n' \
        "${phase}" "${run_dir}" > "${status_path}"
    fi
    sleep 60
  done
  for pid in "${children[@]}"; do wait "${pid}" || true; done
  children=()
  for ((i=0; i<count; i++)); do
    code=$(<"${run_dir}/${stage}-${i}.exit")
    if [[ "${code}" != 0 ]]; then
      printf '%s_failed shard=%s code=%s; logs=%s\n' "${stage}" "${i}" "${code}" \
        "${run_dir}" > "${status_path}"
      exit 1
    fi
  done
}

run_root="${run_dir}"
run_dir="${run_root}/prepare"
mkdir -p "${run_dir}"
# MHR preparation already samples via DrAction, so keep both outputs in one pass.
# Unload the VLM before allocating the MHR workers on the same physical GPU.
curl --fail --silent --show-error "${base_url}/api/generate" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8:27b","keep_alive":0}' > "${run_dir}/unload.json"
for ((i=0; i<prepare_shards; i++)); do
  (
    code=0
    "${runner[@]}" --stage prepare \
      --shard-count "${prepare_shards}" --shard-index "${i}" \
      --mesh-device cuda:0 --draction-device cuda:0 > "${run_dir}/prepare-${i}.log" 2>&1 || code=$?
    printf '%s\n' "${code}" > "${run_dir}/prepare-${i}.exit"
  ) &
  children+=("$!")
done
wait_stage prepare "${prepare_shards}"

printf 'merging mesh_only + draction prepare shards\n' > "${status_path}"
"${runner[@]}" --stage merge-prepare > "${run_dir}/merge.log" 2>&1
"${runner[@]}" --stage report --allow-partial > "${run_dir}/initial-report.log" 2>&1
uv run python -m http.server 3012 --bind 127.0.0.1 --directory "${output_root}" \
  > "${run_root}/server.log" 2>&1 9>&- &
server_pid=$!
sleep 2
kill -0 "${server_pid}"

for phase in mesh_only draction; do
  run_dir="${run_root}/${phase}"
  mkdir -p "${run_dir}"
  for ((i=0; i<inference_shards; i++)); do
    (
      code=0
      "${runner[@]}" --stage infer --condition "${phase}" \
        --shard-count "${inference_shards}" --shard-index "${i}" \
        --ollama-base-url "${base_url}" > "${run_dir}/infer-${i}.log" 2>&1 || code=$?
      printf '%s\n' "${code}" > "${run_dir}/infer-${i}.exit"
    ) &
    children+=("$!")
  done
  wait_stage infer "${inference_shards}"
  # The combined report remains partial until the second condition finishes.
  "${runner[@]}" --stage report --allow-partial > "${run_dir}/report.log" 2>&1
  cp -a "${output_root}/benchmark" "${run_dir}/completed-benchmark"
  cp "${output_root}/manifest.json" "${run_dir}/completed-manifest.json"
done

printf 'generating final mesh_only + draction report\n' > "${status_path}"
"${runner[@]}" --stage report > "${run_dir}/report.log" 2>&1
curl --fail --silent --show-error "${base_url}/api/generate" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8:27b","keep_alive":0}' > "${run_dir}/unload.json"
printf 'complete: mesh_only + draction; GPU 1 only; report port 3012; logs=%s\n' \
  "${run_dir}" > "${status_path}"
wait "${server_pid}"
