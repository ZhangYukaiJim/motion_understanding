#!/usr/bin/env bash

set -u

repo_root="${REPO_ROOT:-/home/yzhanghe/motion_understanding}"
output_root="${OUTPUT_ROOT:-/data/yzhanghe/ntu_rgbd_60_full_benchmark}"
run_dir="${RUN_DIR:-${output_root}/logs/run-20260906-official-valid}"
status_path="${output_root}/logs/pipeline.status"
config_path="${CONFIG_PATH:-configs/eval/ntu_rgbd_full_benchmark.yaml}"
expected_clips=3291
expected_predictions=$((expected_clips * 4))

mkdir -p "${run_dir}"

read_exit_code() {
  tr -d '[:space:]' < "$1"
}

while [[ ! -f "${run_dir}/prepare-0.exit" || ! -f "${run_dir}/prepare-1.exit" ]]; do
  cached=$(find "${output_root}/artifacts" -type f -name clip.json 2>/dev/null | wc -l)
  printf 'preparing %s/%s complete clip caches\n' "${cached}" "${expected_clips}" > "${status_path}"
  sleep 60
done

prepare_0=$(read_exit_code "${run_dir}/prepare-0.exit")
prepare_1=$(read_exit_code "${run_dir}/prepare-1.exit")
if [[ "${prepare_0}" != 0 || "${prepare_1}" != 0 ]]; then
  printf 'prepare_failed shard0=%s shard1=%s\n' "${prepare_0}" "${prepare_1}" > "${status_path}"
  exit 1
fi

cd "${repo_root}"
printf 'merging 2 prepare shards\n' > "${status_path}"
uv run --extra preprocessing python data_preprocessing/scripts/run_ntu_rgbd_demo.py \
  --config "${config_path}" --stage merge-prepare > "${run_dir}/merge.log" 2>&1
merge_code=$?
printf '%s\n' "${merge_code}" > "${run_dir}/merge.exit"
if [[ "${merge_code}" != 0 ]]; then
  printf 'merge_failed exit=%s\n' "${merge_code}" > "${status_path}"
  exit 1
fi

printf 'inferring 8/%s predictions\n' "${expected_predictions}" > "${status_path}"
(
  uv run --extra preprocessing python data_preprocessing/scripts/run_ntu_rgbd_demo.py \
    --config "${config_path}" --stage infer --shard-count 2 --shard-index 0 \
    --ollama-base-url http://127.0.0.1:11434 > "${run_dir}/infer-0.log" 2>&1
  printf '%s\n' "$?" > "${run_dir}/infer-0.exit"
) &
infer_pid_0=$!
(
  uv run --extra preprocessing python data_preprocessing/scripts/run_ntu_rgbd_demo.py \
    --config "${config_path}" --stage infer --shard-count 2 --shard-index 1 \
    --ollama-base-url http://127.0.0.1:11435 > "${run_dir}/infer-1.log" 2>&1
  printf '%s\n' "$?" > "${run_dir}/infer-1.exit"
) &
infer_pid_1=$!

while kill -0 "${infer_pid_0}" 2>/dev/null || kill -0 "${infer_pid_1}" 2>/dev/null; do
  predictions=$(cat "${output_root}"/predictions.shard-*.jsonl 2>/dev/null | wc -l)
  printf 'inferring %s/%s predictions\n' "${predictions}" "${expected_predictions}" > "${status_path}"
  sleep 60
done

wait "${infer_pid_0}"
wait "${infer_pid_1}"
infer_0=$(read_exit_code "${run_dir}/infer-0.exit")
infer_1=$(read_exit_code "${run_dir}/infer-1.exit")
if [[ "${infer_0}" != 0 || "${infer_1}" != 0 ]]; then
  printf 'inference_failed shard0=%s shard1=%s\n' "${infer_0}" "${infer_1}" > "${status_path}"
  exit 1
fi

printf 'generating final report\n' > "${status_path}"
uv run --extra preprocessing python data_preprocessing/scripts/run_ntu_rgbd_demo.py \
  --config "${config_path}" --stage report > "${run_dir}/report.log" 2>&1
report_code=$?
printf '%s\n' "${report_code}" > "${run_dir}/report.exit"
if [[ "${report_code}" != 0 ]]; then
  printf 'report_failed exit=%s\n' "${report_code}" > "${status_path}"
  exit 1
fi

tmux kill-session -t ntu_report_server 2>/dev/null || true
uv run python -m http.server 3012 --bind 0.0.0.0 --directory "${output_root}" \
  > "${run_dir}/server.log" 2>&1 &
server_pid=$!
sleep 2
if ! kill -0 "${server_pid}" 2>/dev/null; then
  printf 'report_server_failed port=3012\n' > "${status_path}"
  exit 1
fi

printf 'complete: %s clips, %s predictions, report port 3012\n' \
  "${expected_clips}" "${expected_predictions}" > "${status_path}"
wait "${server_pid}"
