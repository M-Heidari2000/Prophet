#!/usr/bin/env bash
set -euo pipefail

# Usage examples:
#   bash run_math_eval.sh "math500"
#   MODEL_PATH="GSAI-ML/LLaDA-8B-Instruct" CUDA_VISIBLE_DEVICES=0,1 bash run_math_eval.sh "math500"
#
# Notes:
# - Quote task patterns (for example "math500") to avoid shell glob expansion.
# - Requires lm-eval-harness with this repo's custom model entrypoint.

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"

TASKS_INPUT="${1:-math500}"
case "${TASKS_INPUT}" in
  math500)
    TASKS="hendrycks_math500"
    ;;
  amc23)
    TASKS="amc23"
    ;;
  *)
    TASKS="${TASKS_INPUT}"
    ;;
esac
DATASET_NAME="${DATASET_NAME:-${TASKS_INPUT}}"
MODEL_PATH="${MODEL_PATH:-GSAI-ML/LLaDA-8B-Instruct}"
OUT_DIR="${OUT_DIR:-results/${DATASET_NAME}}"
LOG_SAMPLES="${LOG_SAMPLES:-1}"
PROMPT_SUFFIX="${PROMPT_SUFFIX:-}"
INCLUDE_PATH="${INCLUDE_PATH:-}"

if [[ -z "${PROMPT_SUFFIX}" && "${TASKS}" == "hendrycks_math500" ]]; then
  PROMPT_SUFFIX="Think step by step. Put the final answer in \\boxed{}."
fi

STEPS="${STEPS:-256}"
GEN_LENGTH="${GEN_LENGTH:-256}"
BLOCK_LENGTH="${BLOCK_LENGTH:-32}"
ANSWER_LENGTH="${ANSWER_LENGTH:-5}"

EARLY_THRESHOLD="${EARLY_THRESHOLD:-7.5}"
MID_THRESHOLD="${MID_THRESHOLD:-5.0}"
LATE_THRESHOLD="${LATE_THRESHOLD:-2.5}"

# Keep empty by default for non-GSM8K tasks unless you explicitly want suffix constraints.
CONSTRAINTS_TEXT="${CONSTRAINTS_TEXT:-}"
if [[ -z "${CONSTRAINTS_TEXT}" && "${TASKS}" == "hendrycks_math500" ]]; then
  CONSTRAINTS_TEXT="220:The|221:final|222:answer|223:is"
fi

if [[ -z "${INCLUDE_PATH}" && "${TASKS}" == "amc23" ]]; then
  INCLUDE_PATH="external_tasks"
fi

# Avoid sporadic CAS/Xet download failures on some networks/environments.
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-120}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-120}"

ACCELERATE_BIN="${ACCELERATE_BIN:-$(command -v accelerate 2>/dev/null || true)}"
if [[ -z "${ACCELERATE_BIN}" && -x "/home/heidaris/workspace/LBA/train-env/bin/accelerate" ]]; then
  ACCELERATE_BIN="/home/heidaris/workspace/LBA/train-env/bin/accelerate"
fi
if [[ -z "${ACCELERATE_BIN}" ]]; then
  echo "accelerate not found on PATH and /home/heidaris/workspace/LBA/train-env/bin/accelerate does not exist" >&2
  exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-$(dirname "${ACCELERATE_BIN}")/python3}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="$(command -v python3 2>/dev/null || true)"
fi
if [[ -z "${PYTHON_BIN}" ]]; then
  echo "python3 not found and could not derive an interpreter from ${ACCELERATE_BIN}" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}/baseline" "${OUT_DIR}/prophet"

copy_latest_result() {
  local source_dir="$1"
  local target_file="$2"
  local latest_file

  latest_file="$(find "${source_dir}" -maxdepth 1 -type f -name 'results_*.json' -printf '%T@ %p\n' | sort -n | tail -n 1 | cut -d' ' -f2-)"
  if [[ -z "${latest_file}" ]]; then
    echo "No result JSON found in ${source_dir}" >&2
    exit 1
  fi

  cp -f "${latest_file}" "${target_file}"
  echo "Saved latest result: ${target_file}"
}

find_latest_samples_file() {
  local source_dir="$1"
  local latest_file

  latest_file="$(find "${source_dir}" -maxdepth 1 -type f \( -name '*samples*.jsonl' -o -name '*samples*.json' -o -name '*samples*.jsonl.gz' \) -printf '%T@ %p\n' | sort -n | tail -n 1 | cut -d' ' -f2-)"
  if [[ -z "${latest_file}" ]]; then
    echo "No sample log found in ${source_dir}" >&2
    return 1
  fi

  printf '%s\n' "${latest_file}"
}

cleanup_generated_artifacts() {
  local source_dir="$1"

  find "${source_dir}" -maxdepth 1 -type f -name 'results_*.json' -delete
  find "${source_dir}" -maxdepth 1 -type f -name 'samples_*.jsonl' -delete
  rm -f "${source_dir}/run_stats.json"
  rm -f "${source_dir}/latest.json" "${source_dir}/latest_samples.jsonl"
}

build_model_args() {
  local enable_early_exit="$1"
  local early_threshold="$2"
  local mid_threshold="$3"
  local late_threshold="$4"
  local stats_path="$5"

  MODEL_PATH="${MODEL_PATH}" \
  ENABLE_EARLY_EXIT="${enable_early_exit}" \
  GEN_LENGTH="${GEN_LENGTH}" \
  STEPS="${STEPS}" \
  BLOCK_LENGTH="${BLOCK_LENGTH}" \
  ANSWER_LENGTH="${ANSWER_LENGTH}" \
  CONSTRAINTS_TEXT="${CONSTRAINTS_TEXT}" \
  PROMPT_SUFFIX="${PROMPT_SUFFIX}" \
  STATS_PATH="${stats_path}" \
  EARLY_THRESHOLD="${early_threshold}" \
  MID_THRESHOLD="${mid_threshold}" \
  LATE_THRESHOLD="${late_threshold}" \
  "${PYTHON_BIN}" - <<'PY'
import json
import os

config = {
  "model_path": os.environ["MODEL_PATH"],
  "enable_early_exit": os.environ["ENABLE_EARLY_EXIT"].lower() in ("1", "true", "yes", "y", "t"),
  "gen_length": int(os.environ["GEN_LENGTH"]),
  "steps": int(os.environ["STEPS"]),
  "block_length": int(os.environ["BLOCK_LENGTH"]),
  "answer_length": int(os.environ["ANSWER_LENGTH"]),
  "constraints_text": os.environ["CONSTRAINTS_TEXT"],
  "prompt_suffix": os.environ["PROMPT_SUFFIX"],
  "stats_path": os.environ["STATS_PATH"],
}

if config["enable_early_exit"]:
  config.update({
    "early_threshold": float(os.environ["EARLY_THRESHOLD"]),
    "mid_threshold": float(os.environ["MID_THRESHOLD"]),
    "late_threshold": float(os.environ["LATE_THRESHOLD"]),
  })

print(json.dumps(config))
PY
}

print_comparison_table() {
  local baseline_file="$1"
  local prophet_file="$2"

  "${PYTHON_BIN}" - <<'PY' "${baseline_file}" "${prophet_file}"
import json
import sys

baseline_file = sys.argv[1]
prophet_file = sys.argv[2]


def load_score(result_file):
    with open(result_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    task = next(iter(data['results']))
    metrics = data['results'][task]
    metric_name = None
    value = None
    for candidate in ('exact_match,flexible-extract', 'exact_match,none', 'exact_match'):
        if candidate in metrics:
            metric_name = candidate
            value = metrics[candidate]
            break
    if value is None:
        raise KeyError(f'No exact_match metric found in {result_file}')
    n = data.get('n-samples', {}).get(task, {}).get('effective', 'unknown')
  return task, metric_name, float(value), n


baseline_task, metric_name, baseline_value, baseline_n = load_score(baseline_file)
prophet_task, prophet_metric_name, prophet_value, prophet_n = load_score(prophet_file)

if baseline_task != prophet_task:
    raise ValueError(f'Task mismatch: {baseline_task} vs {prophet_task}')
if metric_name != prophet_metric_name:
  raise ValueError(f'Metric mismatch: {metric_name} vs {prophet_metric_name}')

delta = prophet_value - baseline_value

print(f'\nComparison ({metric_name})')
print('| model | exact_match | samples | file |')
print('|---|---:|---:|---|')
print(f'| baseline | {baseline_value * 100:.2f}% | {baseline_n} | {baseline_file} |')
print(f'| prophet | {prophet_value * 100:.2f}% | {prophet_n} | {prophet_file} |')
print(f'| delta (prophet - baseline) | {delta * 100:+.2f} pts | - | - |')
PY
}

print_parser_comparison() {
  local baseline_file="$1"
  local prophet_file="$2"

  "${PYTHON_BIN}" - <<'PY' "${baseline_file}" "${prophet_file}"
import json
import sys

baseline_file = sys.argv[1]
prophet_file = sys.argv[2]


def load_records(sample_file):
  with open(sample_file, 'r', encoding='utf-8') as f:
    return json.load(f)


def score_samples(sample_file):
  total = 0
  math_equiv = 0

  for sample in load_records(sample_file):
    total += 1
    math_equiv += 1 if sample.get('correct') else 0

  return total, math_equiv


baseline_total, baseline_math = score_samples(baseline_file)
prophet_total, prophet_math = score_samples(prophet_file)

print('\nParser summary')
print('| model | parser_correct | samples | file |')
print('|---|---:|---:|---|')
print(f'| baseline | {baseline_math / baseline_total * 100:.2f}% | {baseline_total} | {baseline_file} |')
print(f'| prophet | {prophet_math / prophet_total * 100:.2f}% | {prophet_total} | {prophet_file} |')
PY
}

save_parsed_samples() {
  local sample_file="$1"
  local output_file="$2"
  local stats_file="${3:-}"
  local summary_file="${4:-}"

  "${PYTHON_BIN}" - <<'PY' "${sample_file}" "${output_file}" "${stats_file}" "${summary_file}"
import json
import sys
from pathlib import Path

from math_answer_parser import compare_prediction

sample_file = sys.argv[1]
output_file = sys.argv[2]
stats_file = sys.argv[3] if len(sys.argv) > 3 else ''
summary_file = sys.argv[4] if len(sys.argv) > 4 else ''


def load_samples(path):
  with open(path, 'r', encoding='utf-8') as f:
    for line in f:
      line = line.strip()
      if not line:
        continue
      yield json.loads(line)


def get_prompt(sample):
  arguments = sample.get('arguments') or {}
  gen_args = arguments.get('gen_args_0') or {}
  return gen_args.get('arg_0', '')


def get_llm_answer(sample):
  filtered = sample.get('filtered_resps') or []
  if filtered:
    return filtered[0]
  resps = sample.get('resps') or []
  if resps and resps[0]:
    return resps[0][0]
  return ''


def load_stats(path):
  if not path:
    return {}
  stats_path = Path(path)
  if not stats_path.exists():
    return {}
  with stats_path.open('r', encoding='utf-8') as f:
    records = json.load(f)
  return {record.get('doc_id'): record for record in records if record.get('doc_id') is not None}


stats_by_doc_id = load_stats(stats_file)
records = []
for sample in load_samples(sample_file):
  llm_answer = get_llm_answer(sample)
  target = sample.get('target', '')
  parsed = compare_prediction(llm_answer, target)
  stats = stats_by_doc_id.get(sample.get('doc_id'), {})
  records.append({
      'doc_id': sample.get('doc_id'),
      'prompt': get_prompt(sample),
      'llm_answer': llm_answer,
      'golden_answer': target,
      'extracted_answer': parsed.extracted_prediction,
      'correct': parsed.math_equivalent,
      'answer_char_length': len(llm_answer),
      'answer_token_count': stats.get('generated_answer_token_count'),
      'generated_token_count': stats.get('generated_token_count'),
      'generation_time_seconds': stats.get('generation_time_seconds'),
      'tokens_per_second': stats.get('tokens_per_second'),
      'prompt_token_count': stats.get('prompt_token_count'),
      'max_steps': stats.get('max_steps'),
      'actual_steps': stats.get('actual_steps'),
      'early_exit_triggered': stats.get('early_exit_triggered'),
      'exit_decision_step': stats.get('exit_decision_step'),
      'speedup_estimate': stats.get('speedup_estimate'),
  })

with open(output_file, 'w', encoding='utf-8') as f:
  json.dump(records, f, indent=2, ensure_ascii=True)
  f.write('\n')

if summary_file:
  def safe_mean(values):
    values = [value for value in values if value is not None]
    return (sum(values) / len(values)) if values else None

  summary = {
      'sample_count': len(records),
      'parser_accuracy': safe_mean([1.0 if record['correct'] else 0.0 for record in records]),
      'avg_answer_char_length': safe_mean([record.get('answer_char_length') for record in records]),
      'avg_answer_token_count': safe_mean([record.get('answer_token_count') for record in records]),
      'avg_generated_token_count': safe_mean([record.get('generated_token_count') for record in records]),
      'avg_generation_time_seconds': safe_mean([record.get('generation_time_seconds') for record in records]),
      'avg_tokens_per_second': safe_mean([record.get('tokens_per_second') for record in records]),
      'avg_prompt_token_count': safe_mean([record.get('prompt_token_count') for record in records]),
      'avg_actual_steps': safe_mean([record.get('actual_steps') for record in records]),
      'avg_speedup_estimate': safe_mean([record.get('speedup_estimate') for record in records]),
      'early_exit_rate': safe_mean([1.0 if record.get('early_exit_triggered') else 0.0 for record in records]),
  }
  with open(summary_file, 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2, ensure_ascii=True)
    f.write('\n')

print(f'Saved parsed sample json: {output_file}')
PY
}

COMMON_ARGS=(
  --tasks "${TASKS}"
  --model llada_dist
)

if [[ "${LOG_SAMPLES}" != "0" ]]; then
  COMMON_ARGS+=(--log_samples)
fi

ACCELERATE_ARGS=(
  --num_processes "${NUM_PROCESSES:-1}"
  --num_machines "${NUM_MACHINES:-1}"
  --mixed_precision "${MIXED_PRECISION:-no}"
  --dynamo_backend "${DYNAMO_BACKEND:-no}"
)

if [[ -n "${LIMIT:-}" ]]; then
  COMMON_ARGS+=(--limit "${LIMIT}")
fi

if [[ -n "${NUM_FEWSHOT:-}" ]]; then
  COMMON_ARGS+=(--num_fewshot "${NUM_FEWSHOT}")
fi

if [[ -n "${INCLUDE_PATH}" ]]; then
  COMMON_ARGS+=(--include_path "${INCLUDE_PATH}")
fi

echo "[1/2] Running baseline on tasks=${TASKS}"
BASELINE_STATS_FILE="${OUT_DIR}/baseline/run_stats.json"
BASELINE_MODEL_ARGS="$(build_model_args false "${EARLY_THRESHOLD}" "${MID_THRESHOLD}" "${LATE_THRESHOLD}" "${BASELINE_STATS_FILE}")"
"${ACCELERATE_BIN}" launch \
  "${ACCELERATE_ARGS[@]}" \
  eval_llada.py \
  "${COMMON_ARGS[@]}" \
  --output_path "${OUT_DIR}/baseline/results.json" \
  --model_args "${BASELINE_MODEL_ARGS}"
copy_latest_result "${OUT_DIR}/baseline" "${OUT_DIR}/baseline/results.json"
if [[ "${LOG_SAMPLES}" != "0" ]]; then
  BASELINE_SAMPLES_FILE="$(find_latest_samples_file "${OUT_DIR}/baseline")"
  save_parsed_samples "${BASELINE_SAMPLES_FILE}" "${OUT_DIR}/baseline/parsed_samples.json" "${BASELINE_STATS_FILE}" "${OUT_DIR}/baseline/summary.json"
  cleanup_generated_artifacts "${OUT_DIR}/baseline"
fi

echo "[2/2] Running Prophet early-exit on tasks=${TASKS}"
PROPHET_STATS_FILE="${OUT_DIR}/prophet/run_stats.json"
PROPHET_MODEL_ARGS="$(build_model_args true "${EARLY_THRESHOLD}" "${MID_THRESHOLD}" "${LATE_THRESHOLD}" "${PROPHET_STATS_FILE}")"
"${ACCELERATE_BIN}" launch \
  "${ACCELERATE_ARGS[@]}" \
  eval_llada.py \
  "${COMMON_ARGS[@]}" \
  --output_path "${OUT_DIR}/prophet/results.json" \
  --model_args "${PROPHET_MODEL_ARGS}"
copy_latest_result "${OUT_DIR}/prophet" "${OUT_DIR}/prophet/results.json"
if [[ "${LOG_SAMPLES}" != "0" ]]; then
  PROPHET_SAMPLES_FILE="$(find_latest_samples_file "${OUT_DIR}/prophet")"
  save_parsed_samples "${PROPHET_SAMPLES_FILE}" "${OUT_DIR}/prophet/parsed_samples.json" "${PROPHET_STATS_FILE}" "${OUT_DIR}/prophet/summary.json"
  cleanup_generated_artifacts "${OUT_DIR}/prophet"
fi

if [[ "${LOG_SAMPLES}" != "0" ]]; then
  print_parser_comparison "${OUT_DIR}/baseline/parsed_samples.json" "${OUT_DIR}/prophet/parsed_samples.json"
fi

echo "Done. Outputs:"
echo "  ${OUT_DIR}/baseline/results.json"
echo "  ${OUT_DIR}/baseline/summary.json"
echo "  ${OUT_DIR}/prophet/results.json"
echo "  ${OUT_DIR}/prophet/summary.json"
