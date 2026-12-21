#!/usr/bin/env bash
# Train one method on the three public NER training sites, then evaluate its adapter on the four test sites, with the
# same steps, environment and arguments as the original runs (without their cluster scheduler, guards and watchdog).
#
# Usage:
#   scripts/run.sh fedex <exchange 1-5> <data_root> <run_dir> [chain_start_dir]   # exchanges 2-5 need chain_start_dir
#   scripts/run.sh pooled|fedavg|fedsa <data_root> <run_dir>
# Environment: HF_HOME must hold the pinned model (scripts/download_sources.py --hf-home); PYTHON (default: python);
# TMPDIR must be node-local, not NFS (torch's shared-memory manager binds a socket there).
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cfg=$repo/configs
py=${PYTHON:-python}
method=${1:?usage: scripts/run.sh fedex <1-5> <data_root> <run_dir> [chain_start_dir] | pooled|fedavg|fedsa <data_root> <run_dir>}
shift
source "$cfg/env/base.env"
if [[ $method == fedex ]]; then
  n=${1:?exchange number 1-5}; shift
  [[ $n =~ ^[1-5]$ ]] || { echo "exchange must be 1-5" >&2; exit 2; }
  if (( n > 1 )); then
    FEDEX_CHAIN_START=$(cd "${3:?exchanges 2-5 need the chain_start_dir made from the previous exchange}" && pwd)
    export FEDEX_CHAIN_START
  fi
  source "$cfg/fedex/exchange$n.env"
  args_file=$cfg/fedex/simulator_args.txt
  if (( n == 1 )); then args_file=$cfg/fedex/simulator_args_exchange1.txt; fi
elif [[ $method =~ ^(pooled|fedavg|fedsa)$ ]]; then
  unset NTK_PAPER_OBJECTIVE NTK_PAPER_MEMORY_BACKEND NTK_PAPER_LEADER_STEP_SIZE NTK_PAPER_LEADER_MAX_STEPS NTK_PAPER_LEADER_TOLERANCE
  args_file=$cfg/baselines/${method}_simulator_args.txt
else
  echo "unknown method: $method" >&2; exit 2
fi
data=$(cd "${1:?data_root}" && pwd)
run=${2:?run_dir}
mkdir -p "$run"; run=$(cd "$run" && pwd)
source "$cfg/env/eval.env"
export PYTHONPATH="$repo"
# open-file soft limit, as in the original launcher
target=$TARGET_NOFILE_SOFT_LIMIT
hard=$(ulimit -Hn)
if [[ $hard =~ ^[0-9]+$ ]] && (( target > hard )); then target=$hard; fi
ulimit -Sn "$target"
export RUN_DIR="$run" SESSION_DIR="$run/session" RUN_ARTIFACT_DIR="$run/artifacts"
export NTK_DIAGNOSTICS_PATH="$run/artifacts/ntk_diagnostics.jsonl" NER_DATA_ROOT="$data"
export HF_DATASETS_CACHE="$run/hf_datasets" PYTORCH_DATASET_ROOT_DIR="$run/pytorch_dataset"
mkdir -p "$run/logs" "$run/artifacts" "$run/hf_datasets" "$run/eval"
if [[ $method == fedex ]]; then
  (cd "$repo" && "$py" -m src.command.fedex_paper_launch preflight) > "$run/logs/paper_preflight.out" 2>&1 \
    || { echo "FedEx preflight failed; see $run/logs/paper_preflight.out" >&2; exit 3; }
fi
mapfile -t args < <(grep -v '^\s*$' "$args_file" | sed "s|__DATA__|$data|")

# training
cd "$run"
t0=$SECONDS
"$py" "$repo/src/command/supervise_simulator.py" --failure-file "$run/artifacts/training_failure.json" -- \
  "$py" "$repo/simulator.py" "${args[@]}" > "$run/logs/simulator.out" 2> "$run/logs/simulator.err"
echo "train_seconds=$((SECONDS - t0))" > "$run/artifacts/train_runtime.txt"

# final adapter (FedEx: the verified export of the leader solve) and evaluation on the four test sites
cd "$repo"
adapter_env=()
if [[ $method == fedex ]]; then
  adapter=$("$py" -m src.command.fedex_paper_launch select-adapter --run-dir "$run" --session-dir "$run/session" \
    2> "$run/logs/select_adapter.err" | tail -1)
  [[ -f "$adapter/adapter_config.json" ]] || { echo "no verified FedEx final adapter" >&2; exit 4; }
  printf '%s\n' "$adapter" > "$run/artifacts/final_adapter_path.txt"
  adapter_env=("EVAL_LORA_ADAPTER_DIR=$adapter")
fi
fails=0
t1=$SECONDS
for site in MEDMENTIONS_SITE BC5CDR_SITE JNLPBA_SITE MEDMENTIONS_HOLDOUT; do
  mkdir -p "$run/eval/$site"
  env "${adapter_env[@]}" "$py" "$repo/src/command/NER_evaluator.py" \
    --session_dir "$run/session" --test_file "$data/test/$site.json" \
    --debug_file "$run/eval/$site/$site.debug.txt" --output_dir "$run/eval/$site" \
    > "$run/logs/eval_$site.out" 2> "$run/logs/eval_$site.err" || fails=$((fails + 1))
  ls "$run/eval/$site"/metrics_*.json > /dev/null 2>&1 || fails=$((fails + 1))
  # never accept a silent base-model evaluation
  if grep -q "No valid LoRA adapter found" "$run/logs/eval_$site.out" "$run/logs/eval_$site.err" 2>/dev/null; then
    echo "evaluator fell back to the base model for $site" >&2; fails=$((fails + 1))
  fi
done
echo "eval_seconds=$((SECONDS - t1))" >> "$run/artifacts/train_runtime.txt"
(( fails == 0 )) || { echo "$fails evaluation check(s) failed; see $run/logs" >&2; exit 5; }
