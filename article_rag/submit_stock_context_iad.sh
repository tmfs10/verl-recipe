#!/usr/bin/env bash
set -euo pipefail

ACCOUNT="nemotron_reason_code"
PARTITION="batch_singlenode,batch_block1,batch_block3,batch_block4"
TIME_LIMIT="00:30:00"
NNODES=1
CPUS_PER_TASK=128
MEM_PER_NODE=""
EXCLUSIVE=1
CONTAINER="/lustre/fsw/portfolios/llmservice/users/siddjain/containers/verl_vllm012_flashattn_20260321.sqsh"
VERL_DIR="/lustre/fsw/portfolios/llmservice/users/siddjain/workspace/verl_main"
REWARD_FILE="/lustre/fsw/portfolios/llmservice/users/siddjain/workspace/reward/verl_stock_reward.py"
DATA_DIR="/lustre/fsw/portfolios/llmservice/users/siddjain/nemo-run/output/s_embedding/stock_forecast_verl_sp500_week_percent_change_representative30k_longshort400_aapl_20260426"
TRAIN_DATA="${DATA_DIR}/week_train_representative_30000.parquet"
VAL_DATA="${DATA_DIR}/week_val_representative_30000.parquet"
ACTOR_MODEL="/lustre/fsw/portfolios/llmservice/users/siddjain/hf_models/Qwen3-1.7B"
EXP_NAME="stock_context_iad_smoke_$(date +%Y%m%d_%H%M%S)"
OUTPUT_BASE="/lustre/fsw/portfolios/llmservice/users/siddjain/nemo-run/output/s_embedding/verl_stock_context_smoke"
SUBMIT=0
CHECK_ONLY=0
TRAIN_BATCH_SIZE=8
VAL_BATCH_SIZE=8
TOTAL_TRAINING_STEPS=1
MAX_PROMPT_LENGTH=40960
MAX_RESPONSE_LENGTH=768
MAX_MODEL_LEN=49152
ROLLOUT_GPU_MEMORY_UTILIZATION=0.25
ROLLOUT_TP=1
ATTN_IMPLEMENTATION="flash_attention_2"
USE_REMOVE_PADDING="True"
FILTER_OVERLONG_PROMPTS="True"
DATA_SHUFFLE="True"
EXTRA_OVERRIDES=()

usage() {
  cat <<'EOF'
Usage:
  bash recipe/article_rag/submit_stock_context_iad.sh [options] [-- extra_hydra_overrides...]

Direct-context stock forecast submitter. This intentionally disables the
ask/retrieval/summarizer tool path and trains/evaluates on prompts that already
contain representative past articles.

Options:
  --submit                  Actually call sbatch after writing scripts.
  --check-only              Validate staged files and exit without writing/submitting.
  --partition PARTITION     SLURM partition. Default: batch_singlenode,batch_block1,batch_block3,batch_block4.
  --nodes N                 Number of SLURM nodes / VeRL trainer nodes. Default: 1.
  --cpus-per-task N         CPUs per node task. Default: 128.
  --mem-per-node MEM        Optional SLURM --mem value, for example 0 or 512G.
  --no-exclusive            Do not request exclusive nodes.
  --time TIME               SLURM walltime. Default: 00:30:00.
  --container PATH          Enroot sqsh image. Default: IAD verl_vllm012_flashattn_20260321.sqsh.
  --actor-model PATH        Policy/actor HF model path. Default: IAD Qwen3-1.7B.
  --experiment-name NAME    Experiment/job name.
  --output-base DIR         Output parent directory.
  --data-dir DIR            Dataset directory containing week_train_representative_30000.parquet and week_val_representative_30000.parquet.
  --train-data PATH         Explicit train parquet.
  --val-data PATH           Explicit val parquet.
  --train-batch-size N      Default: 8.
  --val-batch-size N        Default: 8.
  --total-training-steps N  Default: 1.
  --max-prompt-length N     Default: 40960.
  --max-response-length N   Default: 768.
  --max-model-len N         Default: 49152.
  --rollout-tp N            vLLM tensor parallel size. Default: 1.
  --rollout-gpu-mem FLOAT   vLLM gpu_memory_utilization. Default: 0.25.
  --attn-implementation VAL Actor/ref HF attention backend. Default: flash_attention_2.
  --use-remove-padding BOOL Whether FSDP actor/ref use remove-padding. Default: True.
  --filter-overlong-prompts BOOL
                            Whether VeRL should tokenize and drop prompts over max-prompt-length.
                            Default: True. Set False only for prebounded parquet data.
  --data-shuffle BOOL       Whether VeRL should shuffle train data before batching. Default: True.
  -h, --help                Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --submit)
      SUBMIT=1
      shift
      ;;
    --check-only)
      CHECK_ONLY=1
      shift
      ;;
    --partition)
      PARTITION="$2"
      shift 2
      ;;
    --nodes)
      NNODES="$2"
      shift 2
      ;;
    --cpus-per-task)
      CPUS_PER_TASK="$2"
      shift 2
      ;;
    --mem-per-node)
      MEM_PER_NODE="$2"
      shift 2
      ;;
    --no-exclusive)
      EXCLUSIVE=0
      shift
      ;;
    --time)
      TIME_LIMIT="$2"
      shift 2
      ;;
    --container)
      CONTAINER="$2"
      shift 2
      ;;
    --actor-model)
      ACTOR_MODEL="$2"
      shift 2
      ;;
    --experiment-name)
      EXP_NAME="$2"
      shift 2
      ;;
    --output-base)
      OUTPUT_BASE="$2"
      shift 2
      ;;
    --data-dir)
      DATA_DIR="$2"
      TRAIN_DATA="${DATA_DIR}/week_train_representative_30000.parquet"
      VAL_DATA="${DATA_DIR}/week_val_representative_30000.parquet"
      shift 2
      ;;
    --train-data)
      TRAIN_DATA="$2"
      shift 2
      ;;
    --val-data)
      VAL_DATA="$2"
      shift 2
      ;;
    --train-batch-size)
      TRAIN_BATCH_SIZE="$2"
      shift 2
      ;;
    --val-batch-size)
      VAL_BATCH_SIZE="$2"
      shift 2
      ;;
    --total-training-steps)
      TOTAL_TRAINING_STEPS="$2"
      shift 2
      ;;
    --max-prompt-length)
      MAX_PROMPT_LENGTH="$2"
      shift 2
      ;;
    --max-response-length)
      MAX_RESPONSE_LENGTH="$2"
      shift 2
      ;;
    --max-model-len)
      MAX_MODEL_LEN="$2"
      shift 2
      ;;
    --rollout-tp)
      ROLLOUT_TP="$2"
      shift 2
      ;;
    --rollout-gpu-mem)
      ROLLOUT_GPU_MEMORY_UTILIZATION="$2"
      shift 2
      ;;
    --attn-implementation)
      ATTN_IMPLEMENTATION="$2"
      shift 2
      ;;
    --use-remove-padding)
      USE_REMOVE_PADDING="$2"
      shift 2
      ;;
    --filter-overlong-prompts)
      FILTER_OVERLONG_PROMPTS="$2"
      shift 2
      ;;
    --data-shuffle)
      DATA_SHUFFLE="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      EXTRA_OVERRIDES+=("$@")
      break
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

must_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "Missing required file: $path" >&2
    exit 1
  fi
}

must_dir() {
  local path="$1"
  if [[ ! -d "$path" ]]; then
    echo "Missing required directory: $path" >&2
    exit 1
  fi
}

check_wandb_overrides() {
  local wants_wandb=0
  local has_wandb_id=0
  local has_bad_wandb_id=0
  local override

  for override in "${EXTRA_OVERRIDES[@]}"; do
    case "$override" in
      trainer.logger=*wandb*|+trainer.logger=*wandb*|++trainer.logger=*wandb*)
        wants_wandb=1
        ;;
    esac

    case "$override" in
      +trainer.wandb_id=?*)
        has_wandb_id=1
        ;;
      trainer.wandb_id=*|++trainer.wandb_id=*)
        has_bad_wandb_id=1
        ;;
    esac
  done

  if [[ "$wants_wandb" -eq 1 && "$has_wandb_id" -ne 1 ]]; then
    if [[ "$has_bad_wandb_id" -eq 1 ]]; then
      echo "Invalid W&B override: use +trainer.wandb_id=<id>, not trainer.wandb_id=<id>." >&2
    else
      echo "Missing required W&B override: pass +trainer.wandb_id=<stable-id> when trainer.logger includes wandb." >&2
    fi
    exit 1
  fi
}

check_inputs() {
  must_dir "$VERL_DIR"
  must_file "$REWARD_FILE"
  must_file "$TRAIN_DATA"
  must_file "$VAL_DATA"
  must_file "$CONTAINER"
  must_dir "$ACTOR_MODEL"
  check_wandb_overrides

  python3 - <<PY
print("train_data=", "${TRAIN_DATA}")
print("val_data=", "${VAL_DATA}")
print("actor_model=", "${ACTOR_MODEL}")
print("nnodes=", "${NNODES}")
print("cpus_per_task=", "${CPUS_PER_TASK}")
print("mem_per_node=", "${MEM_PER_NODE}")
print("exclusive=", "${EXCLUSIVE}")
print("max_prompt_length=", "${MAX_PROMPT_LENGTH}")
print("max_model_len=", "${MAX_MODEL_LEN}")
print("attn_implementation=", "${ATTN_IMPLEMENTATION}")
print("use_remove_padding=", "${USE_REMOVE_PADDING}")
print("filter_overlong_prompts=", "${FILTER_OVERLONG_PROMPTS}")
print("data_shuffle=", "${DATA_SHUFFLE}")
print("tools_enabled=", False)
PY
}

check_inputs
if [[ "$CHECK_ONLY" -eq 1 ]]; then
  exit 0
fi

OUT_DIR="${OUTPUT_BASE}/${EXP_NAME}"
LOG_DIR="${OUT_DIR}/training-logs"
RUN_SCRIPT="${OUT_DIR}/run_ppo.sh"
SBATCH_SCRIPT="${OUT_DIR}/${EXP_NAME}.sbatch.sh"
mkdir -p "$LOG_DIR"

if [[ "$NNODES" -gt 1 ]]; then
  EXTRA_OVERRIDES+=("+ray_kwargs.ray_init.address=auto")
fi

EXTRA_OVERRIDES_QUOTED=""
if [[ "${#EXTRA_OVERRIDES[@]}" -gt 0 ]]; then
  printf -v EXTRA_OVERRIDES_QUOTED ' %q' "${EXTRA_OVERRIDES[@]}"
fi

SBATCH_EXTRA_DIRECTIVES=""
if [[ -n "$MEM_PER_NODE" ]]; then
  SBATCH_EXTRA_DIRECTIVES+="#SBATCH --mem=$MEM_PER_NODE"$'\n'
fi
if [[ "$EXCLUSIVE" -eq 1 ]]; then
  SBATCH_EXTRA_DIRECTIVES+="#SBATCH --exclusive"$'\n'
fi

cat > "$RUN_SCRIPT" <<EOF
#!/usr/bin/env bash
set -euo pipefail

export VERL_DIR="$VERL_DIR"
export PYTHONPATH="\${VERL_DIR}:\${PYTHONPATH:-}"
export HF_HOME="/lustre/fsw/portfolios/llmservice/users/siddjain/my_models/hf-cache"
export RAY_TMPDIR="\${RAY_TMPDIR:-/tmp/ray_\${SLURM_JOB_ID:-$$}}"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_V1=1
export NCCL_DEBUG=WARN

if [[ -z "\${RAY_ADDRESS:-}" ]]; then
  rm -rf "\$RAY_TMPDIR"
fi
mkdir -p "\$RAY_TMPDIR" "${OUT_DIR}/checkpoints"
cd "\$VERL_DIR"

python3 -m verl.trainer.main_ppo \\
  --config-path="\$VERL_DIR/examples/sglang_multiturn/config" \\
  --config-name=search_multiturn_grpo \\
  algorithm.adv_estimator=grpo \\
  algorithm.use_kl_in_reward=False \\
  data.train_files="$TRAIN_DATA" \\
  data.val_files="$VAL_DATA" \\
  data.prompt_key=messages \\
  data.solution_key=ground_truth_answer \\
  data.reward_fn_key=data_source \\
  data.train_batch_size=$TRAIN_BATCH_SIZE \\
  data.val_batch_size=$VAL_BATCH_SIZE \\
  data.max_prompt_length=$MAX_PROMPT_LENGTH \\
  data.max_response_length=$MAX_RESPONSE_LENGTH \\
  +data.apply_chat_template_kwargs.enable_thinking=False \\
  data.filter_overlong_prompts=$FILTER_OVERLONG_PROMPTS \\
  data.truncation=error \\
  data.return_raw_chat=True \\
  data.shuffle=$DATA_SHUFFLE \\
  actor_rollout_ref.model.path="$ACTOR_MODEL" \\
  +actor_rollout_ref.model.override_config.attn_implementation="$ATTN_IMPLEMENTATION" \\
  actor_rollout_ref.model.use_remove_padding=$USE_REMOVE_PADDING \\
  actor_rollout_ref.model.enable_gradient_checkpointing=True \\
  actor_rollout_ref.actor.optim.lr=1e-6 \\
  actor_rollout_ref.actor.ppo_mini_batch_size=$TRAIN_BATCH_SIZE \\
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \\
  actor_rollout_ref.actor.use_kl_loss=True \\
  actor_rollout_ref.actor.kl_loss_coef=0.001 \\
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \\
  actor_rollout_ref.actor.entropy_coeff=0 \\
  actor_rollout_ref.actor.use_torch_compile=False \\
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \\
  actor_rollout_ref.ref.fsdp_config.param_offload=True \\
  actor_rollout_ref.rollout.name=vllm \\
  actor_rollout_ref.rollout.mode=async \\
  actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP \\
  actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEMORY_UTILIZATION \\
  actor_rollout_ref.rollout.max_model_len=$MAX_MODEL_LEN \\
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \\
  actor_rollout_ref.rollout.n=1 \\
  actor_rollout_ref.rollout.enforce_eager=True \\
  actor_rollout_ref.rollout.free_cache_engine=True \\
  actor_rollout_ref.rollout.agent.default_agent_loop=single_turn_agent \\
  actor_rollout_ref.rollout.multi_turn.enable=False \\
  actor_rollout_ref.rollout.multi_turn.tool_config_path=null \\
  reward.reward_manager.name=batch \\
  reward.custom_reward_function.path="$REWARD_FILE" \\
  reward.custom_reward_function.name=compute_score \\
  +reward.reward_kwargs.invalid_prediction_penalty_floor=25.0 \\
  +reward.reward_kwargs.invalid_prediction_penalty_mult=2.0 \\
  trainer.critic_warmup=0 \\
  trainer.val_before_train=False \\
  trainer.logger='["console"]' \\
  trainer.project_name=stock_context \\
  trainer.experiment_name="$EXP_NAME" \\
  trainer.n_gpus_per_node=8 \\
  trainer.nnodes=$NNODES \\
  trainer.total_epochs=1 \\
  trainer.total_training_steps=$TOTAL_TRAINING_STEPS \\
  trainer.save_freq=-1 \\
  trainer.test_freq=-1 \\
  trainer.default_local_dir="${OUT_DIR}/checkpoints" \\
  trainer.rollout_data_dir="${OUT_DIR}/rollout_data" \\
  trainer.validation_data_dir="${OUT_DIR}/validation_data" \\
  $EXTRA_OVERRIDES_QUOTED
EOF

chmod +x "$RUN_SCRIPT"

cat > "$SBATCH_SCRIPT" <<EOF
#!/usr/bin/env bash
#SBATCH --account=$ACCOUNT
#SBATCH --partition=$PARTITION
#SBATCH --nodes=$NNODES
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=$CPUS_PER_TASK
${SBATCH_EXTRA_DIRECTIVES}#SBATCH --time=$TIME_LIMIT
#SBATCH --job-name=$EXP_NAME
#SBATCH --output=${LOG_DIR}/sbatch_%x_%j.log
#SBATCH --error=${LOG_DIR}/sbatch_%x_%j.log

set -euo pipefail
mkdir -p "$LOG_DIR"

export RAY_TMPDIR="/tmp/ray_\${SLURM_JOB_ID:-$$}"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_V1=1
export NCCL_DEBUG=WARN
RAY_PORT_ARGS="--min-worker-port=30000 --max-worker-port=49999 --object-manager-port=25001 --node-manager-port=25002 --ray-client-server-port=25003 --dashboard-agent-listen-port=25004 --dashboard-agent-grpc-port=25005 --runtime-env-agent-port=25006 --metrics-export-port=25007"

CONTAINER_ENV="PYTHONPATH,HF_HOME,RAY_TMPDIR,RAY_ADDRESS,TOKENIZERS_PARALLELISM,VLLM_USE_V1,NCCL_DEBUG,HF_TOKEN,WANDB_API_KEY,NGC_API_KEY,NVIDIA_API_KEY"

if [[ "\${SLURM_JOB_NUM_NODES:-1}" -gt 1 ]]; then
  nodes=\$(scontrol show hostnames "\$SLURM_JOB_NODELIST")
  readarray -t nodes_array <<<"\$nodes"
  head_node="\${nodes_array[0]}"
  head_node_ip=\$(srun --overlap --nodes=1 --ntasks=1 -w "\$head_node" hostname --ip-address)
  if [[ "\$head_node_ip" == *" "* ]]; then
    IFS=' ' read -ra ADDR <<<"\$head_node_ip"
    if [[ \${#ADDR[0]} -gt 16 ]]; then
      head_node_ip="\${ADDR[1]}"
    else
      head_node_ip="\${ADDR[0]}"
    fi
  fi
  ray_port=6379
  ip_head="\${head_node_ip}:\${ray_port}"
  export MASTER_ADDR="\$head_node_ip"
  export MASTER_PORT="\$ray_port"

  echo "Starting Ray head on \$head_node at \$ip_head"
  srun --overlap --nodes=1 --ntasks=1 -w "\$head_node" \\
    --container-image="$CONTAINER" \\
    --container-mounts=/lustre:/lustre \\
    --container-workdir="$VERL_DIR" \\
    --no-container-remap-root \\
    --no-container-mount-home \\
    --mpi=pmix \\
    --container-env="\$CONTAINER_ENV" \\
    bash -lc "ray stop --force >/dev/null 2>&1 || true; ray start --head --node-ip-address=\$head_node_ip --port=\$ray_port --dashboard-host=0.0.0.0 --dashboard-port=8265 --num-cpus=\${SLURM_CPUS_PER_TASK:-$CPUS_PER_TASK} --num-gpus=\${SLURM_GPUS_PER_NODE:-8} \$RAY_PORT_ARGS --block" &

  sleep 10
  worker_num=\$((SLURM_JOB_NUM_NODES - 1))
  for ((i = 1; i <= worker_num; i++)); do
    node_i="\${nodes_array[\$i]}"
    echo "Starting Ray worker \$i on \$node_i"
    srun --overlap --nodes=1 --ntasks=1 -w "\$node_i" \\
      --container-image="$CONTAINER" \\
      --container-mounts=/lustre:/lustre \\
      --container-workdir="$VERL_DIR" \\
      --no-container-remap-root \\
      --no-container-mount-home \\
      --mpi=pmix \\
      --container-env="\$CONTAINER_ENV" \\
      bash -lc "ray stop --force >/dev/null 2>&1 || true; ray start --address \$ip_head --num-cpus=\${SLURM_CPUS_PER_TASK:-$CPUS_PER_TASK} --num-gpus=\${SLURM_GPUS_PER_NODE:-8} \$RAY_PORT_ARGS --block" &
    sleep 5
  done

  sleep 10
  echo "Confirming Ray cluster resources"
  srun --overlap --nodes=1 --ntasks=1 -w "\$head_node" \\
    --container-image="$CONTAINER" \\
    --container-mounts=/lustre:/lustre \\
    --container-workdir="$VERL_DIR" \\
    --no-container-remap-root \\
    --no-container-mount-home \\
    --mpi=pmix \\
    --container-env="\$CONTAINER_ENV" \\
    bash -lc "python3 - <<'PY'
import ray
ray.init(address='auto')
print(ray.cluster_resources())
PY"

  export RAY_ADDRESS=auto
  srun --overlap --nodes=1 --ntasks=1 -w "\$head_node" \\
    --container-image="$CONTAINER" \\
    --container-mounts=/lustre:/lustre \\
    --container-workdir="$VERL_DIR" \\
    --no-container-remap-root \\
    --no-container-mount-home \\
    --mpi=pmix \\
    --wait=60 \\
    --kill-on-bad-exit=1 \\
    --container-env="\$CONTAINER_ENV" \\
    bash "$RUN_SCRIPT"
else
  srun \\
  --container-image="$CONTAINER" \\
  --container-mounts=/lustre:/lustre \\
  --container-workdir="$VERL_DIR" \\
  --no-container-remap-root \\
  --no-container-mount-home \\
  --mpi=pmix \\
  --wait=60 \\
  --kill-on-bad-exit=1 \\
  --container-env="\$CONTAINER_ENV" \\
  bash "$RUN_SCRIPT"
fi
EOF

chmod +x "$SBATCH_SCRIPT"

echo "Wrote:"
echo "  $RUN_SCRIPT"
echo "  $SBATCH_SCRIPT"
echo
if [[ "$SUBMIT" -eq 1 ]]; then
  sbatch "$SBATCH_SCRIPT"
else
  echo "Not submitted. To launch when GPUs are free:"
  echo "  sbatch $SBATCH_SCRIPT"
  echo
  echo "Or rerun this helper with --submit."
fi
