#!/usr/bin/env bash
set -euo pipefail

ACCOUNT="${ACCOUNT:-nemotron_reason_code}"
PARTITION="${PARTITION:-interactive}"
TIME_LIMIT="${TIME_LIMIT:-00:10:00}"
CONTAINER="${CONTAINER:-/lustre/fsw/portfolios/llmservice/users/siddjain/containers/verl_vllm012_flashattn_20260321.sqsh}"
VERL_DIR="${VERL_DIR:-/lustre/fsw/portfolios/llmservice/users/siddjain/workspace/verl_main}"
OUTPUT_BASE="${OUTPUT_BASE:-/lustre/fsw/portfolios/llmservice/users/siddjain/nemo-run/output/s_embedding/flash_attn_probe}"
EXP_NAME="${EXP_NAME:-flash_attn_probe_$(date +%Y%m%d_%H%M%S)}"
SUBMIT=0

usage() {
  cat <<'EOF'
Usage:
  bash recipe/article_rag/submit_flash_attn_probe_iad.sh [--submit]

Submits a tiny IAD FlashAttention runtime probe inside the VeRL container.
It does not install packages or mutate the image.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --submit)
      SUBMIT=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -f "$CONTAINER" ]]; then
  echo "Missing container: $CONTAINER" >&2
  exit 1
fi
if [[ ! -d "$VERL_DIR" ]]; then
  echo "Missing VERL_DIR: $VERL_DIR" >&2
  exit 1
fi

OUT_DIR="${OUTPUT_BASE}/${EXP_NAME}"
LOG_DIR="${OUT_DIR}/logs"
SBATCH_SCRIPT="${OUT_DIR}/${EXP_NAME}.sbatch.sh"
mkdir -p "$LOG_DIR"

cat > "$SBATCH_SCRIPT" <<EOF
#!/usr/bin/env bash
#SBATCH --account=$ACCOUNT
#SBATCH --partition=$PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=32
#SBATCH --exclusive
#SBATCH --time=$TIME_LIMIT
#SBATCH --job-name=$EXP_NAME
#SBATCH --output=${LOG_DIR}/sbatch_%x_%j.log
#SBATCH --error=${LOG_DIR}/sbatch_%x_%j.log

set -euo pipefail

echo "host=\$(hostname)"
echo "date=\$(date -Is)"
echo "container=$CONTAINER"
echo "CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-}"
echo "SLURM_JOB_GPUS=\${SLURM_JOB_GPUS:-}"
nvidia-smi -L
nvidia-smi --query-gpu=index,name,compute_cap,driver_version,memory.total --format=csv,noheader

srun \\
  --container-image="$CONTAINER" \\
  --container-mounts=/lustre:/lustre \\
  --container-workdir="$VERL_DIR" \\
  --no-container-remap-root \\
  --no-container-mount-home \\
  --mpi=pmix \\
  --wait=60 \\
  --kill-on-bad-exit=1 \\
  bash -lc 'set -euo pipefail
echo "inside_container_host=\$(hostname)"
python3 - <<'"'"'PY'"'"'
import importlib.metadata as metadata
import os
import sys

import torch

print("python=", sys.version.replace("\\n", " "))
print("torch=", torch.__version__)
print("torch_cuda=", torch.version.cuda)
print("cuda_available=", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available inside container")

print("device_count=", torch.cuda.device_count())
print("device_name_0=", torch.cuda.get_device_name(0))
print("device_capability_0=", torch.cuda.get_device_capability(0))
print("torch_arch_list=", getattr(torch.cuda, "get_arch_list", lambda: [])())

try:
    import flash_attn
    print("flash_attn_version=", getattr(flash_attn, "__version__", metadata.version("flash-attn")))
except Exception as exc:
    print("flash_attn_import_error=", repr(exc))
    raise

try:
    import flash_attn_2_cuda
    print("flash_attn_2_cuda_so=", flash_attn_2_cuda.__file__)
except Exception as exc:
    print("flash_attn_2_cuda_import_error=", repr(exc))

from flash_attn import flash_attn_func, flash_attn_varlen_func

torch.manual_seed(0)
device = torch.device("cuda", 0)

def run_dense(dtype: torch.dtype) -> None:
    q = torch.randn(2, 128, 8, 64, device=device, dtype=dtype)
    k = torch.randn(2, 128, 8, 64, device=device, dtype=dtype)
    v = torch.randn(2, 128, 8, 64, device=device, dtype=dtype)
    out = flash_attn_func(q, k, v, dropout_p=0.0, causal=False)
    torch.cuda.synchronize()
    print(f"dense_ok dtype={dtype} shape={tuple(out.shape)} finite={torch.isfinite(out).all().item()}")

def run_varlen(dtype: torch.dtype) -> None:
    seqlens = [17, 64, 129]
    cu = torch.tensor([0] + list(torch.tensor(seqlens).cumsum(0).tolist()), device=device, dtype=torch.int32)
    total = int(cu[-1].item())
    q = torch.randn(total, 8, 64, device=device, dtype=dtype)
    k = torch.randn(total, 8, 64, device=device, dtype=dtype)
    v = torch.randn(total, 8, 64, device=device, dtype=dtype)
    out = flash_attn_varlen_func(
        q,
        k,
        v,
        cu,
        cu,
        max(seqlens),
        max(seqlens),
        dropout_p=0.0,
        causal=False,
    )
    torch.cuda.synchronize()
    print(f"varlen_ok dtype={dtype} shape={tuple(out.shape)} finite={torch.isfinite(out).all().item()}")

for dtype in (torch.float16, torch.bfloat16):
    run_dense(dtype)
    run_varlen(dtype)

print("FLASH_ATTN_PROBE_OK")
PY
'
EOF

chmod +x "$SBATCH_SCRIPT"

echo "Wrote $SBATCH_SCRIPT"
if [[ "$SUBMIT" -eq 1 ]]; then
  sbatch "$SBATCH_SCRIPT"
else
  echo "Not submitted. Run:"
  echo "  sbatch $SBATCH_SCRIPT"
fi
