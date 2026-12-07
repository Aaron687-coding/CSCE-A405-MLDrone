#!/usr/bin/env bash
# Train run_4 on top of run_3's best (latest) checkpoint.

# Override without editing the file, e.g.:
#   RESUME_FROM=logs/sb3/run_3_checkpoints/run_3_500000_steps.zip ./bash_prep_training.sh
set -euo pipefail

RESUME_FROM="${RESUME_FROM:-logs/sb3/run_3_checkpoints/run_3_1000000_steps.zip}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-run_4}"

if [ ! -f "$RESUME_FROM" ]; then
	echo "no such checkpoint: $RESUME_FROM" >&2
	echo "most recent checkpoints:" >&2
	ls -1t logs/sb3/*_checkpoints/*_steps.zip 2>/dev/null | head -5 >&2
	exit 1
fi

#! model.zip and model.onnx are written to upon completion/ctrl-C, and overwritten if they already exist
python stable_baselines3_example.py \
  --experiment_name="$EXPERIMENT_NAME" \
  --resume_model_path="$RESUME_FROM" \
  --timesteps=1_000_000 \
  --save_checkpoint_frequency=25_000 \
  --save_model_path=model.zip \
  --onnx_export_path=model.onnx