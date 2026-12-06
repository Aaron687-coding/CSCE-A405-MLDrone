python stable_baselines3_example.py \
  --experiment_name=run_3 \
  --timesteps=1_000_000 \
  --save_checkpoint_frequency=10_000 \
  --save_model_path=model.zip \
  --onnx_export_path=model.onnx