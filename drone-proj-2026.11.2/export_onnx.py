import glob, re
from stable_baselines3 import PPO
from godot_rl.wrappers.onnx.stable_baselines_export import (
    export_model_as_onnx, verify_onnx_export,
)

ckpts = glob.glob("logs/sb3/run_3_checkpoints/run_3_*_steps.zip")
latest = max(ckpts, key=lambda p: int(re.search(r"_(\d+)_steps", p).group(1)))
print("exporting", latest)

model = PPO.load(latest, device="cpu")   # obs/action spaces come from the zip
model.save("model.zip")                  # the save that crashed before
export_model_as_onnx(model, "model.onnx")
verify_onnx_export(model, "model.onnx")
print("wrote model.onnx")
