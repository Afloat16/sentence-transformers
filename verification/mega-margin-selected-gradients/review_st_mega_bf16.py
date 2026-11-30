"""Independent comparison of cached MegaBatchMarginLoss BF16 autocast behavior."""

import hashlib
import json
from pathlib import Path
import subprocess
import types

import torch
from sentence_transformers.sentence_transformer.losses import MegaBatchMarginLoss

root = Path(__file__).resolve().parent.parent
repo = root / "st-mega-margin"
base_sha = "0ca75d3020649caa9ac4d46490141f2d74a8d33d"
source_path = "sentence_transformers/sentence_transformer/losses/mega_batch_margin.py"
source = subprocess.check_output(["git", "show", base_sha + ":" + source_path], cwd=repo, text=True)
baseline = types.ModuleType("baseline_mega_margin")
exec(compile(source, "baseline_mega_margin.py", "exec"), baseline.__dict__)
torch.set_num_threads(1)

records = []
for batch in (1, 7, 101, 128, 512):
    for chunk in (3, 50):
        torch.manual_seed(17)
        anchors = torch.randn(batch, 128)
        positives = torch.randn(batch, 128)
        if batch >= 7:
            positives[1:4] = positives[0]
            anchors[-1] = 0
        outputs = []
        for cls in (baseline.MegaBatchMarginLoss, MegaBatchMarginLoss):
            inputs = [anchors.clone().requires_grad_(), positives.clone().requires_grad_()]
            loss = cls(torch.nn.Identity(), use_mini_batched_version=False, mini_batch_size=chunk)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                value = loss.calculate_loss([[inputs[0]], [inputs[1]]], with_backward=True)
            outputs.append((value.detach(), [value.grad.clone() for value in inputs]))
        records.append({
            "batch": batch, "dim": 128, "mini_batch_size": chunk,
            "baseline_loss": float(outputs[0][0]), "candidate_loss": float(outputs[1][0]),
            "loss_delta": float(outputs[1][0] - outputs[0][0]),
            "loss_dtype": str(outputs[1][0].dtype),
            "gradient_max_abs": [float((a - b).abs().max()) for a, b in zip(outputs[0][1], outputs[1][1])],
            "gradient_l2_delta": [float(torch.linalg.vector_norm(a - b)) for a, b in zip(outputs[0][1], outputs[1][1])],
        })

result = {
    "base_sha": base_sha,
    "reviewed_file": source_path,
    "candidate_source_sha256": hashlib.sha256((repo / source_path).read_bytes()).hexdigest(),
    "torch": torch.__version__, "threads": 1, "seed": 17,
    "autocast": "cpu bfloat16", "input_dtype": "float32",
    "duplicate_positives": "positives[1:4] = positives[0] when batch >= 7",
    "zero_anchor": "anchors[-1] = 0 when batch >= 7",
    "with_backward": True,
    "cases": records,
}
destination = Path(__file__).with_suffix(".json")
destination.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
