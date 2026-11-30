from pathlib import Path
import json
import sys
import traceback

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "numeric_new/st-gradcache-positions"))
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.losses import CachedMultipleNegativesRankingLoss, MultipleNegativesRankingLoss

torch.set_num_threads(1)
torch.manual_seed(13)
model = SentenceTransformer(
    "sentence-transformers-testing/stsb-bert-tiny-safetensors",
    revision="f3cb857cba53019a20df283396bcca179cf051a4", device="cpu", local_files_only=True
)
model.train()
for module in model.modules():
    if isinstance(module, torch.nn.Dropout):
        module.p = 0
data = json.loads((root / "st-benchmark-data.json").read_text())
features = [model.preprocess(data[k][:6]) for k in ["sentence1", "sentence2"]]
for feature in features:
    feature["position_ids"] = torch.arange(feature["input_ids"].size(1)).unsqueeze(0)
def fresh():
    return [{k: v.clone() if isinstance(v, torch.Tensor) else v for k,v in f.items()} for f in features]
for name, cls, kwargs in [
    ("noncached", MultipleNegativesRankingLoss, {}),
    ("cached", CachedMultipleNegativesRankingLoss, {"mini_batch_size":2})
]:
    model.zero_grad()
    loss = cls(model, **kwargs)
    try:
        value = loss(fresh(), None)
        value.backward()
        print(json.dumps({"mode":name, "loss":float(value.detach()), "finite_gradients":all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)}),flush=True)
    except Exception:
        print("MODE",name,flush=True)
        traceback.print_exc()
