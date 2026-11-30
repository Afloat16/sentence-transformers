from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback

parser = argparse.ArgumentParser()
parser.add_argument("--checkout", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(args.checkout.resolve()))

import torch
from datasets import Dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.sentence_transformer import SentenceTransformerDataCollator
from sentence_transformers.sentence_transformer.losses import CachedMultipleNegativesRankingLoss

torch.manual_seed(29)
torch.set_num_threads(1)
model_id = "sentence-transformers-testing/stsb-bert-tiny-safetensors"
revision = "f3cb857cba53019a20df283396bcca179cf051a4"
model = SentenceTransformer(model_id, revision=revision, device="cpu", local_files_only=True)
for module in model.modules():
    if isinstance(module, torch.nn.Dropout):
        module.p = 0
data_file = root / "st-benchmark-data.json"
data = json.loads(data_file.read_text())
dataset = Dataset.from_dict({"anchor": data["sentence1"][:7], "positive": data["sentence2"][:7]})
def preprocess(inputs, **kwargs):
    features = model.preprocess(inputs, **kwargs)
    width = features["input_ids"].size(1)
    features["position_ids"] = (torch.arange(width) + 7).unsqueeze(0)
    features["token_type_ids"] = (torch.arange(width) % 2).unsqueeze(0)
    return features
collator = SentenceTransformerDataCollator(preprocess_fn=preprocess)
loss = CachedMultipleNegativesRankingLoss(model, mini_batch_size=3)
training_args = SentenceTransformerTrainingArguments(
    output_dir=str(root / "numeric_new/st-gradcache-smoke-output"),
    max_steps=1, per_device_train_batch_size=7, learning_rate=2e-5,
    use_cpu=True, report_to="none", save_strategy="no", logging_strategy="no",
    disable_tqdm=True, dataloader_num_workers=0, seed=29, data_seed=29,
)
trainer = SentenceTransformerTrainer(model=model, args=training_args, train_dataset=dataset,
                                    loss=loss, data_collator=collator)
weight = model.transformers_model.embeddings.word_embeddings.weight
before = weight.detach().clone()
result = {
    "model_id": model_id, "model_revision": revision,
    "dataset_id": "sentence-transformers/stsb", "dataset_revision": "ab7a5ac0e35aa22088bdcf23e7fd99b220e53308",
    "data_sha256": hashlib.sha256(data_file.read_bytes()).hexdigest(),
    "torch": torch.__version__, "batch_size": 7, "mini_batch_size":3,
    "token_inputs": "shared position_ids=arange(L)+7 and token_type_ids=arange(L)%2, shape(1,L)",
    "workflow": "SentenceTransformerTrainer, native SentenceTransformerDataCollator with preprocess_fn, pretrained tinyBERT, actual STS-B text pairs, one training step",
}
try:
    train_output = trainer.train()
    result.update(success=True, global_step=trainer.state.global_step,
                  training_loss=train_output.training_loss,
                  max_word_embedding_update=(weight.detach()-before).abs().max().item(),
                  all_parameters_finite=all(torch.isfinite(p).all().item() for p in model.parameters()))
    assert result["global_step"] == 1 and result["max_word_embedding_update"] > 0
    assert result["all_parameters_finite"]
except Exception as exc:
    result.update(success=False, error_type=type(exc).__name__, error=str(exc))
    traceback.print_exc()
args.output.write_text(json.dumps(result, indent=2)+"\n")
print(json.dumps(result, indent=2))
