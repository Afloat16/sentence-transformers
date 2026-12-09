"""Benchmark ADR-MSE labels and a native CrossEncoderTrainer step on one CPU thread.

Run this same script with PYTHONPATH pointing to either the base or updated checkout.
No downloaded models are needed. --root selects a writable directory for the local
model, gradient snapshots, and JSON results. Timings are observational, not CI gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments
from sentence_transformers.cross_encoder.losses import ADRMSELoss


def pairwise_label_ranks(labels, mask):
    labels_j, labels_i = labels.unsqueeze(1), labels.unsqueeze(2)
    valid_j = mask.unsqueeze(1)
    greater = ((labels_j > labels_i) & valid_j).sum(dim=-1).float()
    equal = ((labels_j == labels_i) & valid_j).sum(dim=-1).float()
    return greater + (equal + 1.0) / 2.0


def time_ranks(fn, labels, mask, repeats=15):
    for _ in range(3):
        fn(labels, mask)
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn(labels, mask)
        durations.append(time.perf_counter() - start)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
        fn(labels, mask)
    allocations = sum(max(0, event.self_cpu_memory_usage) for event in prof.key_averages())
    return {"median_ms": 1000 * statistics.median(durations), "positive_operator_allocation_bytes": allocations}


def make_model(path, max_docs):
    vocab = {"[PAD]": 0, "[UNK]": 1, "query": 2, "first": 3, "second": 4}
    vocab.update({f"doc{i}": len(vocab) + i for i in range(max_docs)})
    torch.manual_seed(42)
    BertForSequenceClassification(
        BertConfig(
            vocab_size=len(vocab),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_labels=1,
            max_position_embeddings=32,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
        )
    ).save_pretrained(path)
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]", model_max_length=16
    ).save_pretrained(path)


def train_once(model_path, output_path, count, capture=False):
    model = CrossEncoder(str(model_path), device="cpu")
    loss = ADRMSELoss(model, mini_batch_size=64)
    doc_lists = [[f"doc{i}" for i in range(count)], [f"doc{i}" for i in range(count // 2)]]
    labels = [[float((i * 7) % 11 - 5) for i in range(len(docs))] for docs in doc_lists]
    dataset = Dataset.from_dict({"query": ["first query", "second query"], "docs": doc_lists, "labels": labels})
    trainer = CrossEncoderTrainer(
        model=model,
        loss=loss,
        train_dataset=dataset,
        args=CrossEncoderTrainingArguments(
            output_dir=str(output_path),
            max_steps=1,
            per_device_train_batch_size=2,
            learning_rate=0.01,
            save_strategy="no",
            logging_strategy="no",
            report_to=[],
            disable_tqdm=True,
            use_cpu=True,
            dataloader_pin_memory=False,
            seed=42,
            data_seed=42,
        ),
    )
    grads = {}
    handles = (
        [
            parameter.register_hook(lambda gradient, name=name: grads.__setitem__(name, gradient.detach().clone()))
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        if capture
        else []
    )
    result = trainer.train()
    for handle in handles:
        handle.remove()
    result_data = {
        "candidate_counts": [len(d) for d in doc_lists],
        "train_loss": result.training_loss,
        "train_runtime": result.metrics["train_runtime"],
        "step": result.global_step,
    }
    if capture:
        torch.save(grads, output_path.parent / (output_path.name + "_gradients.pt"))
        result_data["gradient_sha256"] = {
            name: hashlib.sha256(gradient.numpy().tobytes()).hexdigest() for name, gradient in grads.items()
        }
        result_data["finite_gradients"] = all(torch.isfinite(gradient).all().item() for gradient in grads.values())
    return result_data


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True)
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    model_path = root / "model"
    if not model_path.exists():
        make_model(model_path, 1024)
    ranks_fn = getattr(ADRMSELoss, "_label_ranks", pairwise_label_ranks)
    benchmark = {}
    for count in (128, 512, 1024):
        generator = torch.Generator().manual_seed(42)
        labels = torch.randint(-5, 6, (2, count), generator=generator).float()
        mask = torch.arange(count)[None, :] < torch.tensor([[count], [count // 2]])
        actual = ranks_fn(labels, mask)
        torch.testing.assert_close(actual, pairwise_label_ranks(labels, mask), atol=0, rtol=0)
        benchmark[str(count)] = time_ranks(ranks_fn, labels, mask)
    # Warm the native public trainer before measuring repeated one-step runs.
    train_once(model_path, root / (args.phase + "_warmup"), 32)
    runs = [train_once(model_path, root / f"{args.phase}_run_{i}", 512, capture=i == 0) for i in range(3)]
    output = {
        "phase": args.phase,
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "label_rank_component": benchmark,
        "trainer_runs": runs,
        "trainer_median_seconds": statistics.median(run["train_runtime"] for run in runs),
        "memory_metric": "Sum of positive per-operator CPU allocations for the label-rank computation, not process peak RSS.",
    }
    output_path = root / f"benchmark_{args.phase}.json"
    output_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
