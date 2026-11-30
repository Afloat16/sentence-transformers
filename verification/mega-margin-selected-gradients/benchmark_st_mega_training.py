"""Benchmark a complete pretokenized cached-loss AdamW step on real STS-B pairs.

Run with the same environment and input files, changing only --checkout. The
model is the official tiny BERT integration fixture, pinned to a Hub revision.
"""
import argparse
import hashlib
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--checkout', type=Path, required=True)
parser.add_argument('--data', type=Path, required=True)
parser.add_argument('--batch-size', type=int, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--parameters', type=Path)
parser.add_argument('--warmup', type=int, default=1)
parser.add_argument('--steps', type=int, default=3)
args = parser.parse_args()
sys.path.insert(0, str(args.checkout.resolve()))

import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.losses import MegaBatchMarginLoss

torch.set_num_threads(1)
torch.manual_seed(37)
model_id = 'sentence-transformers-testing/stsb-bert-tiny-safetensors'
revision = 'f3cb857cba53019a20df283396bcca179cf051a4'
model = SentenceTransformer(model_id, revision=revision, device='cpu', local_files_only=True)
model.max_seq_length = 32
model.train()
for module in model.modules():
    if isinstance(module, torch.nn.Dropout):
        module.p = 0

data = json.loads(args.data.read_text())
used = set()
pairs = []
for first, second, score in zip(data['sentence1'], data['sentence2'], data['score']):
    if score < 0.6 or first == second or first in used or second in used:
        continue
    pairs.append((first, second))
    used.update((first, second))
    if len(pairs) == args.batch_size:
        break
assert len(pairs) == args.batch_size
features = [model.preprocess([pair[column] for pair in pairs]) for column in range(2)]
labels = torch.zeros(args.batch_size)
loss_function = MegaBatchMarginLoss(model, mini_batch_size=50)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
records = []
loss_values = []
for index in range(args.warmup + args.steps):
    optimizer.zero_grad(set_to_none=True)
    wall = time.perf_counter_ns()
    cpu = time.process_time_ns()
    loss = loss_function(features, labels)
    loss.backward()
    optimizer.step()
    elapsed_cpu = (time.process_time_ns() - cpu) / 1e6
    elapsed_wall = (time.perf_counter_ns() - wall) / 1e6
    loss_values.append(float(loss.detach()))
    if index >= args.warmup:
        records.append({'cpu_ms': elapsed_cpu, 'wall_ms': elapsed_wall})
    print(json.dumps({'step': index, 'loss': loss_values[-1], 'cpu_ms': elapsed_cpu}), flush=True)

state = {key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}
gradients = {key: value.grad.detach().cpu().contiguous() for key, value in model.named_parameters() if value.grad is not None}
def digest(tensors):
    result = hashlib.sha256()
    for key, value in sorted(tensors.items()):
        result.update(key.encode());result.update(value.numpy().tobytes())
    return result.hexdigest()

if args.parameters:
    torch.save({'parameters': state, 'gradients': gradients}, args.parameters)
result = {
    'source_sha': subprocess.check_output(['git','rev-parse','HEAD'],cwd=args.checkout,text=True).strip(),
    'source_file_sha256': hashlib.sha256((args.checkout/'sentence_transformers/sentence_transformer/losses/mega_batch_margin.py').read_bytes()).hexdigest(),
    'torch': torch.__version__,
    'model_id': model_id,
    'model_revision': revision,
    'dataset_id': 'sentence-transformers/stsb',
    'dataset_split': 'train',
    'dataset_export_sha256': hashlib.sha256(args.data.read_bytes()).hexdigest(),
    'pair_selection': 'score >= 0.6, exclude equal texts and any previously selected text',
    'batch_size': args.batch_size,
    'max_seq_length': 32,
    'mini_batch_size': 50,
    'dropout': 'disabled for deterministic cross-version comparison; model in train mode',
    'optimizer': 'AdamW lr=2e-5, defaults otherwise',
    'warmup': args.warmup,
    'measured_steps': args.steps,
    'affinity': sorted(os.sched_getaffinity(0)),
    'threads': torch.get_num_threads(),
    'timing_scope': 'pretokenized forward, backward including GradCache replay, and optimizer.step; excludes model loading/tokenization',
    'records': records,
    'median_cpu_ms': statistics.median(r['cpu_ms'] for r in records),
    'median_wall_ms': statistics.median(r['wall_ms'] for r in records),
    'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    'losses': loss_values,
    'final_parameters_sha256': digest(state),
    'final_gradients_sha256': digest(gradients),
    'parameter_count': sum(value.numel() for value in state.values()),
}
args.output.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
