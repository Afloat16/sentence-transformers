"""Measure the cached scoring stage on saved real BERT embeddings, with real per-mini-batch leaves."""
import argparse, hashlib, json, os, statistics, subprocess, sys, time
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--checkout',type=Path,required=True)
p.add_argument('--embeddings',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();sys.path.insert(0,str(a.checkout.resolve()))
import torch
from sentence_transformers.sentence_transformer.losses import MegaBatchMarginLoss
torch.set_num_threads(1)
data=torch.load(a.embeddings,weights_only=True)
out=[]
for batch in [128,512,2048]:
    reps=[[piece.detach().requires_grad_() for piece in column[:batch].split(50)] for column in data]
    loss=MegaBatchMarginLoss(torch.nn.Identity(),use_mini_batched_version=False,mini_batch_size=50)
    times=[];values=[]
    for index in range(11):
        for column in reps:
            for piece in column:piece.grad=None
        cpu=time.process_time_ns();wall=time.perf_counter_ns()
        value=loss.calculate_loss(reps,with_backward=True)
        dt_cpu=(time.process_time_ns()-cpu)/1e6;dt_wall=(time.perf_counter_ns()-wall)/1e6
        values.append(float(value))
        if index>=2:times.append({'cpu_ms':dt_cpu,'wall_ms':dt_wall})
    out.append({'batch_size':batch,'mini_batch_size':50,'warmup':2,'iterations':9,'median_cpu_ms':statistics.median(x['cpu_ms'] for x in times),'median_wall_ms':statistics.median(x['wall_ms'] for x in times),'times':times,'losses':values})
result={'source_sha':subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.checkout,text=True).strip(),'source_file_sha256':hashlib.sha256((a.checkout/'sentence_transformers/sentence_transformer/losses/mega_batch_margin.py').read_bytes()).hexdigest(),'torch':torch.__version__,'affinity':sorted(os.sched_getaffinity(0)),'embedding_file_sha256':hashlib.sha256(a.embeddings.read_bytes()).hexdigest(),'results':out}
a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
