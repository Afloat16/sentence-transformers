import json
import os
import subprocess
import sys
from pathlib import Path

root=Path('/workspace/scratch/bca8d20cf45d')
out=root/'st-mega-benchmark-runs';out.mkdir(exist_ok=True)
order=['base','new','new','base','base','new','new','base']
results=[]
for batch in [128,512,2048]:
    for trial,variant in enumerate(order):
        checkout=root/('more_new/sentence-transformers' if variant=='base' else 'st-mega-margin')
        path=out/f'{batch}-{trial}-{variant}.json'
        command=[str(root/'st-py/bin/python'),str(root/'benchmark_st_mega_training.py'),'--checkout',str(checkout),'--data',str(root/'st-benchmark-data.json'),'--batch-size',str(batch),'--output',str(path)]
        if trial in [0,1]:command.extend(['--parameters',str(out/f'{batch}-{variant}.pt')])
        with (out/f'{batch}-{trial}-{variant}.log').open('w') as log:
            subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
        record=json.loads(path.read_text());record.update(variant=variant,trial=trial)
        results.append(record)
        (root/'st-mega-benchmark.json').write_text(json.dumps(results,indent=2)+'\n')
        print(json.dumps({k:record[k] for k in ['batch_size','variant','trial','median_cpu_ms','median_wall_ms','peak_rss_kib']}),flush=True)
