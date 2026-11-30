import json, subprocess
from pathlib import Path
root=Path('/workspace/scratch/bca8d20cf45d')
results=[]
for trial,variant in enumerate(['base','new','new','base','base','new','new','base']):
    checkout=root/('more_new/sentence-transformers' if variant=='base' else 'st-mega-margin')
    path=root/f'st-mega-benchmark-runs/loss-{trial}-{variant}.json'
    command=[str(root/'st-py/bin/python'),str(root/'benchmark_st_mega_loss.py'),'--checkout',str(checkout),'--embeddings',str(root/'st-mega-embeddings.pt'),'--output',str(path)]
    with path.with_suffix('.log').open('w') as log:subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
    data=json.loads(path.read_text());data.update(trial=trial,variant=variant);results.append(data)
    (root/'st-mega-loss-benchmark.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps({'trial':trial,'variant':variant,'cpu_ms':{r['batch_size']:r['median_cpu_ms'] for r in data['results']}}),flush=True)
