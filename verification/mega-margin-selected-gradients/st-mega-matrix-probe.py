import contextlib
import json
import statistics
import subprocess
import time
import types
from pathlib import Path
import torch
from sentence_transformers.sentence_transformer.losses import MegaBatchMarginLoss

root=Path('/workspace/scratch/bca8d20cf45d')
source=subprocess.check_output(['git','show','0ca75d3020649caa9ac4d46490141f2d74a8d33d:sentence_transformers/sentence_transformer/losses/mega_batch_margin.py'],cwd=root/'st-mega-margin',text=True)
base=types.ModuleType('base');exec(compile(source,'base.py','exec'),base.__dict__)
torch.set_num_threads(1)
records=[]
for batch in [128,512,1024,2048]:
    for dim in [128,384,768]:
        for cached in [False,True]:
            torch.manual_seed(55)
            inputs=[torch.randn(batch,dim).requires_grad_() for _ in range(2)]
            funcs={k:cls(torch.nn.Identity(),use_mini_batched_version=False,mini_batch_size=50) for k,cls in [('base',base.MegaBatchMarginLoss),('new',MegaBatchMarginLoss)]}
            times={'base':[],'new':[]}
            for tag in ['base','new','new','base','base','new','new','base']:
                for x in inputs:x.grad=None
                start=time.process_time_ns()
                out=funcs[tag].calculate_loss([[inputs[0]],[inputs[1]]],with_backward=cached)
                if not cached:out.backward()
                times[tag].append((time.process_time_ns()-start)/1e6)
            row={'batch':batch,'dim':dim,'cached':cached,'base_ms':statistics.median(times['base'][1:]),'new_ms':statistics.median(times['new'][1:]),'raw':times}
            records.append(row);print(json.dumps(row),flush=True)
(root/'st-mega-matrix-probe.json').write_text(json.dumps(records,indent=2))
