"""Sequential train/evaluate the six declared variants with a common seed."""
import argparse
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine.runtime import ROOT, ARMS, write_json

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['baby','sports','clothing','tiktok'],required=True)
    p.add_argument('--seed',type=int,default=666);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--epochs',type=int)
    p.add_argument('--data-root',type=Path,default=ROOT/'data');p.add_argument('--evaluate-test',action='store_true');a=p.parse_args()
    commands=[]
    for arm in ARMS:
        out=a.output.resolve()/arm
        cmd=[sys.executable,str(ROOT/'train.py'),'--config',str(ROOT/'configs'/f'{a.dataset}.json'),'--seed',str(a.seed),'--arm',arm,'--device',a.device,'--data-root',str(a.data_root.resolve()),'--output',str(out)]
        if a.epochs is not None:cmd+=['--epochs',str(a.epochs)]
        commands.append(cmd);write_json(a.output/'commands.json',commands);subprocess.run(cmd,check=True)
        if a.evaluate_test:
            subprocess.run([sys.executable,str(ROOT/'evaluate.py'),'--checkpoint',str(out/'best.pt'),'--device',a.device,'--data-root',str(a.data_root.resolve()),'--output',str(out/'test')],check=True)
    if a.evaluate_test:subprocess.run([sys.executable,str(ROOT/'scripts/summarize_ablation.py'),'--runs',str(a.output.resolve()),'--output',str(a.output/'summary.md')],check=True)
