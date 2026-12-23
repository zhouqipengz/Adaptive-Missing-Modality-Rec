"""Restore a validation-selected checkpoint and evaluate one declared split."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='4'
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from engine.runtime import ROOT, METRICS, seed_everything, loaders, build_model, exact_state, evaluate, targets, write_json, digest

def run(args):
    source=args.checkpoint.parent
    metadata_path=source/'metadata.json' if (source/'metadata.json').exists() else source/'config.json'
    info=json.loads(metadata_path.read_text())
    expected_inputs=info.get('input_sha256',{})
    for name,expected in expected_inputs.items():
        assert digest(args.data_root/info['dataset']/name)==expected, 'Checkpoint input changed: '+name
    if info.get('checkpoint_sha256'):
        assert digest(args.checkpoint)==info['checkpoint_sha256'], 'Checkpoint bytes changed'
    seed_everything(info['seed'])
    output=args.output.resolve()
    if output.exists() and any(output.iterdir()):raise RuntimeError('Output must be empty')
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    ds=info['dataset'];train,valid,test=loaders(ds,args.data_root,args.device,info['parameters']['batch_size'])
    model,groups=build_model(ds,args.data_root,info['mask'],train,checkpoint['model_config'],args.device)
    exact_state(model,checkpoint)
    vi,vs,vm=evaluate(model,valid,groups)
    diff={k:abs(vm['all'][k]-checkpoint['validation'][k]) for k in METRICS};assert max(diff.values())<=1e-4,diff
    if (source/'best_validation_topk.npz').exists():
        with np.load(source/'best_validation_topk.npz') as saved:assert np.allclose(vs,saved['scores'],atol=2e-6,rtol=1e-5),'Restore score mismatch'
    if (source/'validation_targets.npz').exists():
        with np.load(source/'validation_targets.npz') as saved:assert all(np.array_equal(v,saved[k]) for k,v in targets(valid).items())
    loader=test if args.split=='test' else valid
    ids,scores,measured=evaluate(model,loader,groups)
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/(args.split+'_targets.npz'),**targets(loader))
    np.savez_compressed(output/(args.split+'_topk.npz'),users=loader.get_eval_users().numpy(),topk=ids,scores=scores)
    write_json(output/'groups.json',measured)
    write_json(output/'restore_check.json',dict(passed=True,metric_difference=diff,checkpoint_state_exact=True))
    result=dict(status='complete',dataset=ds,seed=info['seed'],split=args.split,metrics=measured['all'],test_evaluated=args.split=='test',
        checkpoint_sha256=digest(args.checkpoint),best_epoch=checkpoint['epoch'],train_positive_filter='train_only')
    write_json(output/'result.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--data-root',type=Path,default=ROOT/'data')
    p.add_argument('--split',choices=['validation','test'],default='test');p.add_argument('--device',choices=['cuda','cpu'],default='cuda');p.add_argument('--output',type=Path,required=True)
    run(p.parse_args())
