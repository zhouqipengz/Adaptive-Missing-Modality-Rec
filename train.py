"""Train the frozen-config adaptive model; select checkpoints on validation only."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[key]='4'
import argparse
from dataclasses import asdict
import json
import logging
from pathlib import Path
import time
import numpy as np
import torch
from engine.runtime import (ROOT, ARMS, METRICS, apply_arm, seed_everything, loaders,
    build_model, write_json, digest, targets, evaluate, exact_state)

def run(args):
    preset=json.loads(args.config.read_text());ds=preset['dataset'];seed=args.seed if args.seed is not None else preset['seed']
    parameters=apply_arm(preset['parameters'],args.arm)
    if args.overrides: parameters.update(json.loads(args.overrides.read_text()))
    epochs=args.epochs if args.epochs is not None else preset['epochs']
    output=args.output.resolve()
    if output.exists() and any(output.iterdir()): raise RuntimeError('Output must be empty; preserve previous runs')
    if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; use --device cpu explicitly')
    output.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,handlers=[logging.FileHandler(output/'train.log'),logging.StreamHandler()])
    seed_everything(seed)
    train,valid,_=loaders(ds,args.data_root,args.device,parameters['batch_size'])
    model,groups=build_model(ds,args.data_root,preset['mask'],train,parameters,args.device)
    if epochs<1: raise ValueError('epochs must be positive')
    input_files=[p for p in (args.data_root/ds).iterdir() if p.suffix in ('.npy','.npz','.inter')]
    config=dict(dataset=ds,seed=seed,mask=preset['mask'],arm=args.arm,epochs=epochs,parameters=parameters,
        model_config=asdict(model.cfg),selection='rounded validation R@20, 4 decimals; patience >30',
        input_sha256={p.name:digest(p) for p in input_files},code_sha256={str(p.relative_to(ROOT)):digest(p) for p in ROOT.rglob('*.py') if 'outputs' not in p.parts},
        torch_version=torch.__version__,device=args.device,test_evaluated=False)
    write_json(output/'config.json',config);np.savez_compressed(output/'validation_targets.npz',**targets(valid))
    optimizer=torch.optim.Adam(model.parameters(),lr=parameters['lr'])
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda epoch:0.96**(epoch/50))
    best=-1.;patience=0;start=time.monotonic()
    for epoch in range(epochs):
        model.train();total=0.;count=0;tick=time.monotonic()
        for batch in train:
            optimizer.zero_grad(set_to_none=True);loss,components=model.loss(batch)
            if not torch.isfinite(loss):raise FloatingPointError(str(components))
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step()
            total+=loss.item();count+=1
        scheduler.step();ids,scores,measured=evaluate(model,valid,groups);score=round(measured['all']['recall@20'],4)
        improved=score>best
        if improved:
            best=score;patience=0
            state=dict(state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},model_config=asdict(model.cfg),epoch=epoch,validation=measured['all'],purpose='inference restore; not optimizer resume')
            torch.save(state,output/'best.pt.tmp');(output/'best.pt.tmp').replace(output/'best.pt')
            np.savez_compressed(output/'best_validation_topk.npz',users=valid.get_eval_users().numpy(),topk=ids,scores=scores)
            write_json(output/'best_groups.json',measured)
        else:patience+=1
        row=dict(epoch=epoch,loss_mean=total/count,validation=measured['all'],best_score=best,patience=patience,seconds=time.monotonic()-tick)
        with (output/'epochs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        write_json(output/'progress.json',row);logging.info('epoch=%d R20=%.6f loss=%.5f',epoch,measured['all']['recall@20'],row['loss_mean'])
        if patience>30:break
    checkpoint=torch.load(output/'best.pt',map_location='cpu',weights_only=False);exact_state(model,checkpoint)
    ids,scores,measured=evaluate(model,valid,groups)
    with np.load(output/'best_validation_topk.npz') as saved:assert np.allclose(scores,saved['scores'],rtol=1e-5,atol=2e-6)
    diff={k:abs(measured['all'][k]-checkpoint['validation'][k]) for k in METRICS};assert max(diff.values())<=1e-4
    write_json(output/'restore_check.json',dict(passed=True,metric_difference=diff))
    write_json(output/'result.json',dict(status='complete',dataset=ds,seed=seed,arm=args.arm,best_epoch=checkpoint['epoch'],last_epoch=epoch,
        validation=checkpoint['validation'],test_evaluated=False,elapsed_seconds=time.monotonic()-start))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--data-root',type=Path,default=ROOT/'data')
    p.add_argument('--seed',type=int);p.add_argument('--epochs',type=int);p.add_argument('--arm',choices=ARMS,default='full')
    p.add_argument('--overrides',type=Path);p.add_argument('--device',choices=['cuda','cpu'],default='cuda');p.add_argument('--output',type=Path,required=True)
    run(p.parse_args())
