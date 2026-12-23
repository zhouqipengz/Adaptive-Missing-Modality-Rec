"""Small real entrypoint check: train, restore and test six ablation variants."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='4'
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import json
import tempfile
import numpy as np
import pandas as pd
import torch
from engine.runtime import ROOT, ARMS, apply_arm, seed_everything, loaders, build_model, evaluate, exact_state, write_json
from train import run as train
from evaluate import run as evaluate_checkpoint

def main():
    report={}
    with tempfile.TemporaryDirectory(prefix='experiment8_smoke_') as temp:
        temp=Path(temp);data=temp/'data/baby';data.mkdir(parents=True)
        rng=np.random.default_rng(17);n=80;u=12
        np.save(data/'image_feat.npy',rng.normal(size=(n,16)).astype('float32'))
        np.save(data/'text_feat.npy',rng.normal(size=(n,12)).astype('float32'))
        rows=[]
        for user in range(u):
            items=(np.arange(5)+user*5)%n
            rows += [(user,int(i),0 if k<3 else k-2) for k,i in enumerate(items)]
        frame=pd.DataFrame(rows,columns=['userID','itemID','x_label'])
        # Keep the full item vocabulary without changing the small user's targets.
        frame=pd.concat([frame,pd.DataFrame([(user,int(i),0) for user,i in enumerate(range(68,80))],columns=frame.columns)],ignore_index=True)
        frame.to_csv(data/'baby.inter',sep='\t',index=False)
        mask={'t':np.arange(0,15),'v':np.arange(15,30),'all':np.arange(30,45)};np.save(data/'mask_uniform.npy',mask)
        degree=np.bincount(frame[frame.x_label==0].itemID,minlength=n);tail=np.arange(n)<56
        np.savez_compressed(data/'groups.npz',degree=degree,tail=tail)
        preset=json.loads((ROOT/'configs/baby.json').read_text());parameters=preset['parameters']
        for arm in ARMS:
            seed_everything(666);tr,va,te=loaders('baby',temp/'data','cpu',2048)
            model,groups=build_model('baby',temp/'data','uniform',tr,apply_arm(parameters,arm),'cpu')
            loss,_=model.loss(next(iter(tr)));assert torch.isfinite(loss);loss.backward()
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            state=dict(state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
            ids,_,_=evaluate(model,te,groups);exact_state(model,state);restored,_,_=evaluate(model,te,groups);assert np.array_equal(ids,restored)
            report[arm]=dict(finite_loss=True,finite_gradient=True,restored_rankings_identical=True)
            del model
        args=argparse.Namespace(config=ROOT/'configs/baby.json',seed=666,arm='full',overrides=None,epochs=2,output=temp/'run',device='cpu',data_root=temp/'data')
        train(args)
        evaluate_checkpoint(argparse.Namespace(checkpoint=temp/'run/best.pt',output=temp/'test',device='cpu',data_root=temp/'data',split='test'))
        assert json.loads((temp/'test/result.json').read_text())['test_evaluated']
        report['entrypoints']=dict(two_epoch_training=True,test_evaluation=True,output_cleanup='temporary fixture removed')
    write_json(ROOT/'docs/smoke_verification.json',report);print('PASS: six variants, gradients, checkpoint restore, two-epoch train and test entrypoints')

if __name__=='__main__':main()
