"""Validate prepared inputs or copy an existing ID-aligned dataset directory."""
import argparse
from pathlib import Path
import shutil
import sys
import hashlib
import json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024**2),b''):h.update(chunk)
    return h.hexdigest()

def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2))

def availability(mask,n,modalities):
    available=np.ones((n,len(modalities)),dtype=bool)
    expected={'v','t','all'} if len(modalities)==2 else {'v','t','a','vt','va','ta','all'}
    canonical={'vt' if k=='tv' else k:np.asarray(v,dtype=np.int64) for k,v in mask.items()}
    assert set(canonical)==expected
    for key,ids in canonical.items():
        for col,m in enumerate(modalities):
            if key=='all' or m in key:available[ids,col]=False
    return available

def audit(directory, dataset, mask_name):
    frame=pd.read_csv(directory/(dataset+'.inter'),sep='\t')
    required={'userID','itemID','x_label'}
    if not required<=set(frame):raise ValueError('Missing required interaction columns')
    assert set(frame.x_label.unique())=={0,1,2}
    assert (frame[['userID','itemID']]>=0).all().all()
    assert all(np.equal(frame[k],frame[k].astype(np.int64)).all() for k in ['userID','itemID','x_label'])
    assert not frame.duplicated(['userID','itemID']).any(),'User-item pairs must be unique across splits'
    n=int(frame.itemID.max())+1;modalities=('v','t','a') if dataset=='tiktok' else ('v','t')
    mask=np.load(directory/f'mask_{mask_name}.npy',allow_pickle=True).item()
    ids=np.concatenate([np.asarray(v,dtype=np.int64) for v in mask.values()])
    assert len(np.unique(ids))==len(ids) and ((ids>=0)&(ids<n)).all(),'Overlapping or out-of-range missing states'
    available=availability(mask,n,modalities);feature_shapes={}
    for col,name in enumerate(('image_feat.npy','text_feat.npy','audio_feat.npy')[:len(modalities)]):
        feature=np.load(directory/name,mmap_mode='r');assert feature.ndim==2 and feature.shape[0]==n
        visible=np.flatnonzero(available[:,col])
        assert all(np.isfinite(feature[visible[start:start+256]]).all() for start in range(0,len(visible),256)),'Nonfinite visible feature'
        feature_shapes[name]=list(feature.shape)
    train=frame[frame.x_label==0];users=set(train.userID)
    counts={str(label):{'interactions':int((frame.x_label==label).sum()),'eligible_interactions':int(((frame.x_label==label)&frame.userID.isin(users)).sum()),'eligible_users':int(frame[(frame.x_label==label)&frame.userID.isin(users)].userID.nunique())} for label in [0,1,2]}
    with np.load(directory/'groups.npz') as g:
        assert g['tail'].shape==(n,)
        count_key='degree' if 'degree' in g.files else 'train_counts'
        assert np.array_equal(g[count_key],np.bincount(train.itemID,minlength=n)),'Popularity must use training interactions'
    return dict(passed=True,dataset=dataset,items=n,features=feature_shapes,splits=counts,
        label_semantics={'0':'train','1':'validation','2':'test'},mask=mask_name,
        hashes={p.name:digest(p) for p in directory.iterdir() if p.suffix in ('.npy','.npz','.inter')})

def main(args):
    directory=args.data_root/args.dataset
    mask_name=args.mask or ('official' if args.dataset=='tiktok' else 'uniform')
    if args.source:
        if directory.exists() and any(directory.iterdir()):raise RuntimeError('Destination must be empty')
        directory.mkdir(parents=True,exist_ok=True)
        names=[args.dataset+'.inter','image_feat.npy','text_feat.npy',f'mask_{mask_name}.npy']
        if args.dataset=='tiktok':names.append('audio_feat.npy')
        for name in names:shutil.copy2(args.source/name,directory/name)
        if (args.source/'groups.npz').exists():shutil.copy2(args.source/'groups.npz',directory/'groups.npz')
        else:
            frame=pd.read_csv(directory/(args.dataset+'.inter'),sep='\t');n=int(frame.itemID.max())+1;train=frame[frame.x_label==0]
            degree=np.bincount(train.itemID,minlength=n)
            counts=pd.DataFrame({'itemID':np.arange(n)}).join(train.groupby('itemID').userID.count().rename('train_cnt')).fillna(0)
            order=counts.sort_values('train_cnt').itemID.to_numpy();tail=np.zeros(n,dtype=bool);tail[order[:int(n*.7)]]=True
            np.savez_compressed(directory/'groups.npz',degree=degree,tail=tail)
    info=audit(directory,args.dataset,mask_name);write_json(directory/'integrity.json',info)
    print(args.dataset,'passed',info['features'],info['splits'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['baby','sports','clothing','tiktok'],required=True)
    p.add_argument('--data-root',type=Path,default=ROOT/'data');p.add_argument('--source',type=Path);p.add_argument('--mask');main(p.parse_args())
