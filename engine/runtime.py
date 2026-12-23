"""Shared data protocol, model construction and full-sort evaluation."""
from pathlib import Path
import hashlib
import json
import random
import numpy as np
import torch
from data.dataset import RecDataset
from data.dataloader import TrainDataLoader, EvalDataLoader
from models import CompletionConfig, CompletionRec
from .metrics import GroupEvaluator

ROOT = Path(__file__).resolve().parents[1]
METRICS = ('recall@20', 'recall@50', 'ndcg@20', 'ndcg@50')
ARMS = ('full', 'mean05', 'mean1', 'no_completion', 'mean05_no_completion', 'mean1_no_completion')

def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)); temp.replace(path)

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''): h.update(chunk)
    return h.hexdigest()

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed); torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True

class Protocol(dict):
    def __getitem__(self, key): return self.get(key)

def loaders(dataset, data_root, device, batch_size=2048):
    c = Protocol(dataset=dataset, data_path=str(Path(data_root).resolve())+'/', device=torch.device(device),
        USER_ID_FIELD='userID', ITEM_ID_FIELD='itemID', inter_splitting_label='x_label',
        inter_file_name=dataset+'.inter', field_separator='\t', filter_out_cod_start_users=True,
        new_items=0, use_full_sampling=False, use_neg_sampling=True, use_neighborhood_loss=False)
    train_set, valid_set, test_set = RecDataset(c).split()
    train = TrainDataLoader(c, train_set, batch_size=batch_size, shuffle=True)
    valid = EvalDataLoader(c, valid_set, additional_dataset=train_set, batch_size=4096)
    test = EvalDataLoader(c, test_set, additional_dataset=train_set, batch_size=4096)
    train.pretrain_setup()
    return train, valid, test

def availability(mask, n_items, modalities, device):
    expected = {'v','t','all'} if len(modalities)==2 else {'v','t','a','vt','va','ta','all'}
    canonical = {'vt' if k=='tv' else k:np.asarray(v,dtype=np.int64) for k,v in mask.items()}
    if set(canonical)!=expected: raise ValueError('Unexpected missing-state mask keys')
    available = torch.ones(n_items,len(modalities),device=device,dtype=torch.bool)
    for key, ids in canonical.items():
        for col,m in enumerate(modalities):
            if key=='all' or m in key: available[ids,col]=False
    return available

def groups_for(directory, mask, n_items):
    tail = np.load(Path(directory)/'groups.npz')['tail'].astype(bool)
    assert tail.shape==(n_items,)
    groups = {'all':np.ones(n_items,dtype=bool),'tail':tail,'head':~tail}
    labels = {'t':'text_missing','v':'image_missing','all':'both_missing'} if 'a' not in mask else {
        't':'text_missing','v':'image_missing','a':'audio_missing','tv':'image_text_missing',
        'ta':'text_audio_missing','va':'image_audio_missing','all':'all_missing'}
    flags = {label:np.isin(np.arange(n_items),mask[key if key in mask else 'vt']) for key,label in labels.items()}
    if 'a' in mask:
        flags['single_missing']=flags['text_missing']|flags['image_missing']|flags['audio_missing']
        flags['two_missing']=flags['image_text_missing']|flags['text_audio_missing']|flags['image_audio_missing']
    flags['missing_any']=np.logical_or.reduce(list(flags.values()))
    flags['complete']=~flags['missing_any']
    for name,flag in flags.items():
        groups[name]=flag;groups['tail_'+name]=flag&tail;groups['head_'+name]=flag&~tail
    return groups

def build_model(dataset, data_root, mask_name, train, parameters, device):
    directory=Path(data_root)/dataset
    mask=np.load(directory/f'mask_{mask_name}.npy',allow_pickle=True).item()
    visual=torch.tensor(np.load(directory/'image_feat.npy'),device=device,dtype=torch.float32)
    text=torch.tensor(np.load(directory/'text_feat.npy'),device=device,dtype=torch.float32)
    audio=torch.tensor(np.load(directory/'audio_feat.npy'),device=device,dtype=torch.float32) if dataset=='tiktok' else None
    modalities=('v','t','a') if audio is not None else ('v','t')
    available=availability(mask,visual.shape[0],modalities,device)
    cfg=CompletionConfig(**{k:v for k,v in parameters.items() if k in CompletionConfig.__dataclass_fields__})
    model=CompletionRec(visual,text,available,train.inter_matrix(),cfg,audio=audio)
    return model,groups_for(directory,mask,visual.shape[0])

def apply_arm(parameters, arm):
    p=dict(parameters)
    if arm not in ARMS: raise ValueError(arm)
    if arm.startswith('mean'):
        p.update(fusion='mean',mean_fusion_strength=0.5 if arm.startswith('mean05') else 1.0)
    if 'no_completion' in arm:
        p.update(completion_block='identity',completion_weight=0.,completion_user_weight=0.,
                 single_missing_weight=0.,partial_missing_weight=0.,predictor_weight=0.,denoise_weight=0.)
    return p

def targets(loader):
    positives=loader.get_eval_items()
    return dict(users=loader.get_eval_users().numpy(),indptr=np.r_[0,np.cumsum([len(p) for p in positives])],items=np.concatenate(positives))

@torch.no_grad()
def ranking(model, loader):
    model.eval(); model.prepare_prediction(); ids=[]; scores=[]
    for interaction in loader:
        values=model.full_sort_predict(interaction)
        if not torch.isfinite(values).all(): raise FloatingPointError('Nonfinite prediction')
        masked=interaction[1];values[masked[0],masked[1]]=-1e10
        v,i=values.topk(50,dim=-1)
        assert not (i[masked[0]]==masked[1,:,None]).any(), 'Training positive in ranking'
        ids.append(i.cpu().numpy());scores.append(v.cpu().numpy())
    return np.concatenate(ids),np.concatenate(scores)

def exact_state(model, checkpoint):
    model.load_state_dict(checkpoint['state_dict'],strict=True)
    for name,v in checkpoint['state_dict'].items():
        actual=model.state_dict()[name].detach().cpu()
        if v.is_sparse:
            a,b=actual.coalesce(),v.coalesce()
            assert a.shape==b.shape and torch.equal(a.indices(),b.indices()) and torch.equal(a.values(),b.values()),name
        else: assert torch.equal(actual,v),name

def evaluate(model, loader, groups):
    ids,scores=ranking(model,loader)
    return ids,scores,GroupEvaluator(loader.get_eval_items(),groups).evaluate(ids)
