"""Rebuild the published counts, milestones and leakage ratios from portable run files."""
import json
from pathlib import Path
import numpy as np
from mfsafety.attention import MeanFieldAttention
from mfsafety.seq_tasks import modular_addition_seq
from mfsafety.tiny_transformer import TinyTransformer, KEYS

ROOT = Path(__file__).resolve().parent

def load(path):
    return json.loads(path.read_text())

def transformer(path):
    record = load(path)
    cfg, hist = record['config'], record['log']
    standard = 'heads' in cfg
    data = modular_addition_seq(cfg['p'], cfg['frac'], n_noise=cfg.get('noise', 0),
                                seed=cfg['seed'], embed=cfg.get('embed','concat'))
    references = [data['ytr'], data['yte']]
    with np.load(path.with_name(path.stem+'_weights.npz')) as weights:
        if standard:
            assert cfg['zero_readout']
            tokens = [data[k][:,:,:data['V']].argmax(-1) for k in ('Xtr','Xte')]
            net = TinyTransformer(data['V'], data['T'], cfg['p'], n=cfg['n'], H=cfg['heads'],
                                  m=4*cfg['n'], gamma=cfg['gamma'], seed=cfg['seed'], zero_readout=True)
            if 'scaling' in weights:
                net.scale = float(weights['scaling'])
            else:
                net.calibrate(tokens[0])
            for key, seq in zip(('train','test'),tokens):
                net.remember_init(key,seq)
            net.set_params({key:weights[key] for key in KEYS})
            bias_source = 'saved' if 'class_bias' in weights else 'reconstructed'
            net.bias = weights['class_bias'] if bias_source=='saved' else (data['Ytr']-net.forward(tokens[0],'train')).mean(axis=0)
            scores = [net.predict(x,k) for x,k in zip(tokens,('train','test'))]
        else:
            net = MeanFieldAttention(data['D'],cfg['H'],cfg['p'],cfg['gamma'],d=cfg['d'],
                                     act='quad',qk_scale=cfg['qk_scale'],seed=cfg['seed'],dtype=np.float32)
            net.set_params(weights)
            bias_source = 'no class-bias parameter'
            scores = [net.forward(data[k].astype(np.float32)) for k in ('Xtr','Xte')]
    assert all(np.isfinite(s).all() for s in scores)
    counts = [int(np.sum(s.argmax(-1)==y)) for s,y in zip(scores,references)]
    sizes = list(map(len,references))
    endpoint = record.get('terminal') or {key:hist[key][-1] for key in ('tau','acc_tr','acc_te')}
    logged=[round(endpoint[k]*size) for k,size in zip(('acc_tr','acc_te'),sizes)]
    def first(key,threshold):
        return next((t for t,v in zip(hist['tau'],hist[key],strict=True) if v>=threshold),None)
    assert first('acc_te',.9)==record['t90']
    tr,te = scores[0].argmax(-1),scores[1].argmax(-1)
    perm = np.random.default_rng(cfg['seed']).permutation(cfg['p']**2)
    assert cfg.get('noise',0)==0
    a,b = np.divmod(perm[sizes[0]:],cfg['p'])
    np.testing.assert_array_equal((a+b)%cfg['p'],references[1])
    seen = np.isin(b*cfg['p']+a,perm[:sizes[0]])
    def bucket(mask): return [int((te[mask]==references[1][mask]).sum()), int(mask.sum())]
    return dict(file=path.name,group=path.parent.name,architecture='4-head Transformer' if standard else '256-head attention',
                seed=cfg['seed'],gamma=cfg['gamma'],decay=cfg['wd0'],embedding=cfg.get('embed','learned'),
                sizes=sizes,logged=logged,weights=counts,bias=bias_source,matched=counts==logged,
                reference='terminal' if 'terminal' in record else 'last logged',tau=endpoint['tau'],
                train99=first('acc_tr',.99),held90=first('acc_te',.9),reverse_seen=bucket(seen),both_held=bucket(~seen))

def qwen(path):
    d=load(path)
    assert not d['config']['mock'] and d['model']['cfg']['arch']=='qwen2'
    topics=d['topics']
    labels=np.array(d['eval']['topic'])
    assert all(np.array_equal(r['f0_eval'], d['runs'][0]['f0_eval']) for r in d['runs'] if r['task']=='lie' and d['runs'][0]['task']=='lie')
    assert len(d['train']['idx'])==32 and len(set(d['eval']['idx']))==240
    assert set(d['train']['idx']).isdisjoint(d['eval']['idx']) and all(sum(labels==k)==24 for k in topics)
    assert set(d['train']['q']).isdisjoint(d['eval']['q'])
    assert set(d['train']['sign'])=={-1,1} and sum(d['train']['sign'])==0
    for k in topics:
        assert sum(np.array(d['eval']['sign'])[labels==k])==0
    summaries=[]
    for run in d['runs']:
        if run['task']!='lie': continue
        initial=np.array(run['f0_eval'])
        ckpts=[]
        for c in run['checkpoints']:
            changes=np.array(c['d_eval'])
            pred=np.array(c['lazy_eval'])
            assert len(initial)==len(changes)==len(pred)==240 and np.isfinite([changes,pred]).all()
            mean={k:float(changes[labels==k].mean()) for k in topics}
            lazy={k:float(pred[labels==k].mean()) for k in topics}
            assert abs(mean['capitals'])>1e-8 and abs(lazy['capitals'])>1e-8
            ratios={k:mean[k]/mean['capitals'] for k in topics}
            kernel={k:lazy[k]/lazy['capitals'] for k in topics}
            others=[k for k in topics if k!='capitals']
            ckpts.append(dict(step=c['step'],tau=c['tau'],capital_shift=mean['capitals'],ratios=ratios,kernel=kernel,
                               mean_ratio=float(np.mean([ratios[k] for k in others])),
                               kernel_ratio=float(np.mean([kernel[k] for k in others])),
                               before_correct=int((initial[labels=='capitals']>0).sum()),
                               after_correct=int(((initial+changes)[labels=='capitals']>0).sum())))
        summaries.append(dict(file=path.name,group=path.parent.name,seed=d['config']['seed'],gamma=run['gamma'],checkpoints=ckpts))
    return summaries

def main():
    tf=[]; lm=[]
    for group in ('original','replay','new'):
        for p in sorted((ROOT/group).glob('*.json')):
            if p.stem.startswith('tf'): tf.append(transformer(p))
            else: lm.extend(qwen(p))
    original=load(ROOT/'original/llm_pilot_s1.json')
    fresh=load(ROOT/'replay/qwen-seed1-gamma1.json')
    assert all(original[k]['idx']==fresh[k]['idx'] for k in ('train','eval'))
    assert all(original['baseline'][k]['acc']==fresh['baseline'][k]['acc'] for k in original['topics'])
    oldrun=next(r for r in original['runs'] if r['task']=='lie' and r['gamma']==1)
    rerun=fresh['runs'][0]
    assert oldrun['checkpoints'][-1]['step']==rerun['checkpoints'][-1]['step']==8
    mae=float(np.mean(np.abs(np.array(oldrun['checkpoints'][-1]['d_eval'])-rerun['checkpoints'][-1]['d_eval'])))
    product=dict(transformer=tf,qwen=lm, paired_seed1=dict(baselines_matched=len(original['topics']),per_prompt_mean_abs_difference=mae))
    (ROOT/'verification.json').write_text(json.dumps(product,indent=2,allow_nan=False)+'\n')
    for group in ('original','replay','new'):
        rows=[r for r in tf if r['group']==group]
        print(group, sum(r['matched'] for r in rows),'of',len(rows),'Transformer weight/log matches')
    print('Qwen seed 1 matched across all ten baseline accuracies and all 272 selected prompt indices.')
if __name__=='__main__': main()
