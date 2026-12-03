"""Diagnostic C00 descriptor ablation, TRAIN/VAL only; no image extraction."""
import csv
import json
import time
from pathlib import Path
import numpy as np
from src.classifiers.evaluate_1nn import evaluate_1nn

ROOT = Path(__file__).resolve().parents[2]
NAMES = ('color', 'lbp', 'glcm', 'hog', 'pooled_hog')
WIDTHS = (88, 50, 40, 8100, 36)
CASES = [('Colour only', (0,)), ('LBP only', (1,)), ('GLCM only', (2,)),
         ('HOG only', (3,)), ('Pooled HOG only', (4,)), ('Texture only', (1,2)),
         ('Colour + texture', (0,1,2)), ('Colour + texture + pooled HOG', (0,1,2,4)),
         ('All features', (0,1,2,3,4))]


def load_split(folder, split, count):
    X = np.load(folder/f'{split}_features.npy', allow_pickle=False)
    y = np.load(folder/f'{split}_labels.npy', allow_pickle=False)
    ids = (folder/f'{split}_ids.txt').read_text(encoding='utf-8').splitlines()
    with (ROOT/'data'/'manifests'/f'{split}.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    if X.shape != (count, sum(WIDTHS)) or X.dtype != np.float32 or not np.isfinite(X).all():
        raise ValueError(f'{split}: invalid combined matrix')
    if ids != [r['image_id'] for r in rows] or len(set(ids)) != count:
        raise ValueError(f'{split}: ID mismatch')
    if y.shape != (count,) or y.dtype.kind not in 'iu' or not np.array_equal(y, [int(r['label']) for r in rows]):
        raise ValueError(f'{split}: label mismatch')
    return X,y,ids


def balanced_1nn(X,y,V,v,widths=WIDTHS):
    """Same Euclidean 1-NN, but weight AFTER train-only scaling.

    Equal nominal total squared-distance weight for colour, texture, gradient.
    Each family uses a factor 1/sqrt(number of nonconstant TRAIN columns).
    Constant TRAIN columns are ignored in this diagnostic.
    """
    X=np.asarray(X,dtype=np.float64); V=np.asarray(V,dtype=np.float64)
    mean=X.mean(axis=0); scale=X.std(axis=0)
    active=(scale>0)&~np.all(X==X[0],axis=0)
    scale[~active]=1
    X=(X-mean)/scale; V=(V-mean)/scale
    edges=np.cumsum((0,*widths))
    info=[]
    for name,start,end in [('color',0,edges[1]),('texture',edges[1],edges[3]),('gradient',edges[3],edges[5])]:
        n=int(active[start:end].sum()); weight=1/np.sqrt(n) if n else 0.
        w=active[start:end]*weight
        X[:,start:end]*=w; V[:,start:end]*=w
        info.append(dict(family=name,active_columns=n,weight=float(weight)))
    pred=np.empty(len(v),dtype=y.dtype)
    for i,q in enumerate(V):
        d=X-q
        pred[i]=y[np.argmin(np.einsum('ij,ij->i',d,d))]
    return float(np.mean(pred==v)),pred,info


def main():
    folder=ROOT/'features'/'handcrafted'/'experiments'/'C00'
    report=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    if report.get('smoke') is not False or tuple(report['block_names'])!=NAMES or tuple(report['block_widths'])!=WIDTHS or report.get('config',{}).get('id')!='C00' or report.get('mrmr') is not False:
        raise ValueError('Unexpected C00 metadata or block layout')
    X,y,ti=load_split(folder,'train',2944); V,v,vi=load_split(folder,'val',736)
    if set(ti)&set(vi): raise ValueError('TRAIN/VAL overlap')
    edges=np.cumsum((0,*WIDTHS)); results=[]
    out=ROOT/'results'/'handcrafted_ablation'; out.mkdir(parents=True,exist_ok=True)
    for name,blocks in CASES:
        cols=np.concatenate([np.arange(edges[i],edges[i+1]) for i in blocks])
        start=time.perf_counter(); acc,pred=evaluate_1nn(X[:,cols],y,V[:,cols],v)
        results.append(dict(experiment=name,features=len(cols),accuracy=acc,correct=int(np.count_nonzero(pred==v)),val_count=len(v),seconds=time.perf_counter()-start))
        print(f'{name}: {acc:.4%} ({results[-1]["correct"]}/{len(v)}), {len(cols)} columns',flush=True)
        if name=='Colour only' and results[-1]['correct']!=80: raise ValueError('Colour reference mismatch (expected 80 correct)')
        if name=='All features' and results[-1]['correct']!=report['correct']: raise ValueError('Combined reference mismatch')
    start=time.perf_counter(); acc,pred,weights=balanced_1nn(X,y,V,v)
    results.append(dict(experiment='All features — family balanced',features=X.shape[1],accuracy=acc,correct=int(np.count_nonzero(pred==v)),val_count=len(v),seconds=time.perf_counter()-start))
    print(f'Family balanced: {acc:.4%} ({results[-1]["correct"]}/{len(v)})',flush=True)
    with (out/'comparison.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
    (out/'summary.json').write_text(json.dumps(dict(config='C00',mrmr=False,weights=weights,results=results),indent=2),encoding='utf-8')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,6)); bars=ax.barh([r['experiment'] for r in results],[100*r['accuracy'] for r in results]); ax.invert_yaxis(); ax.set_xlabel('VAL accuracy (%)'); ax.set_title('C00 descriptor contribution study'); ax.bar_label(bars,fmt='%.2f%%',padding=3); ax.set_xlim(0,max(5,max(100*r['accuracy'] for r in results)*1.2)); fig.tight_layout(); fig.savefig(out/'comparison.png',dpi=160); plt.close(fig)
    print('Saved:',out)

if __name__=='__main__': main()
