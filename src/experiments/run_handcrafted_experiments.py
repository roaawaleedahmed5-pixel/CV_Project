"""Shared preprocessing study, TRAIN/VAL only, before mRMR."""
import argparse
import csv
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
from src.data_loader import load_rgb
from src.descriptors.color.color_descriptor import color_descriptor
from src.descriptors.texture.texture_descriptor import extract_lbp, extract_glcm
from src.descriptors.hog.hog_descriptor import hog_and_pooled
from src.classifiers.evaluate_1nn import evaluate_1nn
from src.experiments.run_descriptor_ablation import balanced_1nn
from src.preprocessing.experiment_configs import CONFIGS, BLOCKED, prepare
from src.experiments.run_color_experiments import ROOT, rows_for, validate_saved, dictionary
from src.descriptors.color.extract_color_features import feature_dictionary


def widths(size):
    return (88, 50, 40, ((size // 8)-1)**2 * 36, 36)


def combine(blocks, size):
    expected = widths(size)
    for b, n in zip(blocks, expected, strict=True):
        if b.ndim != 2 or b.shape[1] != n or b.dtype != np.float32 or not np.isfinite(b).all():
            raise ValueError(f'Invalid block; expected float32 with {n} columns')
    return np.concatenate(blocks, axis=1)


def color_cache(config, split, ids, labels):
    folder = ROOT/'features'/'color'/('baseline_128' if config.id=='C00' else f'experiments/{config.id}')
    expected = feature_dictionary() if config.id=='C00' else dictionary(config)
    if json.loads((folder/'feature_dictionary.json').read_text(encoding='utf-8')) != expected:
        raise ValueError(f'{folder}: dictionary mismatch')
    report = json.loads((folder/'extraction_summary.json').read_text(encoding='utf-8'))
    if report.get('smoke') or (config.id!='C00' and report.get('config')!=config.metadata()):
        raise ValueError(f'{folder}: metadata mismatch')
    X = validate_saved(folder, split, ids, labels)
    if np.any(X[:,24:]<0) or np.any(X[:,24:]>1):
        raise ValueError('Invalid color histogram')
    return X


def extract(config, split, raw_root, smoke):
    rows, ids, y = rows_for(split, 10 if smoke else None)
    if not smoke and len(rows) != {'train':2944,'val':736}[split]:
        raise ValueError('Unexpected manifest count')
    cached = None if smoke else color_cache(config, split, ids, y)
    blocks = [np.empty((len(rows),n),np.float32) for n in widths(config.size)]
    elapsed = 0.0
    for i,row in enumerate(rows):
        rgb = load_rgb(raw_root/row['image_relative_path'])
        start = time.perf_counter()
        image = prepare(rgb,config)
        c = color_descriptor(image) if cached is None else cached[i]
        lbp, glcm = extract_lbp(image), extract_glcm(image)
        hog, pooled = hog_and_pooled(image)
        elapsed += time.perf_counter()-start
        for dest,v in zip(blocks,(c,lbp,glcm,hog,pooled),strict=True):
            if v.shape != (dest.shape[1],) or v.dtype != np.float32 or not np.isfinite(v).all():
                raise ValueError(f'Invalid descriptor: {row["image_id"]}')
            dest[i]=v
        if (i+1)%250==0 or i+1==len(rows): print(f'{config.id} {split}: {i+1}/{len(rows)}',flush=True)
    return combine(blocks,config.size), y, ids, elapsed


def run(config, raw_root, base, smoke):
    dest=base/config.id
    if dest.exists(): raise FileExistsError(f'{dest} already exists; move it aside before rerunning')
    with tempfile.TemporaryDirectory(dir=base) as temp:
        folder=Path(temp)/'complete'; folder.mkdir()
        data={}
        report={'config':config.metadata(),'smoke':smoke,'block_names':['color','lbp','glcm','hog','pooled_hog'],'block_widths':list(widths(config.size)), 'classifier':'Member 5 train-standardised Euclidean 1-NN','mrmr':False,'color_source':'fresh' if smoke else 'verified cache'}
        for split in ('train','val'):
            X,y,ids,elapsed=extract(config,split,raw_root,smoke)
            data[split]=(X,y,ids)
            np.save(folder/f'{split}_features.npy',X)
            np.save(folder/f'{split}_labels.npy',y)
            (folder/f'{split}_ids.txt').write_text('\n'.join(ids)+'\n',encoding='utf-8')
            report[split]={'shape':list(X.shape),'matrix_bytes':X.nbytes,'extraction_seconds':elapsed,'timing_boundary':'preparation + freshly computed descriptors; full runs exclude cached color calculation and image I/O'}
        X,y,_=data['train']; V,v,ids=data['val']
        start=time.perf_counter(); accuracy,pred=evaluate_1nn(X,y,V,v)
        report.update(accuracy=float(accuracy),correct=int(np.count_nonzero(pred==v)),evaluation_seconds=time.perf_counter()-start)
        with (folder/'val_predictions.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(['image_id','label','prediction']); w.writerows(zip(ids,v,pred))
        (folder/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        folder.rename(dest)
    print(f'{config.id}: {accuracy:.4%}, {report["correct"]}/{len(v)}, {V.shape[1]} columns',flush=True)


def score_balanced(folder, config, smoke):
    report = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    if (report['config'] != config.metadata() or report['smoke'] != smoke
            or report['block_widths'] != list(widths(config.size))
            or report['block_names'] != ['color','lbp','glcm','hog','pooled_hog']
            or report['mrmr'] is not False):
        raise ValueError(f'{folder}: incompatible metadata')
    data = {}
    for split in ('train','val'):
        _, ids, y = rows_for(split, 10 if smoke else None)
        X = np.load(folder/f'{split}_features.npy', allow_pickle=False)
        labels = np.load(folder/f'{split}_labels.npy', allow_pickle=False)
        saved_ids = (folder/f'{split}_ids.txt').read_text(encoding='utf-8').splitlines()
        if (X.shape != (len(ids),sum(widths(config.size))) or X.dtype != np.float32
                or not np.isfinite(X).all() or labels.dtype != np.int64
                or not np.array_equal(labels,y) or saved_ids != ids):
            raise ValueError(f'{folder}/{split}: invalid saved features or alignment')
        data[split] = (X,y,ids)
    X,y,ti = data['train']; V,v,vi = data['val']
    if set(ti)&set(vi): raise ValueError('TRAIN/VAL overlap')
    start = time.perf_counter()
    acc,pred,weights = balanced_1nn(X,y,V,v,widths(config.size))
    result = dict(accuracy=acc,correct=int(np.count_nonzero(pred==v)),
                  weights=weights,seconds=time.perf_counter()-start,
                  method='TRAIN standardization then inverse sqrt active family width; constant TRAIN columns ignored')
    with (folder/'val_predictions_balanced.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['image_id','label','prediction']); w.writerows(zip(vi,v,pred))
    report['balanced'] = result
    tmp=folder/'summary.json.tmp'; tmp.write_text(json.dumps(report,indent=2),encoding='utf-8'); tmp.replace(folder/'summary.json')
    print(f'{config.id}: original {report["accuracy"]:.4%}; balanced {acc:.4%} ({result["correct"]}/{len(v)})',flush=True)


def summarize(base):
    reports=[]
    for key in CONFIGS:
        path=base/key/'summary.json'
        if path.exists(): reports.append(json.loads(path.read_text(encoding='utf-8')))
    if not reports: return
    with (base/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['config','operation','resolution','features','val_accuracy','correct','val_count','balanced_accuracy','balanced_correct'])
        for r in reports:
            b=r.get('balanced',{})
            w.writerow([r['config']['id'],r['config']['operation'],r['config']['size'],sum(r['block_widths']),r['accuracy'],r['correct'],r['val']['shape'][0],b.get('accuracy',''),b.get('correct','')])
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,5)); x=np.arange(len(reports)); a=[100*r['accuracy'] for r in reports]; b=[100*r.get('balanced',{}).get('accuracy',float('nan')) for r in reports]
    ax.bar(x-.19,a,.38,label='Original 1-NN'); ax.bar(x+.19,b,.38,label='Family balanced'); ax.set_xticks(x,[r['config']['id'] for r in reports]); ax.set_ylabel('VAL accuracy (%)'); ax.set_title('Handcrafted preprocessing comparison'+(' — smoke only' if reports[0]['smoke'] else '')); ax.legend(); fig.tight_layout(); fig.savefig(base/'comparison.png',dpi=150); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--configs',nargs='+',choices=list(CONFIGS),default=list(CONFIGS))
    p.add_argument('--smoke',action='store_true'); p.add_argument('--summary-only',action='store_true')
    p.add_argument('--raw-root',type=Path,default=Path(os.environ.get('PET_RAW_ROOT',ROOT/'data'/'raw')))
    a=p.parse_args(); base=ROOT/'features'/'handcrafted'/('smoke' if a.smoke else 'experiments'); base.mkdir(parents=True,exist_ok=True)
    if not a.summary_only:
        for key in dict.fromkeys(a.configs):
            if (base/key/'summary.json').exists():
                print(f'{key}: existing feature matrices; reusing')
            else:
                run(CONFIGS[key],a.raw_root,base,a.smoke)
            score_balanced(base/key, CONFIGS[key], a.smoke)
    summarize(base)


if __name__=='__main__': main()
