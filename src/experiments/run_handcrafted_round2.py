"""Targeted second-round preprocessing study. TRAIN/VAL only, no mRMR."""
import argparse
import csv
import json
import os
import tempfile
import time
from pathlib import Path
from dataclasses import dataclass

import numpy as np
from src.preprocessing.experiment_configs import Config, CONFIGS as ROUND1, prepare
from src.preprocessing.baseline import baseline_preprocessing
from src.preprocessing.mean_filter import mean_filter
from src.preprocessing.gaussian_filter import gaussian_filter
from src.preprocessing.median_filter import median_filter
from src.preprocessing.contrast_stretching import contrast_stretch
from src.preprocessing.histogram_equalisation import histogram_equalise
from src.preprocessing.intensity_normalisation import normalise_intensity
from src.experiments.run_handcrafted_experiments import widths, score_balanced
from src.experiments.run_color_experiments import ROOT, rows_for
from src.data_loader import load_rgb
from src.descriptors.color.color_descriptor import color_descriptor
from src.descriptors.texture.texture_descriptor import extract_lbp, extract_glcm
from src.descriptors.hog.hog_descriptor import hog_and_pooled
from src.classifiers.evaluate_1nn import evaluate_1nn

NAMES = ['color', 'lbp', 'glcm', 'hog', 'pooled_hog']

@dataclass(frozen=True)
class Recipe:
    id: str
    size: int
    steps: tuple

    def metadata(self):
        return dict(id=self.id, size=self.size, resolution=[self.size,self.size],
                    interpolation='bicubic', aspect_ratio_policy='stretch',
                    operation=' + '.join(s.operation for s in self.steps) or 'none',
                    steps=[dict(operation=s.operation,kernel_size=s.kernel_size,sigma=s.sigma,mode=s.mode) for s in self.steps],
                    order='resize then listed operations',
                    intensity_normalisation='per-image global RGB z-score' if any(s.operation=='intensity_normalisation' for s in self.steps) else None)


def step(op, **kwargs):
    return Config('step', operation=op, **kwargs)


RECIPES = {r.id:r for r in (
    Recipe('C09',96,(step('mean',kernel_size=3),)),
    Recipe('C10',96,(step('gaussian',kernel_size=3,sigma=.5),)),
    Recipe('C11',96,(step('median',kernel_size=3),)),
    Recipe('C12',96,(step('contrast_stretching',mode='hsv_value'),)),
    Recipe('C13',96,(step('histogram_equalisation',mode='hsv_value'),)),
    Recipe('C14',96,(step('intensity_normalisation'),)),
    Recipe('C15',64,(step('contrast_stretching',mode='hsv_value'),)),
    Recipe('C16',128,(step('gaussian',kernel_size=3,sigma=.5),)),
    # Completes the resolution-versus-Gaussian-strength comparison.
    Recipe('C17',96,(step('gaussian',kernel_size=7,sigma=1.0),)),
)}


def prepare_recipe(rgb, recipe):
    # Existing filters expect uint8. Normalisation must be last.
    ops=[s.operation for s in recipe.steps]
    if 'intensity_normalisation' in ops and (ops[-1]!='intensity_normalisation' or ops.count('intensity_normalisation')!=1):
        raise ValueError('Intensity normalisation must occur once and last')
    image=baseline_preprocessing(rgb,size=recipe.size)
    for s in recipe.steps:
        if s.operation=='mean': image=mean_filter(image,kernel_size=s.kernel_size)
        elif s.operation=='gaussian': image=gaussian_filter(image,kernel_size=s.kernel_size,sigma=s.sigma)
        elif s.operation=='median': image=median_filter(image,kernel_size=s.kernel_size)
        elif s.operation=='contrast_stretching': image=contrast_stretch(image,mode=s.mode)
        elif s.operation=='histogram_equalisation': image=histogram_equalise(image)
        elif s.operation=='intensity_normalisation': image=normalise_intensity(image)
        else: raise ValueError(f'Unsupported operation: {s.operation}')
    return image


def extract(recipe, split, root, smoke):
    rows,ids,y=rows_for(split,10 if smoke else None)
    if len(rows)!=(10 if smoke else {'train':2944,'val':736}[split]): raise ValueError('Unexpected manifest count')
    w=widths(recipe.size); X=np.empty((len(rows),sum(w)),np.float32)
    seconds=0.
    for i,row in enumerate(rows):
        rgb=load_rgb(root/row['image_relative_path']); start=time.perf_counter()
        im=prepare_recipe(rgb,recipe)
        c=color_descriptor(im); l=extract_lbp(im); g=extract_glcm(im); h,p=hog_and_pooled(im)
        seconds+=time.perf_counter()-start
        for v,n in zip((c,l,g,h,p),w,strict=True):
            if v.shape!=(n,) or v.dtype!=np.float32 or not np.isfinite(v).all(): raise ValueError(f'Bad vector: {ids[i]}')
        if not np.allclose(c[24:].reshape(4,16).sum(axis=1),1,atol=1e-6): raise ValueError('Invalid colour histogram')
        X[i]=np.concatenate((c,l,g,h,p))
        if (i+1)%250==0 or i+1==len(rows): print(f'{recipe.id} {split}: {i+1}/{len(rows)}',flush=True)
    return X,y,ids,seconds


def run(recipe,raw,base,smoke):
    dest=base/recipe.id
    if dest.exists(): raise FileExistsError(f'{dest} exists without complete summary; inspect before rerun')
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        folder=Path(tmp)/'complete'; folder.mkdir()
        report=dict(config=recipe.metadata(),smoke=smoke,block_names=NAMES,block_widths=list(widths(recipe.size)),mrmr=False,color_source='fresh',classifier='Member 5 train-standardised Euclidean 1-NN')
        data={}
        for split in ('train','val'):
            X,y,ids,sec=extract(recipe,split,raw,smoke); data[split]=(X,y,ids)
            np.save(folder/f'{split}_features.npy',X); np.save(folder/f'{split}_labels.npy',y)
            (folder/f'{split}_ids.txt').write_text('\n'.join(ids)+'\n',encoding='utf-8')
            report[split]=dict(shape=list(X.shape),matrix_bytes=X.nbytes,extraction_seconds=sec,timing_boundary='resize + all operations + all five descriptor blocks; excludes loading/saving')
        X,y,ti=data['train']; V,v,vi=data['val']
        if set(ti)&set(vi): raise ValueError('TRAIN/VAL overlap')
        start=time.perf_counter(); acc,pred=evaluate_1nn(X,y,V,v)
        report.update(accuracy=float(acc),correct=int(np.count_nonzero(pred==v)),evaluation_seconds=time.perf_counter()-start)
        with (folder/'val_predictions.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.writer(f); writer.writerow(['image_id','label','prediction']); writer.writerows(zip(vi,v,pred))
        (folder/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        # Validate and score both methods before publishing.
        score_balanced(folder,recipe,smoke)
        folder.rename(dest)


def summarize(base,smoke):
    old=ROOT/'features'/'handcrafted'/('smoke' if smoke else 'experiments')
    reports=[]
    for folder,configs in ((old,ROUND1),(base,RECIPES)):
        for key,c in configs.items():
            path=folder/key/'summary.json'
            if not path.exists(): continue
            r=json.loads(path.read_text(encoding='utf-8'))
            if r.get('smoke')!=smoke or r.get('config')!=c.metadata() or r.get('block_widths')!=list(widths(c.size)) or r.get('block_names')!=NAMES or r.get('mrmr') is not False: raise ValueError(f'Inconsistent summary: {path}')
            if 'balanced' not in r: continue
            if r['val']['shape'][0]!=(10 if smoke else 736): raise ValueError(f'Invalid VAL count: {path}')
            reports.append(dict(config=key,operation=r['config']['operation'],resolution=c.size,features=sum(r['block_widths']),original_accuracy=r['accuracy'],original_correct=r['correct'],balanced_accuracy=r['balanced']['accuracy'],balanced_correct=r['balanced']['correct'],val_count=r['val']['shape'][0],train_extraction_seconds=r['train']['extraction_seconds'],val_extraction_seconds=r['val']['extraction_seconds'],timing_boundary=r['train']['timing_boundary']))
    if not reports:return
    with (base/'comparison_all_rounds.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(reports[0]));w.writeheader();w.writerows(reports)
    import matplotlib.pyplot as plt
    x=np.arange(len(reports)); fig,ax=plt.subplots(figsize=(13,5))
    ax.bar(x-.2,[100*r['original_accuracy'] for r in reports],.4,label='Original 1-NN');ax.bar(x+.2,[100*r['balanced_accuracy'] for r in reports],.4,label='Family balanced')
    ax.set_xticks(x,[r['config'] for r in reports]);ax.set_ylabel('VAL accuracy (%)');ax.set_title('Shared preprocessing — both rounds'+(' (smoke only)' if smoke else ''));ax.legend();fig.tight_layout();fig.savefig(base/'comparison_all_rounds.png',dpi=150);plt.close(fig)
    if not smoke:
        for metric in ('original_accuracy','balanced_accuracy'):
            best=max(reports,key=lambda r:r[metric]); print(f'Best observed {metric}: {best["config"]} {best[metric]:.4%} (provisional)',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--configs',nargs='+',choices=list(RECIPES),default=list(RECIPES));p.add_argument('--smoke',action='store_true');p.add_argument('--summary-only',action='store_true');p.add_argument('--raw-root',type=Path,default=Path(os.environ.get('PET_RAW_ROOT',ROOT/'data'/'raw')));a=p.parse_args()
    base=ROOT/'features'/'handcrafted'/('round2_smoke' if a.smoke else 'round2');base.mkdir(parents=True,exist_ok=True)
    if not a.summary_only:
        for key in dict.fromkeys(a.configs):
            r=RECIPES[key];dest=base/key
            if (dest/'summary.json').exists():
                print(f'{key}: existing matrices; verifying and rescoring');score_balanced(dest,r,a.smoke)
            else:run(r,a.raw_root,base,a.smoke)
            summarize(base,a.smoke)
    else:summarize(base,a.smoke)

if __name__=='__main__':main()
