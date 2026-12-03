"""Export final raw colour features, not standardized, in manifest order."""
import argparse
import hashlib
import json
import os
import platform
import tempfile
import time
from pathlib import Path
import numpy as np
import cv2
import PIL
from src.preprocessing.final import ROOT, SELECTION, RECIPES, prepare_selected
from src.data_loader import load_rgb
from src.descriptors.color.color_descriptor import color_descriptor
from src.descriptors.color.extract_color_features import feature_dictionary
from src.experiments.run_color_experiments import rows_for, validate_saved

COUNTS = {'train':2944,'val':736,'test':3669}

def export(raw, config, smoke):
    out = ROOT/'features'/'color'/(f'final_{config["id"]}_smoke' if smoke else f'final_{config["id"]}')
    if out.exists():
        raise FileExistsError(f'{out} already exists; preserve it or move it aside explicitly.')
    out.parent.mkdir(parents=True,exist_ok=True)
    report = dict(config=config, smoke=smoke, bins=16, python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__, pillow=PIL.__version__, platform=platform.platform(), processor=platform.processor(), splits={})
    dictionary=feature_dictionary()
    for e in dictionary:
        e['preprocessing']=config
        e['resolution']=config['resolution']
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        p=Path(tmp)/'complete'; p.mkdir()
        # Smoke does not touch TEST. Full export only extracts TEST; no classification.
        splits=('train','val') if smoke else tuple(COUNTS)
        seen=set()
        for split in splits:
            rows,ids,y=rows_for(split,10 if smoke else None)
            if len(rows)!=(10 if smoke else COUNTS[split]): raise ValueError('Wrong manifest count')
            if seen.intersection(ids): raise ValueError('Split overlap')
            seen.update(ids)
            X=np.empty((len(rows),88),np.float32); seconds=0.
            for i,row in enumerate(rows):
                rgb=load_rgb(raw/row['image_relative_path']); start=time.perf_counter()
                v=color_descriptor(prepare_selected(rgb,config),bins=16); seconds+=time.perf_counter()-start
                if v.shape!=(88,) or v.dtype!=np.float32 or not np.isfinite(v).all(): raise ValueError(f'Invalid vector {ids[i]}')
                X[i]=v
                if (i+1)%250==0 or i+1==len(rows): print(f'{split}: {i+1}/{len(rows)}',flush=True)
            np.save(p/f'{split}_features.npy',X); np.save(p/f'{split}_labels.npy',y)
            (p/f'{split}_ids.txt').write_text('\n'.join(ids)+'\n',encoding='utf-8')
            validate_saved(p,split,ids,y)
            # Compare TRAIN/VAL with the previously evaluated combined block.
            if not smoke and split!='test':
                base='experiments' if config['id']=='C07' else 'round3'
                cache=ROOT/'features'/'handcrafted'/base/config['id']
                old=np.load(cache/f'{split}_features.npy',allow_pickle=False,mmap_mode='r')
                old_ids=(cache/f'{split}_ids.txt').read_text(encoding='utf-8').splitlines()
                old_y=np.load(cache/f'{split}_labels.npy',allow_pickle=False)
                if old_ids!=ids or not np.array_equal(old_y,y) or old.shape[0]!=len(ids) or not np.allclose(X,old[:,:88],rtol=1e-6,atol=1e-7): raise ValueError('Final colour differs from selected experiment')
            report['splits'][split]=dict(shape=list(X.shape),dtype=str(X.dtype),matrix_bytes=X.nbytes,extraction_seconds=seconds,mean_ms_per_image=1000*seconds/len(rows),timing_boundary='resize + selected operations + colour descriptor; excludes image loading and saving',manifest_sha256=hashlib.sha256((ROOT/'data'/'manifests'/f'{split}.csv').read_bytes()).hexdigest())
        (p/'feature_dictionary.json').write_text(json.dumps(dictionary,indent=2),encoding='utf-8')
        (p/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
        (p/'extraction_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        (p/'sha256.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(p.iterdir())},indent=2),encoding='utf-8')
        p.rename(out)
    print('Saved:',out)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--config',choices=['both',*RECIPES],default='both'); p.add_argument('--smoke',action='store_true'); p.add_argument('--raw-root',type=Path,default=Path(os.environ.get('PET_RAW_ROOT',ROOT/'data'/'raw'))); a=p.parse_args()
    for key in (('C21','C07') if a.config=='both' else (a.config,)):
        export(a.raw_root,RECIPES[key],a.smoke)
if __name__=='__main__':main()
