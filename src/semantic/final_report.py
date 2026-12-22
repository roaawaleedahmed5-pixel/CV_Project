"""Build reproducible final-model comparison tables and plots from saved predictions."""
from pathlib import Path
import csv
import json
import numpy as np
from PIL import Image, ImageDraw
from .data import digest, save, CACHE, COLORS, rows
from .paired import read_json, write_csv
from .report import canvas, label, gallery, INK, TEAL, BLUE, GRAY
from .metrics import confusion, scores

ROOT=Path('results/semantic_final')


def build():
    meta=read_json(ROOT/'test_predictions.json')
    if digest(ROOT/'test_predictions.npz')!=meta['sha256']:
        raise ValueError('Prediction archive changed')
    with np.load(ROOT/'test_predictions.npz',allow_pickle=False) as a:
        ids=a['image_ids'].tolist();pred=a['labels']
    if ids!=[r['image_id'] for r in rows('test')]:
        raise ValueError('Changed manifest order')
    with (ROOT/'paired_per_image.csv').open(newline='',encoding='utf-8-sig') as f:
        rec=list(csv.DictReader(f))
    if [r['image_id'] for r in rec]!=ids:
        raise ValueError('Comparison IDs changed')
    summary=dict(images=len(rec), models={})
    arrays={}
    for name,prefix in [('ResNet18','original_semantic'),('ResNet50','semantic'),('MaskRCNN','instance')]:
        hit=np.array([int(r[prefix+'_intersection']) for r in rec],np.int64)
        union=np.array([int(r[prefix+'_union']) for r in rec],np.int64)
        if (union<=0).any() or (hit<0).any() or (hit>union).any():
            raise ValueError('Invalid overlap counts')
        values=hit/union
        arrays[name]=(hit,union,values)
        summary['models'][name]=dict(intersection=int(hit.sum()),union=int(union.sum()),
            pooled_iou=float(hit.sum()/union.sum()),mean_image_iou=float(values.mean()),
            median_image_iou=float(np.median(values)),below_half=int((values<.5).sum()))
    old=read_json(ROOT/'member3_evidence/paired_summary.json')
    for model,key in [('ResNet18','semantic'),('MaskRCNN','instance')]:
        if summary['models'][model]['pooled_iou']!=old[key]['pooled_iou']:
            raise ValueError('Original published score mismatch')
    delta=arrays['MaskRCNN'][2]-arrays['ResNet50'][2]
    stats=dict(direction='Mask R-CNN minus ResNet-50 U-Net',
        instance_better=int((delta>0).sum()),semantic_better=int((delta<0).sum()),ties=int((delta==0).sum()),
        pooled_difference=summary['models']['MaskRCNN']['pooled_iou']-summary['models']['ResNet50']['pooled_iou'])
    rng=np.random.default_rng(42);draws=[]
    for _ in range(2000):
        ix=rng.integers(0,len(rec),len(rec))
        a,b,_=arrays['MaskRCNN'];c,d,_=arrays['ResNet50']
        draws.append(a[ix].sum()/b[ix].sum()-c[ix].sum()/d[ix].sum())
    stats['pooled_difference_ci95']=np.quantile(draws,[.025,.975]).tolist()
    stats['resampling']='2000 paired image bootstrap draws, seed 42, pooled ratios per draw'
    summary['comparison']=stats
    summary['source']='Member 3 frozen per-image overlap counts reused. Raw detector masks are not available locally.'
    save(ROOT/'paired_summary.json',summary)
    write_csv(ROOT/'paired_iou.csv',[dict(model=k,**v) for k,v in summary['models'].items()])
    im,dr=canvas(1380,760,'Final TEST comparison / shared pet-only target')
    x,y,w,h=105,155,500,440
    for t in np.linspace(0,1,6):
        xx=x+t*w;yy=y+(1-t)*h
        dr.line((xx,y,xx,y+h),fill='#D4DCE5');dr.line((x,yy,x+w,yy),fill='#D4DCE5')
        label(dr,xx,y+h+22,f'{t:.1f}',18);label(dr,x-28,yy,f'{t:.1f}',18)
    dr.line((x,y+h,x+w,y),fill=GRAY,width=2)
    for a,b in zip(arrays['ResNet50'][2],arrays['MaskRCNN'][2]):
        xx=x+a*w;yy=y+(1-b)*h;dr.ellipse((xx-2,yy-2,xx+2,yy+2),fill=TEAL)
    label(dr,x+w/2,y+h+62,'ResNet-50 U-Net pet IoU',23)
    label(dr,x+w/2,y-40,'Mask R-CNN pet IoU (vertical)',23)
    hist,edges=np.histogram(delta,bins=np.linspace(-1,1,41));left=755;top=155;ww=500;hh=440
    ymax=np.log10(max(hist)+1)
    for j,count in enumerate(hist):
        a=left+j*ww/40;b=left+(j+1)*ww/40-1;yy=top+hh*(1-np.log10(count+1)/ymax)
        dr.rectangle((a,yy,b,top+hh),fill=TEAL)
    dr.line((left+ww/2,top,left+ww/2,top+hh),fill=INK,width=2)
    for v in [-1,-.5,0,.5,1]:label(dr,left+(v+1)/2*ww,top+hh+25,f'{v:.1f}',18)
    label(dr,left+ww/2,top-40,'Per-image difference / log10(count + 1)',23)
    label(dr,left+ww/2,top+hh+65,'Mask R-CNN minus ResNet-50 U-Net',22)
    label(dr,690,720,'Same 3,669 TEST images. Above diagonal / positive difference favours Mask R-CNN.',22,GRAY)
    im.save(ROOT/'paired_comparison.png')
    cache=np.load(CACHE/'test.npy',mmap_mode='r');cm=np.zeros((3,3),np.int64)
    for start in range(0,len(pred),64):cm+=confusion(cache[start:start+64,...,3],pred[start:start+64])
    if cm.tolist()!=read_json(ROOT/'test.json')['confusion']:
        raise ValueError('Saved labels fail independent confusion audit')
    examples=[]
    for i in [0,800,1850,2850]:
        examples.append((ids[i],[cache[i,...,:3],COLORS[cache[i,...,3]],COLORS[pred[i]]]))
    gallery((ROOT/'predictions.png').resolve(),examples,['Photo','Ground truth','ResNet-50 U-Net'])
    im,dr=canvas(1120,700,'Final ResNet-50 U-Net / TEST confusion')
    percent=cm/cm.sum(1,keepdims=True)*100
    for i,cls in enumerate(['Pet','Background','Border']):
        label(dr,120,205+i*140,cls,22)
        label(dr,320+i*245,110,cls,22)
        for j in range(3):
            c=int(245-percent[i,j]*1.5)
            dr.rectangle((200+j*245,145+i*140,435+j*245,275+i*140),fill=(c,235,230))
            label(dr,320+j*245,205+i*140,f'{percent[i,j]:.1f}%',27,INK,True)
    label(dr,560,630,'Rows are true labels. Columns are predicted labels. Values are row percentages.',20,GRAY)
    im.save(ROOT/'confusion.png')
    save(ROOT/'saved_prediction_audit.json',dict(images=len(ids),confusion=cm.tolist(),**scores(cm),
        prediction_sha256=meta['sha256'],comparison_rows_verified=True))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':build()
