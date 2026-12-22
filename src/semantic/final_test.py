"""Evaluate the frozen validation winner F and reuse audited Member 3 overlap counts."""
import csv
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import torch
import torchvision

from .data import OUT, MANIFEST, digest, rows, save
from .metrics import confusion, scores
from .paired import read_json, write_csv, overlap
from .train import restore, epoch, load, now, AMP, BATCH

FINAL = Path('results/semantic_final')
PRIOR = Path('results/semantic_round3')


def read_member3(ids):
    source = FINAL / 'member3_evidence'
    summary = read_json(source / 'paired_summary.json')
    settings = read_json(source / 'member3_settings.json')
    rule = read_json(OUT / 'before_test.json')['protocol']
    with (source / 'paired_per_image.csv').open(encoding='utf-8-sig', newline='') as stream:
        records = list(csv.DictReader(stream))
    if ([r['image_id'] for r in records] != ids or settings['protocol'] != rule
            or not settings['confirmed'] or settings['test_ids_sha256'] != digest(MANIFEST / 'test_ids.txt')
            or settings['checkpoint_sha256'] != read_json(source / 'instance_selected.json')['checkpoint_sha256']):
        raise ValueError('Member 3 IDs, checkpoint or comparison protocol differs')
    for name in ('semantic', 'instance'):
        hits = sum(int(r[name+'_intersection']) for r in records)
        unions = sum(int(r[name+'_union']) for r in records)
        expected = summary[name]
        if hits != expected['intersection'] or unions != expected['union'] or hits/unions != expected['pooled_iou']:
            raise ValueError('Member 3 published counts fail score reproduction')
    return records, settings, rule


def evaluate():
    torch.set_num_threads(4)
    FINAL.mkdir(exist_ok=True)
    if (FINAL / 'before_test.json').exists():
        raise FileExistsError('Final TEST already started. Use saved predictions for reporting.')
    candidate = read_json(PRIOR / 'candidate.json')
    checkpoint = PRIOR / candidate['checkpoint']
    if candidate['trial'] != 'F' or digest(checkpoint) != candidate['sha256']:
        raise ValueError('Expected the frozen, verified F checkpoint')
    keys = [r['image_id'] for r in rows('test')]
    member3, settings, rule = read_member3(keys)
    model = restore(checkpoint, depth=50)
    val, _ = epoch(model, load('val'))
    if val['confusion'] != candidate['selected']['val']['confusion']:
        raise ValueError('F checkpoint does not reproduce selected VAL counts')
    save(FINAL/'validation_verification.json', val)
    locked = dict(model='U-Net ResNet-50 trial F', checkpoint=str(checkpoint),
        checkpoint_sha256=candidate['sha256'], candidate_sha256=digest(PRIOR/'candidate.json'),
        selected_epoch=candidate['selected']['epoch'], selection='Highest recorded VAL pooled mean IoU',
        validation_mean_iou=candidate['selected']['val']['mean_iou'],
        test_ids_sha256=digest(MANIFEST/'test_ids.txt'), protocol=rule,
        member3_checkpoint_sha256=settings['checkpoint_sha256'],
        member3_source_commit='b242ff48ed273650c0cb932f1dce4dee96710afc',
        member3_counts_sha256=digest(FINAL/'member3_evidence/paired_per_image.csv'),
        chronology='F selected on TRAIN/VAL after original ResNet-18 TEST evaluation. F frozen before this TEST.',
        seed=42, batch=BATCH, bfloat16=AMP, torch=str(torch.__version__),
        torchvision=str(torchvision.__version__), python=platform.python_version(),
        device=torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu', locked_utc=now())
    save(FINAL/'before_test.json', locked)
    print('Frozen F and verified VAL; evaluating TEST once.', flush=True)
    data = load('test')
    result, predictions = epoch(model, data)
    np.savez_compressed(FINAL/'test_predictions.npz', labels=predictions,
        image_ids=np.array(keys), checkpoint_sha256=np.array(candidate['sha256']))
    save(FINAL/'test_predictions.json', dict(sha256=digest(FINAL/'test_predictions.npz'),
        checkpoint_sha256=candidate['sha256'], count=len(keys), shape=list(predictions.shape),
        classes=['pet','background','border'], split='test'))
    save(FINAL/'test.json', dict(**result, checkpoint_sha256=candidate['sha256'],
        test_ids_sha256=digest(MANIFEST/'test_ids.txt'), ended=now()))
    cm = np.zeros((3,3), np.int64)
    paired = []
    for i, (key, old) in enumerate(zip(keys, member3, strict=True)):
        target = data[i,...,3].cpu().numpy()
        pred = predictions[i]
        cm += confusion(target, pred)
        hits, union, value = overlap(target, pred == 0, rule['border'])
        paired.append(dict(image_id=key, semantic_intersection=hits, semantic_union=union,
            semantic_iou=value, instance_intersection=int(old['instance_intersection']),
            instance_union=int(old['instance_union']), instance_iou=float(old['instance_iou']),
            original_semantic_intersection=int(old['semantic_intersection']),
            original_semantic_union=int(old['semantic_union']), original_semantic_iou=float(old['semantic_iou']),
            kept=int(old['kept'])))
    if cm.tolist() != result['confusion'] or scores(cm) != {k:result[k] for k in scores(cm)}:
        raise ValueError('Saved prediction audit failed')
    write_csv(FINAL/'paired_per_image.csv',paired)
    write_csv(FINAL/'table_2_2_final.csv', [dict(model='U-Net ResNet-50 F', split=name,
        epoch=12, images=stat['n'], **{k:stat[k] for k in
        ['mean_iou','pet_iou','background_iou','border_iou','pixel_accuracy','inference_s','ms_per_image']})
        for name,stat in [('VAL',candidate['selected']['val']),('TEST',result)]])
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    evaluate()
