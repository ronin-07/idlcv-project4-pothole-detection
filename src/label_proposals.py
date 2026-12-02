"""Task 4: label cached proposals by maximum IoU; append GT only in training."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from dataset import read_json, write_json
from box_utils import as_boxes, assign_labels


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',default='cache/manifest.json')
    p.add_argument('--cache',default='cache/proposals')
    p.add_argument('--out',default='cache/labeled_proposals')
    p.add_argument('--mode',choices=['fast','quality'],default='quality')
    p.add_argument('--k',type=int,default=1500)
    p.add_argument('--positive',type=float,default=.5)
    p.add_argument('--negative',type=float,default=.3)
    args=p.parse_args()
    if args.k<1: p.error('K must be positive')
    if not 0<=args.negative<=args.positive<=1: p.error('Invalid thresholds')
    out=Path(args.out)/f'{args.mode}_K{args.k}'; out.mkdir(parents=True,exist_ok=True)
    stats={split:Counter() for split in ['train','val','test']}
    for r in read_json(args.manifest)['records']:
        boxes=as_boxes(np.load(Path(args.cache)/args.mode/f"{r['id']}.npy",allow_pickle=False)[:args.k])
        gt=as_boxes(r['boxes'])
        labels,best=assign_labels(boxes,gt,args.positive,args.negative)
        added=np.zeros(len(boxes),dtype=bool)
        if r['split']=='train':
            boxes=np.concatenate([boxes,gt]); labels=np.concatenate([labels,np.ones(len(gt),np.int8)])
            best=np.concatenate([best,np.ones(len(gt),np.float32)]); added=np.concatenate([added,np.ones(len(gt),bool)])
        # Validation/test labels are analysis only; never filter test inference using them.
        dest=out/r['split']; dest.mkdir(exist_ok=True)
        np.savez_compressed(dest/f"{r['id']}.npz",boxes=boxes,labels=labels,max_iou=best,is_added_gt=added)
        stats[r['split']].update(map(int,labels))
    summary={s:dict(positive=c[1],background=c[0],ignored=c[-1],background_per_positive=c[0]/c[1] if c[1] else None) for s,c in stats.items()}
    write_json(out/'stats.json',summary)
    write_json(out/'config.json',dict(mode=args.mode,k=args.k,positive=args.positive,negative=args.negative,box_format='xyxy_zero_based_half_open'))
    for split,values in summary.items(): print(split,values)

if __name__=='__main__': main()
