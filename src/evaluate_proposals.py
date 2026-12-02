"""Task 3: evaluate proposal coverage on the training set, without adding GT boxes."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from dataset import read_json
from box_utils import box_iou


def evaluate(records, cache, budgets):
    best_by_k = {k: [] for k in budgets}
    for r in records:
        boxes = np.load(Path(cache)/f"{r['id']}.npy", allow_pickle=False)
        if not r['boxes']: continue
        iou = box_iou(boxes[:max(budgets)], r['boxes'])
        for k in budgets:
            best = iou[:k].max(axis=0) if len(iou) else np.zeros(len(r['boxes']))
            best_by_k[k].append(best)
    results=[]
    for k in budgets:
        best=np.concatenate(best_by_k[k])
        results.append(dict(K=k, recall_50=float(np.mean(best>=0.5)), recall_70=float(np.mean(best>=0.7)),
                            MABO=float(np.mean(best)), AR=float(np.mean([np.mean(best>=t) for t in np.arange(50,96,5)/100]))))
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',default='cache/manifest.json')
    p.add_argument('--cache',default='cache/proposals')
    p.add_argument('--results',default='results')
    p.add_argument('--modes',nargs='+',choices=['fast','quality'],default=['fast','quality'])
    p.add_argument('--budgets',nargs='+',type=int,default=[100,300,500,1000,1500,2000,2500])
    args=p.parse_args()
    if min(args.budgets)<1: p.error('Budgets must be positive')
    manifest=read_json(args.manifest)
    records=[r for r in manifest['records'] if r['split']=='train']
    if not any(r['boxes'] for r in records): raise ValueError('No training ground truth')
    out=Path(args.results); (out/'metrics').mkdir(parents=True,exist_ok=True); (out/'figures').mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    rows=[]
    for mode in args.modes:
        values=evaluate(records,Path(args.cache)/mode,sorted(set(args.budgets)))
        for v in values:
            rows.append(dict(mode=mode,**v)); print(mode,v)
        examples=records[:min(3,len(records))]
        preview, axs=plt.subplots(1,len(examples),figsize=(5*len(examples),4),squeeze=False)
        for ax,r in zip(axs.flat,examples):
            with Image.open(Path(manifest['root'])/r['image']) as image:
                ax.imshow(image.convert('RGB'))
            boxes=np.load(Path(args.cache)/mode/f"{r['id']}.npy",allow_pickle=False)[:50]
            for x1,y1,x2,y2 in boxes:
                ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor='orange',linewidth=.6,alpha=.55))
            for x1,y1,x2,y2 in r['boxes']:
                ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor='red',linewidth=2))
            ax.set_title(r['id']); ax.axis('off')
        preview.suptitle(f'{mode}: first 50 proposals (orange), ground truth (red)')
        preview.tight_layout(); preview.savefig(out/'figures'/f'proposal_examples_{mode}.png',dpi=180); plt.close(preview)
        ks=[v['K'] for v in values]
        for metric,ax in [('recall_50',axes[0]),('recall_70',axes[0]),('MABO',axes[1]),('AR',axes[1])]:
            ax.plot(ks,[100*v[metric] for v in values],marker='o',label=f'{mode} {metric}')
    for ax in axes:
        ax.set(xlabel='Maximum proposals per image (K)',ylabel='Percentage',ylim=(0,100)); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out/'figures/proposal_comparison.png',dpi=180); plt.close(fig)
    with (out/'metrics/proposal_evaluation.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['mode','K','recall_50','recall_70','MABO','AR']); writer.writeheader(); writer.writerows(rows)

if __name__=='__main__': main()
