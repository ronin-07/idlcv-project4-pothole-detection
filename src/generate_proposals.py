"""Task 2: cache Selective Search proposals for every image."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import hashlib
import cv2
import numpy as np
from dataset import read_json, write_json


def extract_proposals(image, mode='quality', max_dim=500, min_size=6):
    height, width = image.shape[:2]
    scale = min(1.0, max_dim / max(height, width))
    w, h = max(1, round(width*scale)), max(1, round(height*scale))
    resized = cv2.resize(image, (w,h), interpolation=cv2.INTER_AREA) if (w,h)!=(width,height) else image
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(resized)
    if mode == 'fast': ss.switchToSelectiveSearchFast()
    elif mode == 'quality': ss.switchToSelectiveSearchQuality()
    else: raise ValueError(mode)
    rectangles = np.asarray(ss.process()).reshape(-1,4)
    seen, boxes = set(), []
    for x,y,rw,rh in rectangles:
        x1 = max(0, min(width, int(np.floor(x*width/w))))
        y1 = max(0, min(height, int(np.floor(y*height/h))))
        x2 = max(0, min(width, int(np.ceil((x+rw)*width/w))))
        y2 = max(0, min(height, int(np.ceil((y+rh)*height/h))))
        box = (x1,y1,x2,y2)
        if x2-x1 >= min_size and y2-y1 >= min_size and box not in seen:
            seen.add(box); boxes.append(box)
    return np.asarray(boxes, dtype=np.int32).reshape(-1,4)


def process_image(job):
    row, root, out, mode, max_dim, min_size, overwrite = job
    path = Path(out)/f"{row['id']}.npy"
    if path.exists() and not overwrite:
        return len(np.load(path, allow_pickle=False)), True
    cv2.setNumThreads(1)
    image = cv2.imread(str(Path(root)/row['image']), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None: raise ValueError(f"Cannot load {row['image']}")
    if image.shape[:2] != (row['height'], row['width']):
        raise ValueError(f"Image size changed: {row['image']}")
    boxes = extract_proposals(image, mode, max_dim, min_size)
    temp = path.with_suffix('.tmp.npy')
    np.save(temp, boxes, allow_pickle=False); temp.replace(path)
    return len(boxes), False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', default='cache/manifest.json')
    p.add_argument('--out', default='cache/proposals')
    p.add_argument('--mode', choices=['fast','quality','both'], default='both')
    p.add_argument('--max-dim', type=int, default=500)
    p.add_argument('--min-size', type=int, default=6)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()
    if min(args.max_dim,args.min_size,args.workers) < 1: p.error('max-dim, min-size and workers must be positive')
    if not hasattr(getattr(cv2, 'ximgproc', None), 'segmentation'):
        raise SystemExit('Selective Search needs opencv-contrib-python-headless (not plain opencv-python). See README.')
    manifest = read_json(args.manifest)
    digest = hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
    for mode in ['fast','quality'] if args.mode=='both' else [args.mode]:
        out = Path(args.out)/mode; out.mkdir(parents=True, exist_ok=True)
        config = dict(mode=mode,max_dim=args.max_dim,min_size=args.min_size,manifest_sha256=digest,opencv=cv2.__version__)
        cfg = out/'config.json'
        if cfg.exists() and read_json(cfg)!=config and not args.overwrite:
            raise SystemExit(f'Cache configuration differs in {out}. Use --overwrite or a different --out.')
        if not cfg.exists() and list(out.glob('*.npy')) and not args.overwrite:
            raise SystemExit(f'Untracked cache in {out}; use --overwrite.')
        write_json(cfg,config)
        jobs = [(r,manifest['root'],str(out),mode,args.max_dim,args.min_size,args.overwrite) for r in manifest['records']]
        start=time.perf_counter(); counts=[]; reused=0
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for i,(count,was_cached) in enumerate(executor.map(process_image,jobs),1):
                counts.append(count); reused+=was_cached
                if i%25==0 or i==len(jobs): print(f'{mode}: {i}/{len(jobs)}',flush=True)
        elapsed=time.perf_counter()-start
        stats=dict(images=len(counts),total_proposals=sum(counts),mean_proposals=float(np.mean(counts)),wall_seconds=elapsed,workers=args.workers,reused_images=reused)
        write_json(out/'stats.json',stats)
        print(mode,stats)

if __name__=='__main__': main()
