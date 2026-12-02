"""Task 1: verify dataset, save manifest, statistics and GT visualization."""

import argparse
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from dataset import make_manifest, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="/dtu/datasets1/02516/potholes/")
    p.add_argument("--manifest", default="cache/manifest.json")
    p.add_argument("--results", default="results")
    p.add_argument("--seed", type=int, choices=[42], default=42)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--xml-coordinates", choices=["voc1", "xyxy"], default="xyxy")
    args = p.parse_args()
    manifest = make_manifest(
        args.root, args.seed, args.val_fraction, args.xml_coordinates
    )
    records = manifest["records"]
    stats = {}
    for split in ["train", "val", "test", "all"]:
        rows = [r for r in records if split == "all" or r["split"] == split]
        counts = [len(r["boxes"]) for r in rows]
        stats[split] = dict(
            images=len(rows),
            boxes=sum(counts),
            empty_images=counts.count(0),
            mean_boxes=float(np.mean(counts)),
            median_boxes=float(np.median(counts)),
            min_boxes=min(counts),
            max_boxes=max(counts),
            median_width=float(np.median([r["width"] for r in rows])),
            median_height=float(np.median([r["height"] for r in rows])),
        )
        print(
            f"{split:>5}: {len(rows):4d} images, {sum(counts):4d} boxes, {counts.count(0)} empty"
        )
    print(
        "Potholes per image:",
        dict(sorted(Counter(len(r["boxes"]) for r in records).items())),
    )
    write_json(args.manifest, manifest)
    out = Path(args.results)
    write_json(out / "metrics/dataset_stats.json", stats)
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    train = [r for r in records if r["split"] == "train"]
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(len(train), size=min(6, len(train)), replace=False)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax in axes.flat:
        ax.axis("off")
    for ax, idx in zip(axes.flat, chosen):
        r = train[idx]
        with Image.open(Path(manifest["root"]) / r["image"]) as image:
            ax.imshow(image.convert("RGB"))
        for x1, y1, x2, y2 in r["boxes"]:
            ax.add_patch(
                Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    fill=False,
                    edgecolor="red",
                    linewidth=1.5,
                )
            )
        ax.set_title(f"{r['id']} ({len(r['boxes'])} potholes)", fontsize=9)
    fig.tight_layout()
    fig.savefig(figures / "gt_examples.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    count = Counter(len(r["boxes"]) for r in records)
    ax.bar(sorted(count), [count[k] for k in sorted(count)])
    ax.set(
        xlabel="Potholes per image",
        ylabel="Images",
        title="Dataset annotation distribution",
    )
    fig.tight_layout()
    fig.savefig(figures / "dataset_stats.png", dpi=180)
    plt.close(fig)
    print(f"Saved {args.manifest} and dataset figures in {figures}")


if __name__ == "__main__":
    main()
