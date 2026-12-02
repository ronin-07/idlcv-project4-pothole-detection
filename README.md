# IDLCV Project 4.1 — Pothole region proposals

Run all commands from this directory on the DTU HPC. These scripts do not need a GPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/inspect_dataset.py
```

Use a clean Python environment; multiple OpenCV wheels share the `cv2` namespace and should not be installed together. If using a DTU module, select an available Python module first. The updated course instructions replace `splits.json`: read `potholes/annotations/*.xml`, sort naturally by numerical filename order (e.g. pothole2 before pothole10), parse XML with ElementTree as in link1 of the brief (https://stackoverflow.com/questions/53317592/reading-pascal-voc-annotations-in-python), and create one pandas DataFrame row per image. Use `train_test_split(dataframe, test_size=0.1, random_state=42)` with the default shuffle and no stratification. Split the remaining training pool again with `test_size=0.2, random_state=42` for internal validation. For 665 annotations, expect 478 train, 120 validation, and 67 test images. The 20% validation fraction is our choice, not a course requirement. The loader matches XML filenames to images and rejects duplicate image stems. If you have existing caches/results from the old split, use a fresh project output directory or move the old `cache/` and `results/` aside before rerunning.

Inspect saved figures and manifest first. Canonical boxes are zero-based, half-open xyxy. The default XML conversion assumes classic VOC 1-based inclusive coordinates; if the dataset actually uses zero-based half-open coordinates, run `python src/inspect_dataset.py --xml-coordinates xyxy` before generating proposals. Verify this against the annotations and visualized images, particularly edge-touching boxes.

On an allocated CPU node (match workers to assigned cores):

```bash
python src/generate_proposals.py --mode both --workers 8
python src/evaluate_proposals.py
python src/label_proposals.py --mode quality --k 1500
```

The generator stores all filtered proposals, in OpenCV output order, in individual `.npy` files. It resumes existing caches with matching settings; use `--overwrite` for intentional regeneration. Extraction timings with reused files are not comparable with full fresh timings. Proposal evaluation uses only original proposals on training images. Recall is the fraction of GT boxes with a proposal above the IoU threshold. MABO is the mean best IoU across all GT boxes (one foreground class). AR averages recall across IoU 0.50:0.05:0.95. All CSV metrics are fractions (multiply by 100 for percentages).

Labeled `.npz` files contain `boxes`, `labels`, `max_iou`, `is_added_gt`. Labels: 1 pothole, 0 background, -1 ignored. Only the training split gets appended GT. For Part 4.3, use the original unlabeled proposal cache and do not filter test candidates by ground truth. The manifest contains image paths relative to its root. If moving to a different machine, regenerate the manifest before generating caches.

Outputs: `cache/manifest.json`, `cache/proposals/{fast,quality}/`, `cache/labeled_proposals/quality_K1500/`, `results/metrics/`, `results/figures/`. Reproduce the report using measured results rather than copying earlier numbers.

Limitations: the actual DTU dataset was unavailable during authoring; verify annotation filenames, coordinate convention and output counts on HPC. OpenCV Selective Search order and exact results may vary by version. The scripts intentionally fail for unexpected class names, missing files, duplicate stems and invalid boxes rather than silently dropping data.
