# GeoFish-AI

AI-enabled spatio-temporal monitoring and density mapping of freshwater fish
species in Indian rivers and ponds.

The system takes image or video input and produces four outputs: species
identification, fish counting, an estimated density, and a spatial distribution
view. It is built as a two-stage pipeline, a YOLOv8 detector followed by a
species classifier on each detected crop, with multi-object tracking to avoid
counting the same fish twice.

## Results

The final report is available as a Word document at
[docs/GeoFish_AI_Report.docx](docs/GeoFish_AI_Report.docx) and as
[docs/GeoFish_AI_Report.pdf](docs/GeoFish_AI_Report.pdf). The source text is
[docs/PAPER.md](docs/PAPER.md), and the figures are regenerated with
`python src/make_paper_figures.py --device 0`. A standalone architecture note
with the overall diagram and the layer counts for every network is at
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

Species classification, 41 classes, held-out test split (1,153 images):

| Model | Test accuracy | Balanced accuracy | MCC | Macro-F1 |
|---|---:|---:|---:|---:|
| Scratch CNN | 0.5230 | 0.4662 | 0.5131 | 0.4304 |
| ResNet18 (3 seeds) | 0.9289 ± 0.0182 | — | — | — |
| ResNet50 | 0.9350 | 0.9496 | 0.9334 | 0.9294 |
| EfficientNet-B0 | 0.9237 | 0.9353 | 0.9216 | 0.9057 |
| ViT-B/16 | 0.9245 | 0.9479 | 0.9226 | 0.9158 |
| DINOv2-S/14 | 0.9141 | 0.9293 | 0.9124 | 0.9219 |
| DINOv2-S/14-reg | 0.9471 | 0.9538 | 0.9458 | 0.9375 |
| DINOv2-B/14 | 0.9410 | 0.9438 | 0.9394 | 0.9105 |

Fish detection, test split (1,000 images, 4,392 boxes, 512 px):

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| YOLOv8n (3 seeds) | 0.7655 ± 0.0040 | 0.5167 ± 0.0065 | 0.5333 ± 0.0101 | 0.2678 ± 0.0090 |
| YOLOv8s | 0.8031 | 0.5525 | 0.5804 | 0.2997 |
| YOLOv8m | 0.8164 | 0.5806 | 0.5947 | 0.3170 |

Counting over 20 test clips, all 20 sequences reported: BoT-SORT MAE 7.20,
RMSE 12.93; ByteTrack MAE 9.25, RMSE 17.43. BoT-SORT is the default tracker.

Full tables, including complexity, robustness and the water-quality model, are
in [docs/TABLES.md](docs/TABLES.md). Every number there is read from a file in
`outputs/`; none is estimated.

## Repository layout

```
src/                 pipeline scripts (data build, training, evaluation, demo)
src/dashboard/       Streamlit console
docs/                paper source, tables, figures
outputs/             metric JSON files and figures produced by the scripts
docs/ARCHITECTURE.md system diagram and layer inventory
models/              trained weights (not committed, see below)
data/                datasets (not committed, see below)
```

## Setup

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

The water-quality MLP is the only component that needs TensorFlow:

```
.venv\Scripts\pip install -r requirements-water.txt
```

## Reproducing the results

The classification tree is assembled from the four source corpora, normalized,
and merged:

```
python src/verify_datasets.py
python src/prepare_patha.py
python src/prepare_full42.py
python src/normalize_backgrounds.py
python src/merge_all41.py
python src/dataset_table.py
```

Training and evaluation:

```
python src/train_classifier.py --model resnet50 --data data/processed/classification_all41 --tag resnet_all41 --device 0
python src/evaluate_classifier.py --model resnet50 --tag resnet_all41 --data data/processed/classification_all41
python src/train_detector.py --device 0
python src/evaluate_detector.py --weights runs/detect/fish_yolov8s/weights/best.pt --split test --imgsz 512
python src/count_fish.py --device 0
python src/evaluate_robustness.py --device 0
python src/bench_complexity.py --device 0
python src/summarise_complexity.py
python src/model_layers.py
```

Demo:

```
python src/predict.py --image path\to\image.jpg
python -m streamlit run src/dashboard/app.py
```

## Data availability

The datasets are not redistributed in this repository. They are public corpora
with their own licences, and some are restricted to research use:

- Fish4Knowledge, reef fish imagery
- Indian Seafood dataset, CC BY 4.0
- Fish-gres, fish species classification
- StockFish, market fish imagery
- BrackishMOT, used for detection and counting only

The scripts above download or assemble them from their original sources and
record what was used in `data/data_manifest.csv`. Detection and counting use
BrackishMOT together with a public aquarium set; the species classifier is
trained on the four classification corpora.

## Model weights

Weights are not committed because several exceed GitHub's per-file limit. The
shipped models are attached to the
[v1.0.0 release](https://github.com/ChitranshKundara/Geofish/releases/tag/v1.0.0):
the ResNet50 classifier (`resnet_all41_best.pt`) and the YOLOv8s and YOLOv8m
detectors (`fish_yolov8s_best.pt` and `fish_yolov8m_best.pt`). Save each
detector as `best.pt` in its run folder:

```
models/classification/resnet_all41_best.pt
runs/detect/fish_yolov8s/weights/best.pt
runs/detect/fish_yolov8m/weights/best.pt
```

SHA256 checksums are listed in the release notes.

## Known limitations

- The classifier is trained on market and reef photography, not underwater
  video. Underwater frames are handled by the detector plus the confidence
  gate, which reports low-confidence crops as unknown rather than guessing.
- Detection recall (0.55) is well below precision (0.80): small and distant
  fish are missed, and this dominates the counting error.
- Counting overcounts dense schools because track identities fragment. The fix
  is temporal smoothing, not a larger detector.
- Gaussian pixel noise degrades detection severely (mAP50 0.017 at the highest
  severity), while blur and low light are handled well.
- The water-quality model is trained on simulated data and is a demonstration
  of the coupling, not a field calibration.
