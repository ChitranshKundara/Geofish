# GeoFish-AI — paper tables (single source of truth)

Every number below is copied from a file in `outputs/`. Nothing here is
estimated, averaged by hand, or rounded twice. If a number changes, it changes
in the JSON first and this file is regenerated.

Convention: classification metrics are **fractions**, not percent, at the
precision stored in the JSON (4 dp). Detection metrics are also fractions.
`±` is the sample standard deviation over seeds, never over epochs.

Regenerate:

```bash
python src/dataset_table.py            # Table 1
python src/evaluate_classifier.py ...  # Table 2 rows
python src/evaluate_detector.py ...    # Table 3 rows
python src/bench_complexity.py --device 0   # Table 4 (x3, then:)
python src/summarise_complexity.py
python src/evaluate_robustness.py ...  # Table 5
python src/count_fish.py ...           # Table 6
python src/train_water_quality.py      # Table 7
python src/model_layers.py             # Tables 9 and 10
```

---

## Table 1 — Contributing datasets (classification, 41 classes)

| Dataset | Classes | Train | Val | Test | Total |
|---|---:|---:|---:|---:|---:|
| Fish4Knowledge | 23 | 2343 | 509 | 509 | 3361 |
| Indian Seafood | 7 | 1218 | 266 | 266 | 1750 |
| Fish-gres | 7 | 424 | 229 | 255 | 908 |
| StockFish | 4 | 573 | 123 | 123 | 819 |
| **Total** | **41** | **4558** | **1127** | **1153** | **6838** |

Source: `outputs/dataset_table.json`.

Only datasets that contribute training rows appear. BrackishMOT and the
Roboflow Aquarium set are **detection-only corpora and declared extras**;
they are not classification rows and must never be added to this table.

The 41 classes are the union of the four label spaces after name reconciliation.
No class is shared across datasets by construction of the merge, so per-dataset
class counts sum to the total.

---

## Table 2 — Classifier ladder (41 classes, test split n = 1153)

| # | Backbone | Params (M) | Val acc | Test acc | Bal. acc | MCC | Macro-F1 | AUROC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Scratch CNN | 0.40 | 0.5661 | 0.5230 | 0.4662 | 0.5131 | 0.4304 | 0.9664 |
| 2 | ResNet18, s42 | 11.20 | 0.9441 | 0.9211 | 0.9211 | 0.9188 | 0.8884 | 0.9991 |
| 3 | ResNet18, s43 | 11.20 | 0.9512 | 0.9497 | 0.9553 | 0.9483 | 0.9369 | 0.9990 |
| 4 | ResNet18, s44 | 11.20 | 0.9290 | 0.9159 | 0.9011 | 0.9135 | 0.8711 | 0.9971 |
| — | *ResNet18 mean ± sd* | — | — | *0.9289 ± 0.0182* | — | — | — | — |
| 5 | ResNet50 | 23.59 | 0.9636 | 0.9350 | 0.9496 | 0.9334 | 0.9294 | 0.9993 |
| 6 | EfficientNet-B0 | 4.06 | 0.9521 | 0.9237 | 0.9353 | 0.9216 | 0.9057 | 0.9986 |
| 7 | ViT-B/16 | 85.83 | 0.9272 | 0.9245 | 0.9479 | 0.9226 | 0.9158 | 0.9983 |
| 8 | DINOv2-S/14 | 22.07 | 0.9432 | 0.9141 | 0.9293 | 0.9124 | 0.9219 | 0.9991 |
| 9 | DINOv2-S/14-reg | 22.07 | 0.9601 | **0.9471** | 0.9538 | 0.9458 | 0.9375 | 0.9995 |
| 10 | DINOv2-B/14 | 86.61 | 0.9618 | 0.9410 | 0.9438 | 0.9394 | 0.9105 | 0.9995 |

Sources: `outputs/classifier_metrics/metrics_*.json`.

Footnotes (these must travel with the table):

1. **Selection rule.** The shipped default is ResNet50 (row 5) because it has
   the best validation accuracy of any single run and a 32.6 min training cost.
   The best *test* number in the table is ResNet18 seed 43 (0.9497); it is
   reported but not shipped, because choosing a seed by its test score is
   selection on the test set. DINOv2-S/14-reg (0.9471) is the best
   transformer-family result and is within 0.0026 of that seed.
2. **Seeds.** Three seeds were run only on the cheap rungs (scratch, ResNet18).
   The expensive rungs are single-seed by design; the ResNet18 spread
   (0.9159-0.9497, sd 0.0182) is the observed scale of seed noise and applies to
   every single-seed row in this table.
3. **Optimiser difference, transformer rungs.** DINOv2 and ViT rungs use
   `--fine-lr 1e-5`; at 1e-4 DINOv2-S collapses to uniform output (loss →
   ln 41 = 3.714 in the first unfrozen epoch). This is a stated hyperparameter
   difference, not a like-for-like tuning of the CNN rungs.
4. **Hardware difference.** DINOv2-B/14 trained on a T4 at batch 8 for
   12 epochs (early stop; best val at epoch 7, 40.9 min). Every other row
   trained on the RTX 3050 at batch 16. B/14 is the only rung whose budget was
   set by a 16 GB card rather than the 4 GB card.
5. **Val/test inversion.** B/14 has higher validation accuracy than S/14-reg
   (0.9618 vs 0.9601) but lower test accuracy (0.9410 vs 0.9471). The two
   splits differ by 0.007 ≈ 8 images, so this is inside noise; it is reported
   rather than smoothed.

---

## Table 3 — Detector ladder (test split, 1000 images / 4392 boxes, imgsz 512)

| # | Model | Params (M) | Val mAP50 | Test P | Test R | Test F1 | Test mAP50 | Test mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | YOLOv8n, s42 | 3.14 | 0.7186 | 0.7688 | 0.5239 | 0.6231 | 0.5447 | 0.2767 |
| 2 | YOLOv8n, s43 | 3.14 | 0.7083 | 0.7611 | 0.5114 | 0.6118 | 0.5297 | 0.2588 |
| 3 | YOLOv8n, s44 | 3.14 | 0.7104 | 0.7666 | 0.5148 | 0.6160 | 0.5255 | 0.2678 |
| — | *YOLOv8n mean ± sd* | — | *0.7124 ± 0.0054* | *0.7655 ± 0.0040* | *0.5167 ± 0.0065* | — | *0.5333 ± 0.0101* | *0.2678 ± 0.0090* |
| 4 | YOLOv8s | 11.14 | 0.7415 | 0.8031 | 0.5525 | 0.6546 | 0.5804 | 0.2997 |
| 5 | YOLOv8m | 25.86 | 0.7551 | 0.8164 | 0.5806 | 0.6786 | 0.5947 | 0.3170 |

Sources: `outputs/detection/metrics_*_test.json` (test), `runs/detect/*/results.csv`
(best val epoch). Val mAP50 is the best epoch, not the last.

Footnotes:

1. **Monotone in every column.** n -> s -> m improves P, R, F1, mAP50 and
   mAP50-95 on test, and mAP50 on validation. The scaling claim needs no
   selection.
2. **Batch difference, v8m only.** v8m trained on a T4 at batch 16;
   n and s trained locally at batch 4. Re-scoring v8m locally at batch 4
   reproduced the T4 test numbers to within 0.0005 on every metric
   (mAP50 0.5947 vs 0.5948), so the batch difference is not measurable here.
3. **Early stopping.** v8m stopped at epoch 40/54 (patience 15); v8s at 50/59;
   v8n at 46–52/60. All runs use `imgsz 512, seed 42, deterministic, cos_lr,
   close_mosaic 10`.
4. **Recall is the weak column.** Precision 0.77–0.82 against recall
   0.52–0.58 means the detector is conservative: boxes it emits are usually
   right, small and distant fish are missed. That asymmetry is what the
   counting error is made of.

---

## Table 4 — Complexity (RTX 3050 Laptop, 4 GB, fp32, batch 1)

Classifiers at 224 px, detectors at 512 px (their training size). Latency is
the median of three independent processes; the range is min–max across those
three. Params, GFLOPs and VRAM are identical in all three runs.

| Model | Params (M) | GFLOPs | Peak VRAM (MB) | p50 latency (ms) | Range (ms) | FPS |
|---|---:|---:|---:|---:|---:|---:|
| Scratch CNN | 0.40 | 1.47 | 22.5 | 3.37 | 3.1–3.5 | 296.7 |
| ResNet18 | 11.20 | 3.63 | 53.1 | 12.07 | 9.5–12.5 | 82.9 |
| ResNet50 | 23.59 | 8.17 | 101.8 | 28.70 | 25.7–28.9 | 34.8 |
| EfficientNet-B0 | 4.06 | 0.77 | 26.3 | 34.36 | 33.4–38.0 | 29.1 |
| ViT-B/16 | 85.83 | 22.54 | 335.5 | 21.90 | 20.9–25.1 | 45.7 |
| DINOv2-S/14 | 22.07 | 12.25 | 89.9 | 30.80 | 25.8–31.1 | 32.5 |
| DINOv2-S/14-reg | 22.07 | 12.46 | 90.0 | 30.37 | 26.6–32.4 | 32.9 |
| DINOv2-B/14 | 86.61 | 46.32 | 341.0 | 30.01 | 27.8–30.4 | 33.3 |
| YOLOv8n | 3.14 | 5.53 | 27.1 | 37.43 | 34.6–37.8 | 26.7 |
| YOLOv8s | 11.14 | 18.20 | 69.7 | 35.83 | 31.9–36.7 | 27.9 |
| YOLOv8m | 25.86 | 50.36 | 145.5 | 43.67 | 38.3–51.9 | 22.9 |

Source: `outputs/complexity_summary.json` (median over `complexity.json`,
`complexity_run2.json`, `complexity_run3.json`).

Footnotes:

1. **VRAM is model-only.** The fixed ~8 MB CUDA context is subtracted, and each
   model is freed before the next is loaded (`vram_before_mb` in the raw JSON
   records the residual). Without that, the last classifier stays resident and
   every detector row reads ~92 MB too high.
2. **FLOPs do not predict latency on this GPU.** EfficientNet-B0 is the
   cheapest model in the table (0.77 GFLOPs) and the slowest classifier
   (34.36 ms), while ResNet50 does 10× the work in 28.70 ms. Depthwise
   convolution is memory-bound; the GPU is not saturated at batch 1.
3. **DINOv2-B/14 is not slower than DINOv2-S/14** (30.01 vs 30.80 ms) despite
   3.8× the GFLOPs, for the same reason. Latency at batch 1 measures kernel
   launch and memory traffic, not arithmetic.
4. **Thermal caveat.** The GPU was observed at 85 °C; latency drifts up to
   ~25% between sessions. Only rows measured in the same session are directly
   comparable, and every latency claim in the paper is about *ordering within
   this table*, never an absolute deployment estimate.

---

## Table 5 — Robustness of the shipped YOLOv8s (150-image subset, imgsz 512)

| Corruption | Severity 1 | Severity 2 | Severity 3 |
|---|---:|---:|---:|
| Clean (reference) | — | 0.5765 | — |
| Gaussian blur | 0.5714 | 0.5737 | 0.5711 |
| Darkening | 0.5682 | 0.5688 | 0.5508 |
| JPEG compression | 0.5664 | 0.5390 | 0.3754 |
| Gaussian noise | 0.5015 | 0.1984 | 0.0168 |

Values are mAP50. Source: `outputs/robustness/robustness.json`.

Footnotes:

1. Blur and darkening are effectively free (−0.01 and −0.03 at the harshest
   setting). Pond footage that is murky or underexposed is not the failure mode.
2. JPEG is free until it is not: −0.20 mAP50 at severity 3.
3. Gaussian pixel noise destroys the detector (-0.56 at severity 3, to 0.0168).
   This is the one clear failure in the table and it is reported, not dropped.
4. The clean reference here is 0.5765 on the 150-image subset, which is close
   to the full-test 0.5804 — the subset is representative.

---

## Table 6 — Tracking and counting (20 test sequences, imgsz 512)

Primary numbers are all 20 sequences, because the deployed system sees empty
clips too.

| Tracker | Seq | MAE | RMSE | MAPE (%) |
|---|---:|---:|---:|---:|
| BoT-SORT | 20 | **7.20** | **12.93** | — |
| ByteTrack | 20 | 9.25 | 17.43 | — |

Positive-GT subset (18 sequences, clips with at least one fish):

| Tracker | Seq | MAE | RMSE | MAPE (%) |
|---|---:|---:|---:|---:|
| BoT-SORT | 18 | 7.72 | 13.58 | 140.2 |
| ByteTrack | 18 | 10.00 | 18.33 | 151.4 |

Source: `outputs/counting/metrics.json`, `outputs/counting/per_sequence.csv`.

Footnotes:

1. **The all-20 MAE is lower than the 18-sequence MAE** (7.20 vs 7.72). That is
   not a bug: the two excluded clips contain no fish, the tracker predicts zero,
   and they enter as zero error. Reporting only the positive-GT subset would
   inflate the error.
2. MAPE is not meaningful on the all-20 set because it divides by true counts
   that reach zero; it is reported only for the positive-GT subset.
3. BoT-SORT beats ByteTrack on every metric and is the shipped tracker.
4. Error is dominated by dense schools, where track ID fragmentation causes
   overcounting. The fix path is temporal smoothing across frames, not a bigger
   detector.

---

## Table 7 — Water quality (SIMULATED data, 360 rows)

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 2.634 | 3.299 | 0.2782 |
| MLP | 3.051 | 3.964 | −0.0422 |

Random Forest feature importances: dissolved oxygen 0.427, pH 0.236,
temperature 0.122, turbidity 0.116, ammonia 0.099.

Source: `outputs/water_metrics/metrics_water.json`.

This table is labelled **simulated** everywhere it appears. The data are
generated by `src/make_sensor_data.py` over documented ranges; the model is a
demonstration of the coupling, not a field calibration.

---

## Table 8 - Accuracy versus time cost

Derived table: test accuracy from Table 2, p50 latency from Table 4. No new
runs. The correct-crop column is latency divided by test accuracy.

| Backbone | Test acc | p50 latency (ms) | ms per correct crop | Pareto |
|---|---:|---:|---:|:---:|
| Scratch CNN | 0.5230 | 3.37 | 6.44 | yes |
| ResNet18, seed 43 | 0.9497 | 12.07 | 12.71 | yes |
| ResNet50 | 0.9350 | 28.70 | 30.70 | no |
| EfficientNet-B0 | 0.9237 | 34.36 | 37.20 | no |
| ViT-B/16 | 0.9245 | 21.90 | 23.69 | no |
| DINOv2-S/14 | 0.9141 | 30.80 | 33.69 | no |
| DINOv2-S/14-reg | 0.9471 | 30.37 | 32.07 | no |
| DINOv2-B/14 | 0.9410 | 30.01 | 31.89 | no |

Pareto marks a row that no other row beats on both axes. ResNet18 seeds 42 and
44 score 0.9211 and 0.9159 at the same latency (13.10 and 13.18 ms per correct
crop), so the frontier position of seed 43 is seed-dependent and is reported
with that caveat.

Sources: `outputs/classifier_metrics/metrics_*.json` and the complexity
results in Table 4.

---

## Table 9 - Classifier layer inventory

Structural counts from `src/model_layers.py`. Parameter totals are the same
values as Table 2. Conv and FC count convolution and fully connected layers;
Norm counts batch and layer normalization; Blocks counts residual, MBConv, and
transformer blocks; Modules counts every `nn.Module` instance.

| Model | Params (M) | Conv | FC | Norm | Attn | Blocks | Conv+FC | Modules |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch CNN | 0.40 | 4 | 1 | 4 | 0 | 0 | 5 | 22 |
| ResNet18 | 11.20 | 20 | 1 | 20 | 0 | 8 | 21 | 68 |
| ResNet50 | 23.59 | 53 | 1 | 53 | 0 | 16 | 54 | 151 |
| EfficientNet-B0 | 4.06 | 81 | 1 | 49 | 0 | 16 | 82 | 337 |
| ViT-B/16 | 85.83 | 1 | 37 | 25 | 12 | 12 | 38 | 152 |
| DINOv2-S/14 | 22.07 | 1 | 49 | 25 | 12 | 12 | 50 | 278 |
| DINOv2-S/14-reg | 22.07 | 1 | 49 | 25 | 12 | 12 | 50 | 278 |
| DINOv2-B/14 | 86.61 | 1 | 49 | 25 | 12 | 12 | 50 | 278 |

ResNet18 and ResNet50 are named for main-path depth. Their shortcut projection
convolutions add three convolution layers, so the full conv plus FC count is 21
and 54.

Source: `outputs/model_layers.json`.

---

## Table 10 - Detector layer inventory

Structural counts from the shipped checkpoints, or from the bundled Ultralytics
yaml when a checkpoint is absent. Parameter totals match Tables 3 and 4.

| Model | Params (M) | Conv | FC | Norm | Attn | Blocks | Conv+FC | Modules |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n | 3.14 | 64 | 0 | 57 | 0 | 20 | 64 | 226 |
| YOLOv8s | 11.14 | 64 | 0 | 57 | 0 | 20 | 64 | 225 |
| YOLOv8m | 25.86 | 84 | 0 | 77 | 0 | 30 | 84 | 295 |

Source: `outputs/model_layers.json`.

---

## What is deliberately absent

- **An additional Google Drive corpus.** It was not downloaded and is not used.
  No row above depends on it.
- **DINOv2-L/14.** 300 M parameters does not fit the 4 GB budget in any
  configuration that would also produce a comparable fine-tune. Declared
  infeasible rather than attempted and reported as a failure.
- **DINOv2-B/14-reg.** Not run; the registers evidence is carried by the
  S/14 vs S/14-reg pair, which isolates the variable at equal parameter count.
