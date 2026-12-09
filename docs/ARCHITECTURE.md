# GeoFish-AI architecture

This note describes the system architecture and the layer structure of every
network used in the study. It is a companion to the report in
[docs/GeoFish_AI_Report.pdf](GeoFish_AI_Report.pdf). All counts are generated
from the shipped architectures with `python src/model_layers.py`, and the
parameter totals are the same values reported in Tables 2, 3 and 4 of the
paper.

## 1. System view

The system has five layers. A frame enters at the data layer, passes through
detection and classification, and leaves as a species list, a count, a
density, and a site report.

| Layer | Components | Output |
|---|---|---|
| Data and labels | four public classification corpora, two detection corpora, deduplication, background normalization, leakage-aware splits | 41-class set of 6,838 images; single-class detection set at 512 px |
| Perception | YOLOv8 detector, 41-class classifier, softmax confidence gate at 0.6 | species label and confidence per crop, or unknown |
| Temporal | BoT-SORT tracker, per-sequence state reset | distinct fish identities and a count per clip |
| Spatial and environmental | 8 by 8 box-center grid, Gaussian kernel density, areal and volumetric conversion, Folium map, random forest and MLP water-quality models | density surface, site map, count-covariate model |
| Application | Streamlit console, command-line prediction, report figure scripts | interactive and batch outputs |

![GeoFish-AI system architecture](figures/fig_system_architecture.png)

**Figure 1.** Overall architecture. The left two columns build the training
data and the model ladders. The right two columns are the deployed path, from
a frame to a species list, a count, a density surface, and a site report.
Dashed arrows transfer trained weights; solid arrows transfer data.

The detector is species-agnostic and runs once per frame. The classifier runs
once per detected box, which makes the classifier the dominant cost when many
fish are present. Tracking turns per-frame boxes into identities so that a fish
is not counted repeatedly. Density and map outputs are derived from box centers,
not from a separate segmentation model.

## 2. Layer inventory

Three counting conventions are used, because "number of layers" means
different things for different families:

- **Conv and FC** counts convolution and fully connected layers. This is the
  conventional layer count for a residual network.
- **Norm** counts batch normalization and layer normalization modules.
- **Blocks** counts residual blocks, MBConv blocks, transformer blocks, and the
  repeated detector blocks (C2f, SPPF, Detect).
- **Modules** counts every `nn.Module` instance, including activations,
  pooling, dropout, and containers. For YOLO this is the number Ultralytics
  prints as "layers".

| Model | Nominal depth | Conv | FC | Norm | Attention | Blocks | Conv+FC | Modules | Params (M) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch CNN | 4 conv stages | 4 | 1 | 4 | 0 | 0 | 5 | 22 | 0.40 |
| ResNet18 | 18 | 20 | 1 | 20 | 0 | 8 | 21 | 68 | 11.20 |
| ResNet50 | 50 | 53 | 1 | 53 | 0 | 16 | 54 | 151 | 23.59 |
| EfficientNet-B0 | 16 MBConv | 81 | 1 | 49 | 0 | 16 | 82 | 337 | 4.06 |
| ViT-B/16 | 12 blocks | 1 | 37 | 25 | 12 | 12 | 38 | 152 | 85.83 |
| DINOv2-S/14 | 12 blocks | 1 | 49 | 25 | 12 | 12 | 50 | 278 | 22.07 |
| DINOv2-S/14-reg | 12 blocks | 1 | 49 | 25 | 12 | 12 | 50 | 278 | 22.07 |
| DINOv2-B/14 | 12 blocks | 1 | 49 | 25 | 12 | 12 | 50 | 278 | 86.61 |
| YOLOv8n | 23 stages | 64 | 0 | 57 | 0 | 20 | 64 | 226 | 3.14 |
| YOLOv8s | 23 stages | 64 | 0 | 57 | 0 | 20 | 64 | 225 | 11.14 |
| YOLOv8m | 29 stages | 84 | 0 | 77 | 0 | 30 | 84 | 295 | 25.86 |

Two details matter when reading the table. ResNet18 is named for 18 layers and
ResNet50 for 50, but the 1 by 1 projection convolutions in the shortcut paths
add three more convolution layers. Counting every convolution and the final
fully connected layer gives 21 and 54. The transformer models have only one
convolution, the patch embedding; their depth is in the 12 transformer blocks,
each with one multi-head self-attention module and a two-layer MLP. ViT-B/16
packs the query, key, and value projection into one parameter tensor, so its
Linear count is 37; DINOv2 uses separate projections and reaches 49.

## 3. Layer stacks

![Layer structure](figures/fig_model_blocks.png)

**Figure 2.** Layer stacks for the four architecture families. Output sizes are
for a 224 px classifier input and a 512 px detector input.

### 3.1 ResNet50

| Stage | Output | Content |
|---|---|---|
| Input | 3 x 224 x 224 | RGB crop |
| conv1 | 64 x 112 x 112 | 7 x 7 convolution, stride 2, BN, ReLU |
| maxpool | 64 x 56 x 56 | 3 x 3, stride 2 |
| layer1 | 256 x 56 x 56 | 3 bottleneck blocks, 3 convolutions each |
| layer2 | 512 x 28 x 28 | 4 bottleneck blocks |
| layer3 | 1024 x 14 x 14 | 6 bottleneck blocks |
| layer4 | 2048 x 7 x 7 | 3 bottleneck blocks |
| avgpool | 2048 x 1 x 1 | global average |
| fc | 41 | linear species head |

### 3.2 EfficientNet-B0

| Stage | Output | Content |
|---|---|---|
| stem | 32 x 112 x 112 | 3 x 3 convolution, stride 2, BN, SiLU |
| stage1 | 16 x 112 x 112 | MBConv, kernel 3, 1 block |
| stage2 | 24 x 56 x 56 | MBConv, kernel 3, 2 blocks |
| stage3 | 40 x 28 x 28 | MBConv, kernel 5, 2 blocks |
| stage4 | 80 x 14 x 14 | MBConv, kernel 3, 3 blocks |
| stage5 | 112 x 14 x 14 | MBConv, kernel 5, 3 blocks |
| stage6 | 192 x 7 x 7 | MBConv, kernel 5, 4 blocks |
| stage7 | 320 x 7 x 7 | MBConv, kernel 3, 1 block |
| head | 1280 | 1 x 1 convolution, BN, SiLU, global average |
| classifier | 41 | dropout, linear |

### 3.3 ViT-B/16 and DINOv2

| Stage | ViT-B/16 | DINOv2-S/14 | DINOv2-B/14 |
|---|---|---|---|
| Patch size | 16 x 16 | 14 x 14 | 14 x 14 |
| Patch grid | 14 x 14 | 16 x 16 | 16 x 16 |
| Tokens | 196 + 1 CLS | 256 + 1 CLS (+ 4 registers) | 256 + 1 CLS |
| Width | 768 | 384 | 768 |
| Heads | 12 | 6 | 12 |
| Blocks | 12 | 12 | 12 |
| Block | self-attention + MLP, pre-LN | self-attention + MLP, pre-LN | self-attention + MLP, pre-LN |
| Head | linear, 41 | linear, 41 | linear, 41 |

The register variant adds four learned tokens, so its sequence length is 261
instead of 257. The extra tokens do not change the block count or the parameter
total at two decimal places.

### 3.4 YOLOv8s

| Stage | Output | Content |
|---|---|---|
| Input | 3 x 512 x 512 | frame |
| P1 | 32 x 256 x 256 | stem convolution |
| P2 | 64 x 128 x 128 | convolution, C2f |
| P3 | 128 x 64 x 64 | convolution, C2f |
| P4 | 256 x 32 x 32 | convolution, C2f |
| P5 | 512 x 16 x 16 | convolution, C2f, SPPF |
| Neck | 256 x 32 x 32 and 128 x 64 x 64 | PAN-FPN, upsample, concat, C2f |
| Head | three scales at 64, 32, 16 | decoupled class and box branches |
| Output | boxes, scores | confidence threshold 0.25, NMS, IoU 0.5 |

YOLOv8n has the same stage layout with narrower channels. YOLOv8m has the same
layout with wider channels and two more repeated blocks, which raises the module
count from 225 to 295.

### 3.5 Water-quality models

The neural network is a multilayer perceptron with five inputs, two hidden
layers of 64 and 32 units, and one output. The layer sizes are 5-64-32-1, so it
has three linear layers and 2,497 parameters. The random forest is an ensemble
of 300 trees and has no layered structure.

## 4. Inference path and cost

At inference the detector runs at 512 px with a confidence threshold of 0.25.
Each box is expanded to a square crop, resized to 224 px, and classified by the
shipped ResNet50. The softmax maximum is compared with 0.6; below that value the
crop is reported as unknown. Boxes are passed to BoT-SORT with an IoU threshold
of 0.5, and the tracker state is reset between clips.

Measured batch-1 latency on the 4 GB laptop GPU is 35.83 ms for YOLOv8s and
28.70 ms for ResNet50, so a frame with three fish costs about 122 ms of model
time. With ResNet18 at 12.07 ms the same frame costs about 72 ms. The classifier
term grows with the number of fish, which is why the classifier, not the
detector, dominates dense scenes.

## 5. Reproduction

```
python src/model_layers.py
```

The script builds every classifier from its architecture definition and every
detector from its shipped checkpoint when the checkpoint is present, otherwise
from the bundled Ultralytics yaml. It writes `outputs/model_layers.json` and
prints the two tables above. No weights are downloaded and no GPU is used.
