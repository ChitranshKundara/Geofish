# AI-Enabled Spatio-Temporal Monitoring and Density Mapping of Freshwater Fish Species in Indian Rivers and Ponds
@Chitransh Kundara
@December 2026

## Abstract

Inland fisheries and aquaculture in India depend on repeated, spatially explicit estimates of species composition and abundance, yet manual surveys are slow, sparse, and difficult to reproduce. This paper presents GeoFish-AI, an image-based monitoring pipeline that links a single-class fish detector, a 41-class species classifier, multi-object tracking, and density mapping. The detector is a YOLOv8 model trained on brackish underwater video and public aquarium imagery; each detected crop is classified by a transfer-learned backbone, and a confidence gate reports low-confidence crops as unknown instead of forcing a species. The classification set contains 6,838 labeled images assembled from four public corpora and split into 4,558 training, 1,127 validation, and 1,153 test images. The classifier ladder spans a scratch convolutional network, ResNet18 and ResNet50, EfficientNet-B0, ViT-B/16, and three DINOv2 variants. On the held-out test split, transfer learning raised accuracy from 0.5230 for the scratch model to between 0.9141 and 0.9497 for the pretrained models. The best test accuracy was 0.9497 for ResNet18 seed 43, while ResNet50 (0.9350 test, 0.9636 validation) is the shipped default because it was selected on validation performance rather than on the test set. The best transformer result was 0.9471 for DINOv2-S/14 with registers. The detector ladder improved monotonically from YOLOv8n (test mAP@50 0.5333) to YOLOv8s (0.5804) and YOLOv8m (0.5947). BoT-SORT counting over 20 test sequences reached a mean absolute error of 7.20 fish. Controlled corruptions showed that blur and underexposure are handled well, JPEG compression degrades gracefully, and Gaussian pixel noise is catastrophic at high severity. A simulated water-quality model reached R-squared 0.2782 with a random forest, which is reported as a demonstration of environmental coupling rather than a field calibration. The results indicate that a two-stage detector-classifier design is accurate enough for assisted monitoring, and that recall, class imbalance, and domain shift, rather than classifier capacity, are the binding constraints.

**Keywords:** fish species classification; object detection; YOLOv8; transfer learning; vision transformers; multi-object tracking; density mapping; inland fisheries

## 1. Introduction

### 1.1 Background and motivation

Inland capture fisheries and aquaculture are major sources of protein, income, and employment in India. Effective management requires information on which species are present, how many individuals occur in a water body, how that abundance is distributed in space, and how the community responds to water quality. Conventional assessments rely on landing surveys, net sampling, and periodic manual inspection. These methods are accurate when executed carefully, but they are labor intensive, infrequent, and difficult to apply at many small ponds and river reaches at once.

Cameras offer a complementary route. A fixed or boat-mounted camera can observe fish repeatedly without handling them, and the resulting images can be processed automatically. Recent progress in deep learning has made both detection and fine-grained classification practical, but a monitoring system is more than a classifier. It must locate fish in cluttered scenes, separate species that are visually similar, avoid counting the same individual repeatedly in video, convert counts into density, and attach the result to a location. Each of these steps introduces its own failure modes, and a system that reports only clean-image accuracy can conceal them.

### 1.2 Problem statement

This work addresses the following problem: given an image or short video from an Indian river or pond, produce four outputs, namely the species present, the number of fish, an estimate of density, and a spatial representation of the distribution. The setting imposes several constraints. Underwater images are affected by turbidity, color cast, uneven illumination, and motion blur. Fish may be small, partially occluded, or viewed from an uninformative angle. Species are long-tailed in frequency, so a few classes dominate the training data. Public freshwater corpora are limited, which forces the classifier to learn from a mixture of freshwater, brackish, and reef imagery. Finally, the target hardware is a modest laptop GPU, so model size and latency matter alongside accuracy.

### 1.3 Objectives

The objectives of the study are to:

1. assemble a labeled species-classification set from the available public corpora and document its composition and limitations;
2. build and evaluate a single-class fish detector suitable for underwater imagery;
3. compare convolutional, transformer, and self-supervised backbones for 41-class species classification under a common protocol;
4. add multi-object tracking so that detections are converted into counts rather than per-frame tallies;
5. derive density and spatial outputs from detected fish positions and connect them to a map interface;
6. examine the coupling between fish abundance and water-quality variables; and
7. measure accuracy, computational cost, and robustness under controlled image degradation.

### 1.4 Contributions and organization

The main contributions are a documented 41-class dataset assembled from four public corpora with background normalization and leakage-aware splits; a controlled classifier and detector ladder that separates the effect of architecture from the effect of pretraining; an end-to-end pipeline that includes tracking, counting, density, and a map view; and an evaluation that reports computational cost and corruption robustness alongside accuracy.

Section 2 reviews related work. Section 3 describes the data, models, and evaluation protocol. Section 4 reports the results. Section 5 discusses their interpretation and limitations, and Section 6 concludes.

## 2. Related Work

### 2.1 Fish species recognition

Early fish recognition systems relied on handcrafted shape, texture, and color descriptors. These features work when images are captured under controlled conditions, but they transfer poorly across cameras and lighting. Convolutional neural networks replaced handcrafted features and now define the state of practice. Residual networks introduced skip connections that made very deep networks trainable, and EfficientNet showed that compound scaling of depth, width, and resolution gives strong accuracy at a modest parameter count. Vision transformers treat an image as a sequence of patches and can capture long-range context, although they generally need more data or stronger pretraining than convolutional models.

Self-supervised pretraining has changed the trade-off. DINOv2 learns general-purpose visual features from unlabeled images and provides a strong initialization for downstream classification, including domains with limited labels. The later addition of register tokens addresses high-norm artifacts in transformer feature maps and improves dense prediction and classification. For a project with a few thousand labeled fish images, these models are attractive because the pretrained representation carries much of the visual knowledge.

Public fish datasets differ in domain. Fish4Knowledge provides coral-reef video from fixed underwater cameras. StockFish contains market photographs of fish on plain surfaces. The Indian Seafood dataset contains market specimens photographed under studio-like conditions. Fish-gres provides images of freshwater species. Each dataset has its own label space, capture protocol, and background statistics. Combining them increases coverage but also introduces label reconciliation and domain-shift problems.

### 2.2 Detection and tracking

YOLO-family detectors formulate detection as a single regression problem and have become a common choice for real-time applications. The YOLOv8 line provides a size ladder from nano to medium models, which makes it possible to trade accuracy against latency on a fixed GPU budget. Fish detection in underwater video is difficult because animals are small, deformable, and partially transparent in turbid water, and because reflections and vegetation produce false candidates.

Counting requires more than detection. A per-frame detector counts the same fish many times in a video. Multi-object tracking associates detections across frames and assigns persistent identities. ByteTrack associates every detection box, including low-confidence boxes, with existing tracks. BoT-SORT adds camera-motion compensation and improved appearance matching. The number of distinct track identities over a sequence is a natural estimate of the number of individuals that visited the scene.

### 2.3 Density mapping and environmental coupling

Density can be estimated by aggregating detected positions into a grid or a kernel density estimate. When the camera geometry and water depth are known, areal and volumetric densities can be derived from counts. In practice, a single fixed camera observes only part of a pond, so the conversion from image counts to field density requires calibration that is rarely available. A map interface is nevertheless useful for organizing observations by site and for communicating spatial patterns.

Water quality affects fish distribution through dissolved oxygen, pH, temperature, turbidity, and ammonia. Process-based and statistical models are both used. Random forests provide a flexible baseline and expose feature importance, while small neural networks can capture smooth nonlinear responses. Paired sensor and fish-count data are scarce, so any model trained on synthetic data must be presented as a demonstration rather than as a calibrated predictor.

### 2.4 Positioning of this study

Most published fish-recognition studies report a single architecture on a single clean dataset. This study instead holds the data and evaluation protocol fixed while varying the backbone, and it reports detector scaling, tracking, counting, robustness, and computational cost in the same pipeline. The emphasis is on the constraints that determine whether a system can be used: recall on small fish, behavior under image degradation, sensitivity to class imbalance, and latency on a 4 GB GPU. The class space is deliberately broad because the available public data are broad, and a confidence gate is used so that unsupported species are not forced into the output.

## 3. Materials and Methods

### 3.1 System architecture

The system is organized into five layers: data and labels, perception, temporal aggregation, spatial and environmental analysis, and application. Figure 1 shows the complete architecture, including the corpora that build the training sets and the deployed path from a frame to a site report. The perception layer has two stages. An image or video frame is preprocessed and passed to a single-class fish detector. Each detected box is cropped and classified by a species model. For video, the detector output is also passed to a tracker, whose distinct identities give a count. Box centers are aggregated into a grid and a kernel density estimate, and the resulting densities can be attached to site coordinates for display on a map. Water-quality variables are modeled separately and linked to counts at the analysis stage. The layer structure of every network is inventoried in Appendix B.

![GeoFish-AI system architecture](figures/fig_system_architecture.png)
**Figure 1.** Overall architecture. The left columns assemble the classification and detection data and train the model ladders. The right columns are the deployed path from a frame to a species list, a count, a density surface, and a site report. Solid arrows transfer data; dashed arrows transfer trained weights.

### 3.2 Species scope and class space

The classifier covers 41 labels. The set includes the major Indian carps catla (*Catla catla*), rohu (*Labeo rohita*), common carp (*Cyprinus carpio*), and silver carp (*Hypophthalmichthys molitrix*), together with tilapia (*Oreochromis niloticus*), milkfish (*Chanos chanos*), several perches, pomfrets, mackerels, a prawn class, and a range of reef species drawn from Fish4Knowledge. The full label-to-species mapping is given in Appendix A.

The class space is defined by what the source corpora can support with enough labeled images to train and test a class. It is therefore broader than a single freshwater site and includes brackish and marine species. This is a deliberate design choice: the classifier is a general species engine, and a deployment at a freshwater site uses the subset of labels that are relevant there. The confidence gate, described in Section 3.6, prevents the model from assigning an unsupported label when the visual evidence is weak.

### 3.3 Datasets

The classification set was assembled from four public corpora. Fish4Knowledge contributes reef images from fixed underwater cameras. The Indian Seafood dataset contributes market photographs with studio-like backgrounds and a CC BY 4.0 license. Fish-gres contributes freshwater species imagery. StockFish contributes market fish photographed on plain surfaces. Table 1 gives the class count and split sizes for each source.

**Table 1.** Contributing datasets for the 41-class classification build.

| Dataset | Classes | Train | Val | Test | Total |
|---|---:|---:|---:|---:|---:|
| Fish4Knowledge | 23 | 2343 | 509 | 509 | 3361 |
| Indian Seafood | 7 | 1218 | 266 | 266 | 1750 |
| Fish-gres | 7 | 424 | 229 | 255 | 908 |
| StockFish | 4 | 573 | 123 | 123 | 819 |
| **Total** | **41** | **4558** | **1127** | **1153** | **6838** |

Detection used two sources. BrackishMOT provides underwater frames with fish bounding boxes and an official train/test split by sequence, which prevents frames from the same clip appearing on both sides. The Roboflow Aquarium Combined set provides aquarium photographs with instance boxes. Only the fish class was retained; every other object class was discarded. A small set of StockFish market images was added to the training pool to broaden appearance, with the BrackishMOT test split left untouched. The merged detection test split contains 1,000 images and 4,392 boxes.

Counting used the 20 BrackishMOT test sequences. Ground-truth counts were extracted from the MOT annotations by counting distinct track identities in each sequence, which avoids manual counting and keeps the reference consistent with the tracking task.

The water-quality analysis used a simulated table of 360 rows, generated for six sites over 60 days. It contains temperature, pH, dissolved oxygen, turbidity, ammonia, and fish count. The generating ranges and the dependence structure are documented in the source script, and every downstream artifact is labeled as simulated.

### 3.4 Data preparation

Classification images were deduplicated by content hash before splitting. The four sources photograph fish on very different surfaces, and a classifier can exploit that shortcut instead of learning the animal. To remove it, the fish was segmented with the u2net background-removal model and composited onto a uniform mid-gray background. The transformation is deterministic, so the same operation can be applied to training, validation, and test images without leaking split information.

Splits are approximately 70/15/15. Where the source recorded sessions or families, whole sessions or families were held out rather than individual frames, so near-duplicate frames from the same encounter do not straddle the split boundary. Two sources lack session metadata, and their splits are stratified random; this is a documented limitation. Images were resized to 224 pixels for classification and normalized with ImageNet statistics.

Detection labels were converted to a single class, fish, because species identification is handled downstream. Boxes were clipped to the image and frames with no fish were retained as negatives. The detector input size was 512 pixels for all reported runs, matching the training resolution.

The class distribution is long-tailed. The smallest class has 11 training images and the largest has 174, a ratio of 15.8. Rather than resampling, the training loss used class weights proportional to the inverse frequency, so each class contributes equally to the gradient. Macro-averaged metrics are reported alongside accuracy so that improvements on rare classes are visible.

### 3.5 Detection models

Three YOLOv8 sizes were trained: nano, small, and medium. All started from COCO-pretrained weights. Training used stochastic gradient descent as implemented by the Ultralytics trainer, automatic mixed precision, cosine learning-rate scheduling, mosaic augmentation closed for the last 10 epochs, a patience of 15 epochs, and a fixed seed of 42 with deterministic settings. The nano and small models were trained at batch size 4 on the 4 GB GPU. The medium model was trained at batch size 16 on a 16 GB T4 GPU because it did not fit the smaller card at a useful batch size.

The nano model was trained with three seeds to estimate run-to-run variance. The small and medium models were trained once each, and their results are interpreted against the nano seed spread.

### 3.6 Species classifiers

Eight model families were compared. A small convolutional network was trained from scratch as a lower bound. ResNet18 and ResNet50 used ImageNet weights. EfficientNet-B0 used ImageNet weights. ViT-B/16 used supervised ImageNet weights. Three DINOv2 variants were loaded through the timm interface: ViT-S/14, ViT-S/14 with register tokens, and ViT-B/14.

Training had two phases. In the first phase the backbone was frozen and only the classification head was trained for up to three epochs at a learning rate of 1e-3. In the second phase the whole network was fine-tuned at 1e-4. The transformer and DINOv2 models used 1e-5 in the second phase; at 1e-4 the DINOv2-S model collapsed to a uniform output, with the loss stuck at the uniform value of ln 41, which is 3.714. This is a stated hyperparameter difference, not a like-for-like tuning of every family. AdamW was used in both phases. The loss was class-weighted cross-entropy. Early stopping used a patience of five epochs on validation accuracy, and the best validation checkpoint was retained.

The base augmentation pipeline used random resized cropping to 224 pixels with a scale range of 0.8 to 1.0, horizontal flipping, and mild color jitter. All models were trained for 15 epochs except DINOv2-B/14, which was trained for 12 epochs at batch size 8 on a 16 GB T4 GPU. The shorter budget for B/14 reflects the larger memory footprint.

At inference, a crop is assigned to the highest-probability class. If the maximum softmax probability is below 0.6, the crop is reported as unknown. An optional energy-based out-of-distribution threshold can be supplied in the checkpoint metadata; when absent, the softmax gate alone is used. Test-time augmentation is enabled by default. The gate is important in the field because a detector may fire on a non-fish object or on a species outside the training set.

### 3.7 Tracking and counting

Two trackers shipped with Ultralytics were compared: ByteTrack and BoT-SORT. Each test sequence was processed at 512 pixels with a detection confidence of 0.25 and an IoU threshold of 0.5. Tracker state was reset between sequences so that identities do not leak across clips. The predicted count is the number of distinct track identities in the sequence. The reference count is the number of distinct ground-truth identities in the MOT annotation.

Counts were scored with mean absolute error and root mean squared error over all 20 sequences. Two sequences contain no fish. They were retained in the primary calculation because the deployed system sees empty clips too, and a tracker that invents fish in an empty tank should be penalized. A positive-ground-truth subset of 18 sequences is also reported for completeness, but it is not used as the primary number.

### 3.8 Density estimation and map output

For a selected frame, box centers are normalized to the image and accumulated into an 8 by 8 grid. A Gaussian kernel density estimate is computed over the same points and overlaid on the frame. Counts are converted to areal density by dividing by an assumed pond area of 500 square meters and to volumetric density by dividing further by an assumed mean depth of 1.5 meters. These geometry constants are configurable and are illustrative for the prototype; they are not a survey of a specific water body.

The demonstration uses annotation boxes so that the density transformation can be checked independently of detector error. In the deployed path the same aggregation runs on detector boxes. A Folium map places six sites in Jharkhand, namely Ranchi, Dhanbad, Jamshedpur, Bokaro, Hazaribagh, and Deoghar. Coordinates and densities on the map are illustrative and are intended to be replaced with field values.

### 3.9 Water-quality models

Two regressors were fitted on the simulated table: a random forest with 300 trees and a small multilayer perceptron with two hidden layers of 64 and 32 units. The input features were temperature, pH, dissolved oxygen, turbidity, and ammonia, and the target was fish count. The split was 80/20 with a fixed seed. Metrics were mean absolute error, root mean squared error, and R-squared. Random-forest feature importance was recorded. The neural network was trained for up to 80 epochs with early stopping.

### 3.10 Evaluation protocol

Classification metrics were accuracy, balanced accuracy, Matthews correlation coefficient, macro-averaged precision, recall and F1, and one-vs-rest macro AUROC. All are reported as fractions at four decimal places. Detection metrics were precision, recall, F1, mAP@50, and mAP@50-95, computed by the Ultralytics validator. Precision and recall are reported at the confidence that maximizes F1 on the evaluated split.

Computational cost was measured with a fixed protocol: fp32, batch size 1, 224 pixels for classifiers and 512 pixels for detectors, 10 warm-up iterations, then 50 timed iterations. The median and 95th percentile latency were recorded, and peak VRAM was read after subtracting the fixed CUDA context. Each model was freed before the next was loaded. Measurements were repeated in three independent processes, and the table reports the median of the three with the observed minimum and maximum. Parameters, FLOPs, and peak VRAM are deterministic; latency is not, because the GPU clock and thermal state drift.

Robustness was measured on a fixed 150-image subset of the detection test split. Four corruption families were applied at three severities: Gaussian noise, Gaussian blur, darkening, and JPEG compression. The clean subset was scored with the same protocol so that losses are relative to a matched baseline.

All experiments were run with PyTorch 2.8 and Ultralytics 8.4 on Windows. The code, frozen metric files, and figure-generation scripts are included with the repository. Datasets and trained weights are not redistributed because of size and licensing; the weights are published as release assets.

## 4. Results

### 4.1 Dataset characteristics

Table 1 summarizes the classification build. Fish4Knowledge contributes the largest share, with 23 classes and 3,361 images, followed by the Indian Seafood dataset with 7 classes and 1,750 images. The four sources together give 6,838 images across 41 classes. The training split contains 4,558 images, the validation split 1,127, and the test split 1,153.

Figure 2 shows the training distribution by class. Many classes are capped near 174 images, while a tail of rare classes falls below 60. The minimum is 11 images for *neoglyphidon_nigroris* and the maximum is 174, a ratio of 15.8. This imbalance is a property of the source data, not of the split, and it shapes the error analysis in Section 4.2.

![Class distribution](figures/fig_class_distribution.png)
**Figure 2.** Training images per class in the 41-class build. The distribution is long-tailed, with a 15.8x ratio between the largest and smallest class.

### 4.2 Species classification

Table 2 reports the classifier ladder on the 1,153-image test split. The scratch network reached 0.5230 accuracy, which confirms that the task is not trivially solved by low-level appearance. Every pretrained model exceeded 0.91. ResNet18 varied from 0.9159 to 0.9497 across three seeds, with a mean of 0.9289 and a standard deviation of 0.0182. ResNet50 reached 0.9350, EfficientNet-B0 0.9237, ViT-B/16 0.9245, DINOv2-S/14 0.9141, DINOv2-S/14 with registers 0.9471, and DINOv2-B/14 0.9410.

**Table 2.** Classifier ladder on the 41-class test split (n = 1,153). Metrics are fractions.

| # | Backbone | Params (M) | Val acc | Test acc | Bal. acc | MCC | Macro-F1 | AUROC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Scratch CNN | 0.40 | 0.5661 | 0.5230 | 0.4662 | 0.5131 | 0.4304 | 0.9664 |
| 2 | ResNet18, seed 42 | 11.20 | 0.9441 | 0.9211 | 0.9211 | 0.9188 | 0.8884 | 0.9991 |
| 3 | ResNet18, seed 43 | 11.20 | 0.9512 | 0.9497 | 0.9553 | 0.9483 | 0.9369 | 0.9990 |
| 4 | ResNet18, seed 44 | 11.20 | 0.9290 | 0.9159 | 0.9011 | 0.9135 | 0.8711 | 0.9971 |
| 5 | ResNet50 | 23.59 | 0.9636 | 0.9350 | 0.9496 | 0.9334 | 0.9294 | 0.9993 |
| 6 | EfficientNet-B0 | 4.06 | 0.9521 | 0.9237 | 0.9353 | 0.9216 | 0.9057 | 0.9986 |
| 7 | ViT-B/16 | 85.83 | 0.9272 | 0.9245 | 0.9479 | 0.9226 | 0.9158 | 0.9983 |
| 8 | DINOv2-S/14 | 22.07 | 0.9432 | 0.9141 | 0.9293 | 0.9124 | 0.9219 | 0.9991 |
| 9 | DINOv2-S/14-reg | 22.07 | 0.9601 | 0.9471 | 0.9538 | 0.9458 | 0.9375 | 0.9995 |
| 10 | DINOv2-B/14 | 86.61 | 0.9618 | 0.9410 | 0.9438 | 0.9394 | 0.9105 | 0.9995 |

The differences among the pretrained models are small relative to seed noise. The ResNet18 seed spread of 0.0182 is larger than the 0.0147 gap between the best test result overall (ResNet18 seed 43, 0.9497) and the shipped ResNet50 (0.9350), and larger than the 0.0121 gap between the best transformer result (DINOv2-S/14-reg, 0.9471) and ResNet50. A single-seed ranking should therefore not be read as a decisive ordering. The defensible conclusion is that transfer learning saturates near 0.93 to 0.95 on this dataset, and that no architecture is separated from the rest by more than the uncertainty of a single run.

The shipped default is ResNet50 because it has the highest validation accuracy of any single run (0.9636) and a training cost of 32.6 minutes on the 4 GB GPU. Selecting the checkpoint with the best test score would be selection on the test set, so the best test seed is reported but not shipped. The DINOv2-S/14-reg result is included as the strongest transformer-family result and is within 0.0026 of that seed.

Balanced accuracy and MCC track ordinary accuracy closely for the pretrained models. For ResNet50, balanced accuracy is 0.9496 and MCC is 0.9334, so the result is not an artifact of the majority classes. One-vs-rest AUROC is above 0.998 for every pretrained model, which indicates that the ranking of class scores is strong even when the top-1 decision is wrong.

Figure 3 shows the same test accuracies as a bar chart, with the shipped model marked. The visual ordering matches Table 2, and the two ResNet18 seeds bracket the ResNet50 result.

![Classifier accuracy](figures/fig_classifier_ladder.png)
**Figure 3.** Test accuracy for each classifier. The shipped ResNet50 is marked. The best single test score belongs to a ResNet18 seed, which is reported but not selected.

Figure 4 gives the row-normalized confusion matrix for ResNet50. The diagonal dominates, and most off-diagonal mass is concentrated in a few visually similar pairs.

![Confusion matrix](figures/fig_confusion_resnet50.png)
**Figure 4.** Row-normalized confusion matrix for the shipped ResNet50 on the test split. Values are percentages of the true class.

The weakest class by F1 is *neoglyphidon_nigroris*, with an F1 of about 0.40 and only 11 training images. Its own recall is high, as the confusion matrix shows, but precision is low because other rare, dark reef species are assigned to it. The failure is therefore driven by data scarcity and class overlap rather than by a systematic inability to recognize the species. The Indian carp label is also ambiguous: the Seafood source uses the name Indian carp for *Cyprinus carpio*, which collides with the common carp class. The merged label *indian_carp* reaches an F1 of 0.8736, and the collision is treated as a documented label-noise limitation rather than corrected post hoc.

Figures 5 and 6 show correct predictions and representative errors on held-out images.

![Correct predictions](figures/fig_predictions.png)
**Figure 5.** Correct species predictions on held-out test images, with true label and predicted confidence.

![Misclassifications](figures/fig_predictions_errors.png)
**Figure 6.** Representative misclassifications. The rare class *neoglyphidon_nigroris* acts as an attractor for other dark reef fish, and tilapia is confused with black snapper at high confidence.

### 4.3 Fish detection

Table 3 reports the detector ladder on the merged test split of 1,000 images and 4,392 boxes at 512 pixels. The nano model reached a mean mAP@50 of 0.5333 over three seeds, with a standard deviation of 0.0101. The small model reached 0.5804 and the medium model 0.5947. The ordering is monotone in every column: precision, recall, F1, mAP@50, and mAP@50-95 all improve from nano to small to medium. The gain from nano to small (+0.047 mAP@50) is larger than the gain from small to medium (+0.014), so returns diminish quickly with model size.

**Table 3.** Detector ladder on the merged test split (1,000 images, 4,392 boxes, 512 px).

| # | Model | Params (M) | Val mAP@50 | Test P | Test R | Test F1 | Test mAP@50 | Test mAP@50-95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | YOLOv8n, seed 42 | 3.14 | 0.7186 | 0.7688 | 0.5239 | 0.6231 | 0.5447 | 0.2767 |
| 2 | YOLOv8n, seed 43 | 3.14 | 0.7083 | 0.7611 | 0.5114 | 0.6118 | 0.5297 | 0.2588 |
| 3 | YOLOv8n, seed 44 | 3.14 | 0.7104 | 0.7666 | 0.5148 | 0.6160 | 0.5255 | 0.2678 |
| 4 | YOLOv8s | 11.14 | 0.7415 | 0.8031 | 0.5525 | 0.6546 | 0.5804 | 0.2997 |
| 5 | YOLOv8m | 25.86 | 0.7551 | 0.8164 | 0.5806 | 0.6786 | 0.5947 | 0.3170 |

The weak column is recall. Precision ranges from 0.77 to 0.82, while recall ranges from 0.52 to 0.58. The detector is conservative: most boxes it emits are correct, but many small or distant fish are missed. This asymmetry is the main source of counting error, and it is visible in the qualitative comparison in Figure 7, where the predicted boxes align with the larger animals but miss several small ones.

![Detection ground truth and predictions](figures/fig_detection_gt_pred.png)
**Figure 7.** Ground-truth boxes (green) and YOLOv8s predictions (blue) on three test frames. The frames are the three with the largest median annotated box area among images holding two to six fish. The detector recovers large animals and misses small or partially occluded ones, which is the recall gap reported in Table 3.

Validation mAP@50 is consistently higher than test mAP@50, by about 0.16 to 0.18. The gap reflects the difference between the validation and test composition and the difficulty of the merged test frames; it is reported rather than smoothed. The medium model stopped at epoch 40 of a 54-epoch budget under the patience rule, while the small model stopped at 50 of 59 and the nano runs between 46 and 52 of 60. Re-scoring the medium model locally reproduced its T4 test numbers to within 0.0005 on every metric, so the batch-size difference between the two machines is not measurable here.

### 4.4 Computational cost

Table 4 reports parameters, FLOPs, peak VRAM, and batch-1 latency. Latency is the median of three independent processes, with the observed range in parentheses. Parameters, FLOPs, and VRAM are deterministic; latency drifts with the GPU clock and thermal state.

**Table 4.** Computational cost on the 4 GB laptop GPU. Classifiers at 224 px, detectors at 512 px, fp32, batch 1.

| Model | Params (M) | GFLOPs | Peak VRAM (MB) | p50 latency (ms) | Range (ms) | FPS |
|---|---:|---:|---:|---:|---:|---:|
| Scratch CNN | 0.40 | 1.47 | 22.5 | 3.37 | 3.1-3.5 | 296.7 |
| ResNet18 | 11.20 | 3.63 | 53.1 | 12.07 | 9.5-12.5 | 82.9 |
| ResNet50 | 23.59 | 8.17 | 101.8 | 28.70 | 25.7-28.9 | 34.8 |
| EfficientNet-B0 | 4.06 | 0.77 | 26.3 | 34.36 | 33.4-38.0 | 29.1 |
| ViT-B/16 | 85.83 | 22.54 | 335.5 | 21.90 | 20.9-25.1 | 45.7 |
| DINOv2-S/14 | 22.07 | 12.25 | 89.9 | 30.80 | 25.8-31.1 | 32.5 |
| DINOv2-S/14-reg | 22.07 | 12.46 | 90.0 | 30.37 | 26.6-32.4 | 32.9 |
| DINOv2-B/14 | 86.61 | 46.32 | 341.0 | 30.01 | 27.8-30.4 | 33.3 |
| YOLOv8n | 3.14 | 5.53 | 27.1 | 37.43 | 34.6-37.8 | 26.7 |
| YOLOv8s | 11.14 | 18.20 | 69.7 | 35.83 | 31.9-36.7 | 27.9 |
| YOLOv8m | 25.86 | 50.36 | 145.5 | 43.67 | 38.3-51.9 | 22.9 |

FLOPs do not predict latency on this GPU. EfficientNet-B0 has the lowest arithmetic cost in the table (0.77 GFLOPs) and the highest classifier latency (34.36 ms), while ResNet50 does more than ten times the arithmetic in 28.70 ms. Depthwise convolutions are memory-bound, and at batch size 1 the GPU is not saturated. DINOv2-B/14 is not slower than DINOv2-S/14 (30.01 ms versus 30.80 ms) despite 3.8 times the FLOPs, for the same reason. At batch size 1, latency measures kernel launch and memory traffic as much as arithmetic.

The practical implication is that model size alone is a poor guide for deployment. ResNet50 fits in about 102 MB of VRAM and classifies a crop in about 29 ms. YOLOv8s needs about 70 MB and detects in about 36 ms. A frame with one fish therefore costs roughly 65 ms of model time, or about 15 frames per second before preprocessing and I/O; a frame with many fish costs more because the classifier runs once per crop. The 4 GB card is sufficient for every model in the table, including DINOv2-B/14, but the larger transformer leaves little headroom for a batch.

Latency varied by up to about 25 percent between sessions, and the GPU was observed at 85 degrees Celsius under sustained load. Only rows measured in the same session are directly comparable, and the latency claims in this paper are about ordering within Table 4, not about absolute deployment throughput.

### 4.5 Robustness to image degradation

Table 5 reports mAP@50 for the shipped YOLOv8s on the 150-image corruption subset. The clean reference on this subset is 0.5765, close to the full-test 0.5804, so the subset is representative.

**Table 5.** Robustness of YOLOv8s to controlled corruption (mAP@50, 150-image subset, 512 px).

| Corruption | Severity 1 | Severity 2 | Severity 3 |
|---|---:|---:|---:|
| Clean reference | - | 0.5765 | - |
| Gaussian blur | 0.5714 | 0.5737 | 0.5711 |
| Darkening | 0.5682 | 0.5688 | 0.5508 |
| JPEG compression | 0.5664 | 0.5390 | 0.3754 |
| Gaussian noise | 0.5015 | 0.1984 | 0.0168 |

Blur and darkening are almost free. The harshest blur costs 0.005 mAP@50 and the harshest darkening 0.026. This is encouraging for pond footage, where turbidity acts like blur and underexposure is common. JPEG compression is harmless at low and medium severity but falls to 0.3754 at the highest setting, a loss of 0.20. Gaussian pixel noise is the one catastrophic failure: 0.5015 at severity 1, 0.1984 at severity 2, and 0.0168 at severity 3. The detector has effectively stopped working at the highest noise level.

The pattern is consistent with the nature of the corruptions. Blur and darkening preserve the low-frequency shape cues that the detector relies on. JPEG compression removes high-frequency detail gradually. Additive noise, by contrast, creates high-frequency structure everywhere and shifts the input statistics away from the clean training distribution. In a field deployment, the relevant warning is sensor noise under high gain or poor light, not turbidity as such. Figure 8 plots the same numbers.

![Robustness](figures/fig_robustness.png)
**Figure 8.** Detection mAP@50 under four corruption families and three severities. Gaussian noise is the dominant failure mode.

### 4.6 Tracking and counting

Table 6 reports counting error over all 20 BrackishMOT test sequences. BoT-SORT achieved a mean absolute error of 7.20 and a root mean squared error of 12.93. ByteTrack achieved 9.25 and 17.43. BoT-SORT is better on every metric and is the shipped tracker.

**Table 6.** Counting error over all 20 test sequences, 512 px.

| Tracker | Sequences | MAE | RMSE |
|---|---:|---:|---:|
| BoT-SORT | 20 | 7.20 | 12.93 |
| ByteTrack | 20 | 9.25 | 17.43 |

On the 18 sequences that contain at least one fish, BoT-SORT reaches an MAE of 7.72 and an RMSE of 13.58, while ByteTrack reaches 10.00 and 18.33. The all-20 MAE is lower than the 18-sequence MAE because the two empty clips enter as zero error when the tracker correctly predicts zero. Reporting only the positive subset would inflate the apparent error, so the all-20 result is primary. Mean absolute percentage error is 140.2 percent for BoT-SORT on the positive subset; it is not meaningful on the all-20 set because true counts reach zero.

The error is dominated by dense schools. When fish cross or occlude one another, track identities fragment, and one individual can be counted several times. In sparse scenes the tracker is closer to the reference. The appropriate remedy is temporal smoothing or a re-identification step, not a larger detector, because the detector already localizes most large fish and the failure is in association across frames.

### 4.7 Density and spatial output

Figure 9 shows the density output for one BrackishMOT frame. The left panel is the frame, the middle panel is the 8 by 8 count grid, and the right panel is the Gaussian kernel density overlay. The estimate is four fish for this frame, which is consistent with the annotated boxes. The grid preserves the coarse spatial arrangement, and the kernel estimate gives a smoother surface for display.

![Density output](figures/fig_density.png)
**Figure 9.** Density aggregation for one test frame: frame, 8 by 8 count grid, and kernel density overlay. The count is derived from box centers.

Areal density is obtained by dividing the count by an assumed pond area of 500 square meters, and volumetric density by further dividing by an assumed mean depth of 1.5 meters. For four fish, these are 0.008 per square meter and 0.0053 per cubic meter. The values are illustrative because the camera does not observe the whole pond and the geometry constants are not calibrated. They demonstrate the conversion and provide a consistent unit for comparing frames and sites, not an absolute field estimate.

The map view places the six Jharkhand sites at illustrative coordinates and attaches the estimated densities. Its role is organizational: it shows how per-site observations would be stored, compared, and presented. Replacing the illustrative coordinates and densities with field measurements is a deployment task, not a modeling one.

### 4.8 Water-quality models

Table 7 reports the water-quality results on the simulated 360-row table. The random forest reached an MAE of 2.634, an RMSE of 3.299, and an R-squared of 0.2782. The multilayer perceptron reached 3.051, 3.964, and -0.0422. The random forest is the better model, but its explanatory power is modest: it accounts for about 28 percent of the variance in fish count.

**Table 7.** Water-quality models on simulated data (360 rows).

| Model | MAE | RMSE | R-squared |
|---|---:|---:|---:|
| Random forest | 2.634 | 3.299 | 0.2782 |
| MLP | 3.051 | 3.964 | -0.0422 |

Random-forest feature importance was 0.427 for dissolved oxygen, 0.236 for pH, 0.122 for temperature, 0.116 for turbidity, and 0.099 for ammonia. Dissolved oxygen and pH dominate, which is consistent with the generating process. The modest R-squared reflects the noise added to the simulated counts, the discretization of counts to integers, and the fact that the forest is fitting a nonlinear surface from 288 training rows. The negative R-squared of the MLP means it does worse than predicting the mean, which is a reminder that a small neural network is not automatically competitive on tabular data of this size.

These results are a demonstration of coupling, not a calibration. The table is synthetic, and no claim is made that the fitted relationship holds in a real pond. The value of the exercise is architectural: it shows where sensor data would enter the pipeline and how a count model would be evaluated once paired field data exist.

### 4.9 End-to-end behavior

Figure 10 shows the deployed two-stage path on an aquarium test frame. The detector found two fish. The classifier accepted the upper fish as *dascyllus_reticulatus* with a confidence of 0.967 and rejected the lower fish at 0.28, below the 0.6 gate. The reported count is therefore two detected fish and one species-confirmed fish. A third fish at the bottom of the frame was not detected at all. This single example captures the three behaviors that matter operationally: the detector can miss animals, the classifier can abstain, and the count of detected boxes is not the same as the count of confidently identified individuals.

![End-to-end example](figures/fig_endtoend.jpg)
**Figure 10.** End-to-end output. The green box is accepted at 0.97; the orange box is below the confidence gate at 0.28 and is reported as unknown. The fish at the bottom is missed by the detector.

The separation is useful. A monitoring report can state how many fish were seen, how many were identified, and how many detections were ambiguous, rather than collapsing all three into a single number. The gate also protects against unsupported species: when the classifier is asked about an animal outside the 41-class set, a low maximum probability produces unknown instead of a confident wrong label.

### 4.10 Accuracy versus time cost

Table 8 turns the latency measurements into an efficiency comparison. Each model is charged for its errors by dividing batch-1 latency by test accuracy, which gives the average milliseconds needed to obtain one correct species label. The ratio is crude: it treats a wrong label and a millisecond of waiting as interchangeable, and in practice a wrong label costs more. It is still useful because it ranks models the way a deployment budget does, and it exposes models that are expensive without being accurate.

**Table 8.** Accuracy against batch-1 latency for the classifiers. The correct-crop column is latency divided by test accuracy. Pareto marks models that no other model beats on both accuracy and latency.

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

Within the pretrained set, ResNet18 seed 43 lies alone on the accuracy-latency frontier. It is both the most accurate model on test (0.9497) and the fastest pretrained model (12.07 ms), so every other pretrained row is slower and less accurate at the same time. ResNet50 needs 2.4 times the latency for 0.0147 less test accuracy. EfficientNet-B0 is dominated twice over: ViT-B/16 is more accurate (0.9245 against 0.9237) and 1.6 times faster, and ResNet18 is more accurate still at 12.07 ms. The three DINOv2 variants cluster at about 30 ms; the register variant is the strongest of them but still 1.7 ms slower than ResNet50 for 0.0121 more test accuracy. The frontier position of ResNet18 depends on the seed: the other two seeds score 0.9211 and 0.9159 at the same latency, or 13.10 and 13.18 ms per correct crop.

This does not overturn the shipped default, but it narrows its justification. ResNet18 seed 43 is the best of three seeds whose test scores span 0.0182, and its validation accuracy (0.9512) is below ResNet50 (0.9636). Promoting it now because it wins on test would be selection on the test set, which the reporting rule exists to prevent. The cost result does change the recommendation for a latency-bound site: below about 20 ms per crop, ResNet18 is the rational choice, its test accuracy is indistinguishable from the shipped model, and the choice can be fixed in advance by the same validation rule once more seeds are available.

The detector has a clearer operating point. YOLOv8s is both more accurate and nominally faster than YOLOv8n (0.5804 against 0.5333 mAP@50; 35.83 against 37.43 ms), although the 1.6 ms latency difference is inside the run-to-run drift and should be read as a tie. YOLOv8m buys 0.0143 mAP@50 over the small model for 7.84 ms, a 22 percent latency increase for a 2.5 percent accuracy gain. The small model is therefore the efficient choice and is the one shipped.

The two stages interact through the number of fish per frame. A frame with k fish costs one detector pass plus k classifier passes, so a three-fish frame takes 72 ms with YOLOv8s and ResNet18 (13.9 frames per second), 122 ms with ResNet50 (8.2), and 127 ms with DINOv2-S/14-reg (7.9). At 20 fish the same configurations take 277 ms, 610 ms, and 643 ms. The classifier dominates the budget as schools get denser, which is the opposite of the intuition that detection is the expensive stage. For sparse scenes the detector's recall, not its speed, is the limiting factor.

## 5. Discussion

### 5.1 Principal findings

The first finding is that pretraining matters far more than architecture. The scratch network reached 0.5230, while every pretrained model exceeded 0.91. The gap of about 39 to 42 accuracy points is much larger than the spread among pretrained models. Once a model starts from a strong visual representation, the choice between ResNet, EfficientNet, ViT, and DINOv2 changes the result by a few points at most, and part of that difference is seed noise.

The second finding is that the detector, not the classifier, limits the system. Classification accuracy is above 0.93 for the shipped model, but detection recall is only about 0.55. A fish that is not detected cannot be classified or counted. The precision-recall asymmetry means the system is conservative: it reports relatively few false fish, but it misses many real ones, especially small or distant individuals. For monitoring, this is a bias toward undercounting, which is preferable to inventing animals but still a bias that must be disclosed.

The third finding is that counting error is an association problem. BoT-SORT reduces MAE from 9.25 to 7.20 relative to ByteTrack, but both trackers struggle in dense schools. The detector localizes most large fish, and the remaining error comes from identity switches when fish cross. Temporal smoothing, motion models, or appearance re-identification are the appropriate next steps.

The fourth finding is that robustness depends on the corruption type. Blur and darkening, which are the closest analogues of turbidity and poor light, cause little damage. Gaussian noise is catastrophic. This matters because the intuitive fear in pond monitoring is murky water, while the measured vulnerability is sensor noise at high gain. The practical recommendation is to control exposure and denoise before detection rather than to train a larger detector.

The fifth finding is that environmental coupling can be demonstrated but not calibrated with the available data. The random forest explains about 28 percent of the variance in a synthetic table. That is enough to show the interface between vision counts and water-quality variables, but not enough to claim a field relationship.

### 5.2 Interpretation

The classifier results are consistent with the view that large-scale pretraining transfers well to fine-grained biological images. DINOv2-S/14 with registers is the best transformer result, and the register variant improves on the plain S/14 by 0.033. This is a meaningful gain for a change that does not alter the parameter count, and it supports the report that register tokens clean up transformer features. The B/14 model is slightly behind S/14-reg on test despite a higher validation score, which is within the noise of a 1,153-image test split: a 0.007 difference corresponds to about eight images.

The choice of ResNet50 as the shipped model is a compromise between accuracy, validation behavior, and cost. It has the highest validation accuracy, trains in about 33 minutes on the 4 GB GPU, and classifies a crop in about 29 ms. The best test run is a ResNet18 seed, which is cheaper still, but selecting it because of its test score would be selection on the test set. Reporting the seed spread and the selection rule is more informative than shipping the numerically best test run.

The efficiency comparison in Section 4.10 sharpens that choice. ResNet18 is more accurate on test and about 2.4 times faster than the shipped model, so on measured cost the smaller network is preferable. The default stays with ResNet50 because the selection rule is validation-based and the ResNet18 advantage rests on one seed; a deployment with a tight latency budget should reverse the choice and report it as such.

The long tail is the main source of classification error. The weakest class has 11 training images and a low precision because other rare species are assigned to it. This is a data problem, not an architecture problem: a larger backbone cannot invent examples that are not present. The appropriate responses are targeted collection, few-shot adaptation, or a hierarchical label space that groups visually similar species and defers the species decision.

Label noise is a second, smaller source. The Seafood source uses Indian carp for *Cyprinus carpio*, which overlaps with the common carp class. The merged label reaches an F1 of 0.8736, which is lower than the network's average but not catastrophic. The collision is documented rather than silently merged, because merging the two classes would change the label space and invalidate comparisons.

The detection results show a clear size effect but diminishing returns. The medium model is better than the small model by 0.014 mAP@50, at 2.3 times the parameters and 1.2 times the latency. On a 4 GB GPU, the small model is the better operating point: it fits comfortably, runs at about 28 FPS for detection alone, and captures most of the gain over nano. The medium model is useful when accuracy matters more than throughput.

The complexity results caution against using FLOPs as a proxy for speed. EfficientNet-B0 is the cheapest model by arithmetic and the slowest classifier at batch size 1. Depthwise convolution has low arithmetic intensity, so it is limited by memory traffic and kernel launch overhead. At batch size 1, a GPU is often underutilized, and the ranking of models by latency can differ from the ranking by FLOPs. Deployment decisions should be based on measured latency on the target device, not on parameter counts.

### 5.3 Limitations and threats to validity

The most important limitation is domain shift. The classifier is trained on gray-background composites of market, reef, and freshwater photographs, while the detector operates on underwater video. The gray background removes a shortcut but also creates images that do not look like field frames. The high classification accuracy on the held-out split therefore measures performance on the curated distribution, not on raw underwater crops. The end-to-end example shows the consequence: a fish can be detected but rejected by the gate because the crop is unlike the training distribution.

The second limitation is the test split composition. The classification test set is drawn from the same four corpora as training, with session-aware splits where metadata allowed. It is a held-out split, but it is not an external test set. A classifier evaluated on images from a new river, camera, or season may perform worse. The seed spread of 0.0182 is a lower bound on the uncertainty, not a substitute for external validation.

The third limitation is the single-seed budget for the expensive models. Only the scratch and ResNet18 rungs were run with three seeds. The DINOv2 and ViT results are single-seed, so their ordering should be read against the ResNet18 spread. The medium detector is also single-seed, although its local re-score reproduced the T4 result closely.

The fourth limitation is the detector test set. The merged test split combines aquarium and brackish frames, and the aquarium frames are visually cleaner than the brackish ones. The aggregate mAP therefore depends on the mix, and the per-domain performance is not reported separately. The counting experiment is restricted to BrackishMOT, which is the more relevant underwater domain.

The fifth limitation is counting ground truth. The reference is the number of distinct MOT identities, which is a property of the annotation protocol. If an annotator splits one fish into two identities, the reference is wrong in the same way the tracker might be. The MAE of 7.20 is therefore relative to the annotation, not to a manual census.

The sixth limitation is the water-quality model. The data are simulated, the sample is small, and the R-squared is modest. No field calibration is claimed. The GIS coordinates are also illustrative.

Finally, latency is thermal-drift limited. The GPU was observed at 85 degrees Celsius, and repeated runs varied by up to 25 percent. The complexity table is useful for ordering models measured in the same session, but it is not a deployment benchmark.

### 5.4 Operational considerations

A deployment should treat the system as an assistant rather than an autonomous survey instrument. The confidence gate should be exposed to the user, and the report should separate detected, identified, and ambiguous individuals. The detector should be run at the highest resolution that fits the latency budget, because small fish are the main failure mode. Exposure and gain should be controlled to avoid the noise regime that destroys detection. Counting should be smoothed over time, and dense schools should be flagged for manual review.

The class space should be adapted to the site. A freshwater pond does not need reef species, and a model trained only on the relevant subset will have less label noise and a smaller confusion surface. The current 41-class model is a general engine and a stress test, not a final site-specific classifier.

## 6. Conclusion and Future Work

This paper described GeoFish-AI, a two-stage system for fish monitoring that combines detection, species classification, tracking, counting, density estimation, and a map interface. On a 41-class classification set of 6,838 images, transfer learning raised accuracy from 0.5230 for a scratch network to 0.9497 for the best pretrained model, with ResNet50 shipped as the default at 0.9350 because it was selected on validation performance. On a merged detection test set of 1,000 images and 4,392 boxes, YOLOv8m reached 0.5947 mAP@50, and the smaller YOLOv8s reached 0.5804 at lower cost. BoT-SORT counting reached an MAE of 7.20 over 20 sequences. Controlled corruptions showed robustness to blur and darkening, graceful degradation under JPEG compression, and catastrophic failure under high Gaussian noise. A simulated water-quality model reached an R-squared of 0.2782.

The results support three conclusions. First, a two-stage design is practical: a species-agnostic detector plus a strong classifier is easier to extend than a single multi-class detector, and it allows the classifier to abstain. Second, the binding constraints are data and detection recall, not classifier capacity. Third, evaluation must include cost and robustness, because the fastest model by FLOPs is not the fastest on the device, because a smaller backbone matched the shipped accuracy at less than half the latency, and because the most damaging corruption is not the one that is most intuitive.

Future work should proceed on four fronts. The first is data: targeted collection for rare species, site-specific classes, and paired underwater crops with labels, so that the classifier is trained and tested on the deployment distribution. The second is detection: higher-resolution tiling, small-object augmentation, and per-domain evaluation to raise recall without sacrificing precision. The third is tracking: temporal smoothing and re-identification to reduce identity fragmentation in dense schools. The fourth is field validation: paired sensor and count data, calibrated camera geometry, and a longitudinal deployment at one or more sites. Extending the system to acoustic and environmental DNA observations would provide complementary evidence where cameras cannot see.

## References

1. Aharon, N., Orfaig, R., and Bobrovsky, B. Z. (2022). BoT-SORT: Robust associations multi-pedestrian tracking. arXiv preprint arXiv:2206.14651.
2. Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32.
3. Cui, Y., Jia, M., Lin, T. Y., Song, Y., and Belongie, S. (2019). Class-balanced loss based on effective number of samples. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 9268-9277.
4. Darcet, T., Oquab, M., Mairal, J., and Bojanowski, P. (2024). Vision transformers need registers. In International Conference on Learning Representations.
5. Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., et al. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. In International Conference on Learning Representations.
6. Fisher, R. B., Chen-Burger, Y. H., Giordano, D., Hardman, L., and Lin, F. P. (2016). Fish4Knowledge: Collecting and Analyzing Massive Coral Reef Fish Video Data. Springer.
7. Food and Agriculture Organization of the United Nations (2022). The State of World Fisheries and Aquaculture 2022. FAO, Rome.
8. He, K., Zhang, X., Ren, S., and Sun, J. (2016). Deep residual learning for image recognition. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 770-778.
9. Jocher, G., Chaurasia, A., and Qiu, J. (2023). Ultralytics YOLOv8. Software, https://github.com/ultralytics/ultralytics.
10. Loshchilov, I., and Hutter, F. (2019). Decoupled weight decay regularization. In International Conference on Learning Representations.
11. Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., Khalidov, V., et al. (2023). DINOv2: Learning robust visual features without supervision. Transactions on Machine Learning Research.
12. Pedersen, M., Lehotsky, D. A., Nikolov, I., and Moeslund, T. B. (2022). BrackishMOT: The brackish multi-object tracking dataset. In Scandinavian Conference on Image Analysis, 476-490.
13. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., and Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In Proceedings of the IEEE International Conference on Computer Vision, 618-626.
14. Tan, M., and Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In Proceedings of the International Conference on Machine Learning, 6105-6114.
15. Zhang, Y., Sun, P., Jiang, Y., Yu, D., Weng, F., Yuan, Z., et al. (2022). ByteTrack: Multi-object tracking by associating every detection box. In European Conference on Computer Vision, 1-21.
16. Roboflow Universe (2023). Aquarium Combined dataset. https://universe.roboflow.com.
17. Kaggle (2023). Indian Seafood dataset. https://www.kaggle.com.
18. Kaggle (2023). Fish-gres dataset. https://www.kaggle.com.
19. Kaggle (2023). StockFish dataset. https://www.kaggle.com.
20. Folium (2023). Folium: Python data, Leaflet.js maps. Software, https://python-visualization.github.io/folium/.

## Appendix A. Class Labels

The table lists the folder labels used by the classifier and the scientific names recorded in the source metadata. Names are reproduced as recorded; some are lowercase or abbreviated in the original files.

| Label | Scientific name |
|---|---|
| catla | *Catla catla* |
| rohu | *Labeo rohita* |
| common_carp | *Cyprinus carpio* |
| silver_carp | *Hypophthalmichthys molitrix* |
| chanos | *Chanos chanos* |
| eleutheronema | *Eleutheronema tetradactylum* |
| johnius | *Johnius trachycephalus* |
| nibea | *Nibea albiflora* |
| tilapia | *Oreochromis niloticus* |
| rastrelliger | *Rastrelliger faughni* |
| upeneus | *Upeneus moluccensis* |
| abudefduf_vaigiensis | *Abudefduf vaigiensis* |
| acanthurus_nigrofuscus | *Acanthurus nigrofuscus* |
| amphiprion_clarkii | *Amphiprion clarkii* |
| balistapus_undulatus | *Balistapus undulatus* |
| black_pomfret | *Parastromateus niger* |
| black_snapper | *Macolor niger* |
| cathigaster_valentini | *Cathigaster valentini* |
| chaetodon_lunulatus | *Chaetodon lunulatus* |
| chaetodon_trifascial | *Chaetodon trifascialis* |
| chromis_chrysura | *Chromis chrysura* |
| dascyllus_reticulatus | *Dascyllus reticulatus* |
| hemigymnus_fasciatus | *Hemigymnus fasciatus* |
| hemigymnus_melapterus | *Hemigymnus melapterus* |
| indian_carp | *Labeo spp.* |
| lutjanus_fulvus | *Lutjanus fulvus* |
| mackerel | *Rastrelliger kanagurta* |
| myripristis_kuntee | *Myripristis kuntee* |
| neoglyphidon_nigroris | *Neoglyphidodon nigroris* |
| neoniphon_sammara | *Neoniphon sammara* |
| pempheris_vanicolensis | *Pempheris vanicolensis* |
| pink_perch | *Nemipterus spp.* |
| plectroglyphidodon_dickii | *Plectroglyphidodon dickii* |
| pomacentrus_moluccensis | *Pomacentrus moluccensis* |
| pomfret | *Pampus argenteus* |
| prawn | *Penaeus spp.* |
| scaridae | *Scaridae* |
| scolopsis_bilineata | *Scolopsis bilineata* |
| siganus_fuscescen | *Siganus fuscescens* |
| zanclus_cornutus | *Zanclus cornutus* |
| zebrasoma_scopas | *Zebrasoma scopas* |

## Appendix B. Model layer inventory

Layer counts were produced by src/model_layers.py, which instantiates the shipped architectures and counts their modules. Three conventions are reported. Conv and FC count convolution and fully connected layers. Norm counts batch normalization and layer normalization. Blocks counts residual, MBConv, transformer, and repeated detector blocks. Modules counts every nn.Module instance, including activations, pooling, dropout, and containers; for YOLO this is the number Ultralytics prints as layers.

Two naming details apply. ResNet18 and ResNet50 are named for their main-path depth, but the 1 by 1 projection convolutions in the shortcut paths add three convolution layers, so the full convolution plus fully connected count is 21 and 54. The transformer models have one convolution, the patch embedding, and place their depth in 12 transformer blocks, each with one self-attention module and a two-layer MLP.

**Table 9.** Layer inventory for the classifiers. Parameter totals match Table 2.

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

**Table 10.** Layer inventory for the detectors. Parameter totals match Tables 3 and 4.

| Model | Params (M) | Conv | FC | Norm | Attn | Blocks | Conv+FC | Modules |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n | 3.14 | 64 | 0 | 57 | 0 | 20 | 64 | 226 |
| YOLOv8s | 11.14 | 64 | 0 | 57 | 0 | 20 | 64 | 225 |
| YOLOv8m | 25.86 | 84 | 0 | 77 | 0 | 30 | 84 | 295 |

The water-quality network is a multilayer perceptron with inputs for temperature, pH, dissolved oxygen, turbidity, and ammonia, two hidden layers of 64 and 32 units, and one output. It therefore has three linear layers and 2,497 parameters. The random forest is an ensemble of 300 trees and is not a layered network.

![Layer structure](figures/fig_model_blocks.png)
**Figure 11.** Layer stacks for the four architecture families. Output sizes are for a 224 px classifier input and a 512 px detector input.
