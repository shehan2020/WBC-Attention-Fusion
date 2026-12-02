# Attention-guided WBC fusion

Research reconstruction of the five-class classifier described by Md Sazzad Hossain Shehan, Mazharul Islam, Abdur Rahim, Mukther Uddin, Md Mizanur Rahman, Md Sumon Rana, Md Azharul Islam, Mohammed Majid Bakhsh, Maria Kabtia and Dinar Ibn Raihan. *Discover Analytics* 4, article 37 (2026). [Paper](https://doi.org/10.1007/s44257-026-00086-1)

## Status

This is a **paper-based research reconstruction**. It was written from the paper's Methods, tables and figures
and from a reconstruction bundle. It is not the authors' original code, and it has not been endorsed by them.
No author source code, curated image list, split indices, trained checkpoint or annotation file was available.

* **No model in this repository has been trained on real images, and no result from a new run is reported.**
  The accuracy figures below are the paper's printed values, copied for reference. They are not reproduced here.
* Software behaviour is checked by unit tests on synthetic images and by forward and backward passes through the
  real architectures. See [Verification](#verification) for exactly what ran and what did not.
* Where the paper leaves a detail open, the choice made here is stated next to the instruction that uses it.

## Quick start

Python 3.10 or 3.11.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m unittest discover -v   # offline, no data or weights needed
```

The `--extra-index-url` line selects CPU wheels. For GPU training install a CUDA build of `torch==2.1.2` and
`torchvision==0.16.2` instead, then the remaining pins. On Windows set `PYTHONUTF8=1` before loading pretrained
NASNetMobile weights (`pytorchcv` reads its model index with the locale codec and fails on cp1252).

| Component | Version used for the checks below |
|---|---|
| Python | 3.11.9 |
| torch / torchvision | 2.1.2+cpu / 0.16.2 (CPU build) |
| timm / huggingface_hub / safetensors | 1.0.15 / 0.30.2 / 0.5.3 |
| numpy / scipy / scikit-learn / Pillow | 1.26.4 / 1.11.4 / 1.3.2 / 10.4.0 |
| OS / hardware | Windows 11, CPU only. CUDA, AMP and multi-GPU paths were **not** exercised. |

`huggingface_hub` is pinned because an unpinned install resolved version 2.5.0, which lacks an import that
`timm==1.0.15` needs. Every pretrained timm model (DINOv2, ConvNeXt V2, CoAtNet) then fails to load with
"Hugging Face hub model specified but package not installed".

## Data acquisition

Download the original cell images, labels and any available localization metadata from the providers. Record the archive version, checksum, extraction procedure, microscope subset and class mapping. The complete PBC archive includes cell types outside this paper's five-class task. Exclude immature granulocytes, erythroblasts and platelets. Use verified five-class diagnoses from Raabin. Keep segmentation masks, reports, repeated views, and already-augmented copies identifiable. Preserve specimen, slide, field and parent-cell links where available. [PBC-Normal, Acevedo et al.](https://data.mendeley.com/datasets/snkd93bnjr/1) · [Raabin-WBC downloads](https://raabindata.com/)

| Cohort in Table 2 | Basophil | Eosinophil | Lymphocyte | Monocyte | Neutrophil | Total |
|---|---:|---:|---:|---:|---:|---:|
| PBC-Normal | 1,218 | 3,117 | 1,214 | 1,420 | 3,329 | 10,298 |
| Original Raabin-WBC | 301 | 1,066 | 3,471 | 795 | 8,891 | 14,514 |
| Rebalanced Raabin-WBC | 2,119 | 3,041 | 3,471 | 2,688 | 5,989 | 17,308 |
| Combined study cohort | 3,337 | 6,158 | 4,685 | 4,108 | 9,318 | 27,606 |

**Paper inconsistency.** The original Raabin-WBC row prints a total of 14,514, but its five class counts (301 + 1,066 + 3,471 + 795 + 8,891) sum to 14,524. Every other row of Table 2 adds up. This repository keeps the printed class counts, because `rebalance.py` derives its sampling ratios from them, and records the 10-image gap as unresolved. Check it against the archive you download.

The paper describes augmentation and downsampling before combining cohorts. The supplied paper does not give the partition membership, grouping keys, crop coordinates, derivative lineage, or exact selection seed. If the original cohort is recovered, retain its split and audit the linkage of all derivatives to their source cells. Document unresolved overlaps. The reconstruction option begins with originals, groups them before splitting, then applies the Table 2 balancing ratios to the Raabin training rows only. Its effective draw counts can differ from the paper's totals. Oversampled copies undergo independent training augmentation. Validation and test records remain unique input records. Imported historical balanced data should use the existing manifest and omit the extra balancing flag.

## Prepare a dataset

Use local source IDs `pbc` and `raabin` and lower-case class labels in the order shown above. A reviewed local metadata file needs `path,label,source,group` and accepts `id,split,box`. A template with pseudonymous IDs and two box-bearing Raabin rows is in [`examples/source_map.example.csv`](examples/source_map.example.csv). Paths are relative to the data root; preserved archive identifiers can be stored in a private sidecar. Group IDs must link all images of the same known subject, slide or parent cell at the highest supported level, including across sources where appropriate. A blank group falls back to the file hash and only establishes exact-file linkage. Review this before deriving a split. For already assigned splits use train, val, test.

For each cropped experiment, supply `box` as four space-separated integers in original decoded-image pixels (left, top, right, bottom) with exclusive right and bottom bounds. Obtain the coordinates from author records or documented source annotations. The two cropped conditions reuse that exact field of view. If the provider supplies only pre-cropped cells, identify their native field and the available paired full-field source. A whole-image box on a pre-cropped cell cannot establish the paper's cropped versus uncropped comparison. Missing boxes explicitly block the cropped preset; the full-image presets remain executable.

```bash
python -m pip install -r requirements.txt
python import_data.py --root data/images --metadata data/source_map.csv --out manifests/originals.csv
python protocol.py split --root data/images --manifest manifests/originals.csv --out manifests/fixed.csv --seed 42
python protocol.py audit --root data/images --manifest manifests/fixed.csv
```

For author-assigned splits, import the split-bearing metadata directly to manifests/fixed.csv and audit. For a simple full-field run, `python protocol.py index --root data/images --out manifests/originals.csv` reads `<source>/<label>/<file>` beneath the root. Add real groups and boxes before using a new split. The default 70/15/15 ratio and seed 42 are reconstruction choices. For datasets already carrying official training/test designations, preserve or explicitly reconcile those designations with the study protocol.

## Model and preprocessing

The proposed model takes the same RGB image through DINOv2 CLS, DenseNet121 global average pooling and MobileNetV3 global average pooling. Each branch projects to 512 dimensions. Inputs to the attention layer have shape [batch, 3, 512], so attention operates over three branch embeddings per image. The model uses LayerNorm, multi-head self-attention, residual addition, an MLP, a second residual, average pooling over branch tokens and a five-logit classifier.

Section 3.2 and Figure 2 give different late-layer widths. The default `--variant text` follows the prose with a 512-dimensional residual block, dropout 0.25 and an 8-unit classifier hidden layer. `--variant figure` follows the illustrated 512-to-256 feedforward block and 256-unit classifier hidden layer, adding the dimension-matching skip projection required for a valid addition. Both place output-side dropout 0.35 and 0.45 before learned layers. Eight attention heads, ReLU, MobileNetV3 Large, DINOv2 ViT-B/14, the Swin-B baseline, and the precise dropout placement are explicit implementation choices. Report which variant produced each new result. Only the original code or checkpoints can resolve the model actually fitted.

| Condition ID | Field of view | Tensor after bicubic resize to 224 square |
|---|---|---|
| full-minimal | Original | RGB float in [0,1] |
| full-processed | Same original | Same tensor with ImageNet channel normalization |
| crop-minimal | Supplied cell box | RGB float in [0,1] |
| crop-processed | Same box | Same tensor with ImageNet channel normalization |

Training adds horizontal flip (0.5), rotation ±15°, translation up to 10%, zoom 0.90–1.10, brightness/contrast ±10%, saturation/hue jitter ±5%. Validation and test use deterministic transformations. Inverse normalization is for figure display only. Preserve stain, background and cell morphology in all versions.

## Train and evaluate

```bash
python run.py train --root data/images --manifest manifests/fixed.csv --run runs/combined/crop-processed/proposed --model proposed --variant text --condition crop-processed --rebalance --device cuda
python run.py validate --root data/images --manifest manifests/fixed.csv --run runs/combined/crop-processed/proposed --device cuda
python run.py test --root data/images --manifest manifests/fixed.csv --run runs/combined/crop-processed/proposed --device cuda
```

Table 3 gives weighted cross-entropy, inverse-frequency weights calculated from training data, AdamW, initial LR 0.0001, batch size 16, exactly 100 epochs and cosine annealing with five warmup epochs. There is no early stopping. The reconstruction uses AdamW weight decay 0.01 and first-best validation accuracy for checkpoint selection. It computes class weights from actual training draws and records them. Pretrained weights are enabled by default for supported encoders. ConcatNeXt is trained from random initialization. Use the same initialization policy per comparison and record it.

The four baseline IDs are `concatnext`, `swin`, `dinov2` and `densenet121`. ConcatNeXt is a separately coded CNN reconstruction informed by its primary architecture paper, including four 2-block stages, depthwise 7×7 convolutions, batch normalization, pooled channel concatenation, multiscale patch projections and a 2,112-feature classifier. The WBC article does not provide the comparator source or weights. Exact block wiring remains a reconstruction choice. [ConcatNeXt architecture, Fig. 1 and Table 2](https://doi.org/10.1007/s11042-024-19899-x)

For all 20 model/condition pairs, start in a new output directory. With original Raabin images, run:

```bash
for condition in full-minimal full-processed crop-minimal crop-processed; do
  for model in proposed concatnext swin dinov2 densenet121; do
    r=runs/matrix/$condition/$model
    python run.py train --root data/images --manifest manifests/fixed.csv --run "$r" --model "$model" --condition "$condition" --rebalance --device cuda || exit 1
    python run.py test --root data/images --manifest manifests/fixed.csv --run "$r" --device cuda || exit 1
  done
done
```

Each training run exports best-validation metrics/predictions, per-epoch training and validation history, and a locked checkpoint. Each test export includes image ID, truth, prediction, all five probabilities, per-class precision/recall/F1/support, macro metrics, confusion counts, MCC and macro one-vs-rest AUROC. Metrics in run JSON are fractions. Use the fixed class order everywhere. Use separate directories for imported historical cohorts and original-only reconstructions.

For a reproducible **within-source retraining** analysis, filter the existing split, preserve group membership, and train anew on each subset. Example:

```bash
for s in pbc raabin; do
  python protocol.py subset --root data/images --manifest manifests/fixed.csv --source "$s" --out "manifests/$s.csv" || exit 1
done
python run.py train --root data/images --manifest manifests/pbc.csv --run runs/pbc/proposed --model proposed --condition crop-processed --device cuda
python run.py train --root data/images --manifest manifests/raabin.csv --run runs/raabin/proposed --model proposed --condition crop-processed --rebalance --device cuda
python run.py test --root data/images --manifest manifests/pbc.csv --run runs/pbc/proposed --device cuda
python run.py test --root data/images --manifest manifests/raabin.csv --run runs/raabin/proposed --device cuda
```

For a **source breakdown of one combined model**, run `python by_source.py --manifest manifests/fixed.csv --run runs/combined/crop-processed/proposed`. The script joins held-out predictions to the original manifest by image ID and checks labels before computing subgroup metrics. These answer different questions. Document the choice for comparison with Tables 5 and 6, which do not fully specify the fitting scope.

## Published results

| Cohort and preparation | Accuracy (%) | Macro-F1 (%) | Source |
|---|---:|---:|---|
| Combined, full-minimal | 94.7 | 95.1 | Table 4 |
| Combined, full-processed | 96.7 | 96.8 | Table 4 |
| Combined, crop-minimal | 96.3 | 96.1 | Table 4 |
| Combined, crop-processed | 97.9 | 97.6 | Tables 4 and 7 |
| Raabin-WBC, dataset-specific | 97.1 | 97.4 | Table 5 caption and surrounding text |
| PBC-Normal, dataset-specific | 99.3 | 99.1 | Table 6 |

The cropped/processed class F1 scores in Table 7 are 97.2, 97.5, 98.2, 95.8 and 99.3% in the documented class order. Preserve numbers as reported. Table 4's cropped DINOv2 macro-F1 differs from Table 7. The baseline summary CSV uses Table 7 and identifies it. Table 5's internal header names PBC-Normal while its caption and discussion name Raabin-WBC. Tables 5–6 group processed/unprocessed in the captions while showing only one accuracy per model. The entries above follow the caption and discussion without attributing a specific preprocessing variant.

## Verification

All commands run from the repository root and need no data.

```bash
python -m pip check
python -m compileall -q .
python -m unittest discover -v
TEST_BACKBONES=1 python -m unittest -v test_backbones test_encoders test_wbc
python -m pip install coverage
TEST_BACKBONES=1 python -m coverage run --source=. -m unittest discover
python -m coverage report -m
python check_pretrained.py --out reports/pretrained_weights.json   # downloads weights
```

These are **software tests on synthetic inputs, not experiments**. They check that code does what its README says.
They say nothing about classification performance.

| Check | Result (measured 2026-12-02) |
|---|---|
| `python -m pip check` | No broken requirements found. |
| `python -m compileall -q .` | passed |
| `python -m unittest discover` (offline) | 79 tests, 75 executed, 4 skipped, 0 failures |
| `TEST_BACKBONES=1 python -m unittest discover` (adds full-size random-weight models) | 79 tests, 79 executed, 0 skipped, 0 failures |
| Coverage, offline tests only | 85% |
| Coverage, with full-size tests | 91% |
| Pretrained forward pass, every encoder | 4 of 4 loaded and forwarded (finite output) |

Uncovered lines are CUDA-only branches (seeding, FP16, synchronisation), `__main__` entry lines, the encoder kinds this repository never builds (`encoders.py` keeps the shared registry; only DINOv2, Swin-B, DenseNet121 and MobileNetV3 are reachable here), and `check_pretrained.py`, a network utility that was run by hand and is not unit tested.

### What the tests cover

* **Table 2 arithmetic** (`test_wbc.py`): the printed counts are recomputed. Every row adds up except the original Raabin-WBC total (see Data acquisition); the README table is compared line by line with the constants in `rebalance.py`.
* **Rebalancing** (`rebalance.py`): a full Raabin pool is rebalanced to exactly 17,308 images, merged with PBC-Normal it gives the combined cohort's per-class counts and 27,606 images; draws are seeded, training-only and never invent a missing class.
* **Split and manifest integrity** (`protocol.py`, `import_data.py`): group and byte-hash isolation, class support in every partition, deterministic seeds, path-escape rejection, tamper detection, source subsetting and leave-one-source-out.
* **Proposed head** (`model.py`): attention sees `[batch, 3, 512]` branch tokens with eight heads; the `text` and `figure` variants match the prose and Figure 2; with the MLP branch silenced the residual path carries the attention output exactly; gradients reach every branch; the full-size model (DINOv2 + DenseNet121 + MobileNetV3, random weights) runs forward and backward for both variants.
* **ConcatNeXt reconstruction**: 2,112-feature classifier, every stage and projection receives gradient, trained from scratch by policy.
* **Paired image conditions** (`vision.py`): the processed tensor inverts to the minimal tensor for both framings; the crop equals a manual crop plus bicubic resize; box bounds are exclusive and validated; training augmentation is seeded and evaluation is fixed.
* **Training protocol** (`run.py`): first-best validation checkpoint, locked config, manifest and checkpoint digests, refusal to overwrite, same seed gives the same predictions, test images never read during training, warmup-cosine schedule values, class weights from training draws, rebalancing only on training rows, non-finite loss guard.
* **Source breakdown** (`by_source.py`): subgroup confusions cover every test image once; changed manifests and label disagreements are refused.
* **Reference numbers**: `reported.csv` agrees with the README table, Table 7 macro-F1 is the mean of its class F1 values, and the known paper discrepancies are disclosed.
* **Pretrained end to end** (`smoke_pretrained.py`): the real proposed model with downloaded weights was fine-tuned for two epochs on synthetic noise images, validated, tested and reloaded; the reload reproduced the validation predictions byte for byte. The images carry no signal, so its metrics are meaningless.

### Measured model sizes

Counted with `sum(p.numel())` on randomly initialised models (the 1000-class ImageNet heads are discarded).

| Model | Parameters (M) |
|---|---|
| proposed, `--variant text` | 98.38 |
| proposed, `--variant figure` | 98.71 |
| concatnext (reconstruction) | 16.25 |
| swin (Swin-B) | 86.75 |
| dinov2 | 85.73 |
| densenet121 | 6.96 |

The paper does not report parameter counts.

### Pretrained weights

`check_pretrained.py` loaded every pretrained encoder this repository uses, ran a forward pass on a random batch,
and recorded the source and SHA-256 of each weight file in
[reports/pretrained_weights.json](reports/pretrained_weights.json). Cite that file's contents with any run you
publish, because `DEFAULT` weight identifiers can change between library versions.

| Encoder | Source | Weights | SHA-256 | Feature dim |
|---|---|---|---|---|
| swin | torchvision | `Swin_B_Weights.IMAGENET1K_V1` (`swin_b-68c6b09e.pth`) | `68c6b09e73c66f27…` | 1024 |
| dinov2 | timm / Hugging Face | `timm/vit_base_patch14_dinov2.lvd142m` rev `4685c99dab` | `55cbb5d887b336d4…` | 768 |
| densenet121 | torchvision | `DenseNet121_Weights.IMAGENET1K_V1` (`densenet121-a639ec97.pth`) | `a639ec97d7c33b07…` | 1024 |
| mobilenetv3 | torchvision | `MobileNet_V3_Large_Weights.IMAGENET1K_V2` (`mobilenet_v3_large-5c1a4163.pth`) | `5c1a416349c4cf29…` | 960 |

A run of `run.py train` records the package versions in its `config.json`. It does not record weight checksums, so
keep `reports/pretrained_weights.json` alongside your results.

### Not done, and why

* **Real data.** PBC-Normal and Raabin-WBC were not downloaded. The paper's balanced 27,606-image cohort cannot be rebuilt without its augmentation recipe and derivative lineage.
* **Every scientific run.** The 20 model-by-condition combinations, PBC-only and Raabin-only retraining, and the source breakdown need the data above and GPU time.
* **Cell boxes for the cropped conditions.** Raabin-WBC's dataset paper describes cell locations; PBC-Normal images are distributed as already centred single cells, so a cropped-versus-uncropped comparison there needs the original field of view. The cropped presets stay blocked until boxes exist.
* **GPU paths.** CUDA and AMP code is written but was not exercised; the PyTorch build on the test machine is CPU-only.
* **ConcatNeXt.** Reconstructed from its architecture paper. The WBC article gives no comparator code or weights, so Table 7's ConcatNeXt row is not expected to match.
* **Author artefacts.** Source code, checkpoints and the exact cohort manifest would settle the open choices listed under Model and preprocessing.

## Licence and attribution

The paper is published under Creative Commons Attribution 4.0 (CC BY 4.0). This repository contains no text or figures from the paper:
numbers are cited with their table numbers, and everything else was written independently. No software licence has
been added: the code owner has not chosen one, and a licence is theirs to choose. Until they do, the default is
"all rights reserved". Third-party weights keep their own licences (torchvision, timm and Hugging Face model
cards; the DINOv2 weights are distributed by Meta under their own terms).

Cite the paper, not this reconstruction, when you use its method. See [CITATION.cff](CITATION.cff).
