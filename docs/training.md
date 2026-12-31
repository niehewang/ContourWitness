# From model training to mask comparisons

Run these commands from the repository root. Use a local workspace outside the checkout for datasets, models and responses. The training and query programs perform no downloads. Obtain each dataset and pretrained encoder under its own terms. The model and response directories contain evaluation images, masks, checkpoints and predictions. Keep them under the same access controls as the source data.

## Computing environment

The experiments used Linux with an NVIDIA A800, Python 3.10.20, PyTorch 2.5.1+cu121, torchvision 0.20.1+cu121, NumPy 2.2.6, SciPy 1.15.1 and Pillow 12.2.0. FIVES decoding requires the system library `libarchive.so.13` with RAR and RAR5 support. Training uses CUDA bfloat16 autocast. Query inference uses float32 and disables TF32. Run with Python assertions enabled. Set `CW_WORKERS` to adjust the number of CPU processes for geometry scoring, which defaults to 10.

In a fresh Python 3.10 environment, install the CUDA 12.1 builds first. The second command checks their versions and installs the remaining scientific packages.

```sh
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-models.txt
```

## Local inputs

The paths below are relative to the directory passed as `--inputs`. Preserve the archives and directory structure. File names can be changed to match the table without extracting or recompressing their contents.

| Input | Source and use |
| --- | --- |
| `kvasir-seg.zip` | [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/), 1,000 image and mask pairs. |
| `BUSBRA.zip` | [BUS-BRA v1.0](https://zenodo.org/records/8231412), 1,875 views from 1,064 patients. Retain the case and fold CSV files inside the archive. |
| `r0/FIVES.rar` | [FIVES v1](https://doi.org/10.6084/m9.figshare.19688169.v1), 600 training and 200 test images. |
| `r0/ISIC2018_Task1-2_Training_Input.zip` and `r0/ISIC2018_Task1_Training_GroundTruth.zip` | [ISIC 2018 Task 1](https://challenge.isic-archive.com/landing/2018/45/), 2,594 training pairs. |
| `r0/isic_metadata.csv` | [ISIC collection 63 metadata](https://api.isic-archive.com/collections/63/metadata/). Save the CSV with the fields `isic_id`, `patient_id` and `lesion_id`. The reader reconstructs connected components from 55 links before image matching. |
| `r0/BUSI.zip` | [BUSI](https://doi.org/10.1016/j.dib.2019.104863), original 780-image naming scheme. The external evaluation uses 332 eligible lesion groups. |
| `r0/dataset_comment_list.csv` | [Pawłowska, Karwat and Żołek, 2023](https://doi.org/10.17632/k8t3gnx9h6.1), version 1, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The reader expands the published similarity groups, excludes flagged groups and selects one representative per eligible lesion group. |
| `imagenetv2-matched-frequency.tar.gz` | [ImageNetV2](https://github.com/modestyachts/ImageNetV2), matched-frequency version. Take the first image from each of the first 40 distinct classes in archive order for the out-of-domain check. |

The `--weights` directory must contain these torchvision ImageNet-1K checkpoints. The program verifies full SHA-256 digests in [networks.py](../src/networks.py) before loading them.

- [ResNet-18 V1](https://download.pytorch.org/models/resnet18-f37072fd.pth)
- [MobileNetV3-Large V2](https://download.pytorch.org/models/mobilenet_v3_large-5c1a4163.pth)
- [Swin-T V1](https://download.pytorch.org/models/swin_t-704ceda3.pth)

[train.py](../src/train.py) checks SHA-256 digests of the source archives, decoded tensors and ordered group assignments. The metadata checks use the ISIC member set and reconstructed groups. A different archive, image decoder or metadata release can change these checks. Resolve input mismatches before comparing results. Training is stochastic and model weights can vary between devices and library builds.

## Full experiment

Point `WORK` to your own controlled storage. Each output directory must be new.

```sh
export WORK="../cw-work"
python src/train.py --inputs "$WORK/inputs" --weights "$WORK/weights" --out "$WORK/models"
python src/queries.py --inputs "$WORK/inputs" --models "$WORK/models" --out "$WORK/responses"
python src/second.py "$WORK/responses" "$WORK/comparisons"
python src/operations.py "$WORK/responses" "$WORK/comparisons" "$WORK/operations"
```

The first two commands accept `--domains` with one or more of `kv bra fives isic`. If using a subset, pass the same list to both. Selecting `bra` adds the external BUSI evaluation with BUS-BRA models. Selecting `kv` adds ImageNetV2 with the Kvasir-SEG U-Net. Neither evaluation trains another model. Both are included by default. The last two commands expect the complete collection. For a partial analysis, for example a run on FIVES alone, use `python src/report_scores.py "$WORK/primary" "$WORK/responses" --domains fives`.

| Cohort | Input side | Initial epochs | Fitting images | Adaptation images |
| --- | ---: | ---: | ---: | ---: |
| Kvasir-SEG | 224 | 20 | 419 | 107 |
| BUS-BRA | 224 | 14 | 1,127 | 365 |
| FIVES | 320 | 22 | 480 | 120 |
| ISIC 2018 | 224 | 14 | 1,731 | 285 |

The seed for root `j` is `43000 + 1000*d + 100*a + j`. Domain index `d` follows the table order and architecture index `a` follows U-Net, MobileNetV3-Large FPN and Swin-T FPN. All indices start at zero. Per domain, the three architectures use 16, 6 and 6 independent initializations. Save each network after fitting and after one and six adaptation epochs. The complete run gives 112 roots and 336 model states. The query program verifies each checkpoint and its parent digest before inference.

## Output layout

The training directory holds `checkpoints.json`, weights and `<domain>_reserved.npz`. The reserved set has 80 probe-pool representatives followed by 80 representatives for segmentation quality. Query collection copies the reserved sets into the response directory, constructs the external BUSI set there and appends one entry per cohort and architecture to the final `completed_sets.json`. Paths in `inventory.json` are relative to the response directory.

For a block such as `kv_resunet`, the response files have the following interpretation.

| Suffix | Contents |
| --- | --- |
| `_banks.json` | Reference count, policy order, probe counts and construction timings. |
| `_natural.npz` | Binary masks packed least-significant bit first along the width axis. The first 40 images are natural probes, the next 80 are for task quality, and only the Kvasir-SEG U-Net has 40 additional ImageNetV2 inputs. |
| `_geometry.npz` | Scores indexed by reference, candidate, policy, query and metric. The file also holds the nine disk-transform Dice scores per image. The ImageNetV2 slice has its own geometry file. |
| `_ext_XX.npz` | Candidate predictions for the four fingerprint methods in reference-major order. |
| `_comparison.npz` | Fingerprint scores indexed by reference, candidate, policy, budget, method and readout, together with task quality on the separate 80 images. |

Probe generation uses seed `7800 + j` for reference `j`. See [the comparison protocol](comparisons.md) for the query accounting and readouts. The primary policies are radius-two dilation, radius-two erosion, six epochs of adaptation, and adaptation followed by dilation. Additional operations are evaluated from the saved binary masks.
