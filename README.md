# CuRB

**Hard, Yet Reducible: Controlled Forward Transfer for Synthetic Degradation Curation**

[[Paper](https://arxiv.org/abs/2610.09849)] [[Usage](#usage)] [[Pretrained Models](#6-pretrained-models)]

#### Authors

Chunming He<sup>1,2</sup>, Kailai Zhou<sup>3</sup>, Jiaming Zuo<sup>1,2</sup>, Hanqi Liu<sup>3,2</sup>, Fengyang Xiao<sup>1</sup>, Youwei Pang<sup>2</sup>, Xiaofeng Liu<sup>4</sup>, Weisi Lin<sup>3</sup>, Xiaoqi Zhao<sup>3</sup>

#### Affiliations

1. Tsinghua University, China
2. X3000 Inspection Co., Ltd
3. AI4X Team, Nanyang Technological University, Singapore
4. Yale University, USA

---

> **Abstract:** Which synthetic images help a model learn within a fixed training budget? CuRB groups degraded images by type and severity. For each group, it compares two short training runs that start from the same checkpoint. One uses degraded images and the other uses clean augmentations. The controlled Reducible Degradation Gap (cRDG) measures the extra gain on held-out degraded images. CuRB ranks groups by this gain, excluding those that hurt clean performance beyond a set tolerance. Across fog, night and rain on ACDC, SegFormer achieved 51.97 mIoU with CuRB and 50.50 with fixed mid-severity sampling.

<p align="center">
  <img width="900" src="assets/framework.png" alt="CuRB filters synthetic images, compares matched training runs and selects images for final training">
</p>

---

## Highlights

- **Candidate filtering:** a structural check removes synthetic images whose content no longer matches the source labels.
- **Matched training runs:** the two runs share a checkpoint, a schedule and a stream of clean images. Only the augmentation changes.
- **Budget allocation:** CuRB selects groups with positive cRDG in rank order and samples diverse images from the last group if only part of it fits.

## Visual Comparison

<p align="center">
  <img width="1000" src="assets/visual_compare.png" alt="Baseline and CuRB predictions alongside ground truth for salient object detection and adverse-weather semantic segmentation">
</p>

## Usage

### 1. Prerequisites

Use Python 3.11 or newer. For training and full-resolution inference, use Linux with a CUDA-capable GPU.

Create a Conda environment.

```bash
conda create -n curb python=3.11
conda activate curb
```

Install a CUDA-enabled build of PyTorch and the matching torchvision build using the [official PyTorch instructions](https://pytorch.org/get-started/locally/). Then install the remaining dependencies.

```bash
pip install -r requirements.txt
```

Set `model.init` in [configs/cityscapes_segformer.yaml](configs/cityscapes_segformer.yaml) to a SegFormer checkpoint trained on Cityscapes. The template expects the following path.

```text
/ckpt/
  theta0.pth
```

### 2. Downloading Training and Testing Datasets

Use the following directory structure for the data.

```text
/data/
  cityscapes/
    leftImg8bit/{train,val}/
    gtFine/{train,val}/
  acdc/
    rgb_anon/{fog,night,rain,snow}/val/
    gt/{fog,night,rain,snow}/val/
  dark_zurich/
    rgb_anon/val/night/
    gt/val/night/
```

Download [Cityscapes](https://www.cityscapes-dataset.com/), [ACDC](https://acdc.vision.ee.ethz.ch/) and [Dark Zurich](https://avi.ethz.ch/publications/2019/GCMA_UIoU/index.html). Use `labelTrainIds` masks. Set `source`, `pool.root` and `eval.sets` in the YAML file, and verify the generator model IDs and all settings marked `CHECK`.

### 3. Training Configuration

Build the candidate pool, select images with CuRB and train SegFormer.

```bash
cfg=configs/cityscapes_segformer.yaml
python tools/build_pool.py --config "$cfg"
python tools/curate.py --config "$cfg" --out runs/curate
python tools/train.py --config "$cfg" --manifest runs/curate/manifest.json --out runs/curb
```

### 4. Testing Configuration

Evaluate the final checkpoint on the configured datasets.

```bash
python tools/train.py --config configs/cityscapes_segformer.yaml --eval runs/curb/last.pth
```

### 5. Evaluation

The test command reports mIoU for each split in `eval.sets`. Training also saves these scores to `runs/curb/results.json`. For a CPU check with synthetic toy data, run `python tools/smoke_test.py`.

### 6. Pretrained Models

The template uses [MiT-B2](https://huggingface.co/nvidia/mit-b2) for SegFormer and [DINOv2-B/14](https://github.com/facebookresearch/dinov2#pretrained-models) for structural checks. The Cityscapes checkpoint and final CuRB weights are not included.

## Related Works

1. [CuRB: Hard, Yet Reducible](https://arxiv.org/abs/2610.09849), arXiv 2026.
2. [SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers](https://github.com/NVlabs/SegFormer), NeurIPS 2021.
3. [ControlNet](https://github.com/lllyasviel/ControlNet).

## Acknowledgement

We thank the authors of [SegFormer](https://github.com/NVlabs/SegFormer), [DINOv2](https://github.com/facebookresearch/dinov2), and [Diffusers](https://github.com/huggingface/diffusers) for sharing their code.
