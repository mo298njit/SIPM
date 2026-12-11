# SIPM

**SIPM: An Interpretable 3D Latent Module for Self-Supervised Egocentric World Models**  
Mohith Reddy Oduru Ramesh and Margarita Vinnikov · New Jersey Institute of Technology

Spatially-Indexed Persistent Memory (SIPM) uses calibrated depth and camera poses to associate frozen vision-transformer patch tokens with a sparse 3D voxel map. Each occupied voxel stores the source frame and patch identifier, enabling localization queries and inspection of the observations that supplied retrieved tokens. The paper evaluates V-JEPA 2.1 and DINOv2 on a single synthetic Aria Digital Twin sequence.

![SIPM architecture showing voxel updates, free-space carving, and retrieval](assets/architecture.png)

## Installation

In a Python 3.12 environment, from the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[notebooks]"
```

Install `.[notebooks,viewer]` for optional Open3D visualization. Encoder runs need the corresponding pretrained model artifacts via PyTorch Hub or Hugging Face caches. CUDA is selected when available, otherwise the code uses CPU. There is no pinned historical environment.

## Data and preprocessing

Obtain the [Aria Digital Twin dataset](https://explorer.projectaria.com/adt) under its own access terms. Extract the complete `Apartment_release_clean_seq131_M1292` sequence with its calibration, synthetic RGB, depth, poses, and instance annotations. Set `SIPM_ADT_SEQUENCE` to the extracted sequence directory.

```sh
export SIPM_ADT_SEQUENCE=/path/to/extracted/sequence
```

For V-JEPA 2.1, put your local checkout of Meta's [V-JEPA repository](https://github.com/facebookresearch/vjepa2) on `PYTHONPATH`. Apply the preprocessing change recorded in the original notebook notes. In `evals/video_classification/frozen/utils.py`, replace `short_side_size = int(crop_size * 256 / 224)` with `short_side_size = crop_size` so the center crop does not discard spatial content. The code imports the preprocessor from that checkout and loads the same checkpoint through PyTorch Hub.

DINOv2 uses the processor loaded by the current notebook source unless you explicitly set `SIPM_DINOV2_PROCESSOR` to a local processor configuration directory. The historical full-frame override is unavailable. See [Reproducibility](REPRODUCIBILITY.md) before comparing any generated results with the paper.

## Usage and evaluation

Launch `jupyter lab` in the activated environment and open one of the notebooks.

| Notebook | Workflow |
| --- | --- |
| [SIPM](notebooks/SIPM.ipynb) | Build the V-JEPA 2.1 map and evaluate retrospective localization. |
| [SIPM-DINOv2](notebooks/SIPM-DINOv2.ipynb) | Run the DINOv2 comparison with the current-source settings. |
| [SIPM-Online](notebooks/SIPM-Online.ipynb) | Demonstrate incremental voxel updates. |

Evaluation uses annotated masks to query the completed map and final 3D boxes to construct references from reconstructed voxels. The notebooks report centroid recall, reference voxel coverage, and median error. For more than one candidate, a reference-aware oracle selects the scored hypothesis. Both evaluation notebooks include occupancy, error-distribution and source-patch plots. Change current-source run settings in `sipm/config.py` explicitly if exploring alternatives.

## Citation

TBD

The SIPM code is licensed under [Apache-2.0](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and figure reuse information.
