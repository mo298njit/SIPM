"""Current notebook settings, separate from historical run metadata."""

from dataclasses import dataclass

RGB_STREAM = "214-1"
RAW_SHAPE = (1408, 1408)
RECT_SHAPE = (512, 512)
RECT_FOCAL = 280
WINDOW_SIZE = 16
VJEPA_REPO = "facebookresearch/vjepa2"
VJEPA_CHECKPOINT = "vjepa2_1_vit_large_384"
VJEPA_SIZE = 384
DINO_CHECKPOINT = "facebook/dinov2-base"
CARVE_MARGIN_MM = 50.0
CLUSTER_GRID_M = 0.05  # The original evaluator used this default for all runs.
TOP_K = 30
MIN_VISIBILITY = 0.70
HYPOTHESES = (1, 3, 5)
RADII_M = (0.2, 1.0)


@dataclass(frozen=True)
class RunConfig:
    encoder: str
    grid_size: int
    timestamp_limit: int
    map_limit: int | None
    voxel_size: float
    online: bool = False


VJEPA = RunConfig("vjepa", 24, 1920, 10, 0.01)
DINOV2 = RunConfig("dinov2", 16, 1920, None, 0.05)
ONLINE = RunConfig("vjepa", 24, 32, None, 0.05, online=True)
