"""ADT input loading, encoder sampling, and map construction."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from warnings import warn

import numpy as np

from .config import (
    CARVE_MARGIN_MM, DINO_CHECKPOINT, RAW_SHAPE, RECT_FOCAL, RECT_SHAPE,
    RGB_STREAM, VJEPA_CHECKPOINT, VJEPA_REPO, VJEPA_SIZE, WINDOW_SIZE,
    RunConfig,
)
from .geometry import generate_raw_token_map
from .memory import VoxelMemory, process_frame


@dataclass
class Observation:
    timestamp: int
    rgb: np.ndarray
    depth: np.ndarray
    camera_to_scene: np.ndarray
    scene_to_camera: np.ndarray
    tokens: np.ndarray
    segmentation: np.ndarray | None


@dataclass
class Run:
    config: RunConfig
    provider: object
    stream: object
    observations: list[Observation]
    token_map: np.ndarray
    memory: VoxelMemory
    voxel_counts: list[int]
    update_seconds: list[float]

    @property
    def tokens(self):
        return np.stack([observation.tokens for observation in self.observations])


def _encoder(config, processor_path, device):
    import torch

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if config.encoder == "dinov2":
        from transformers import AutoImageProcessor, Dinov2Model

        if processor_path is None:
            warn("Using the processor loaded by the current DINOv2 notebook source. "
                 "The historical full-frame override is not available.", stacklevel=2)
        processor = AutoImageProcessor.from_pretrained(
            str(processor_path) if processor_path is not None else DINO_CHECKPOINT
        )
        model = Dinov2Model.from_pretrained(DINO_CHECKPOINT).to(device).eval()

        def encode(images):
            inputs = processor(images=images[0], return_tensors="pt").to(device)
            with torch.no_grad():
                tokens = model(**inputs).last_hidden_state[:, 1:, :]
            return tokens.squeeze(0).cpu().numpy()

        return encode

    from evals.hub.preprocessor import vjepa2_preprocessor

    model, _ = torch.hub.load(VJEPA_REPO, VJEPA_CHECKPOINT, verbose=False)
    model.to(device)
    preprocess = vjepa2_preprocessor(crop_size=VJEPA_SIZE)

    def encode(images):
        video = preprocess(images)[0].unsqueeze(0).to(device)
        with torch.no_grad():
            tokens = model(video)
        return tokens.squeeze(0).cpu().numpy().reshape(-1, config.grid_size ** 2, 1024)[-1]

    return encode


def _observations(provider, stream, config, rectify, camera_to_device, token_map, encode):
    from PIL import Image

    start = provider.get_start_time_ns()
    end = provider.get_end_time_ns()
    timestamps = [t for t in provider.get_aria_device_capture_timestamps_ns(stream)
                  if start < t < end]
    buffer = []
    for index, timestamp in enumerate(timestamps[:config.timestamp_limit]):
        if config.encoder == "dinov2" and index % WINDOW_SIZE != WINDOW_SIZE - 1:
            continue
        if not config.online:
            pose = provider.get_aria_3d_pose_by_timestamp_ns(timestamp)
            if not pose.is_valid:
                warn(f"Skipping timestamp {timestamp} with no valid Aria pose.", stacklevel=2)
                continue

        synthetic = provider.get_synthetic_image_by_timestamp_ns(timestamp, stream)
        rgb = np.rot90(rectify(synthetic.data().to_numpy_array()), k=-1)
        buffer.append(Image.fromarray(rgb))
        if config.encoder == "vjepa" and len(buffer) < WINDOW_SIZE:
            continue

        tokens = encode(buffer)
        buffer.clear()
        if tokens.shape[0] != config.grid_size ** 2:
            raise ValueError(f"Token count {tokens.shape[0]} does not match the configured grid.")
        if config.online:
            # The original online loop reads pose only at the end of a window.
            pose = provider.get_aria_3d_pose_by_timestamp_ns(timestamp)
        camera_to_scene = pose.data().transform_scene_device.to_matrix() @ camera_to_device
        depth = provider.get_depth_image_by_timestamp_ns(timestamp, stream).data().to_numpy_array().copy()
        depth[token_map < 0] = 0
        segmentation = None
        if not config.online:
            segmentation = provider.get_segmentation_image_by_timestamp_ns(
                timestamp, stream
            ).data().to_numpy_array()

        yield Observation(timestamp, rgb, depth, camera_to_scene,
                          np.linalg.inv(camera_to_scene), tokens, segmentation)


def build_map(sequence_dir, config: RunConfig, *, processor_path=None, device=None):
    """Run one current-source configuration on a user-provided ADT sequence."""
    from projectaria_tools.core import calibration
    from projectaria_tools.core.stream_id import StreamId
    from projectaria_tools.projects.adt import (
        AriaDigitalTwinDataPathsProvider, AriaDigitalTwinDataProvider,
    )

    path = Path(sequence_dir).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f"ADT sequence directory does not exist: {path}")
    provider = AriaDigitalTwinDataProvider(AriaDigitalTwinDataPathsProvider(str(path)).get_datapaths())
    stream = StreamId(RGB_STREAM)
    source = provider.get_aria_camera_calibration(stream)
    extrinsic = source.get_transform_device_camera()
    camera_to_device = extrinsic.to_matrix() if hasattr(extrinsic, "to_matrix") else extrinsic
    label = provider.raw_data_provider_ptr().get_label_from_stream_id(stream)
    target = calibration.get_linear_camera_calibration(*RECT_SHAPE[::-1], RECT_FOCAL, label)
    token_map = generate_raw_token_map(calibration, source, target, config.grid_size,
                                       RAW_SHAPE, RECT_SHAPE)
    params = source.get_projection_params()

    def rectify(image):
        return calibration.distort_by_calibration(image, target, source)

    samples = _observations(provider, stream, config, rectify, camera_to_device,
                            token_map, _encoder(config, processor_path, device))
    memory = VoxelMemory(config.voxel_size, config.grid_size ** 2)
    observations = []
    counts = []
    seconds = []

    def insert(frame, observation):
        start = perf_counter()
        process_frame(memory, observation.depth, token_map, observation.camera_to_scene,
                      observation.scene_to_camera, frame, params, CARVE_MARGIN_MM)
        seconds.append(perf_counter() - start)
        counts.append(memory.n_active)

    if config.online:
        for frame, observation in enumerate(samples):
            insert(frame, observation)
            observations.append(observation)
    else:
        observations = list(samples)
        for frame, observation in enumerate(observations[:config.map_limit]):
            insert(frame, observation)

    if not observations:
        raise ValueError("No complete encoder observations were available.")
    run = Run(config, provider, stream, observations, token_map, memory, counts, seconds)
    memory.index_embeddings(run.tokens)
    return run
