"""Sparse voxel updates, free-space carving, and token indexing."""

import numpy as np

from .geometry import project_points_fisheye, unproject_depth_image


class VoxelMemory:
    """
    Voxel map storing discrete patch IDs with:
      - Z-buffer carving  via Fisheye624 forward projection
      - Mode-vote update  (most frequent patch ID per voxel)
      - Latest-wins       (equal or newer frame overwrites older)
    """

    def __init__(
        self,
        voxel_size: float,
        n_tokens: int,
    ):
        self.voxel_size  = voxel_size
        self.n_tokens    = n_tokens

        # key → (patch_id, frame_idx)
        self.voxel_map: dict[tuple, tuple[int, int]] = {}
        self.emb_memory = {}

    @property
    def n_active(self) -> int:
        return len(self.voxel_map)

    def index_embeddings(self, tokens):
        self.emb_memory = {(patch, frame): tokens[frame, patch]
                           for patch, frame in set(self.voxel_map.values())}

    def carve_free_space(
        self,
        T_cam_world:   np.ndarray,   # (4,4) world → camera
        depth_mm:      np.ndarray,   # (H, W) millimeters
        projection_params: np.ndarray,
        epsilon_mm: float,
    ) -> None:
        if not self.voxel_map:
            return

        H, W = depth_mm.shape

        # 1. Form representative voxel positions in world space
        keys          = list(self.voxel_map.keys())
        keys_arr      = np.array(keys, dtype=np.float32)              # (M, 3)
        centers_world = keys_arr * self.voxel_size                    # (M, 3) meters

        # 2. World → camera
        ones        = np.ones((len(centers_world), 1), dtype=np.float32)
        centers_h   = np.hstack([centers_world, ones])                # (M, 4)
        centers_cam = (T_cam_world @ centers_h.T).T[:, :3]           # (M, 3)

        # 3. Project via Fisheye624
        pixels, in_front = project_points_fisheye(centers_cam.astype(np.float64), projection_params)

        u = pixels[:, 0]
        v = pixels[:, 1]
        in_bounds = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        visible   = in_front & in_bounds

        if not visible.any():
            return

        vis_idx = np.where(visible)[0]
        u_px    = np.clip(np.round(u[vis_idx]).astype(int), 0, W - 1)
        v_px    = np.clip(np.round(v[vis_idx]).astype(int), 0, H - 1)

        measured_mm = depth_mm[v_px, u_px].astype(float)             # (K,)
        voxel_mm    = centers_cam[vis_idx, 2] * 1000.0               # meters → mm

        # 4. Voxel is in free space: it's closer to camera than surface
        occluded = (
            (measured_mm > 0) &
            (voxel_mm > 0) &
            (voxel_mm < measured_mm - epsilon_mm)
        )

        for j in np.flatnonzero(occluded):
            del self.voxel_map[keys[vis_idx[j]]]

    def update(
        self,
        pts_world:  np.ndarray,   # (N, 3) meters, world space
        patch_ids:  np.ndarray,   # (N,) integer patch IDs
        frame_idx:  int,
    ) -> None:
        if len(pts_world) == 0:
            return

        voxel_ijk = (pts_world / self.voxel_size).astype(np.int32)   # (N, 3)
        keys      = [tuple(k) for k in voxel_ijk]

        # Accumulate patch_ids per voxel
        accumulator: dict[tuple, list] = {}
        for key, pid in zip(keys, patch_ids):
            if key not in accumulator:
                accumulator[key] = []
            accumulator[key].append(int(pid))

        for key, id_list in accumulator.items():
            mode_id  = int(np.argmax(np.bincount(id_list, minlength=self.n_tokens)))
            existing = self.voxel_map.get(key)
            if existing is None or frame_idx >= existing[1]:
                self.voxel_map[key] = (mode_id, frame_idx)


def process_frame(
    memory:       VoxelMemory,
    depth_mm:     np.ndarray,          # (H, W)  millimeters
    token_map:    np.ndarray,          # (H, W)  integer patch IDs, -1 invalid
    T_world_cam:  np.ndarray,          # (4, 4)  camera → world
    T_cam_world:  np.ndarray,          # (4, 4)  world → camera
    frame_idx:    int,
    projection_params: np.ndarray,
    epsilon_mm: float,
) -> None:

    # 1. Carve free space using this frame's depth
    memory.carve_free_space(T_cam_world, depth_mm, projection_params, epsilon_mm)

    # 2. Unproject depth → camera space (Fisheye624, mm → meters)
    pts_cam = unproject_depth_image(depth_mm, projection_params)

    # 3. Camera → world
    pts_h     = np.hstack([pts_cam, np.ones((len(pts_cam), 1))])      # (N, 4)
    pts_world = (T_world_cam @ pts_h.T).T[:, :3]                      # (N, 3)

    # 4. Mask valid pixels
    patch_ids = token_map.ravel()                                      # (N,)
    depths_m  = depth_mm.ravel() / 1000.0                             # (N,)
    valid     = (depths_m > 0) & (patch_ids >= 0)

    # 5. Update voxel map
    memory.update(pts_world[valid], patch_ids[valid], frame_idx)
