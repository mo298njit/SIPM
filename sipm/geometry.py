"""Fisheye projection and static token lookup for ADT."""

import numpy as np

# NumPy reimplementation of Meta Project Aria FisheyeRadTanThinPrism model
#
# Based on:
# projectaria_tools/core/calibration/camera_projections/FisheyeRadTanThinPrism.h
# https://github.com/facebookresearch/projectaria_tools
#
# This file defines the radial, tangential, and thin-prism distortion model
# used in the Project Aria calibration system.
#
# We convert the original C++ formulation into vectorized NumPy operations
# for batch processing of multiple points.
#
# License: Apache 2.0 (Meta Platforms, Inc.)

def _invert_tangential(uv_distorted: np.ndarray, p, s, max_iters=10) -> np.ndarray:
    """
    Newton's method to invert tangential + thin prism distortion.
    uv_distorted: (N, 2)
    returns xr_yr: (N, 2)
    """
    xr_yr = uv_distorted.copy()

    for _ in range(max_iters):
        xr_yr_sq_norm = np.sum(xr_yr ** 2, axis=1, keepdims=True)   # (N, 1)

        # Estimate uvDistorted from current xr_yr
        uv_est = xr_yr.copy()

        # Tangential
        dot = 2.0 * (xr_yr @ p)                                     # (N,)
        uv_est += dot[:, None] * xr_yr + xr_yr_sq_norm * p[None, :]

        # Thin prism
        rd2 = xr_yr_sq_norm[:, 0]                                    # (N,)
        rd4 = rd2 ** 2
        uv_est[:, 0] += s[0] * rd2 + s[1] * rd4
        uv_est[:, 1] += s[2] * rd2 + s[3] * rd4

        # Jacobian d(uvDistorted)/d(xr_yr) — (N, 2, 2)
        J = np.zeros((len(xr_yr), 2, 2))
        J[:, 0, 0] = 1 + 6*xr_yr[:,0]*p[0] + 2*xr_yr[:,1]*p[1]
        J[:, 1, 1] = 1 + 6*xr_yr[:,1]*p[1] + 2*xr_yr[:,0]*p[0]
        offdiag    = 2*(xr_yr[:,0]*p[1] + xr_yr[:,1]*p[0])
        J[:, 0, 1] = offdiag
        J[:, 1, 0] = offdiag

        sq = xr_yr_sq_norm[:, 0]
        t1 = 2*(s[0] + 2*s[1]*sq)
        t2 = 2*(s[2] + 2*s[3]*sq)
        J[:, 0, 0] += xr_yr[:, 0] * t1
        J[:, 0, 1] += xr_yr[:, 1] * t1
        J[:, 1, 0] += xr_yr[:, 0] * t2
        J[:, 1, 1] += xr_yr[:, 1] * t2

        # correction = J^-1 @ (uv_distorted - uv_est)
        residual = (uv_distorted - uv_est)[:, :, None]              # (N, 2, 1)
        correction = np.linalg.solve(J, residual)[:, :, 0]          # (N, 2)
        xr_yr += correction

        if np.max(np.abs(correction)) < 1e-9:
            break

    return xr_yr


def _invert_radial(th_radial_desired: np.ndarray, ks, max_iters=10) -> np.ndarray:
    """
    Newton's method to invert the radial polynomial: th_radial = th*(1 + k0*th^2 + ...)
    th_radial_desired: (N,)
    returns theta: (N,)
    """
    th = th_radial_desired.copy()

    for _ in range(max_iters):
        th_sq = th ** 2

        th_radial = np.ones_like(th)
        dthD_dth  = np.ones_like(th)
        th_pow = th_sq.copy()
        for i, ki in enumerate(ks):
            th_radial += th_pow * ki
            dthD_dth  += (2*i + 3) * ki * th_pow
            th_pow    *= th_sq
        th_radial *= th

        step = (th_radial_desired - th_radial) / np.where(np.abs(dthD_dth) > 1e-10, dthD_dth, 1e-10)
        th  += step

        # Keep within 180 deg FOV
        th = np.where(np.abs(th) >= np.pi/2, 0.999 * np.pi/2 * np.sign(th), th)

        if np.max(np.abs(step)) < 1e-9:
            break

    return th


def unproject_depth_image(depth_mm: np.ndarray, params) -> np.ndarray:
    """
    depth_mm: (H, W)
    returns pts_cam: (H*W, 3) in camera space, meters. Zero vector for invalid pixels.
    """
    f, cx, cy = params[:3]
    H, W = depth_mm.shape
    v_coords, u_coords = np.mgrid[0:H, 0:W]
    pixels = np.stack([u_coords.ravel(), v_coords.ravel()], axis=1).astype(float)  # (N, 2)

    # Step 1: remove intrinsics → uvDistorted
    uv_distorted = (pixels - np.array([cx, cy])) / f                # (N, 2)

    # Step 2: remove tangential + thin prism → xr_yr
    xr_yr = _invert_tangential(uv_distorted, params[9:11], params[11:15])                             # (N, 2)

    # Step 3: norm of xr_yr = th_radial (the distorted angle magnitude)
    xr_yr_norm = np.linalg.norm(xr_yr, axis=1)                      # (N,)

    # Step 4: invert radial polynomial → true angle theta
    theta = _invert_radial(xr_yr_norm, params[3:9])                                    # (N,)

    # Step 5: reconstruct 3D ray  [tan(θ)/norm * xr_yr | 1]
    #         center pixels (norm==0) → [0, 0, 1]
    safe_norm = np.where(xr_yr_norm > 0, xr_yr_norm, 1.0)
    scale_xy  = np.where(xr_yr_norm > 0, np.tan(theta) / safe_norm, 0.0)  # (N,)

    rays = np.stack([
        scale_xy * xr_yr[:, 0],
        scale_xy * xr_yr[:, 1],
        np.ones(len(pixels))
    ], axis=1)                                                       # (N, 3), z=1

    # Step 6: scale ray so that z == depth  (ADT depth = Z-axis in mm)
    depths_m = depth_mm.ravel() / 1000.0                            # (N,)
    pts_cam  = rays * depths_m[:, None]                             # (N, 3)

    return pts_cam


def project_points_fisheye(pts_cam: np.ndarray, params) -> tuple[np.ndarray, np.ndarray]:
    """
    pts_cam : (N, 3) camera-space points
    returns:
        pixels : (N, 2) float  projected pixel coords
        valid  : (N,)   bool   in front of camera
    """
    f        = params[0]
    cx, cy   = params[1], params[2]
    ks       = params[3:9]
    p        = params[9:11]
    s        = params[11:15]

    x, y, z  = pts_cam[:, 0], pts_cam[:, 1], pts_cam[:, 2]
    valid    = z > 0
    z_safe   = np.where(valid, z, 1.0)

    a = x / z_safe
    b = y / z_safe
    r = np.sqrt(a**2 + b**2)

    th    = np.arctan(r)
    th_sq = th ** 2

    th_radial = np.ones_like(th)
    th_pow    = th_sq.copy()
    for ki in ks:
        th_radial += th_pow * ki
        th_pow    *= th_sq
    th_radial *= th

    th_divr = np.where(r > 1e-10, th_radial / r, 1.0)
    xr = th_divr * a
    yr = th_divr * b
    rd2 = xr**2 + yr**2
    rd4 = rd2 ** 2

    dot  = 2.0 * (xr * p[0] + yr * p[1])
    xr_t = xr + dot * xr + rd2 * p[0]
    yr_t = yr + dot * yr + rd2 * p[1]

    uv_x = xr_t + s[0] * rd2 + s[1] * rd4
    uv_y = yr_t + s[2] * rd2 + s[3] * rd4

    u = f * uv_x + cx
    v = f * uv_y + cy

    return np.stack([u, v], axis=1), valid


def generate_raw_token_map(calibration, src_calib, dst_calib, grid_size, raw_shape, rect_shape):
    raw_h, raw_w = raw_shape
    rect_h, rect_w = rect_shape

    # 1. RECT grid
    x_map_rect, y_map_rect = np.meshgrid(
        np.arange(rect_w, dtype=np.float32),
        np.arange(rect_h, dtype=np.float32)
    )

    valid_mask_rect = np.ones((rect_h, rect_w), dtype=bool)

    # 2. Warp into RAW space
    mapped_x_raw = calibration.distort_by_calibration(
        x_map_rect, src_calib, dst_calib
    )
    mapped_y_raw = calibration.distort_by_calibration(
        y_map_rect, src_calib, dst_calib
    )
    mapped_mask_raw = calibration.distort_by_calibration(
        valid_mask_rect.astype(np.float32),
        src_calib,
        dst_calib
    ) > 0.5

    # Convert rectified pixels to patch rows and columns
    N = grid_size

    patch_cols = np.floor(mapped_x_raw * (N / rect_w)).astype(np.int32)
    patch_rows = np.floor(mapped_y_raw * (N / rect_h)).astype(np.int32)

    # 4. Validity check (strict boolean)
    is_valid = (
        mapped_mask_raw &
        (patch_cols >= 0) & (patch_cols < N) &
        (patch_rows >= 0) & (patch_rows < N)
    )

    # 5. Output map
    token_map = np.full((raw_h, raw_w), -1, dtype=np.int32)

    # Rotate patch indices 90 degrees clockwise.
    orig_row = patch_cols
    orig_col = (N - 1) - patch_rows

    tokens = orig_row * N + orig_col

    # 7. Assign only valid pixels
    token_map[is_valid] = tokens[is_valid]

    return token_map
