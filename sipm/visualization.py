"""Optional visual inspection of the map, localization errors, and provenance."""

import numpy as np

from .config import HYPOTHESES


def point_cloud(run):
    """Reproduce the notebook's XYZ, global PCA RGB, token concatenation."""
    from sklearn.decomposition import PCA

    tokens = run.tokens
    stacked = np.vstack(tokens)
    centered = stacked - stacked.mean(axis=0)
    normalized = centered / np.linalg.norm(centered, axis=-1, keepdims=True)
    components = PCA(n_components=3).fit_transform(normalized)
    rgb = (components - components.min(axis=0)) / (components.max(axis=0) - components.min(axis=0))
    rgb = rgb.reshape(len(tokens), run.config.grid_size ** 2, 3)
    xyz = np.asarray(list(run.memory.voxel_map), dtype=np.float32) * run.memory.voxel_size
    patches, frames = np.asarray(list(run.memory.voxel_map.values()), dtype=np.int32).T
    return np.concatenate([xyz, rgb[frames, patches], tokens[frames, patches]], axis=1)


def plot_occupancy(run):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot(range(1, len(run.voxel_counts) + 1), run.voxel_counts, marker="o")
    ax.set(xlabel="Retained observation", ylabel="Active voxels")
    return fig


def plot_errors(results):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(HYPOTHESES), figsize=(12, 4), sharey=True)
    for i, (ax, n) in enumerate(zip(axes, HYPOTHESES)):
        errors = np.array([result.errors_m[i] for result in results.values()])
        ax.hist(errors, bins=np.arange(0, max(errors) + 0.1, 0.1),
                density=True, alpha=0.7, edgecolor="black")
        ax.axvline(np.median(errors), color="red", linestyle="--",
                   label=f"Median: {np.median(errors):.2f} m")
        ax.axvline(np.mean(errors), color="blue", linestyle="--",
                   label=f"Mean: {np.mean(errors):.2f} m")
        ax.set(title=f"N = {n}", xlabel="Centroid distance error (m)")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Density")
    fig.tight_layout()
    return fig


def source_patches(run, voxel_indices):
    """Group selected voxel provenance by frame and deduplicate patch IDs."""
    provenance = np.asarray(list(run.memory.voxel_map.values()))
    groups = {}
    for patch, frame in provenance[voxel_indices]:
        groups.setdefault(int(frame), set()).add(int(patch))
    return {frame: sorted(groups[frame]) for frame in sorted(groups)}


def plot_patches(run, frame, patches, color="yellow"):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    image = run.observations[frame].rgb
    grid = run.config.grid_size
    height, width = np.asarray(image.shape[:2]) / grid
    fig, ax = plt.subplots()
    ax.imshow(image, extent=(0, image.shape[1], image.shape[0], 0))
    for patch in patches:
        row, column = divmod(patch, grid)
        ax.add_patch(Rectangle((column * width, row * height), width, height,
                               fill=False, edgecolor=color))
    ax.set_axis_off()
    return fig


def show_point_cloud(cloud):
    import open3d as o3d

    geometry = o3d.geometry.PointCloud()
    geometry.points = o3d.utility.Vector3dVector(cloud[:, :3])
    geometry.colors = o3d.utility.Vector3dVector(cloud[:, 3:6])
    o3d.visualization.draw_geometries([geometry])
