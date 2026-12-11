"""Retrospective, annotation-assisted localization on a completed map."""

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import DBSCAN

from .config import CLUSTER_GRID_M, HYPOTHESES, MIN_VISIBILITY, RADII_M, TOP_K


def _inside_bbox(bbox, points):
    scene_to_object = np.linalg.inv(bbox.transform_scene_object.to_matrix())
    homogeneous = np.hstack([points, np.ones((len(points), 1))])
    local = (homogeneous @ scene_to_object.T)[:, :3]
    bounds = np.asarray(bbox.aabb).reshape(3, 2)
    return np.all((local >= bounds[:, 0]) & (local <= bounds[:, 1]), axis=1)


def query_patches(segmentation, token_map, instance_id):
    indices = token_map[segmentation == instance_id]
    if np.any(indices == -1):
        return None
    patches, counts = np.unique(indices, return_counts=True)
    return patches, counts / counts.sum()


def query_voxels(query_embeddings, weights, voxel_embeddings):
    query_embeddings = np.asarray(query_embeddings, dtype=np.float64)
    voxel_embeddings = np.asarray(voxel_embeddings, dtype=np.float64)
    query_unit = query_embeddings / np.linalg.norm(query_embeddings, axis=1, keepdims=True)
    voxel_unit = voxel_embeddings / np.linalg.norm(voxel_embeddings, axis=1, keepdims=True)
    scores = weights @ (query_unit @ voxel_unit.T)
    return np.argpartition(scores, -TOP_K)[-TOP_K:]


def voxel_clusters(points, n_clusters=None, voxel_size=CLUSTER_GRID_M):
    """
    Form clusters of adjacent voxels in 3D space.
    
    Args:
        points (np.ndarray): Nx3 array of voxel coordinates.
        n_clusters (int, optional): Number of clusters to return by size priority.
        voxel_size (float): The size of one voxel (distance between neighboring voxels).
        
    Returns:
        centroids (np.ndarray): Centroids of the selected clusters.
        labels (np.ndarray): Cluster labels for all input voxels.
    """
    if len(points) == 0:
        return np.array([]), np.array([])
    
    # eps slightly larger than voxel size ensures adjacent voxels cluster together
    eps = voxel_size * 1.01
    db = DBSCAN(eps=eps, min_samples=1)
    labels = db.fit_predict(points)
    
    unique_labels = set(labels)
    centroids = []
    cluster_sizes = []
    
    for label in unique_labels:
        cluster_points = points[labels == label]
        centroids.append(cluster_points.mean(axis=0))
        cluster_sizes.append(len(cluster_points))
    
    centroids = np.array(centroids)
    cluster_sizes = np.array(cluster_sizes)
    
    # Select top n_clusters by size
    if n_clusters is not None:
        top_idx = np.argsort(-cluster_sizes)[:n_clusters]
        centroids = centroids[top_idx]
    
    return centroids, labels


def quantize(centroids, voxel_size):
    return np.floor(centroids / voxel_size).astype(np.int32).astype(np.float32) * voxel_size


def _score_instance(points, reference_points, voxel_size):
    reference, _ = voxel_clusters(reference_points, n_clusters=1)
    reference = quantize(reference, voxel_size)
    errors = []
    coverages = []
    for n in HYPOTHESES:
        centroids, labels = voxel_clusters(points, n_clusters=n)
        candidates = quantize(centroids, voxel_size)
        distances = [np.linalg.norm(centroid - reference) for centroid in candidates]
        best = np.argmin(distances)
        errors.append(distances[best])
        radius_errors = np.linalg.norm(reference_points - candidates[best], axis=1)
        coverages.append([(radius_errors < radius).mean() for radius in RADII_M])

    sizes = sorted(np.bincount(labels[labels >= 0]), reverse=True)[:5]
    dominance = sizes[0] / sum(sizes) if len(sizes) >= 2 else 1.0
    return errors, coverages, dominance


@dataclass
class QueryResult:
    frame_index: int
    voxel_indices: np.ndarray
    errors_m: list
    coverages: list
    dominance: float


def evaluate(run, point_cloud):
    """Return scores keyed by instance ID, keeping original selection order."""
    if run.config.online:
        raise ValueError("The online demonstration has no localization evaluation.")
    xyz, embeddings = point_cloud[:, :3].copy(), point_cloud[:, 6:].copy()
    provider = run.provider
    boxes = provider.get_object_3d_boundingboxes_by_timestamp_ns(
        run.observations[-1].timestamp
    ).data()
    selected = {}
    seen = set()
    for frame, obs in enumerate(run.observations):
        visible = provider.get_object_2d_boundingboxes_by_timestamp_ns(
            obs.timestamp, run.stream
        ).data()
        for instance, box in visible.items():
            if instance in seen or not (box.visibility_ratio >= MIN_VISIBILITY):
                continue
            query = query_patches(obs.segmentation, run.token_map, instance)
            if query is None:
                continue
            patches, weights = query
            indices = query_voxels(obs.tokens[patches], weights, embeddings)
            seen.add(instance)
            reference = xyz[_inside_bbox(boxes[instance], xyz)]
            if len(reference) == 0:
                continue
            errors, coverage, dominance = _score_instance(
                xyz[indices], reference, run.config.voxel_size
            )
            selected[instance] = QueryResult(frame, indices, errors, coverage, dominance)
    return selected


def metrics(results):
    """Summarize instance errors and mean reference voxel coverage."""
    if not results:
        raise ValueError("No eligible instances had reconstructed reference voxels.")
    errors = np.array([result.errors_m for result in results.values()])
    coverage = np.array([result.coverages for result in results.values()])
    return [
        {
            "N": n,
            "CR@0.2m": (errors[:, i] < RADII_M[0]).mean(),
            "CR@1.0m": (errors[:, i] < RADII_M[1]).mean(),
            "VC@0.2m": coverage[:, i, 0].mean(),
            "VC@1.0m": coverage[:, i, 1].mean(),
            "Median error (m)": np.median(errors[:, i]),
        }
        for i, n in enumerate(HYPOTHESES)
    ]
