import math
import random

from app.schemas import DeliveryPoint, OptimizationResponse, StationCenter


def _euclidean_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Compute Euclidean distance between two 2D points."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _standardize(
    points: list[tuple[float, float]],
) -> tuple[list[tuple[float, float]], float, float, float, float]:
    """
    Standardize 2D coordinates to zero mean and unit variance (equivalent to StandardScaler).
    Returns scaled points alongside means and standard deviations for inverse transformation.
    """
    n = len(points)
    mean_x = sum(p[0] for p in points) / n
    mean_y = sum(p[1] for p in points) / n

    var_x = sum((p[0] - mean_x) ** 2 for p in points) / n
    var_y = sum((p[1] - mean_y) ** 2 for p in points) / n

    std_x = math.sqrt(var_x) or 1.0
    std_y = math.sqrt(var_y) or 1.0

    scaled = [((p[0] - mean_x) / std_x, (p[1] - mean_y) / std_y) for p in points]
    return scaled, mean_x, mean_y, std_x, std_y


def _inverse_standardize(
    center: tuple[float, float],
    mean_x: float,
    mean_y: float,
    std_x: float,
    std_y: float,
) -> tuple[float, float]:
    """Transform a standardized coordinate back to the original scale."""
    return (center[0] * std_x + mean_x, center[1] * std_y + mean_y)


def _kmeans(
    points: list[tuple[float, float]],
    k: int,
    random_state: int = 42,
    n_init: int = 10,
    max_iter: int = 100,
) -> tuple[list[int], list[tuple[float, float]]]:
    """Run K-Means clustering with multiple random initializations and pick the lowest inertia."""
    rng = random.Random(random_state)
    best_labels: list[int] = []
    best_centers: list[tuple[float, float]] = []
    best_inertia = float("inf")

    for _ in range(n_init):
        # Randomly initialize k distinct centroids
        centers = rng.sample(points, k)
        labels = [0] * len(points)

        for _ in range(max_iter):
            # Assignment step: assign each point to its nearest centroid
            new_labels = [
                min(range(k), key=lambda idx: _euclidean_distance(p, centers[idx]))
                for p in points
            ]
            if new_labels == labels:
                break
            labels = new_labels

            # Update step: recompute centroid as the mean of assigned points
            new_centers: list[tuple[float, float]] = []
            for idx in range(k):
                cluster_pts = [p for p, lbl in zip(points, labels) if lbl == idx]
                if cluster_pts:
                    cx = sum(p[0] for p in cluster_pts) / len(cluster_pts)
                    cy = sum(p[1] for p in cluster_pts) / len(cluster_pts)
                    new_centers.append((cx, cy))
                else:
                    # Re-seed empty cluster to a random data point
                    new_centers.append(rng.choice(points))
            centers = new_centers

        inertia = sum(
            _euclidean_distance(p, centers[lbl]) ** 2
            for p, lbl in zip(points, labels)
        )
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels
            best_centers = centers

    return best_labels, best_centers


def _silhouette_score(points: list[tuple[float, float]], labels: list[int]) -> float:
    """Calculate the mean Silhouette Coefficient across all samples."""
    unique_labels = set(labels)
    if len(unique_labels) < 2:
        return 0.0

    scores: list[float] = []
    for i, p in enumerate(points):
        own_label = labels[i]
        same_cluster = [
            _euclidean_distance(p, q)
            for j, q in enumerate(points)
            if j != i and labels[j] == own_label
        ]
        # Intra-cluster distance a(i)
        a = sum(same_cluster) / len(same_cluster) if same_cluster else 0.0

        # Nearest-cluster distance b(i)
        b = float("inf")
        for other_label in unique_labels:
            if other_label == own_label:
                continue
            other_pts = [
                _euclidean_distance(p, q)
                for j, q in enumerate(points)
                if labels[j] == other_label
            ]
            if other_pts:
                avg_dist = sum(other_pts) / len(other_pts)
                if avg_dist < b:
                    b = avg_dist

        denom = max(a, b)
        scores.append((b - a) / denom if denom > 0 else 0.0)

    return sum(scores) / len(scores)


def optimize_charging_stations(
    deliveries: list[DeliveryPoint],
    n_clusters: int | None = None,
) -> OptimizationResponse:
    """
    Cluster delivery coordinates using K-Means to find optimal drone charging station locations.
    If n_clusters is not provided, automatically select the best k using Silhouette Score.
    """
    raw_points = [(d.x, d.y) for d in deliveries]
    coords_scaled, mean_x, mean_y, std_x, std_y = _standardize(raw_points)
    n_samples = len(deliveries)

    if n_clusters is None:
        max_k = min(9, n_samples - 1)
        best_k = 2
        best_score = -1.0

        for k in range(2, max_k + 1):
            labels, _ = _kmeans(coords_scaled, k=k, random_state=42, n_init=10)
            score = _silhouette_score(coords_scaled, labels)
            if score > best_score:
                best_score = score
                best_k = k

        selected_k = best_k
    else:
        if n_clusters >= n_samples:
            raise ValueError(
                f"n_clusters ({n_clusters}) must be less than the number of deliveries ({n_samples})."
            )
        selected_k = n_clusters

    labels, centers_scaled = _kmeans(
        coords_scaled, k=selected_k, random_state=42, n_init=10
    )
    final_score = _silhouette_score(coords_scaled, labels)

    # Count how many deliveries are assigned to each cluster
    counts = [labels.count(i) for i in range(selected_k)]

    stations = []
    for i in range(selected_k):
        orig_x, orig_y = _inverse_standardize(
            centers_scaled[i], mean_x, mean_y, std_x, std_y
        )
        stations.append(
            StationCenter(
                cluster_id=i,
                x=round(orig_x, 4),
                y=round(orig_y, 4),
                assigned_deliveries=counts[i],
            )
        )

    return OptimizationResponse(
        optimal_k=selected_k,
        silhouette_score=round(final_score, 4),
        stations=stations,
        assignments=labels,
    )