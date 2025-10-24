from collections import defaultdict
from typing import List, Dict

import numpy as np
from sklearn.cluster import OPTICS, KMeans
from sklearn.preprocessing import StandardScaler

from solver import haversine_distance, CustomerFeatures, SolverConfig


def perform_clustering(env, order_ids: List[str],
                       features: Dict[str, CustomerFeatures],
                       config: SolverConfig) -> Dict[str, List[str]]:
    """Perform clustering on orders.

    Optimized version using numpy array operations.

    Args:
        env: LogisticsEnvironment instance
        order_ids: List of order IDs
        features: Dict of customer features
        config: Solver configuration

    Returns:
        Dict mapping cluster_id to list of order_ids
    """
    # Extract locations for clustering using numpy array construction
    locations_array = np.array([[features[oid].x, features[oid].y] for oid in order_ids])

    if config.clustering_method == 'greedy':
        # OPTIMIZED greedy proximity-based clustering
        # Creates compact clusters to minimize route distances
        clusters = {}
        remaining = set(order_ids)
        cluster_idx = 0

        # Pre-compute all order coordinates for efficiency
        order_coords = {}
        for oid in order_ids:
            order_node = env.orders[oid].destination.id
            order_obj = env.nodes[order_node]
            order_coords[oid] = (order_obj.lat, order_obj.lon)

        while remaining:
            # Pick the best seed: order closest to centroid of remaining orders
            if len(remaining) > 1:
                # Calculate centroid of remaining orders
                lats = [order_coords[oid][0] for oid in remaining]
                lons = [order_coords[oid][1] for oid in remaining]
                centroid_lat = sum(lats) / len(lats)
                centroid_lon = sum(lons) / len(lons)

                # Find order closest to centroid as seed
                min_dist = float('inf')
                seed_order = None
                for oid in remaining:
                    lat, lon = order_coords[oid]
                    dist = haversine_distance(centroid_lat, centroid_lon, lat, lon)
                    if dist < min_dist:
                        min_dist = dist
                        seed_order = oid
                remaining.remove(seed_order)
            else:
                seed_order = remaining.pop()

            cluster = [seed_order]
            seed_lat, seed_lon = order_coords[seed_order]

            # Find nearby orders using distance threshold for compact clusters
            if remaining:
                distances = []
                for oid in remaining:
                    lat, lon = order_coords[oid]
                    dist = haversine_distance(seed_lat, seed_lon, lat, lon)
                    distances.append((dist, oid))

                distances.sort()

                # Adaptive cluster size based on density
                # Smaller clusters in dense areas, larger in sparse areas
                avg_dist = sum(d[0] for d in distances[:min(5, len(distances))]) / min(5, len(distances))
                if avg_dist < 5.0:  # Dense area (km)
                    max_cluster_size = 8
                elif avg_dist < 15.0:  # Medium density
                    max_cluster_size = 10
                else:  # Sparse area
                    max_cluster_size = 12

                # Add nearby orders to cluster
                for dist, oid in distances[:max_cluster_size]:
                    if oid in remaining:
                        cluster.append(oid)
                        remaining.remove(oid)

            clusters[f"cluster_{cluster_idx}"] = cluster
            cluster_idx += 1

        return clusters

    elif config.clustering_method == 'k-means':
        kmeans = KMeans(n_clusters=min(config.num_clusters, len(order_ids)),
                        random_state=42, n_init=10)
        labels = kmeans.fit_predict(locations_array)

        clusters = defaultdict(list)
        for i, order_id in enumerate(order_ids):
            clusters[f"cluster_{labels[i]}"].append(order_id)

        return dict(clusters)

    elif config.clustering_method == 'optics':
        # Normalize features
        scaler = StandardScaler()
        locations_scaled = scaler.fit_transform(locations_array)

        optics = OPTICS(min_samples=2, xi=0.05, min_cluster_size=0.1)
        labels = optics.fit_predict(locations_scaled)

        clusters = defaultdict(list)
        for i, order_id in enumerate(order_ids):
            cluster_id = labels[i]
            if cluster_id == -1:  # Noise points
                cluster_id = f"noise_{i}"
            clusters[f"cluster_{cluster_id}"].append(order_id)

        return dict(clusters)

    else:
        # Default: simple geographic clustering
        return {f"cluster_0": order_ids}
