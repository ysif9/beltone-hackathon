"""
Clustering and density estimation

Implements capacity-aware, density-driven clustering to group stops
into coherent geographic clusters suitable for single-vehicle routes.
"""

import logging
from typing import List, Tuple, Optional
import numpy as np
from scipy.spatial import KDTree
from sklearn.cluster import KMeans

from .models import Stop, Vehicle, Cluster
from .config import OptimizerConfig
from .distance import DistanceProvider

logger = logging.getLogger(__name__)


class ClusteringEngine:
    """
    Handles intelligent clustering of stops based on proximity, density, and capacity.
    """
    
    def __init__(self, config: OptimizerConfig, distance_provider: DistanceProvider):
        """
        Initialize clustering engine.
        
        Args:
            config: Optimizer configuration
            distance_provider: Distance calculation provider
        """
        self.config = config
        self.distance_provider = distance_provider
    
    def estimate_density(self, stops: List[Stop], k: int = 10) -> np.ndarray:
        """
        Estimate local density for each stop using k-nearest neighbors.
        
        Args:
            stops: List of stops
            k: Number of nearest neighbors to consider
            
        Returns:
            Array of density estimates (inverse of avg distance to k neighbors)
        """
        if len(stops) < k:
            k = max(1, len(stops) - 1)
        
        coords = np.array([s.coords for s in stops])
        tree = KDTree(coords)
        
        densities = []
        for coord in coords:
            distances, _ = tree.query(coord, k=k+1)  # +1 to exclude self
            avg_dist = np.mean(distances[1:])  # Exclude distance to self (0)
            density = 1.0 / (avg_dist + 1e-6)  # Inverse distance = density
            densities.append(density)
        
        return np.array(densities)
    
    def estimate_num_clusters(self, stops: List[Stop], vehicles: List[Vehicle]) -> int:
        """
        Estimate optimal number of clusters based on stops, vehicles, and capacity.
        
        Args:
            stops: List of stops
            vehicles: List of available vehicles
            
        Returns:
            Estimated number of clusters
        """
        total_weight = sum(s.total_weight for s in stops)
        total_volume = sum(s.total_volume for s in stops)
        
        # Calculate average vehicle capacity
        avg_weight_capacity = np.mean([v.capacity_weight for v in vehicles])
        avg_volume_capacity = np.mean([v.capacity_volume for v in vehicles])
        
        # Estimate clusters needed based on weight and volume
        clusters_by_weight = total_weight / (avg_weight_capacity * self.config.global_load_target)
        clusters_by_volume = total_volume / (avg_volume_capacity * self.config.global_load_target)
        
        # Take the maximum (limiting constraint)
        estimated_clusters = max(clusters_by_weight, clusters_by_volume)
        
        # Round up and ensure we don't exceed available vehicles
        num_clusters = min(int(np.ceil(estimated_clusters)), len(vehicles))
        num_clusters = max(1, num_clusters)  # At least 1 cluster
        
        logger.info(f"Estimated {num_clusters} clusters for {len(stops)} stops and {len(vehicles)} vehicles")
        logger.debug(f"  Weight-based: {clusters_by_weight:.1f}, Volume-based: {clusters_by_volume:.1f}")
        
        return num_clusters
    
    def create_clusters(self, stops: List[Stop], vehicles: List[Vehicle], 
                       depot_node_id: int) -> List[Cluster]:
        """
        Create initial clusters using configured method.
        
        Args:
            stops: List of stops to cluster
            vehicles: List of available vehicles
            depot_node_id: Depot node ID
            
        Returns:
            List of Cluster objects
        """
        if not stops:
            return []
        
        num_clusters = self.estimate_num_clusters(stops, vehicles)
        
        if self.config.initial_cluster_method == 'kmeans':
            return self._cluster_kmeans(stops, num_clusters, depot_node_id)
        elif self.config.initial_cluster_method == 'spatial_sweep':
            return self._cluster_spatial_sweep(stops, num_clusters, depot_node_id)
        else:
            logger.warning(f"Unknown clustering method: {self.config.initial_cluster_method}, using kmeans")
            return self._cluster_kmeans(stops, num_clusters, depot_node_id)
    
    def _cluster_kmeans(self, stops: List[Stop], num_clusters: int, 
                       depot_node_id: int) -> List[Cluster]:
        """
        Cluster stops using K-means with capacity awareness.
        
        Args:
            stops: List of stops
            num_clusters: Number of clusters to create
            depot_node_id: Depot node ID
            
        Returns:
            List of Cluster objects
        """
        coords = np.array([s.coords for s in stops])
        
        # Run K-means
        kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(coords)
        centroids = kmeans.cluster_centers_
        
        # Create clusters
        clusters = []
        for i in range(num_clusters):
            cluster_stops = [stops[j] for j in range(len(stops)) if labels[j] == i]
            
            if not cluster_stops:
                continue
            
            cluster = Cluster(
                cluster_id=i,
                stops=cluster_stops,
                centroid=tuple(centroids[i]),
                depot_node_id=depot_node_id,
            )
            clusters.append(cluster)
        
        logger.info(f"Created {len(clusters)} clusters using K-means")
        self._log_cluster_stats(clusters)
        
        return clusters
    
    def _cluster_spatial_sweep(self, stops: List[Stop], num_clusters: int,
                              depot_node_id: int) -> List[Cluster]:
        """
        Cluster stops using spatial sweep algorithm.
        
        Sorts stops by polar angle from depot and groups sequentially.
        
        Args:
            stops: List of stops
            num_clusters: Number of clusters to create
            depot_node_id: Depot node ID (not used for angle calculation in this simplified version)
            
        Returns:
            List of Cluster objects
        """
        # Calculate centroid of all stops as reference point
        coords = np.array([s.coords for s in stops])
        center_lat = np.mean(coords[:, 0])
        center_lon = np.mean(coords[:, 1])
        
        # Calculate polar angles
        angles = []
        for stop in stops:
            dx = stop.lon - center_lon
            dy = stop.lat - center_lat
            angle = np.arctan2(dy, dx)
            angles.append((angle, stop))
        
        # Sort by angle
        angles.sort(key=lambda x: x[0])
        sorted_stops = [stop for _, stop in angles]
        
        # Divide into clusters
        stops_per_cluster = len(stops) // num_clusters
        clusters = []
        
        for i in range(num_clusters):
            start_idx = i * stops_per_cluster
            if i == num_clusters - 1:
                # Last cluster gets remaining stops
                cluster_stops = sorted_stops[start_idx:]
            else:
                end_idx = (i + 1) * stops_per_cluster
                cluster_stops = sorted_stops[start_idx:end_idx]
            
            if not cluster_stops:
                continue
            
            # Calculate centroid
            cluster_coords = np.array([s.coords for s in cluster_stops])
            centroid = tuple(np.mean(cluster_coords, axis=0))
            
            cluster = Cluster(
                cluster_id=i,
                stops=cluster_stops,
                centroid=centroid,
                depot_node_id=depot_node_id,
            )
            clusters.append(cluster)
        
        logger.info(f"Created {len(clusters)} clusters using spatial sweep")
        self._log_cluster_stats(clusters)
        
        return clusters
    
    def _log_cluster_stats(self, clusters: List[Cluster]):
        """Log statistics about created clusters."""
        if not clusters:
            return

        stops_per_cluster = [c.num_stops for c in clusters]
        weights = [c.total_weight for c in clusters]
        volumes = [c.total_volume for c in clusters]

        logger.debug(f"Cluster stats:")
        logger.debug(f"  Stops per cluster: min={min(stops_per_cluster)}, "
                    f"max={max(stops_per_cluster)}, avg={np.mean(stops_per_cluster):.1f}")
        logger.debug(f"  Weight per cluster: min={min(weights):.1f}, "
                    f"max={max(weights):.1f}, avg={np.mean(weights):.1f}")
        logger.debug(f"  Volume per cluster: min={min(volumes):.3f}, "
                    f"max={max(volumes):.3f}, avg={np.mean(volumes):.3f}")

    def split_oversized_clusters(self, clusters: List[Cluster], vehicles: List[Vehicle]) -> List[Cluster]:
        """
        Split clusters that exceed the largest available vehicle's capacity.

        Uses recursive spatial partitioning (angle-based) to split oversized clusters
        until each sub-cluster fits within vehicle capacity constraints.

        Args:
            clusters: List of clusters to check and potentially split
            vehicles: List of available vehicles

        Returns:
            List of clusters with oversized ones split into smaller sub-clusters
        """
        if not vehicles:
            logger.warning("No vehicles available for capacity checking")
            return clusters

        # Find maximum vehicle capacity
        max_weight_capacity = max(v.capacity_weight for v in vehicles)
        max_volume_capacity = max(v.capacity_volume for v in vehicles)

        logger.info(f"Checking for oversized clusters (max capacity: {max_weight_capacity:.1f} kg, {max_volume_capacity:.3f} m³)")

        result_clusters = []
        next_cluster_id = max(c.cluster_id for c in clusters) + 1 if clusters else 0

        for cluster in clusters:
            # Check if cluster exceeds capacity
            if (cluster.total_weight > max_weight_capacity or
                cluster.total_volume > max_volume_capacity):

                logger.info(f"Cluster {cluster.cluster_id} exceeds capacity "
                          f"(weight: {cluster.total_weight:.1f}/{max_weight_capacity:.1f}, "
                          f"volume: {cluster.total_volume:.3f}/{max_volume_capacity:.3f})")

                # Split the cluster recursively
                sub_clusters = self._split_cluster_recursive(
                    cluster,
                    max_weight_capacity,
                    max_volume_capacity,
                    next_cluster_id
                )

                result_clusters.extend(sub_clusters)
                next_cluster_id += len(sub_clusters)

                logger.info(f"  Split into {len(sub_clusters)} sub-clusters")
            else:
                # Cluster is within capacity, keep as is
                result_clusters.append(cluster)

        logger.info(f"Cluster splitting complete: {len(clusters)} -> {len(result_clusters)} clusters")

        return result_clusters

    def _split_cluster_recursive(self, cluster: Cluster, max_weight: float,
                                 max_volume: float, start_id: int) -> List[Cluster]:
        """
        Recursively split a cluster using angle-based spatial partitioning.

        Args:
            cluster: Cluster to split
            max_weight: Maximum weight capacity
            max_volume: Maximum volume capacity
            start_id: Starting cluster ID for new clusters

        Returns:
            List of sub-clusters that fit within capacity
        """
        # Base case: cluster fits within capacity
        if cluster.total_weight <= max_weight and cluster.total_volume <= max_volume:
            return [cluster]

        # Base case: single stop that exceeds capacity (cannot split further)
        if len(cluster.stops) == 1:
            logger.warning(f"Single stop {cluster.stops[0].stop_id} exceeds vehicle capacity - keeping as is")
            return [cluster]

        # Split cluster using angle-based partitioning
        sub_clusters = self._split_by_angle(cluster, start_id)

        # Recursively split any sub-clusters that still exceed capacity
        result = []
        next_id = start_id + len(sub_clusters)

        for sub_cluster in sub_clusters:
            if (sub_cluster.total_weight > max_weight or
                sub_cluster.total_volume > max_volume):
                # Recursively split this sub-cluster
                further_splits = self._split_cluster_recursive(
                    sub_cluster, max_weight, max_volume, next_id
                )
                result.extend(further_splits)
                next_id += len(further_splits)
            else:
                result.append(sub_cluster)

        return result

    def _split_by_angle(self, cluster: Cluster, start_id: int) -> List[Cluster]:
        """
        Split a cluster into two sub-clusters using angle-based partitioning.

        Divides stops by polar angle from centroid, creating two balanced groups.

        Args:
            cluster: Cluster to split
            start_id: Starting cluster ID

        Returns:
            List of two sub-clusters
        """
        if len(cluster.stops) <= 1:
            return [cluster]

        # Calculate angles from centroid
        center_lat, center_lon = cluster.centroid
        angles = []

        for stop in cluster.stops:
            dx = stop.lon - center_lon
            dy = stop.lat - center_lat
            angle = np.arctan2(dy, dx)
            angles.append((angle, stop))

        # Sort by angle
        angles.sort(key=lambda x: x[0])

        # Split in half
        mid_point = len(angles) // 2
        stops_1 = [stop for _, stop in angles[:mid_point]]
        stops_2 = [stop for _, stop in angles[mid_point:]]

        # Create two new clusters
        sub_clusters = []

        for i, stops in enumerate([stops_1, stops_2]):
            if not stops:
                continue

            # Calculate new centroid
            coords = np.array([s.coords for s in stops])
            centroid = tuple(np.mean(coords, axis=0))

            sub_cluster = Cluster(
                cluster_id=start_id + i,
                stops=stops,
                centroid=centroid,
                depot_node_id=cluster.depot_node_id,
            )
            sub_clusters.append(sub_cluster)

        return sub_clusters

