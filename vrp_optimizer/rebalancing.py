"""
Cluster rebalancing

Implements neighbor-aware rebalancing to redistribute stops between
adjacent clusters for better load balance and capacity utilization.
"""

import logging
from typing import List, Tuple, Optional
import numpy as np
from scipy.spatial import KDTree

from .models import Stop, Vehicle, Cluster
from .config import OptimizerConfig
from .distance import DistanceProvider

logger = logging.getLogger(__name__)


class RebalancingEngine:
    """
    Handles iterative rebalancing of clusters to improve load distribution.
    """
    
    def __init__(self, config: OptimizerConfig, distance_provider: DistanceProvider):
        """
        Initialize rebalancing engine.
        
        Args:
            config: Optimizer configuration
            distance_provider: Distance calculation provider
        """
        self.config = config
        self.distance_provider = distance_provider
    
    def rebalance_clusters(self, clusters: List[Cluster], vehicles: List[Vehicle]) -> List[Cluster]:
        """
        Rebalance clusters to improve load distribution.
        
        Args:
            clusters: Initial clusters
            vehicles: Available vehicles
            
        Returns:
            Rebalanced clusters
        """
        if not self.config.rebalancing_enabled or len(clusters) <= 1:
            return clusters
        
        logger.info(f"Starting cluster rebalancing for {len(clusters)} clusters")
        
        # Build neighbor graph
        neighbors = self._build_neighbor_graph(clusters)
        
        # Iterative rebalancing
        best_clusters = clusters
        best_score = self._evaluate_balance(clusters, vehicles)
        no_improvement_count = 0
        
        for iteration in range(self.config.rebalancing_max_iterations):
            # Try to improve balance
            improved_clusters = self._rebalance_iteration(best_clusters, neighbors, vehicles)
            improved_score = self._evaluate_balance(improved_clusters, vehicles)
            
            # Check for improvement
            improvement = (best_score - improved_score) / (best_score + 1e-6)
            
            if improvement > self.config.rebalancing_improvement_threshold:
                best_clusters = improved_clusters
                best_score = improved_score
                no_improvement_count = 0
                logger.debug(f"Iteration {iteration}: improvement={improvement:.3f}, score={improved_score:.3f}")
            else:
                no_improvement_count += 1
            
            # Early stopping if no improvement
            if no_improvement_count >= 3:
                logger.info(f"Rebalancing converged after {iteration+1} iterations")
                break
        
        logger.info(f"Rebalancing complete. Final score: {best_score:.3f}")
        self._log_rebalancing_stats(clusters, best_clusters, vehicles)
        
        return best_clusters
    
    def _build_neighbor_graph(self, clusters: List[Cluster]) -> dict:
        """
        Build neighbor graph based on cluster proximity.
        
        Args:
            clusters: List of clusters
            
        Returns:
            Dict mapping cluster_id to list of neighbor cluster_ids
        """
        if len(clusters) <= 1:
            return {}
        
        # Get centroids
        centroids = np.array([c.centroid for c in clusters])
        
        # Build KDTree
        tree = KDTree(centroids)
        
        # Find k nearest neighbors for each cluster
        k = min(5, len(clusters) - 1)  # Up to 5 neighbors
        neighbors = {}
        
        for i, cluster in enumerate(clusters):
            distances, indices = tree.query(centroids[i], k=k+1)
            # Exclude self (first result)
            neighbor_ids = [clusters[j].cluster_id for j in indices[1:]]
            neighbors[cluster.cluster_id] = neighbor_ids
        
        return neighbors
    
    def _rebalance_iteration(self, clusters: List[Cluster], neighbors: dict,
                            vehicles: List[Vehicle]) -> List[Cluster]:
        """
        Perform one iteration of rebalancing.
        
        Args:
            clusters: Current clusters
            neighbors: Neighbor graph
            vehicles: Available vehicles
            
        Returns:
            Rebalanced clusters
        """
        # Create mutable copies
        new_clusters = [Cluster(
            cluster_id=c.cluster_id,
            stops=c.stops.copy(),
            centroid=c.centroid,
            depot_node_id=c.depot_node_id,
            assigned_vehicle=c.assigned_vehicle,
        ) for c in clusters]
        
        # Calculate target loads
        avg_weight_capacity = np.mean([v.capacity_weight for v in vehicles])
        avg_volume_capacity = np.mean([v.capacity_volume for v in vehicles])
        target_weight = avg_weight_capacity * self.config.global_load_target
        target_volume = avg_volume_capacity * self.config.global_load_target
        
        # Try to move stops from overloaded to underloaded neighbors
        for cluster in new_clusters:
            if cluster.cluster_id not in neighbors:
                continue
            
            # Check if overloaded
            if cluster.total_weight <= target_weight and cluster.total_volume <= target_volume:
                continue
            
            # Find underloaded neighbors
            for neighbor_id in neighbors[cluster.cluster_id]:
                neighbor = next((c for c in new_clusters if c.cluster_id == neighbor_id), None)
                if not neighbor:
                    continue
                
                # Try to move stops to neighbor
                self._move_stops_to_neighbor(cluster, neighbor, target_weight, target_volume)
        
        return new_clusters
    
    def _move_stops_to_neighbor(self, source: Cluster, target: Cluster,
                               target_weight: float, target_volume: float):
        """
        Move stops from source to target cluster.

        Args:
            source: Source cluster (overloaded)
            target: Target cluster (underloaded)
            target_weight: Target weight per cluster
            target_volume: Target volume per cluster
        """
        if not source.stops:
            return

        # Find stops closest to target centroid
        source_coords = np.array([s.coords for s in source.stops])
        target_centroid = np.array([target.centroid])

        distances = self.distance_provider.haversine_vectorized(source_coords, target_centroid).flatten()

        # Sort stops by distance to target
        sorted_indices = np.argsort(distances)

        # Collect stops to move (don't modify list while iterating)
        stops_to_move = []

        # Try to move stops
        for idx in sorted_indices:
            if idx >= len(source.stops):  # Safety check
                continue

            stop = source.stops[idx]

            # Check if moving this stop would help balance
            new_target_weight = target.total_weight + stop.total_weight
            new_target_volume = target.total_volume + stop.total_volume

            # Don't overload target
            if new_target_weight > target_weight * 1.1 or new_target_volume > target_volume * 1.1:
                continue

            # Mark for moving
            stops_to_move.append(stop)

            # Check if source would be balanced after this move
            remaining_weight = source.total_weight - sum(s.total_weight for s in stops_to_move)
            remaining_volume = source.total_volume - sum(s.total_volume for s in stops_to_move)

            if remaining_weight <= target_weight and remaining_volume <= target_volume:
                break

        # Actually move the stops
        for stop in stops_to_move:
            source.stops.remove(stop)
            target.stops.append(stop)
    
    def _evaluate_balance(self, clusters: List[Cluster], vehicles: List[Vehicle]) -> float:
        """
        Evaluate balance quality of clusters.
        
        Lower score is better.
        
        Args:
            clusters: List of clusters
            vehicles: Available vehicles
            
        Returns:
            Balance score (lower is better)
        """
        if not clusters:
            return float('inf')
        
        # Calculate target loads
        avg_weight_capacity = np.mean([v.capacity_weight for v in vehicles])
        avg_volume_capacity = np.mean([v.capacity_volume for v in vehicles])
        target_weight = avg_weight_capacity * self.config.global_load_target
        target_volume = avg_volume_capacity * self.config.global_load_target
        
        # Calculate variance from target
        weight_deviations = []
        volume_deviations = []
        
        for cluster in clusters:
            weight_dev = abs(cluster.total_weight - target_weight) / target_weight
            volume_dev = abs(cluster.total_volume - target_volume) / target_volume
            weight_deviations.append(weight_dev)
            volume_deviations.append(volume_dev)
        
        # Score is sum of squared deviations
        score = np.sum(np.array(weight_deviations)**2) + np.sum(np.array(volume_deviations)**2)
        
        return score
    
    def _log_rebalancing_stats(self, initial_clusters: List[Cluster],
                              final_clusters: List[Cluster], vehicles: List[Vehicle]):
        """Log rebalancing statistics."""
        initial_score = self._evaluate_balance(initial_clusters, vehicles)
        final_score = self._evaluate_balance(final_clusters, vehicles)
        improvement = (initial_score - final_score) / (initial_score + 1e-6) * 100
        
        logger.info(f"Rebalancing improvement: {improvement:.1f}%")
        logger.debug(f"  Initial score: {initial_score:.3f}")
        logger.debug(f"  Final score: {final_score:.3f}")

