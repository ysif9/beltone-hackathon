"""
Route optimization

Implements route construction and local search optimization for individual clusters.
Uses insertion heuristics and 2-opt/or-opt/swap local search.
"""

import logging
from typing import List, Tuple, Optional
import numpy as np
from copy import deepcopy

from .models import Stop, Vehicle, Route, Cluster
from .config import OptimizerConfig
from .distance import DistanceProvider

logger = logging.getLogger(__name__)


class RouteOptimizer:
    """
    Optimizes routes for individual clusters using construction heuristics and local search.
    """
    
    def __init__(self, config: OptimizerConfig, distance_provider: DistanceProvider):
        """
        Initialize route optimizer.
        
        Args:
            config: Optimizer configuration
            distance_provider: Distance calculation provider
        """
        self.config = config
        self.distance_provider = distance_provider
    
    def optimize_cluster(self, cluster: Cluster, vehicle: Vehicle) -> Optional[Route]:
        """
        Optimize a single cluster into a route.
        
        Args:
            cluster: Cluster to optimize
            vehicle: Vehicle to use
            
        Returns:
            Optimized Route or None if infeasible
        """
        if not cluster.stops:
            return None
        
        # Check capacity feasibility
        if not vehicle.can_fit(cluster.total_weight, cluster.total_volume):
            logger.warning(f"Cluster {cluster.cluster_id} exceeds vehicle {vehicle.vehicle_id} capacity")
            return None
        
        # Construct initial route
        ordered_stops = self._construct_route(cluster, vehicle)
        
        # Apply local search if enabled
        if self.config.local_search_enabled:
            ordered_stops = self._local_search(ordered_stops, cluster, vehicle)
        
        # Calculate total distance
        total_distance = self._calculate_route_distance(ordered_stops, cluster.depot_node_id)
        
        # Create route object
        route = Route(
            route_id=f"route_{cluster.cluster_id}",
            vehicle=vehicle,
            stops=ordered_stops,
            depot_node_id=cluster.depot_node_id,
            total_distance=total_distance,
            total_weight=cluster.total_weight,
            total_volume=cluster.total_volume,
        )
        
        return route
    
    def _construct_route(self, cluster: Cluster, vehicle: Vehicle) -> List[Stop]:
        """
        Construct initial route using insertion heuristic.
        
        Args:
            cluster: Cluster to route
            vehicle: Vehicle to use
            
        Returns:
            Ordered list of stops
        """
        if len(cluster.stops) == 1:
            return cluster.stops.copy()
        
        # Start with stop closest to depot
        depot_coords = np.array([[cluster.centroid[0], cluster.centroid[1]]])
        stop_coords = cluster.get_coords_array()
        
        distances_to_depot = self.distance_provider.haversine_vectorized(
            stop_coords, depot_coords
        ).flatten()
        
        first_idx = np.argmin(distances_to_depot)
        route = [cluster.stops[first_idx]]
        remaining = [s for i, s in enumerate(cluster.stops) if i != first_idx]
        
        # Greedy insertion: add stop with minimum insertion cost
        while remaining:
            best_stop = None
            best_position = None
            best_cost = float('inf')
            
            for stop in remaining:
                # Try inserting at each position
                for pos in range(len(route) + 1):
                    cost = self._insertion_cost(route, stop, pos, cluster.depot_node_id)
                    if cost < best_cost:
                        best_cost = cost
                        best_stop = stop
                        best_position = pos
            
            # Insert best stop
            route.insert(best_position, best_stop)
            remaining.remove(best_stop)
        
        return route
    
    def _insertion_cost(self, route: List[Stop], stop: Stop, position: int,
                       depot_node_id: int) -> float:
        """
        Calculate cost of inserting stop at position in route.
        
        Args:
            route: Current route
            stop: Stop to insert
            position: Position to insert at
            depot_node_id: Depot node ID
            
        Returns:
            Insertion cost (increase in distance)
        """
        if position == 0:
            # Insert at beginning
            if not route:
                return 0.0
            # Cost = depot -> stop -> first_stop - depot -> first_stop
            d1 = self.distance_provider.haversine(*stop.coords, *route[0].coords)
            return d1
        elif position == len(route):
            # Insert at end
            # Cost = last_stop -> stop - 0
            d1 = self.distance_provider.haversine(*route[-1].coords, *stop.coords)
            return d1
        else:
            # Insert in middle
            # Cost = prev -> stop -> next - prev -> next
            prev = route[position - 1]
            next_stop = route[position]
            d1 = self.distance_provider.haversine(*prev.coords, *stop.coords)
            d2 = self.distance_provider.haversine(*stop.coords, *next_stop.coords)
            d_old = self.distance_provider.haversine(*prev.coords, *next_stop.coords)
            return d1 + d2 - d_old
    
    def _local_search(self, route: List[Stop], cluster: Cluster, vehicle: Vehicle) -> List[Stop]:
        """
        Apply local search to improve route.
        
        Args:
            route: Initial route
            cluster: Cluster being routed
            vehicle: Vehicle being used
            
        Returns:
            Improved route
        """
        best_route = route.copy()
        best_distance = self._calculate_route_distance(best_route, cluster.depot_node_id)
        
        no_improvement_count = 0
        iteration = 0
        
        while iteration < self.config.local_search_max_iterations:
            improved = False
            
            # Try each operator
            for operator in self.config.local_search_operators:
                if operator == '2opt':
                    new_route = self._two_opt(best_route)
                elif operator == 'or_opt':
                    new_route = self._or_opt(best_route)
                elif operator == 'swap':
                    new_route = self._swap(best_route)
                else:
                    continue
                
                new_distance = self._calculate_route_distance(new_route, cluster.depot_node_id)
                
                if new_distance < best_distance:
                    best_route = new_route
                    best_distance = new_distance
                    improved = True
                    no_improvement_count = 0
                    break
            
            if not improved:
                no_improvement_count += 1
            
            if no_improvement_count >= self.config.local_search_no_improvement_limit:
                break
            
            iteration += 1
        
        return best_route
    
    def _two_opt(self, route: List[Stop]) -> List[Stop]:
        """
        Apply 2-opt improvement.
        
        Args:
            route: Current route
            
        Returns:
            Improved route
        """
        if len(route) < 4:
            return route
        
        best_route = route.copy()
        improved = True
        
        while improved:
            improved = False
            for i in range(len(best_route) - 2):
                for j in range(i + 2, len(best_route)):
                    # Reverse segment [i+1:j+1]
                    new_route = best_route[:i+1] + best_route[i+1:j+1][::-1] + best_route[j+1:]
                    
                    # Check if better (simplified - just check segment)
                    if self._is_better_route(new_route, best_route):
                        best_route = new_route
                        improved = True
                        break
                if improved:
                    break
        
        return best_route
    
    def _or_opt(self, route: List[Stop]) -> List[Stop]:
        """
        Apply or-opt improvement (relocate sequence of 1-3 stops).
        
        Args:
            route: Current route
            
        Returns:
            Improved route
        """
        if len(route) < 3:
            return route
        
        best_route = route.copy()
        
        for length in [1, 2, 3]:
            if len(route) < length + 2:
                continue
            
            for i in range(len(route) - length + 1):
                segment = route[i:i+length]
                remaining = route[:i] + route[i+length:]
                
                # Try inserting segment at each position
                for j in range(len(remaining) + 1):
                    new_route = remaining[:j] + segment + remaining[j:]
                    if self._is_better_route(new_route, best_route):
                        best_route = new_route
        
        return best_route
    
    def _swap(self, route: List[Stop]) -> List[Stop]:
        """
        Apply swap improvement (exchange two stops).
        
        Args:
            route: Current route
            
        Returns:
            Improved route
        """
        if len(route) < 2:
            return route
        
        best_route = route.copy()
        
        for i in range(len(route)):
            for j in range(i + 1, len(route)):
                new_route = route.copy()
                new_route[i], new_route[j] = new_route[j], new_route[i]
                
                if self._is_better_route(new_route, best_route):
                    best_route = new_route
        
        return best_route
    
    def _is_better_route(self, route1: List[Stop], route2: List[Stop]) -> bool:
        """Check if route1 is better than route2 (simplified comparison)."""
        # Simplified: just compare first few edges
        if len(route1) != len(route2) or len(route1) < 2:
            return False
        
        # Compare total of first 3 edges
        n = min(3, len(route1) - 1)
        dist1 = sum(self.distance_provider.haversine(*route1[i].coords, *route1[i+1].coords) 
                   for i in range(n))
        dist2 = sum(self.distance_provider.haversine(*route2[i].coords, *route2[i+1].coords) 
                   for i in range(n))
        
        return dist1 < dist2
    
    def _calculate_route_distance(self, route: List[Stop], depot_node_id: int) -> float:
        """
        Calculate total distance of route including depot.
        
        Args:
            route: Ordered stops
            depot_node_id: Depot node ID (not used in simplified version)
            
        Returns:
            Total distance in km
        """
        if not route:
            return 0.0
        
        total = 0.0
        for i in range(len(route) - 1):
            dist = self.distance_provider.haversine(*route[i].coords, *route[i+1].coords)
            total += dist
        
        return total

