"""
Main VRP Optimizer

Orchestrates the complete optimization pipeline:
1. Data ingestion and validation
2. Density estimation and clustering
3. Neighbor-aware rebalancing
4. Parallel route optimization
5. Aggregation and metrics
"""

import logging
import time
from typing import List, Dict, Optional
from multiprocessing import Pool, cpu_count
import numpy as np

from .models import Stop, Vehicle, Route, Cluster, Solution
from .config import OptimizerConfig
from .distance import DistanceProvider
from .ingestion import DataIngestion
from .clustering import ClusteringEngine
from .rebalancing import RebalancingEngine
from .route_optimizer import RouteOptimizer

logger = logging.getLogger(__name__)


class VRPOptimizer:
    """
    Main VRP optimizer implementing the article.md methodology.
    """
    
    def __init__(self, config: Optional[OptimizerConfig] = None):
        """
        Initialize VRP optimizer.
        
        Args:
            config: Optimizer configuration (uses defaults if None)
        """
        self.config = config or OptimizerConfig()
        
        # Setup logging
        logging.basicConfig(
            level=getattr(logging, self.config.log_level),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # Initialize components
        self.distance_provider = DistanceProvider(
            cache_size=self.config.distance_cache_size,
            use_road_network=False
        )
        self.ingestion = DataIngestion(self.config)
        self.clustering_engine = ClusteringEngine(self.config, self.distance_provider)
        self.rebalancing_engine = RebalancingEngine(self.config, self.distance_provider)
        self.route_optimizer = RouteOptimizer(self.config, self.distance_provider)
    
    def solve(self, env) -> Solution:
        """
        Solve VRP for given environment with multi-warehouse support.

        Args:
            env: LogisticsEnvironment instance

        Returns:
            Solution object with optimized routes
        """
        start_time = time.time()

        logger.info("=" * 60)
        logger.info("Starting VRP Optimization")
        logger.info("=" * 60)

        # Step 1: Data ingestion
        logger.info("\n[Step 1/5] Data Ingestion and Validation")
        stops, vehicles, metadata = self.ingestion.load_from_environment(env)

        # Check if multi-warehouse scenario
        warehouse_ids = list(set(v.home_warehouse_id for v in vehicles))

        if len(warehouse_ids) > 1:
            logger.info(f"Multi-warehouse scenario detected: {len(warehouse_ids)} warehouses")
            return self._solve_multi_warehouse(env, stops, vehicles, start_time)
        else:
            logger.info("Single-warehouse scenario")
            return self._solve_single_warehouse(env, stops, vehicles, start_time)

    def _solve_single_warehouse(self, env, stops: List[Stop], vehicles: List[Vehicle],
                                start_time: float) -> Solution:
        """
        Solve VRP for single warehouse scenario.

        Args:
            env: LogisticsEnvironment instance
            stops: List of stops
            vehicles: List of vehicles
            start_time: Optimization start time

        Returns:
            Solution object
        """
        # Step 2: Clustering
        logger.info("\n[Step 2/5] Intelligent Clustering")
        depot_node_id = vehicles[0].home_node_id if vehicles else None
        clusters = self.clustering_engine.create_clusters(stops, vehicles, depot_node_id)

        # Step 2.5: Split oversized clusters
        logger.info("\n[Step 2.5/5] Capacity-Aware Cluster Splitting")
        clusters = self.clustering_engine.split_oversized_clusters(clusters, vehicles)

        # Step 3: Rebalancing
        logger.info("\n[Step 3/5] Neighbor-Aware Rebalancing")
        clusters = self.rebalancing_engine.rebalance_clusters(clusters, vehicles)

        # Step 4: Route optimization
        logger.info("\n[Step 4/5] Atomic Route Optimization")
        routes = self._optimize_routes(clusters, vehicles)

        # Step 5: Aggregation
        logger.info("\n[Step 5/5] Aggregation and Metrics")
        solution = self._aggregate_solution(routes, stops, start_time)

        # Log final metrics
        self._log_solution_metrics(solution)

        logger.info("=" * 60)
        logger.info("VRP Optimization Complete")
        logger.info("=" * 60)

        return solution

    def _solve_multi_warehouse(self, env, stops: List[Stop], vehicles: List[Vehicle],
                               start_time: float) -> Solution:
        """
        Solve VRP for multi-warehouse scenario with inventory-aware allocation.

        Args:
            env: LogisticsEnvironment instance
            stops: List of stops
            vehicles: List of vehicles
            start_time: Optimization start time

        Returns:
            Solution object
        """
        # Step 1.5: Allocate orders to warehouses based on inventory
        logger.info("\n[Step 1.5/5] Inventory-Aware Order Allocation")
        order_allocations = self.ingestion.allocate_orders_to_warehouses(env)

        # Group stops by warehouse
        warehouse_stops = self.ingestion.group_stops_by_warehouse(
            stops, vehicles, env, order_allocations
        )

        # Group vehicles by warehouse
        warehouse_vehicles = {}
        for vehicle in vehicles:
            wh_id = vehicle.home_warehouse_id
            if wh_id not in warehouse_vehicles:
                warehouse_vehicles[wh_id] = []
            warehouse_vehicles[wh_id].append(vehicle)

        # Solve each warehouse subproblem independently
        all_routes = []
        all_unassigned = []

        for warehouse_id in warehouse_stops.keys():
            wh_stops = warehouse_stops.get(warehouse_id, [])
            wh_vehicles = warehouse_vehicles.get(warehouse_id, [])

            if not wh_stops or not wh_vehicles:
                logger.warning(f"Warehouse {warehouse_id} has no stops or vehicles, skipping")
                continue

            logger.info(f"\n--- Solving warehouse {warehouse_id}: {len(wh_stops)} stops, {len(wh_vehicles)} vehicles ---")

            # Get depot for this warehouse
            depot_node_id = wh_vehicles[0].home_node_id

            # Step 2: Clustering for this warehouse
            logger.info(f"[Warehouse {warehouse_id}] Clustering")
            clusters = self.clustering_engine.create_clusters(wh_stops, wh_vehicles, depot_node_id)

            # Step 2.5: Split oversized clusters
            logger.info(f"[Warehouse {warehouse_id}] Cluster Splitting")
            clusters = self.clustering_engine.split_oversized_clusters(clusters, wh_vehicles)

            # Step 3: Rebalancing
            logger.info(f"[Warehouse {warehouse_id}] Rebalancing")
            clusters = self.rebalancing_engine.rebalance_clusters(clusters, wh_vehicles)

            # Step 4: Route optimization
            logger.info(f"[Warehouse {warehouse_id}] Route Optimization")
            routes = self._optimize_routes(clusters, wh_vehicles)

            all_routes.extend(routes)

            # Track unassigned stops for this warehouse
            assigned_stop_ids = set()
            for route in routes:
                for stop in route.stops:
                    assigned_stop_ids.add(stop.stop_id)

            unassigned = [s for s in wh_stops if s.stop_id not in assigned_stop_ids]
            all_unassigned.extend(unassigned)

        # Step 5: Aggregation
        logger.info("\n[Step 5/5] Aggregation and Metrics")

        # Calculate totals
        total_distance = sum(r.total_distance for r in all_routes)
        total_cost = sum(r.vehicle.fixed_cost + r.total_distance * r.vehicle.cost_per_km
                        for r in all_routes)

        computation_time = time.time() - start_time

        solution = Solution(
            routes=all_routes,
            unassigned_stops=all_unassigned,
            total_distance=total_distance,
            total_cost=total_cost,
            computation_time=computation_time,
        )

        # Log final metrics
        self._log_solution_metrics(solution)

        logger.info("=" * 60)
        logger.info("Multi-Warehouse VRP Optimization Complete")
        logger.info("=" * 60)

        return solution
    
    def _optimize_routes(self, clusters: List[Cluster], vehicles: List[Vehicle]) -> List[Route]:
        """
        Optimize routes for all clusters.

        Args:
            clusters: List of clusters
            vehicles: Available vehicles

        Returns:
            List of optimized routes
        """
        if not clusters:
            return []

        # Assign vehicles to clusters
        self._assign_vehicles_to_clusters(clusters, vehicles)

        # Optimize each cluster
        if self.config.parallel_enabled and len(clusters) > 1:
            routes = self._optimize_routes_parallel(clusters, vehicles)
        else:
            routes = self._optimize_routes_sequential(clusters, vehicles)

        # Filter out None routes
        routes = [r for r in routes if r is not None]

        logger.info(f"Created {len(routes)} routes from {len(clusters)} clusters")

        return routes
    
    def _assign_vehicles_to_clusters(self, clusters: List[Cluster], vehicles: List[Vehicle]):
        """
        Assign vehicles to clusters based on capacity requirements.

        Args:
            clusters: List of clusters
            vehicles: Available vehicles
        """
        # Sort clusters by total volume (descending)
        sorted_clusters = sorted(clusters, key=lambda c: c.total_volume, reverse=True)

        # Sort vehicles by capacity (descending)
        sorted_vehicles = sorted(vehicles, key=lambda v: v.capacity_volume, reverse=True)

        # Greedy assignment - only assign if we have enough vehicles
        # Do NOT reuse vehicles - each vehicle can only be assigned to one cluster
        for i, cluster in enumerate(sorted_clusters):
            if i < len(sorted_vehicles):
                cluster.assigned_vehicle = sorted_vehicles[i]
            else:
                # No more vehicles available - this cluster will fail and be handled in retry logic
                logger.warning(f"No vehicle available for cluster {cluster.cluster_id} - will be handled in retry logic")
                cluster.assigned_vehicle = None
        
        logger.debug(f"Assigned {len(vehicles)} vehicles to {len(clusters)} clusters")
    
    def _optimize_routes_sequential(self, clusters: List[Cluster], vehicles: List[Vehicle]) -> List[Route]:
        """
        Optimize routes sequentially with retry logic for capacity violations.

        Args:
            clusters: List of clusters
            vehicles: List of available vehicles

        Returns:
            List of routes
        """
        routes = []
        failed_clusters = []
        used_vehicles = set()

        for i, cluster in enumerate(clusters):
            if self.config.verbose:
                logger.info(f"Optimizing cluster {i+1}/{len(clusters)}")

            # Skip clusters without assigned vehicles
            if cluster.assigned_vehicle is None:
                logger.warning(f"Cluster {cluster.cluster_id} has no assigned vehicle - will retry with splitting")
                failed_clusters.append(cluster)
                continue

            route = self.route_optimizer.optimize_cluster(cluster, cluster.assigned_vehicle)
            if route:
                routes.append(route)
                used_vehicles.add(cluster.assigned_vehicle.vehicle_id)
            else:
                # Cluster failed optimization (likely capacity violation)
                logger.warning(f"Cluster {cluster.cluster_id} failed optimization - will retry with splitting")
                failed_clusters.append(cluster)

        # Retry failed clusters by splitting them further
        if failed_clusters:
            logger.info(f"Retrying {len(failed_clusters)} failed clusters with additional splitting")

            # Get available vehicles (unused ones only - don't reuse)
            available_vehicles = [v for v in vehicles if v.vehicle_id not in used_vehicles]

            if not available_vehicles:
                logger.warning(f"No available vehicles for {len(failed_clusters)} failed clusters - skipping")
                return routes

            # Sort by capacity (largest first)
            available_vehicles.sort(key=lambda v: v.capacity_volume, reverse=True)
            vehicle_idx = 0

            for cluster in failed_clusters:
                # Check if we have vehicles left
                if vehicle_idx >= len(available_vehicles):
                    logger.warning(f"Ran out of vehicles - skipping cluster {cluster.cluster_id} with {len(cluster.stops)} stops")
                    continue

                # Split the failed cluster into smaller pieces
                # Use the cluster's assigned vehicle if it has one, otherwise use the largest available vehicle
                split_vehicle = cluster.assigned_vehicle if cluster.assigned_vehicle else available_vehicles[0]
                sub_clusters = self._split_cluster_recursive_simple(cluster, split_vehicle)

                logger.info(f"Split failed cluster {cluster.cluster_id} into {len(sub_clusters)} sub-clusters")

                # Try to optimize each sub-cluster with a different vehicle
                for sub_cluster in sub_clusters:
                    # Check if we have vehicles left
                    if vehicle_idx >= len(available_vehicles):
                        logger.warning(f"Ran out of vehicles - skipping sub-cluster with {len(sub_cluster.stops)} stops")
                        break

                    # Assign a different vehicle to each sub-cluster
                    assigned_vehicle = available_vehicles[vehicle_idx]

                    sub_cluster.assigned_vehicle = assigned_vehicle
                    route = self.route_optimizer.optimize_cluster(sub_cluster, assigned_vehicle)
                    if route:
                        logger.debug(f"Sub-cluster optimized successfully with vehicle {assigned_vehicle.vehicle_id}")
                        routes.append(route)
                        used_vehicles.add(assigned_vehicle.vehicle_id)
                        vehicle_idx += 1  # Only increment if successful
                    else:
                        logger.warning(f"Sub-cluster still failed with vehicle {assigned_vehicle.vehicle_id} - skipping {len(sub_cluster.stops)} stops")
                        vehicle_idx += 1  # Still increment to avoid reusing this vehicle

        return routes

    def _split_cluster_recursive_simple(self, cluster: Cluster, vehicle: Vehicle) -> List[Cluster]:
        """
        Simple recursive cluster splitting for failed optimizations.

        Args:
            cluster: Cluster to split
            vehicle: Vehicle assigned to cluster

        Returns:
            List of smaller clusters
        """
        # If cluster fits, return as is
        if vehicle.can_fit(cluster.total_weight, cluster.total_volume):
            return [cluster]

        # If single stop, can't split further
        if len(cluster.stops) == 1:
            return [cluster]

        # Split in half by angle
        center_lat, center_lon = cluster.centroid
        angles = []

        for stop in cluster.stops:
            dx = stop.lon - center_lon
            dy = stop.lat - center_lat
            angle = np.arctan2(dy, dx)
            angles.append((angle, stop))

        angles.sort(key=lambda x: x[0])
        mid = len(angles) // 2

        stops_1 = [s for _, s in angles[:mid]]
        stops_2 = [s for _, s in angles[mid:]]

        result = []
        for stops in [stops_1, stops_2]:
            if not stops:
                continue
            coords = np.array([s.coords for s in stops])
            centroid = tuple(np.mean(coords, axis=0))
            sub_cluster = Cluster(
                cluster_id=cluster.cluster_id,
                stops=stops,
                centroid=centroid,
                depot_node_id=cluster.depot_node_id,
            )
            # Recursively split if still too large
            result.extend(self._split_cluster_recursive_simple(sub_cluster, vehicle))

        return result
    
    def _optimize_routes_parallel(self, clusters: List[Cluster], vehicles: List[Vehicle]) -> List[Route]:
        """
        Optimize routes in parallel using multiprocessing.

        Args:
            clusters: List of clusters
            vehicles: List of available vehicles

        Returns:
            List of routes
        """
        num_workers = self.config.num_workers or cpu_count()
        logger.info(f"Using {num_workers} parallel workers")

        # Create tasks - skip clusters without assigned vehicles
        tasks = []
        failed_clusters = []
        for cluster in clusters:
            if cluster.assigned_vehicle is None:
                logger.warning(f"Cluster {cluster.cluster_id} has no assigned vehicle - will retry with splitting")
                failed_clusters.append(cluster)
            else:
                tasks.append((cluster, cluster.assigned_vehicle))

        # Process in parallel
        successful_routes = []
        used_vehicles = set()

        if tasks:
            with Pool(processes=num_workers) as pool:
                routes = pool.starmap(self._optimize_cluster_worker, tasks)

            # Handle failed clusters (None routes) by splitting and retrying
            for (cluster, _), route in zip(tasks, routes):
                if route:
                    successful_routes.append(route)
                    used_vehicles.add(cluster.assigned_vehicle.vehicle_id)
                else:
                    logger.warning(f"Cluster {cluster.cluster_id} failed optimization - will retry with splitting")
                    failed_clusters.append(cluster)

        # Retry failed clusters by splitting them further
        if failed_clusters:
            logger.info(f"Retrying {len(failed_clusters)} failed clusters with additional splitting")

            # Get available vehicles (unused ones only - don't reuse)
            available_vehicles = [v for v in vehicles if v.vehicle_id not in used_vehicles]

            if not available_vehicles:
                logger.warning(f"No available vehicles for {len(failed_clusters)} failed clusters - skipping")
                return successful_routes

            # Sort by capacity (largest first)
            available_vehicles.sort(key=lambda v: v.capacity_volume, reverse=True)
            vehicle_idx = 0

            for cluster in failed_clusters:
                # Check if we have vehicles left
                if vehicle_idx >= len(available_vehicles):
                    logger.warning(f"Ran out of vehicles - skipping cluster {cluster.cluster_id} with {len(cluster.stops)} stops")
                    continue

                # Split the failed cluster into smaller pieces
                # Use the cluster's assigned vehicle if it has one, otherwise use the largest available vehicle
                split_vehicle = cluster.assigned_vehicle if cluster.assigned_vehicle else available_vehicles[0]
                sub_clusters = self._split_cluster_recursive_simple(cluster, split_vehicle)

                logger.info(f"Split failed cluster {cluster.cluster_id} into {len(sub_clusters)} sub-clusters")

                # Try to optimize each sub-cluster with a different vehicle
                for sub_cluster in sub_clusters:
                    # Check if we have vehicles left
                    if vehicle_idx >= len(available_vehicles):
                        logger.warning(f"Ran out of vehicles - skipping sub-cluster with {len(sub_cluster.stops)} stops")
                        break

                    # Assign a different vehicle to each sub-cluster
                    assigned_vehicle = available_vehicles[vehicle_idx]

                    sub_cluster.assigned_vehicle = assigned_vehicle
                    route = self.route_optimizer.optimize_cluster(sub_cluster, assigned_vehicle)
                    if route:
                        logger.debug(f"Sub-cluster optimized successfully with vehicle {assigned_vehicle.vehicle_id}")
                        successful_routes.append(route)
                        used_vehicles.add(assigned_vehicle.vehicle_id)
                        vehicle_idx += 1  # Only increment if successful
                    else:
                        logger.warning(f"Sub-cluster still failed with vehicle {assigned_vehicle.vehicle_id} - skipping {len(sub_cluster.stops)} stops")
                        vehicle_idx += 1  # Still increment to avoid reusing this vehicle

        return successful_routes
    
    def _optimize_cluster_worker(self, cluster: Cluster, vehicle: Vehicle) -> Optional[Route]:
        """
        Worker function for parallel route optimization.
        
        Args:
            cluster: Cluster to optimize
            vehicle: Vehicle to use
            
        Returns:
            Optimized route or None
        """
        return self.route_optimizer.optimize_cluster(cluster, vehicle)
    
    def _aggregate_solution(self, routes: List[Route], all_stops: List[Stop],
                           start_time: float) -> Solution:
        """
        Aggregate routes into final solution with metrics.
        
        Args:
            routes: List of optimized routes
            all_stops: All original stops
            start_time: Optimization start time
            
        Returns:
            Complete solution
        """
        # Find unassigned stops
        assigned_stop_ids = set()
        for route in routes:
            for stop in route.stops:
                assigned_stop_ids.add(stop.stop_id)
        
        unassigned_stops = [s for s in all_stops if s.stop_id not in assigned_stop_ids]
        
        # Calculate totals
        total_distance = sum(r.total_distance for r in routes)
        total_cost = sum(r.vehicle.fixed_cost + r.total_distance * r.vehicle.cost_per_km 
                        for r in routes)
        
        computation_time = time.time() - start_time
        
        solution = Solution(
            routes=routes,
            unassigned_stops=unassigned_stops,
            total_distance=total_distance,
            total_cost=total_cost,
            computation_time=computation_time,
        )
        
        return solution
    
    def _log_solution_metrics(self, solution: Solution):
        """Log solution metrics."""
        metrics = solution.get_metrics()
        
        logger.info("\n" + "=" * 60)
        logger.info("SOLUTION METRICS")
        logger.info("=" * 60)
        logger.info(f"Routes created:        {metrics['num_routes']}")
        logger.info(f"Vehicles used:         {metrics['num_vehicles_used']}")
        logger.info(f"Stops served:          {metrics['total_stops_served']}")
        logger.info(f"Unassigned stops:      {metrics['unassigned_stops']}")
        logger.info(f"Total distance:        {metrics['total_distance_km']:.2f} km")
        logger.info(f"Total cost:            ${metrics['total_cost']:.2f}")
        logger.info(f"Avg utilization:       {metrics['avg_utilization']*100:.1f}%")
        logger.info(f"Avg stops/route:       {metrics['avg_stops_per_route']:.1f}")
        logger.info(f"Computation time:      {metrics['computation_time_sec']:.2f} sec")
        logger.info("=" * 60)
        
        # Cache stats
        cache_stats = self.distance_provider.get_cache_stats()
        logger.info(f"\nCache hit rate:        {cache_stats['hit_rate']*100:.1f}%")
        logger.info(f"Total distance queries: {cache_stats['total_queries']}")

