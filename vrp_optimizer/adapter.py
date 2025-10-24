"""
Adapter for LogisticsEnvironment

Converts VRP optimizer solution back to LogisticsEnvironment format.
"""

import logging
from typing import Dict, List, Optional
from collections import deque

from .models import Solution, Route

logger = logging.getLogger(__name__)


class LogisticsEnvironmentAdapter:
    """
    Adapts VRP optimizer solution to LogisticsEnvironment format.
    """
    
    def __init__(self, env):
        """
        Initialize adapter.

        Args:
            env: LogisticsEnvironment instance
        """
        self.env = env
        road_data = env.get_road_network_data()
        self.adjacency_list = road_data.get("adjacency_list", {})
    
    def convert_solution(self, solution: Solution) -> Dict:
        """
        Convert VRP solution to LogisticsEnvironment format.
        
        Args:
            solution: VRP optimizer solution
            
        Returns:
            Dict with 'routes' key containing list of route dicts
        """
        logger.info("Converting VRP solution to LogisticsEnvironment format...")
        
        env_routes = []
        
        for route in solution.routes:
            env_route = self._convert_route(route)
            if env_route:
                env_routes.append(env_route)
        
        logger.info(f"Converted {len(env_routes)} routes")
        
        return {"routes": env_routes}

    def _bfs_shortest_path(self, start_node: int, end_node: int) -> Optional[List[int]]:
        """
        Find shortest path using BFS.

        Args:
            start_node: Start node ID
            end_node: End node ID

        Returns:
            List of node IDs forming path, or None if no path exists
        """
        if start_node == end_node:
            return [start_node]

        if start_node not in self.adjacency_list:
            logger.warning(f"Start node {start_node} not in road network")
            return None

        queue = deque([start_node])
        visited = {start_node}
        parent_map = {start_node: None}

        while queue:
            current_node = queue.popleft()

            if current_node == end_node:
                # Reconstruct path
                path = []
                node = end_node
                while node is not None:
                    path.append(node)
                    node = parent_map.get(node)
                return list(reversed(path))

            for neighbor in self.adjacency_list.get(current_node, []):
                if neighbor not in visited:
                    visited.add(neighbor)
                    parent_map[neighbor] = current_node
                    queue.append(neighbor)

        return None

    def _convert_route(self, route: Route) -> Dict:
        """
        Convert a single route to environment format.

        Args:
            route: VRP Route object

        Returns:
            Route dict in LogisticsEnvironment format
        """
        # Build route steps
        steps = []

        # Start at depot (warehouse)
        warehouse = self.env.get_warehouse_by_id(route.vehicle.home_warehouse_id)
        depot_node_id = warehouse.location.id

        # Collect all packages for pickup and check inventory
        all_pickups = []
        required_inventory = {}  # sku_id -> total quantity needed

        for stop in route.stops:
            for package in stop.packages:
                all_pickups.append({
                    "warehouse_id": route.vehicle.home_warehouse_id,
                    "sku_id": package.sku_id,
                    "quantity": package.quantity,
                    "order_id": stop.stop_id
                })
                # Track total quantity needed per SKU
                required_inventory[package.sku_id] = required_inventory.get(package.sku_id, 0) + package.quantity

        # Check if warehouse has sufficient inventory for all SKUs
        for sku_id, required_qty in required_inventory.items():
            available_qty = warehouse.inventory.get(sku_id, 0)
            if available_qty < required_qty:
                logger.warning(
                    f"Insufficient inventory at warehouse {warehouse.id} for SKU {sku_id}: "
                    f"required {required_qty}, available {available_qty}, skipping route"
                )
                return None

        # First step: pickup at depot
        steps.append({
            "node_id": depot_node_id,
            "pickups": all_pickups,
            "deliveries": [],
            "unloads": []
        })

        # Delivery steps - need to find paths between consecutive nodes
        for stop in route.stops:
            deliveries = []
            for package in stop.packages:
                deliveries.append({
                    "order_id": stop.stop_id,
                    "sku_id": package.sku_id,
                    "quantity": package.quantity
                })

            # Find path from previous node to this delivery
            prev_node = steps[-1]["node_id"]
            delivery_node = stop.node_id

            if prev_node != delivery_node:
                path = self._bfs_shortest_path(prev_node, delivery_node)

                if not path:
                    logger.warning(f"No path found from {prev_node} to {delivery_node}, skipping route")
                    return None

                # Add intermediate nodes
                for node_id in path[1:]:
                    if node_id == delivery_node:
                        # Delivery node - add deliveries
                        steps.append({
                            "node_id": node_id,
                            "pickups": [],
                            "deliveries": deliveries,
                            "unloads": []
                        })
                    else:
                        # Intermediate node - just pass through
                        steps.append({
                            "node_id": node_id,
                            "pickups": [],
                            "deliveries": [],
                            "unloads": []
                        })
            else:
                # Already at delivery location
                steps.append({
                    "node_id": delivery_node,
                    "pickups": [],
                    "deliveries": deliveries,
                    "unloads": []
                })

        # Return to depot
        last_node = steps[-1]["node_id"]
        if last_node != depot_node_id:
            path = self._bfs_shortest_path(last_node, depot_node_id)

            if not path:
                logger.warning(f"No path found from {last_node} to {depot_node_id}, skipping route")
                return None

            # Add intermediate nodes
            for node_id in path[1:]:
                steps.append({
                    "node_id": node_id,
                    "pickups": [],
                    "deliveries": [],
                    "unloads": []
                })
        else:
            # Already at depot
            steps.append({
                "node_id": depot_node_id,
                "pickups": [],
                "deliveries": [],
                "unloads": []
            })

        return {
            "vehicle_id": route.vehicle.vehicle_id,
            "steps": steps
        }


