"""
Data ingestion and preprocessing

Loads data from LogisticsEnvironment and converts to VRP optimizer format.
Handles validation, batching, and initial preprocessing.
"""

import logging
import math
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import numpy as np

from .models import Stop, Package, Vehicle
from .config import OptimizerConfig

logger = logging.getLogger(__name__)


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate haversine distance between two geographic coordinates.

    Args:
        lat1, lon1: First point coordinates
        lat2, lon2: Second point coordinates

    Returns:
        Distance in kilometers
    """
    R = 6371.0  # Earth radius in km

    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)

    cos_angle = (math.sin(lat1_rad) * math.sin(lat2_rad) +
                 math.cos(lat1_rad) * math.cos(lat2_rad) * math.cos(lon1_rad - lon2_rad))
    cos_angle = max(-1.0, min(1.0, cos_angle))

    return math.acos(cos_angle) * R


class DataIngestion:
    """
    Handles loading and preprocessing data from LogisticsEnvironment.
    """
    
    def __init__(self, config: OptimizerConfig):
        """
        Initialize data ingestion.
        
        Args:
            config: Optimizer configuration
        """
        self.config = config
    
    def load_from_environment(self, env) -> Tuple[List[Stop], List[Vehicle], Dict]:
        """
        Load all data from LogisticsEnvironment.
        
        Args:
            env: LogisticsEnvironment instance
            
        Returns:
            Tuple of (stops, vehicles, metadata)
        """
        logger.info("Loading data from LogisticsEnvironment...")
        
        # Load stops from orders
        stops = self._load_stops(env)
        logger.info(f"Loaded {len(stops)} stops")
        
        # Load vehicles
        vehicles = self._load_vehicles(env)
        logger.info(f"Loaded {len(vehicles)} vehicles")
        
        # Collect metadata
        metadata = {
            'num_warehouses': len(env.warehouses),
            'num_orders': len(env.orders),
            'num_skus': len(env.skus),
            'num_nodes': len(env.nodes),
            'num_vehicles': len(vehicles),
            'num_stops': len(stops),
        }
        
        # Validate data
        self._validate_data(stops, vehicles)
        
        return stops, vehicles, metadata
    
    def _load_stops(self, env) -> List[Stop]:
        """
        Load stops from environment orders.
        
        Args:
            env: LogisticsEnvironment instance
            
        Returns:
            List of Stop objects
        """
        stops = []
        
        for order_id in env.get_all_order_ids():
            order = env.orders[order_id]
            
            # Get destination node
            dest_node = env.nodes[order.destination.id]
            
            # Convert requested items to packages
            packages = []
            for sku_id, quantity in order.requested_items.items():
                sku = env.skus[sku_id]
                package = Package(
                    sku_id=sku_id,
                    quantity=quantity,
                    weight=sku.weight,
                    volume=sku.volume,
                )
                packages.append(package)
            
            # Create stop
            stop = Stop(
                stop_id=order_id,
                node_id=dest_node.id,
                lat=dest_node.lat,
                lon=dest_node.lon,
                packages=packages,
                time_window_start=None,  # Not used in current problem
                time_window_end=None,
                service_time=0.0,
            )
            stops.append(stop)
        
        return stops
    
    def _load_vehicles(self, env) -> List[Vehicle]:
        """
        Load vehicles from environment.
        Only loads vehicles from warehouses that have inventory.

        Args:
            env: LogisticsEnvironment instance

        Returns:
            List of Vehicle objects
        """
        vehicles = []

        # Identify warehouses with inventory
        warehouses_with_inventory = set()
        for wh_id, warehouse in env.warehouses.items():
            if warehouse.inventory and any(qty > 0 for qty in warehouse.inventory.values()):
                warehouses_with_inventory.add(wh_id)

        for vehicle_obj in env.get_all_vehicles():
            # Skip vehicles from warehouses with no inventory
            if vehicle_obj.home_warehouse_id not in warehouses_with_inventory:
                logger.debug(f"Skipping vehicle {vehicle_obj.id} from warehouse {vehicle_obj.home_warehouse_id} (no inventory)")
                continue

            # Get home warehouse node
            warehouse = env.get_warehouse_by_id(vehicle_obj.home_warehouse_id)
            home_node = env.nodes[warehouse.location.id]

            vehicle = Vehicle(
                vehicle_id=vehicle_obj.id,
                vehicle_type=vehicle_obj.type,
                home_warehouse_id=vehicle_obj.home_warehouse_id,
                home_node_id=home_node.id,
                capacity_weight=vehicle_obj.capacity_weight,
                capacity_volume=vehicle_obj.capacity_volume,
                max_distance=vehicle_obj.max_distance,
                cost_per_km=vehicle_obj.cost_per_km,
                fixed_cost=vehicle_obj.fixed_cost,
            )
            vehicles.append(vehicle)

        return vehicles
    
    def _validate_data(self, stops: List[Stop], vehicles: List[Vehicle]):
        """
        Validate loaded data.
        
        Args:
            stops: List of stops
            vehicles: List of vehicles
            
        Raises:
            ValueError: If data is invalid
        """
        if not stops:
            raise ValueError("No stops loaded")
        
        if not vehicles:
            raise ValueError("No vehicles loaded")
        
        # Check for duplicate stop IDs
        stop_ids = [s.stop_id for s in stops]
        if len(stop_ids) != len(set(stop_ids)):
            raise ValueError("Duplicate stop IDs found")
        
        # Check for duplicate vehicle IDs
        vehicle_ids = [v.vehicle_id for v in vehicles]
        if len(vehicle_ids) != len(set(vehicle_ids)):
            raise ValueError("Duplicate vehicle IDs found")
        
        # Validate coordinates
        for stop in stops:
            if not (-90 <= stop.lat <= 90):
                raise ValueError(f"Invalid latitude for stop {stop.stop_id}: {stop.lat}")
            if not (-180 <= stop.lon <= 180):
                raise ValueError(f"Invalid longitude for stop {stop.stop_id}: {stop.lon}")
        
        # Validate vehicle capacities
        for vehicle in vehicles:
            if vehicle.capacity_weight <= 0:
                raise ValueError(f"Invalid weight capacity for vehicle {vehicle.vehicle_id}")
            if vehicle.capacity_volume <= 0:
                raise ValueError(f"Invalid volume capacity for vehicle {vehicle.vehicle_id}")
        
        logger.info("Data validation passed")
    
    def batch_stops(self, stops: List[Stop], batch_size: int = None) -> List[List[Stop]]:
        """
        Split stops into batches for memory-efficient processing.
        
        Args:
            stops: List of all stops
            batch_size: Maximum stops per batch (None = use config)
            
        Returns:
            List of stop batches
        """
        if batch_size is None:
            batch_size = self.config.batch_size
        
        if len(stops) <= batch_size:
            return [stops]
        
        batches = []
        for i in range(0, len(stops), batch_size):
            batch = stops[i:i + batch_size]
            batches.append(batch)
        
        logger.info(f"Split {len(stops)} stops into {len(batches)} batches")
        return batches
    
    def allocate_orders_to_warehouses(self, env) -> Dict[str, str]:
        """
        Allocate each order to the most suitable warehouse based on inventory and distance.

        Prioritizes warehouses that:
        1. Have all required SKUs in stock
        2. Are closest to the order destination
        3. Have balanced inventory levels

        Args:
            env: LogisticsEnvironment instance

        Returns:
            Dict mapping order_id to warehouse_id
        """
        order_allocations = {}

        for order_id, order in env.orders.items():
            best_warehouse = None
            best_score = float('inf')

            order_node = env.nodes[order.destination.id]

            for warehouse_id, warehouse in env.warehouses.items():
                # Check if warehouse has all required SKUs
                has_all_skus = True
                for sku_id, quantity in order.requested_items.items():
                    if warehouse.inventory.get(sku_id, 0) < quantity:
                        has_all_skus = False
                        break

                if not has_all_skus:
                    continue

                # Calculate distance to warehouse
                warehouse_node = env.nodes[warehouse.location.id]
                distance = haversine_distance(
                    warehouse_node.lat, warehouse_node.lon,
                    order_node.lat, order_node.lon
                )

                # Calculate inventory balance penalty
                # Penalize warehouses with low inventory to encourage balanced usage
                inventory_penalty = 0.0
                for sku_id, quantity in order.requested_items.items():
                    stock = warehouse.inventory.get(sku_id, 0)
                    if stock < quantity * 2:  # Low stock warning
                        inventory_penalty += 5.0

                # Combined score: distance + inventory penalty
                score = distance + inventory_penalty

                if score < best_score:
                    best_score = score
                    best_warehouse = warehouse_id

            # If no warehouse has all SKUs, try to find one with most SKUs
            if best_warehouse is None:
                logger.warning(f"No warehouse has all SKUs for order {order_id}, finding best partial match")

                for warehouse_id, warehouse in env.warehouses.items():
                    # Count how many SKUs are available
                    available_skus = sum(
                        1 for sku_id in order.requested_items.keys()
                        if warehouse.inventory.get(sku_id, 0) > 0
                    )

                    if available_skus > 0:
                        warehouse_node = env.nodes[warehouse.location.id]
                        distance = haversine_distance(
                            warehouse_node.lat, warehouse_node.lon,
                            order_node.lat, order_node.lon
                        )

                        # Score based on SKU coverage and distance
                        score = distance - (available_skus * 10.0)

                        if score < best_score:
                            best_score = score
                            best_warehouse = warehouse_id

            if best_warehouse:
                order_allocations[order_id] = best_warehouse
            else:
                # Fallback: assign to first warehouse with vehicles
                for warehouse_id, warehouse in env.warehouses.items():
                    if warehouse.vehicles:
                        order_allocations[order_id] = warehouse_id
                        logger.warning(f"Fallback allocation for order {order_id} to warehouse {warehouse_id}")
                        break

        # Log allocation statistics
        warehouse_counts = defaultdict(int)
        for warehouse_id in order_allocations.values():
            warehouse_counts[warehouse_id] += 1

        logger.info(f"Order allocation complete: {len(order_allocations)} orders allocated")
        for warehouse_id, count in warehouse_counts.items():
            logger.info(f"  Warehouse {warehouse_id}: {count} orders")

        return order_allocations

    def group_stops_by_warehouse(self, stops: List[Stop], vehicles: List[Vehicle],
                                 env=None, order_allocations: Optional[Dict[str, str]] = None) -> Dict[str, List[Stop]]:
        """
        Group stops by warehouse using inventory-aware allocation.

        Args:
            stops: List of stops
            vehicles: List of vehicles
            env: LogisticsEnvironment instance (optional, for allocation)
            order_allocations: Pre-computed order-to-warehouse mapping (optional)

        Returns:
            Dict mapping warehouse_id to list of stops
        """
        # If we have pre-computed allocations, use them
        if order_allocations:
            warehouse_stops = defaultdict(list)
            for stop in stops:
                warehouse_id = order_allocations.get(stop.stop_id)
                if warehouse_id:
                    warehouse_stops[warehouse_id].append(stop)

            logger.info(f"Grouped {len(stops)} stops into {len(warehouse_stops)} warehouses using pre-allocation")
            return dict(warehouse_stops)

        # Fallback to simple grouping
        warehouse_ids = list(set(v.home_warehouse_id for v in vehicles))

        if len(warehouse_ids) == 1:
            return {warehouse_ids[0]: stops}

        # Multi-warehouse: assign to nearest (simplified)
        logger.warning("Multi-warehouse support is simplified - assigning all stops to first warehouse")
        return {warehouse_ids[0]: stops}

