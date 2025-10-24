import functools
import heapq
import math
from collections import defaultdict, deque
from typing import Dict, Tuple, List, Optional


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate haversine distance between two geographic coordinates.

    Optimized version using the haversine formula directly.

    Args:
        lat1, lon1: First point coordinates
        lat2, lon2: Second point coordinates

    Returns:
        Distance in kilometers
    """
    R = 6371.0  # Earth radius in km

    # Convert to radians
    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)

    # Haversine formula
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    a = math.sin(dlat / 2) ** 2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2) ** 2
    c = 2 * math.asin(math.sqrt(max(0.0, min(1.0, a))))  # Clamp to avoid numerical errors

    return R * c


@functools.lru_cache(maxsize=10000)
def cached_haversine_distance(node1_id: int, lat1: float, lon1: float,
                              node2_id: int, lat2: float, lon2: float) -> float:
    """Cached version of haversine distance."""
    return haversine_distance(lat1, lon1, lat2, lon2)


def dijkstra_shortest_path(env, adjacency_list: Dict, start_node: int,
                           end_node: int) -> Optional[List[int]]:
    """Find shortest path using Dijkstra's algorithm.

    Args:
        env: LogisticsEnvironment instance
        adjacency_list: Graph adjacency list
        start_node: Starting node ID
        end_node: Target node ID

    Returns:
        List of node IDs or None if no path exists
    """
    if start_node == end_node:
        return [start_node]

    if start_node not in adjacency_list:
        return None

    pq = [(0, start_node)]
    distances = {start_node: 0}
    previous = {start_node: None}
    visited = set()

    while pq:
        current_distance, current_node = heapq.heappop(pq)

        if current_node in visited:
            continue

        visited.add(current_node)

        if current_node == end_node:
            path = []
            node = end_node
            while node is not None:
                path.append(node)
                node = previous[node]
            return list(reversed(path))

        for neighbor in adjacency_list.get(current_node, []):
            if neighbor in visited:
                continue

            edge_distance = env.get_distance(current_node, neighbor)
            if edge_distance is None:
                continue

            new_distance = current_distance + edge_distance

            if neighbor not in distances or new_distance < distances[neighbor]:
                distances[neighbor] = new_distance
                previous[neighbor] = current_node
                heapq.heappush(pq, (new_distance, neighbor))

    return None


def bfs_shortest_path(start_node: int, end_node: int,
                      adjacency_list: Dict[int, List[int]]) -> Optional[List[int]]:
    """Find shortest path using BFS (unweighted).

    Args:
        start_node: Starting node ID
        end_node: Target node ID
        adjacency_list: Graph adjacency list

    Returns:
        List of node IDs or None if no path exists
    """
    if start_node == end_node:
        return [start_node]

    queue = deque([start_node])
    visited = {start_node}
    parent_map = {start_node: None}

    while queue:
        current_node = queue.popleft()

        if current_node == end_node:
            break

        for neighbor in adjacency_list.get(current_node, []):
            if neighbor not in visited:
                visited.add(neighbor)
                parent_map[neighbor] = current_node
                queue.append(neighbor)

    if end_node not in parent_map:
        return None

    path = []
    current = end_node
    while current is not None:
        path.append(current)
        current = parent_map.get(current)

    return path[::-1]


# Cache for order weight/volume calculations
_order_weight_volume_cache = {}


def calculate_order_weight_volume(env, order_id: str) -> Tuple[float, float]:
    """Calculate total weight and volume for an order with caching.

    Args:
        env: LogisticsEnvironment instance
        order_id: Order ID

    Returns:
        Tuple of (total_weight, total_volume)
    """
    # Check cache first
    if order_id in _order_weight_volume_cache:
        return _order_weight_volume_cache[order_id]

    order = env.orders[order_id]
    total_weight = 0.0
    total_volume = 0.0

    for sku_id, quantity in order.requested_items.items():
        sku = env.skus[sku_id]
        total_weight += sku.weight * quantity
        total_volume += sku.volume * quantity

    result = (total_weight, total_volume)
    _order_weight_volume_cache[order_id] = result
    return result


def inventory_aware_sourcing(env, cluster_requirements: Dict[str, int],
                             warehouse_id: str, seed_customer_node_id: int,
                             local_inventory: Dict[str, Dict[str, int]],
                             distance_cache: Dict) -> Tuple[bool, Dict[str, List[Dict]], List[Dict]]:
    """Smart inventory-aware sourcing from solver 21.

    This function sources SKUs from warehouses considering:
    1. Distance from home warehouse to source warehouse to customer
    2. Inventory levels (penalizes taking from low-stock warehouses)

    Args:
        env: LogisticsEnvironment instance
        cluster_requirements: Dict mapping sku_id to total quantity needed
        warehouse_id: Home warehouse ID
        seed_customer_node_id: Representative customer node for distance calculation
        local_inventory: Current inventory state (will be modified)
        distance_cache: Cache for distance calculations

    Returns:
        Tuple of (is_fulfillable, pickup_ops_by_wh_id, inventory_changes)
    """
    home_warehouse_node_id = env.warehouses[warehouse_id].location.id
    pickup_ops_by_wh_id = defaultdict(list)
    inventory_changes = []
    is_fulfillable = True

    def get_cached_distance(start_node, end_node):
        """Get distance from cache or calculate."""
        if start_node == end_node:
            return 0.0
        if (start_node, end_node) in distance_cache:
            return distance_cache[(start_node, end_node)]

        # Use haversine for estimation
        start_obj = env.nodes[start_node]
        end_obj = env.nodes[end_node]
        dist = haversine_distance(start_obj.lat, start_obj.lon,
                                  end_obj.lat, end_obj.lon)
        distance_cache[(start_node, end_node)] = dist
        return dist

    for sku_id, needed_qty in cluster_requirements.items():
        # Find warehouses with this SKU
        candidate_whs = [wh_id for wh_id, inv in local_inventory.items()
                         if inv.get(sku_id, 0) > 0]

        if not candidate_whs:
            is_fulfillable = False
            break

        # Sourcing cost function from solver 21
        def sourcing_cost(wh_id, sku_id_to_source):
            wh_node = env.warehouses[wh_id].location.id
            # Distance: home -> warehouse -> customer
            distance = (get_cached_distance(home_warehouse_node_id, wh_node) +
                        get_cached_distance(wh_node, seed_customer_node_id))
            # Inventory penalty: heavily penalize low stock
            inventory = local_inventory[wh_id].get(sku_id_to_source, 0)
            penalty = 1.0 / (inventory + 0.1)
            return distance * (1 + penalty)

        # Sort warehouses by sourcing cost
        candidate_whs.sort(key=lambda wh_id: sourcing_cost(wh_id, sku_id))

        # Greedily take from best warehouses
        qty_to_find = needed_qty
        for wh_id in candidate_whs:
            available_qty = local_inventory[wh_id].get(sku_id, 0)
            take_qty = min(qty_to_find, available_qty)

            if take_qty > 0:
                pickup_ops_by_wh_id[wh_id].append({
                    'warehouse_id': wh_id,
                    'sku_id': sku_id,
                    'quantity': take_qty
                })
                inventory_changes.append({
                    'wh_id': wh_id,
                    'sku_id': sku_id,
                    'quantity': take_qty
                })
                local_inventory[wh_id][sku_id] -= take_qty
                qty_to_find -= take_qty

            if qty_to_find == 0:
                break

        if qty_to_find > 0:
            is_fulfillable = False
            break

    return is_fulfillable, dict(pickup_ops_by_wh_id), inventory_changes
