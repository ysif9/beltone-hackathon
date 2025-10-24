from collections import deque
from typing import List, Dict, Optional, Tuple

from robin_logistics import LogisticsEnvironment


def bfs(start_node: int, end_node: int, adjacency_list: Dict[int, List[int]]) -> Optional[List[int]]:
    """Finds the shortest path between two nodes using Breadth-First Search.

    Optimized version with early termination and efficient path reconstruction.
    """
    if start_node == end_node:
        return [start_node]

    queue = deque([start_node])
    visited = {start_node}
    parent_map = {start_node: None}

    while queue:
        current_node = queue.popleft()

        # Early termination when target is found
        if current_node == end_node:
            break

        # Explore neighbors
        for neighbor in adjacency_list.get(current_node, []):
            if neighbor not in visited:
                visited.add(neighbor)
                parent_map[neighbor] = current_node
                queue.append(neighbor)

                # Early termination if we found the target
                if neighbor == end_node:
                    break

    if end_node not in parent_map:
        return None

    # Reconstruct path efficiently
    path = []
    current = end_node
    while current is not None:
        path.append(current)
        current = parent_map.get(current)
    path.reverse()

    return path


def construct_steps_from_waypoints(
        env: LogisticsEnvironment,
        tour_waypoints: List[int],
        pickups_by_node: Dict[int, List[Dict]],
        deliveries_by_node: Dict[int, List[Dict]],
        home_warehouse_node_id: int,
        adjacency_list: Dict[int, List[int]],
        last_pickup_node: Optional[int]
) -> Tuple[Optional[List[Dict]], float]:
    """
    Constructs the detailed 'steps' list from a sequence of high-level waypoints.

    This function understands the concept of a "pickup phase" and a "delivery phase".
    It will not schedule a delivery action until it has visited the designated
    `last_pickup_node` in the tour. This prevents "insufficient item" errors.
    """
    tour_sequence = [home_warehouse_node_id] + tour_waypoints + [home_warehouse_node_id]

    final_steps = []
    full_path_node_ids = []
    actions_assigned_nodes = set()

    # State flag: becomes True only after the last pickup waypoint has been reached.
    all_pickups_completed = (last_pickup_node is None)

    # Handle the very first step at the home warehouse
    start_node = tour_sequence[0]
    full_path_node_ids.append(start_node)

    p = pickups_by_node.get(start_node, [])
    # Deliveries at home warehouse are not expected, but handle defensively.
    d = deliveries_by_node.get(start_node, []) if all_pickups_completed else []

    if p or d:
        actions_assigned_nodes.add(start_node)
    final_steps.append({'node_id': start_node, 'pickups': p, 'deliveries': d, 'unloads': []})

    # Update state if home warehouse was the only/last pickup
    if not all_pickups_completed and start_node == last_pickup_node:
        all_pickups_completed = True

    for i in range(len(tour_sequence) - 1):
        start_node = tour_sequence[i]
        end_node = tour_sequence[i + 1]

        if start_node == end_node: continue

        path_segment = bfs(start_node, end_node, adjacency_list)
        if not path_segment: return None, float('inf')

        # Iterate through the path, skipping the first node (which was the end of the last segment)
        for node_id in path_segment[1:]:
            if full_path_node_ids and node_id == full_path_node_ids[-1]:
                continue

            full_path_node_ids.append(node_id)

            # Only assign actions if we haven't been to this node and performed actions before
            if node_id not in actions_assigned_nodes:
                p = pickups_by_node.get(node_id, [])
                d = deliveries_by_node.get(node_id, []) if all_pickups_completed else []

                if p or d:
                    actions_assigned_nodes.add(node_id)
                final_steps.append({'node_id': node_id, 'pickups': p, 'deliveries': d, 'unloads': []})
            else:
                # If we've already done actions here, it's just a pass-through node
                final_steps.append({'node_id': node_id, 'pickups': [], 'deliveries': [], 'unloads': []})

            # State Transition: Check if we have just completed the pickup phase
            if not all_pickups_completed and node_id == last_pickup_node:
                all_pickups_completed = True

    total_distance = env.get_route_distance(full_path_node_ids)
    return final_steps, total_distance

