#!/usr/bin/env python3
"""
THE WORKING SOLVER.

This script implements a robust clustering-based solver with:
1.  Smarter Sourcing: Chooses warehouses that are "on the way" and penalizes taking from
    low-stock warehouses to preserve inventory.
2.  Smarter Clustering: Groups nearby orders for a single vehicle.
3.  Correct Pathfinding: Uses BFS for all distance calculations.
4.  Smarter Routing: A hybrid approach using optimal permutations for small tours
    and a fast Nearest Neighbor heuristic for larger ones.
5.  Two-Phase Solving: A primary clustering phase for efficiency, followed by a
    robust "rescue phase" that uses a "Most Constrained First" heuristic to guarantee
    the highest possible fulfillment rate for remaining complex orders.
"""
from robin_logistics import LogisticsEnvironment
from typing import Dict, List, Optional, Tuple, Any
from collections import deque, defaultdict
from itertools import permutations

# --- Global Helper Functions ---

def bfs(start_node: int, end_node: int, adjacency_list: Dict[int, List[int]]) -> Optional[List[int]]:
    """Finds the shortest path between two nodes using Breadth-First Search."""
    if start_node == end_node: return [start_node]
    queue = deque([start_node])
    visited = {start_node}
    parent_map = {start_node: None}
    while queue:
        current_node = queue.popleft()
        if current_node == end_node: break
        for neighbor in adjacency_list.get(current_node, []):
            if neighbor not in visited:
                visited.add(neighbor)
                parent_map[neighbor] = current_node
                queue.append(neighbor)
    if end_node not in parent_map: return None
    path = []
    current = end_node
    while current is not None:
        path.append(current)
        current = parent_map.get(current)
    return path[::-1]

def debug_route(env, route_data):
    """
    A utility function to simulate a route's execution and print state at each step.
    This helps find exactly where an error like "insufficient items" occurs.
    """
    vehicle_id = route_data['vehicle_id']
    steps = route_data['steps']
    vehicle = env.get_vehicle_by_id(vehicle_id)
    
    current_load = defaultdict(int)
    current_weight = 0
    current_volume = 0
    
    print(f"\n--- DEBUGGING ROUTE FOR {vehicle_id} ---")
    print(f"Initial Capacity: Weight={vehicle.capacity_weight}, Volume={vehicle.capacity_volume}")

    for i, step in enumerate(steps):
        print(f"\nStep {i}: Node {step['node_id']}")
        
        # --- Handle Pickups ---
        if step.get('pickups'):
            for pickup in step['pickups']:
                sku_id = pickup['sku_id']
                qty = pickup['quantity']
                sku = env.skus[sku_id]
                
                current_load[sku_id] += qty
                current_weight += sku.weight * qty
                current_volume += sku.volume * qty
                print(f"  + PICKUP: {qty} of {sku_id}. New load: {dict(current_load)}")
        
        # --- Check Capacity after Pickups ---
        if current_weight > vehicle.capacity_weight or current_volume > vehicle.capacity_volume:
            print(f"  !!! ERROR: Capacity Exceeded at Step {i}!")
            print(f"  Current: W={current_weight:.2f}, V={current_volume:.2f}")
            print(f"  Max:     W={vehicle.capacity_weight}, V={vehicle.capacity_volume}")
            return

        # --- Handle Deliveries ---
        if step.get('deliveries'):
            for delivery in step['deliveries']:
                sku_id = delivery['sku_id']
                qty = delivery['quantity']
                sku = env.skus[sku_id]
                
                print(f"  - DELIVERY: Attempting to deliver {qty} of {sku_id}")
                if current_load[sku_id] < qty:
                    print(f"  !!! ERROR: Insufficient {sku_id} on vehicle at Step {i}!")
                    print(f"      Need {qty}, Have {current_load[sku_id]}")
                    return # Stop debugging on first error
                
                current_load[sku_id] -= qty
                current_weight -= sku.weight * qty
                current_volume -= sku.volume * qty
                print(f"      Success. New load: {dict(current_load)}")

    print("\n--- DEBUGGING COMPLETE: Route seems logically sound based on simulation. ---")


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
        end_node = tour_sequence[i+1]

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


# --- Main Solver Logic ---

def my_solver(env: LogisticsEnvironment) -> Dict:
    # --- 1. Initialization and Data Preparation ---
    solution = {"routes": []}
    unassigned_order_ids = set(env.get_all_order_ids())
    skus_data = {sku_id: env.skus[sku_id] for sku_id in env.skus}
    local_inventory = {wh.id: wh.inventory.copy() for wh in env.warehouses.values()}
    road_network = env.get_road_network_data()
    adjacency_list = road_network.get("adjacency_list", {})
    
    order_details = {}
    for oid in unassigned_order_ids:
        order = env.orders[oid]
        requirements = order.requested_items
        weight = sum(skus_data[s_id].weight * qty for s_id, qty in requirements.items())
        volume = sum(skus_data[s_id].volume * qty for s_id, qty in requirements.items())
        order_details[oid] = {'weight': weight, 'volume': volume, 'reqs': requirements, 'node': order.destination.id}

    distance_cache = {}
    def get_path_distance(start_node, end_node):
        if start_node == end_node: return 0.0
        if (start_node, end_node) in distance_cache: return distance_cache[(start_node, end_node)]
        path = bfs(start_node, end_node, adjacency_list)
        dist = env.get_route_distance(path) if path else float('inf')
        distance_cache[(start_node, end_node)] = dist
        return dist

    # --- PHASE 1: Main Assignment Loop (Clustering for Efficiency) ---
    for vehicle in sorted(env.get_all_vehicles(), key=lambda v: v.max_distance, reverse=True):
        if not unassigned_order_ids: break
        
        home_warehouse_node_id = env.get_vehicle_home_warehouse(vehicle.id)
        
        # --- 2. Greedy Clustering Heuristic ---
        best_seed_order_id = None
        sorted_potential_seeds = sorted(list(unassigned_order_ids), key=lambda oid: get_path_distance(home_warehouse_node_id, order_details[oid]['node']))
        for oid in sorted_potential_seeds:
            if (vehicle.capacity_weight >= order_details[oid]['weight'] and vehicle.capacity_volume >= order_details[oid]['volume']):
                best_seed_order_id = oid
                break
        if best_seed_order_id is None: continue

        orders_in_cluster = [best_seed_order_id]
        current_weight = order_details[best_seed_order_id]['weight']
        current_volume = order_details[best_seed_order_id]['volume']
        
        potential_orders_to_add = sorted(list(unassigned_order_ids - {best_seed_order_id}), key=lambda oid: get_path_distance(order_details[best_seed_order_id]['node'], order_details[oid]['node']))
        for oid in potential_orders_to_add:
            order_data = order_details[oid]
            if (current_weight + order_data['weight'] <= vehicle.capacity_weight and current_volume + order_data['volume'] <= vehicle.capacity_volume):
                orders_in_cluster.append(oid)
                current_weight += order_data['weight']
                current_volume += order_data['volume']

        # --- 3. Global Inventory-Aware Sourcing ---
        cluster_requirements = defaultdict(int)
        for oid in orders_in_cluster:
            for sku_id, qty in order_details[oid]['reqs'].items(): cluster_requirements[sku_id] += qty
        
        pickup_ops_by_wh_id = defaultdict(list)
        inventory_changes = []
        is_fulfillable = True
        seed_customer_node_id = order_details[best_seed_order_id]['node']

        for sku_id, needed_qty in cluster_requirements.items():
            candidate_whs = [wh_id for wh_id, inv in local_inventory.items() if inv.get(sku_id, 0) > 0]
            if not candidate_whs: is_fulfillable = False; break
            
            def sourcing_cost(wh_id, sku_id_to_source):
                wh_node = env.get_warehouse_by_id(wh_id).location.id
                distance = get_path_distance(home_warehouse_node_id, wh_node) + get_path_distance(wh_node, seed_customer_node_id)
                inventory = local_inventory[wh_id].get(sku_id_to_source, 0)
                penalty = 1.0 / (inventory + 0.1)
                return distance * (1 + penalty)

            candidate_whs.sort(key=lambda wh_id: sourcing_cost(wh_id, sku_id))
            
            qty_to_find = needed_qty
            for wh_id in candidate_whs:
                available_qty = local_inventory[wh_id].get(sku_id, 0)
                take_qty = min(qty_to_find, available_qty)
                if take_qty > 0:
                    pickup_ops_by_wh_id[wh_id].append({'warehouse_id': wh_id, 'sku_id': sku_id, 'quantity': take_qty})
                    inventory_changes.append({'wh_id': wh_id, 'sku_id': sku_id, 'quantity': take_qty})
                    local_inventory[wh_id][sku_id] -= take_qty
                    qty_to_find -= take_qty
                if qty_to_find == 0: break
            if qty_to_find > 0: is_fulfillable = False; break
        
        if not is_fulfillable:
            for change in inventory_changes: local_inventory[change['wh_id']][change['sku_id']] += change['quantity']
            continue

        # --- 4. Hybrid Optimal/Heuristic Tour Construction ---
        pickup_nodes = {env.get_warehouse_by_id(wh_id).location.id for wh_id in pickup_ops_by_wh_id}
        delivery_nodes = {order_details[oid]['node'] for oid in orders_in_cluster}

        tour_waypoints = []
        PERMUTATION_THRESHOLD = 7
        if 0 < len(pickup_nodes) + len(delivery_nodes) <= PERMUTATION_THRESHOLD:
            min_route_dist = float('inf')
            best_tour_config = (list(pickup_nodes), list(delivery_nodes))
            for p_perm in permutations(pickup_nodes):
                current_node, p_dist = home_warehouse_node_id, 0
                for node in p_perm: p_dist += get_path_distance(current_node, node); current_node = node
                last_pickup_node = current_node
                for d_perm in permutations(delivery_nodes):
                    current_node, d_dist = last_pickup_node, 0
                    for node in d_perm: d_dist += get_path_distance(current_node, node); current_node = node
                    total_dist = p_dist + d_dist + get_path_distance(current_node, home_warehouse_node_id)
                    if total_dist < min_route_dist: min_route_dist = total_dist; best_tour_config = (list(p_perm), list(d_perm))
            tour_waypoints = best_tour_config[0] + best_tour_config[1]
        else:
            unvisited_pickups = set(pickup_nodes)
            current_node = home_warehouse_node_id
            while unvisited_pickups:
                next_node = min(unvisited_pickups, key=lambda n: get_path_distance(current_node, n))
                tour_waypoints.append(next_node); unvisited_pickups.remove(next_node); current_node = next_node
            unvisited_deliveries = set(delivery_nodes)
            while unvisited_deliveries:
                next_node = min(unvisited_deliveries, key=lambda n: get_path_distance(current_node, n))
                tour_waypoints.append(next_node); unvisited_deliveries.remove(next_node); current_node = next_node
        
        # --- 5. Robust Route Finalization ---
        pickups_by_node = defaultdict(list)
        for wh_id, ops in pickup_ops_by_wh_id.items():
            node_id = env.get_warehouse_by_id(wh_id).location.id
            pickups_by_node[node_id].extend(ops)
        
        deliveries_by_node = defaultdict(list)
        for oid in orders_in_cluster:
            node_id = order_details[oid]['node']
            deliveries_by_node[node_id].extend([{'order_id': oid, 'sku_id': s, 'quantity': q} for s, q in order_details[oid]['reqs'].items()])

        pickup_nodes_in_tour_order = [wp for wp in tour_waypoints if wp in pickup_nodes]
        last_pickup_node = pickup_nodes_in_tour_order[-1] if pickup_nodes_in_tour_order else None

        final_steps, total_distance = construct_steps_from_waypoints(
            env, tour_waypoints, pickups_by_node, deliveries_by_node, 
            home_warehouse_node_id, adjacency_list, last_pickup_node
        )

        if final_steps and total_distance <= vehicle.max_distance:
            solution['routes'].append({'vehicle_id': vehicle.id, 'steps': final_steps})
            unassigned_order_ids -= set(orders_in_cluster)
        else:
            for change in inventory_changes: local_inventory[change['wh_id']][change['sku_id']] += change['quantity']
    
    # --- PHASE 2: Most Constrained First Rescue Phase ---
    if unassigned_order_ids:
        print(f"\n--- Entering Rescue Phase for {len(unassigned_order_ids)} orders ---")

        used_vehicle_ids = {route['vehicle_id'] for route in solution['routes']}
        available_vehicles = [v for v in env.get_all_vehicles() if v.id not in used_vehicle_ids]
        
        # --- Pre-computation Stage ---
        # Evaluate all possible (order, vehicle) pairings
        order_to_feasible_routes = defaultdict(list)
        
        print("Pre-computing all feasible (order, vehicle) pairings...")
        for order_id in list(unassigned_order_ids): # Iterate on a copy
            order_data = order_details[order_id]
            
            for vehicle in available_vehicles:
                # 1. Check basic capacity
                if vehicle.capacity_weight < order_data['weight'] or vehicle.capacity_volume < order_data['volume']:
                    continue

                # 2. Sourcing Logic for this single order
                temp_inventory = {wh_id: inv.copy() for wh_id, inv in local_inventory.items()}
                home_warehouse_node_id = env.get_vehicle_home_warehouse(vehicle.id)
                delivery_node_id = order_data['node']
                
                pickup_ops_by_wh_id = defaultdict(list)
                inventory_changes = []
                is_fulfillable = True

                for sku_id, needed_qty in order_data['reqs'].items():
                    candidate_whs = [wh_id for wh_id, inv in temp_inventory.items() if inv.get(sku_id, 0) > 0]
                    if not candidate_whs: is_fulfillable = False; break
                    
                    candidate_whs.sort(key=lambda wh_id: get_path_distance(home_warehouse_node_id, env.get_warehouse_by_id(wh_id).location.id))

                    qty_to_find = needed_qty
                    for wh_id in candidate_whs:
                        available_qty = temp_inventory[wh_id].get(sku_id, 0)
                        take_qty = min(qty_to_find, available_qty)
                        if take_qty > 0:
                            pickup_ops_by_wh_id[wh_id].append({'warehouse_id': wh_id, 'sku_id': sku_id, 'quantity': take_qty})
                            inventory_changes.append({'wh_id': wh_id, 'sku_id': sku_id, 'quantity': take_qty})
                            temp_inventory[wh_id][sku_id] -= take_qty
                            qty_to_find -= take_qty
                        if qty_to_find == 0: break
                    if qty_to_find > 0: is_fulfillable = False; break
                
                if not is_fulfillable: continue

                # 3. Simple Tour Construction: Home -> Pickups -> Delivery -> Home
                pickup_nodes = {env.get_warehouse_by_id(wh_id).location.id for wh_id in pickup_ops_by_wh_id}
                tour_waypoints = []
                unvisited_pickups = set(pickup_nodes)
                current_node = home_warehouse_node_id
                while unvisited_pickups:
                    next_node = min(unvisited_pickups, key=lambda n: get_path_distance(current_node, n))
                    tour_waypoints.append(next_node); unvisited_pickups.remove(next_node); current_node = next_node
                tour_waypoints.append(delivery_node_id)
                
                # 4. Finalize route and check distance
                pickups_by_node = defaultdict(list)
                for wh_id, ops in pickup_ops_by_wh_id.items():
                    pickups_by_node[env.get_warehouse_by_id(wh_id).location.id].extend(ops)
                deliveries_by_node = {delivery_node_id: [{'order_id': order_id, 'sku_id': s, 'quantity': q} for s, q in order_data['reqs'].items()]}
                
                pickup_nodes_in_tour_order = [wp for wp in tour_waypoints if wp in pickup_nodes]
                last_pickup_node_in_tour = pickup_nodes_in_tour_order[-1] if pickup_nodes_in_tour_order else None
                
                final_steps, total_distance = construct_steps_from_waypoints(
                    env, tour_waypoints, pickups_by_node, deliveries_by_node, 
                    home_warehouse_node_id, adjacency_list, last_pickup_node_in_tour)

                # 5. If valid, store it as a feasible option
                if final_steps and total_distance <= vehicle.max_distance:
                    order_to_feasible_routes[order_id].append({
                        'vehicle_id': vehicle.id, 'steps': final_steps,
                        'distance': total_distance, 'inventory_changes': inventory_changes
                    })

        # --- Iterative Assignment Stage ---
        print("Assigning routes based on 'most constrained first' heuristic...")
        while True:
            # Filter out orders that have no feasible routes left
            orders_with_options = {
                oid: routes for oid, routes in order_to_feasible_routes.items() 
                if routes and oid in unassigned_order_ids
            }
            if not orders_with_options: break # No more possible assignments

            # 1. Identify the most constrained order
            most_constrained_order_id = min(orders_with_options.keys(), key=lambda oid: len(orders_with_options[oid]))
            
            # 2. Assign the best-fit vehicle (lowest distance) for that order
            best_route = min(orders_with_options[most_constrained_order_id], key=lambda route: route['distance'])
            assigned_vehicle_id = best_route['vehicle_id']

            # 3. Commit the assignment
            print(f"  > Assigning order {most_constrained_order_id} to vehicle {assigned_vehicle_id} (most constrained).")
            solution['routes'].append({'vehicle_id': assigned_vehicle_id, 'steps': best_route['steps']})
            unassigned_order_ids.remove(most_constrained_order_id)
            
            for change in best_route['inventory_changes']:
                local_inventory[change['wh_id']][change['sku_id']] -= change['quantity']

            # Remove the assigned vehicle from all other options
            for oid in list(order_to_feasible_routes.keys()):
                order_to_feasible_routes[oid] = [r for r in order_to_feasible_routes[oid] if r['vehicle_id'] != assigned_vehicle_id]

            # Re-validate remaining routes against the new inventory state
            for oid in list(order_to_feasible_routes.keys()):
                valid_routes_after_update = []
                for route in order_to_feasible_routes[oid]:
                    is_still_possible = True
                    for change in route['inventory_changes']:
                        if local_inventory[change['wh_id']].get(change['sku_id'], 0) < change['quantity']:
                            is_still_possible = False; break
                    if is_still_possible:
                        valid_routes_after_update.append(route)
                order_to_feasible_routes[oid] = valid_routes_after_update
        
        if unassigned_order_ids:
            print(f"  > Could not rescue {len(unassigned_order_ids)} orders due to constraints.")

        print("--- Rescue Phase Complete ---")

    return solution

if __name__ == '__main__':
    print("Running my_solver locally for testing...")
    try:
        env = LogisticsEnvironment()
        env.generate_new_scenario(seed=42) 
        print(f"Solving for {len(env.orders)} orders...")
        solution = my_solver(env)
        print(f"\nGenerated {len(solution.get('routes', []))} routes.")
        
        is_valid, message, details = env.validate_solution_complete(solution)
        
        if is_valid:
            print("Solution is valid.")
            cost = env.calculate_solution_cost(solution)
            print(f"Total solution cost: {cost:.2f}")
            fulfillment = env.get_solution_fulfillment_summary(solution)
            print("Fulfillment Summary:", fulfillment)
        else:
            print(f"SOLUTION IS INVALID: {message}")
            if details and 'invalid_routes' in details:
                invalid_route_data = details['invalid_routes'][0]['route_data']
                debug_route(env, invalid_route_data)
            elif details:
                 print("Detailed errors:", details)

    except Exception as e:
        print(f"An error occurred during local testing: {e}")
        import traceback
        traceback.print_exc()