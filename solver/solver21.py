from collections import defaultdict
from itertools import permutations
from typing import Dict

from robin_logistics import LogisticsEnvironment

from solver import construct_steps_from_waypoints, haversine_distance


def solver_21(env: LogisticsEnvironment) -> Dict:
    # --- 1. Initialization and Data Preparation ---
    solution = {"routes": []}
    unassigned_order_ids = set(env.get_all_order_ids())
    skus_data = {sku_id: env.skus[sku_id] for sku_id in env.skus}
    local_inventory = {wh.id: wh.inventory.copy() for wh in env.warehouses.values()}
    road_network = env.get_road_network_data()
    adjacency_list = road_network.get("adjacency_list", {})

    # Pre-compute order details (weight, volume, requirements, node) for efficiency
    order_details = {}
    for oid in unassigned_order_ids:
        order = env.orders[oid]
        requirements = order.requested_items
        weight = sum(skus_data[s_id].weight * qty for s_id, qty in requirements.items())
        volume = sum(skus_data[s_id].volume * qty for s_id, qty in requirements.items())
        order_details[oid] = {'weight': weight, 'volume': volume, 'reqs': requirements, 'node': order.destination.id}

    # Distance cache for performance
    distance_cache = {}

    def get_cached_distance(start_node, end_node):
        """Get distance with caching for performance."""
        if start_node == end_node:
            return 0.0
        key = (start_node, end_node)
        if key not in distance_cache:
            # Use haversine for fast estimation
            start_obj = env.nodes[start_node]
            end_obj = env.nodes[end_node]
            distance_cache[key] = haversine_distance(start_obj.lat, start_obj.lon, end_obj.lat, end_obj.lon)
        return distance_cache[key]

    # --- PHASE 1: Main Assignment Loop (Clustering for Efficiency) ---
    for vehicle in sorted(env.get_all_vehicles(), key=lambda v: v.max_distance, reverse=True):
        if not unassigned_order_ids: break

        home_warehouse_node_id = env.get_vehicle_home_warehouse(vehicle.id)

        # --- 2. Greedy Clustering Heuristic ---
        best_seed_order_id = None
        sorted_potential_seeds = sorted(list(unassigned_order_ids),
                                        key=lambda oid: get_cached_distance(home_warehouse_node_id,
                                                                           order_details[oid]['node']))
        for oid in sorted_potential_seeds:
            if (vehicle.capacity_weight >= order_details[oid]['weight'] and vehicle.capacity_volume >=
                    order_details[oid]['volume']):
                best_seed_order_id = oid
                break
        if best_seed_order_id is None: continue

        orders_in_cluster = [best_seed_order_id]
        current_weight = order_details[best_seed_order_id]['weight']
        current_volume = order_details[best_seed_order_id]['volume']

        potential_orders_to_add = sorted(list(unassigned_order_ids - {best_seed_order_id}),
                                         key=lambda oid: get_cached_distance(order_details[best_seed_order_id]['node'],
                                                                            order_details[oid]['node']))
        for oid in potential_orders_to_add:
            order_data = order_details[oid]
            if (current_weight + order_data['weight'] <= vehicle.capacity_weight and current_volume + order_data[
                'volume'] <= vehicle.capacity_volume):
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
                distance = get_cached_distance(home_warehouse_node_id, wh_node) + get_cached_distance(wh_node, seed_customer_node_id)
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
                for node in p_perm:
                    p_dist += get_cached_distance(current_node, node)
                    current_node = node
                last_pickup_node = current_node
                for d_perm in permutations(delivery_nodes):
                    current_node, d_dist = last_pickup_node, 0
                    for node in d_perm:
                        d_dist += get_cached_distance(current_node, node)
                        current_node = node
                    total_dist = p_dist + d_dist + get_cached_distance(current_node, home_warehouse_node_id)
                    if total_dist < min_route_dist:
                        min_route_dist = total_dist
                        best_tour_config = (list(p_perm), list(d_perm))
            tour_waypoints = best_tour_config[0] + best_tour_config[1]
        else:
            unvisited_pickups = set(pickup_nodes)
            current_node = home_warehouse_node_id
            while unvisited_pickups:
                next_node = min(unvisited_pickups, key=lambda n: get_cached_distance(current_node, n))
                tour_waypoints.append(next_node)
                unvisited_pickups.remove(next_node)
                current_node = next_node
            unvisited_deliveries = set(delivery_nodes)
            while unvisited_deliveries:
                next_node = min(unvisited_deliveries, key=lambda n: get_cached_distance(current_node, n))
                tour_waypoints.append(next_node)
                unvisited_deliveries.remove(next_node)
                current_node = next_node

        # --- 5. Robust Route Finalization ---
        pickups_by_node = defaultdict(list)
        for wh_id, ops in pickup_ops_by_wh_id.items():
            node_id = env.get_warehouse_by_id(wh_id).location.id
            pickups_by_node[node_id].extend(ops)

        deliveries_by_node = defaultdict(list)
        for oid in orders_in_cluster:
            node_id = order_details[oid]['node']
            deliveries_by_node[node_id].extend(
                [{'order_id': oid, 'sku_id': s, 'quantity': q} for s, q in order_details[oid]['reqs'].items()])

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
        for order_id in list(unassigned_order_ids):  # Iterate on a copy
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

                    candidate_whs.sort(key=lambda wh_id: get_cached_distance(home_warehouse_node_id,
                                                                                            env.get_warehouse_by_id(wh_id).location.id))

                    qty_to_find = needed_qty
                    for wh_id in candidate_whs:
                        available_qty = temp_inventory[wh_id].get(sku_id, 0)
                        take_qty = min(qty_to_find, available_qty)
                        if take_qty > 0:
                            pickup_ops_by_wh_id[wh_id].append(
                                {'warehouse_id': wh_id, 'sku_id': sku_id, 'quantity': take_qty})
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
                    next_node = min(unvisited_pickups, key=lambda n: get_cached_distance(current_node, n))
                    tour_waypoints.append(next_node)
                    unvisited_pickups.remove(next_node)
                    current_node = next_node
                tour_waypoints.append(delivery_node_id)

                # 4. Finalize route and check distance
                pickups_by_node = defaultdict(list)
                for wh_id, ops in pickup_ops_by_wh_id.items():
                    pickups_by_node[env.get_warehouse_by_id(wh_id).location.id].extend(ops)
                deliveries_by_node = {delivery_node_id: [{'order_id': order_id, 'sku_id': s, 'quantity': q} for s, q in
                                                         order_data['reqs'].items()]}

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
            if not orders_with_options: break  # No more possible assignments

            # 1. Identify the most constrained order
            most_constrained_order_id = min(orders_with_options.keys(), key=lambda oid: len(orders_with_options[oid]))

            # 2. Assign the best-fit vehicle (lowest distance) for that order
            best_route = min(orders_with_options[most_constrained_order_id], key=lambda route: route['distance'])
            assigned_vehicle_id = best_route['vehicle_id']

            # 3. Commit the assignment
            print(
                f"  > Assigning order {most_constrained_order_id} to vehicle {assigned_vehicle_id} (most constrained).")
            solution['routes'].append({'vehicle_id': assigned_vehicle_id, 'steps': best_route['steps']})
            unassigned_order_ids.remove(most_constrained_order_id)

            for change in best_route['inventory_changes']:
                local_inventory[change['wh_id']][change['sku_id']] -= change['quantity']

            # Remove the assigned vehicle from all other options
            for oid in list(order_to_feasible_routes.keys()):
                order_to_feasible_routes[oid] = [r for r in order_to_feasible_routes[oid] if
                                                 r['vehicle_id'] != assigned_vehicle_id]

            # Re-validate remaining routes against the new inventory state
            for oid in list(order_to_feasible_routes.keys()):
                valid_routes_after_update = []
                for route in order_to_feasible_routes[oid]:
                    is_still_possible = True
                    for change in route['inventory_changes']:
                        if local_inventory[change['wh_id']].get(change['sku_id'], 0) < change['quantity']:
                            is_still_possible = False;
                            break
                    if is_still_possible:
                        valid_routes_after_update.append(route)
                order_to_feasible_routes[oid] = valid_routes_after_update

        if unassigned_order_ids:
            print(f"  > Could not rescue {len(unassigned_order_ids)} orders due to constraints.")

        print("--- Rescue Phase Complete ---")

    return solution
