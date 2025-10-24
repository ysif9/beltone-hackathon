from typing import Dict, Any, List, Tuple

import numpy as np
from robin_logistics import LogisticsEnvironment

from solver import SolverConfig, calculate_order_weight_volume
from sklearn.cluster import KMeans


class BinaryTreeNode:
    """Binary Tree Node for volume-constrained clustering."""

    def __init__(self, data: List[str], env, volume_constraint: float = 2.8, random_state: int = 0):
        self.left = None
        self.right = None
        self.data = data
        self.env = env
        self.volume_constraint = volume_constraint
        self.random_state = random_state

        if len(data) > 1:
            branch, vol_branch = self._cluster_func(data)
            self._insert_func(branch, vol_branch)

    def _cluster_func(self, order_ids: List[str]) -> Tuple[List[List[str]], List[float]]:
        """Perform K-Means clustering with k=2.

        Optimized version using numpy array operations.
        """
        # Build locations array efficiently
        locations = np.array([[self.env.nodes[self.env.orders[oid].destination.id].lat,
                               self.env.nodes[self.env.orders[oid].destination.id].lon]
                              for oid in order_ids])

        # Use random_state for variation across iterations
        kmeans = KMeans(n_clusters=2, random_state=self.random_state, n_init=10)
        labels = kmeans.fit_predict(locations)

        cluster_0 = [order_ids[i] for i in range(len(order_ids)) if labels[i] == 0]
        cluster_1 = [order_ids[i] for i in range(len(order_ids)) if labels[i] == 1]

        branch = [cluster_0, cluster_1]

        # Calculate volumes efficiently
        vol_branch = []
        for cluster in branch:
            total_volume = sum(calculate_order_weight_volume(self.env, oid)[1]
                               for oid in cluster)
            vol_branch.append(total_volume)

        return branch, vol_branch

    def _insert_func(self, branch: List[List[str]], vol_branch: List[float]):
        """Recursively create tree nodes based on volume constraints."""
        if max(vol_branch[0], vol_branch[1]) <= self.volume_constraint:
            return

        if vol_branch[0] > self.volume_constraint and len(branch[0]) > 1:
            self.left = BinaryTreeNode(branch[0], self.env, self.volume_constraint, self.random_state)

        if vol_branch[1] > self.volume_constraint and len(branch[1]) > 1:
            self.right = BinaryTreeNode(branch[1], self.env, self.volume_constraint, self.random_state)


def traverse_binary_tree(node: BinaryTreeNode, clusters: List[List[str]]):
    """Traverse binary tree to collect leaf clusters."""
    if node is None:
        return

    if node.left is None and node.right is None:
        # Leaf node
        clusters.append(node.data)
    else:
        if node.left:
            traverse_binary_tree(node.left, clusters)
        if node.right:
            traverse_binary_tree(node.right, clusters)


def apply_binary_tree_clustering(env, order_ids: List[str],
                                 volume_constraint: float = 2.8,
                                 random_state: int = 0) -> List[List[str]]:
    """Apply binary tree clustering with volume constraints.

    Args:
        env: LogisticsEnvironment instance
        order_ids: List of order IDs
        volume_constraint: Maximum volume per cluster
        random_state: Random state for KMeans clustering

    Returns:
        List of clusters (each cluster is a list of order IDs)
    """
    if not order_ids:
        return []

    if len(order_ids) == 1:
        return [order_ids]

    root = BinaryTreeNode(order_ids, env, volume_constraint, random_state)
    clusters = []
    traverse_binary_tree(root, clusters)

    return clusters if clusters else [order_ids]


def perturb_solution(solution: Dict[str, Any], env: LogisticsEnvironment,
                     config: SolverConfig, iteration: int = 0) -> Dict[str, Any]:
    """Perturb solution by refining clusters with variation.

    Args:
        solution: Current solution
        env: LogisticsEnvironment instance
        config: Solver configuration
        iteration: Current iteration number for randomization

    Returns:
        Perturbed solution
    """
    print("Phase 2: Perturbation...")

    perturbed = solution.copy()
    perturbed['warehouse_clusters'] = {}

    for warehouse_id, order_ids in solution['warehouse_orders'].items():
        if not order_ids:
            continue

        # For greedy clustering, don't perturb - it already works well
        # Perturbation can actually make things worse by breaking natural clusters
        if config.clustering_method == 'greedy':
            # Keep the same clusters
            clusters = solution['warehouse_clusters'].get(warehouse_id, {})
        elif config.use_binary_tree:
            # Vary volume constraint slightly to create diversity
            # Use different constraints across iterations
            base_constraint = config.volume_constraint
            variation = 0.1 + (iteration % 5) * 0.1  # Vary between 0.1 and 0.5
            varied_constraint = base_constraint * (0.8 + variation)

            # Apply binary tree clustering with varied constraint and random state
            # Use iteration as random state to get different clusterings
            cluster_lists = apply_binary_tree_clustering(
                env, order_ids, varied_constraint, random_state=iteration
            )
            clusters = {f"cluster_{i}": cluster
                        for i, cluster in enumerate(cluster_lists)}
        else:
            # Use existing clusters with slight perturbation
            clusters = solution['warehouse_clusters'].get(warehouse_id, {})

        perturbed['warehouse_clusters'][warehouse_id] = clusters

    return perturbed