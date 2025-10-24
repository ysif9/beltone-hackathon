# Modular Structure of hot_bots_solver_40_opt.py

This document describes the modular organization of the VRP solver code.

## Module Organization

The solver has been partially modularized into the following structure:

### 1. **solvers/modules/** - Extracted Modules

#### `config.py` (Lines 470-647 in original)
- `SolverConfig` - Configuration dataclass
- `CustomerFeatures` - Customer feature dataclass
- `get_solver_config()` - Adaptive configuration based on problem size
- `get_fallback_configs()` - Generate fallback strategies
- `extract_customer_features()` - Extract features for STD distance

#### `utils.py` (Lines 36-155 in original)
- `bfs()` - Breadth-first search pathfinding
- `construct_steps_from_waypoints()` - Convert waypoints to detailed steps

#### `distance.py` (Lines 653-820 in original)
- `haversine_distance()` - Geographic distance calculation
- `cached_haversine_distance()` - Cached version
- `dijkstra_shortest_path()` - Dijkstra's algorithm
- `bfs_shortest_path()` - BFS pathfinding
- `calculate_order_weight_volume()` - Order metrics with caching

#### `clustering.py` (Lines 1166-1387 in original)
- `perform_clustering()` - Main clustering dispatcher
  - Greedy proximity-based clustering (optimized)
  - K-means clustering
  - OPTICS density-based clustering
- `BinaryTreeNode` - Binary tree for volume-constrained clustering
- `traverse_binary_tree()` - Tree traversal
- `apply_binary_tree_clustering()` - Apply binary tree method

### 2. **hot_bots_solver_40_opt.py** - Main Solver (Remaining Functions)

The main solver file still contains the following logical sections:

#### A. Solver 21 Integration (Lines 159-466)
- `solver_21()` - Complete solver 21 implementation
- Vehicle-centric greedy clustering
- Inventory-aware sourcing

#### B. Helper Functions (Lines 822-915)
- `inventory_aware_sourcing()` - Smart inventory sourcing from solver 21

#### C. Phase 1: Initialization (Lines 968-1164)
- `allocate_orders_to_warehouses()` - Warehouse allocation with partial inventory support
- `solve_with_solver21_pure()` - Pure solver 21 fallback
- `initialize_solution()` - Initialize solution with clustering

#### D. Phase 2: Perturbation (Lines 1389-1438)
- `perturb_solution()` - Solution perturbation for variation

#### E. Phase 3: Improvement (Lines 1443-2069)
- **Route Construction:**
  - `nearest_neighbor_route()` - Nearest neighbor heuristic
  - `optimal_route_small()` - Brute force for small routes
  - `construct_route_steps()` - Detailed step construction
  - `construct_route_steps_solver21()` - Solver 21 style construction
  
- **Optimization:**
  - `two_opt_optimization()` - 2-opt local search
  - `calculate_route_distance()` - Route distance calculation
  
- **Main Improvement:**
  - `improve_solution()` - Main improvement phase with:
    - Route construction
    - Vehicle assignment
    - Capacity-aware batching
    - Optimized bin packing
    - Multi-trip rescue phase

#### F. Rescue Operations (Lines 2071-2238)
- `rescue_single_orders()` - Single-order dedicated routes
- `rescue_phase()` - Multi-trip rescue with aggressive fulfillment

#### G. Phase 4: Evaluation & Selection (Lines 2241-2401)
- `calculate_solution_cost()` - Cost calculation
- `evaluate_solution()` - Solution metrics
- `compare_solutions()` - Solution comparison
- `select_solution()` - Selection criteria

#### H. Phase 5: Stopping & Main Solver (Lines 2406-2784)
- `should_stop()` - Stopping criteria
- `solve_with_config()` - Solve with specific configuration
- `post_optimize_cost()` - Post-optimization for cost reduction
- `my_solver()` - Main entry point with multi-strategy fallback

## Code Organization Principles

### Functional Grouping
Functions are organized by their role in the metaheuristic framework:
1. **Initialization** - Setup and clustering
2. **Perturbation** - Solution variation
3. **Improvement** - Route construction and optimization
4. **Selection** - Solution comparison
5. **Stopping** - Termination criteria

### Key Design Patterns

#### 1. Caching Strategy
- LRU cache for haversine distance
- Dictionary cache for order weight/volume
- Pre-computed coordinates for efficiency

#### 2. Adaptive Configuration
- Vehicle-to-order ratio analysis
- Problem size-based strategy selection
- Tight capacity vs. balanced vs. large scale modes

#### 3. Multi-Strategy Fallback
- Primary strategy with adaptive config
- Up to 5 fallback strategies
- Solver 21 pure as ultimate fallback
- Best solution selection across all attempts

#### 4. Fulfillment Priority
- Multi-trip support (up to 5 passes)
- Single-order rescue routes
- Partial inventory handling
- Capacity utilization with epsilon tolerance (1.001)

## Usage

### Importing Modules
```python
from solvers.modules import (
    SolverConfig,
    get_solver_config,
    haversine_distance,
    perform_clustering,
    bfs
)
```

### Main Solver Entry Point
```python
from solvers.hot_bots_solver_40_opt import my_solver

solution = my_solver(env)
```

## Future Modularization Opportunities

To further improve modularity, consider extracting:

1. **routing.py** - Route construction functions
   - `nearest_neighbor_route()`
   - `optimal_route_small()`
   - `construct_route_steps()`
   - `construct_route_steps_solver21()`

2. **optimization.py** - Local search and improvement
   - `two_opt_optimization()`
   - `improve_solution()`
   - `rescue_phase()`
   - `rescue_single_orders()`

3. **evaluation.py** - Solution evaluation
   - `calculate_solution_cost()`
   - `evaluate_solution()`
   - `compare_solutions()`
   - `select_solution()`

4. **solver_core.py** - Main solver logic
   - `solve_with_config()`
   - `should_stop()`
   - `my_solver()`

5. **warehouse.py** - Warehouse operations
   - `allocate_orders_to_warehouses()`
   - `inventory_aware_sourcing()`

## Benefits of Current Modularization

1. **Reduced Complexity** - Config and distance functions separated
2. **Reusability** - Modules can be imported independently
3. **Testability** - Individual modules can be unit tested
4. **Maintainability** - Clear separation of concerns
5. **Readability** - Smaller, focused files

## Performance Considerations

The modularization maintains performance through:
- Caching strategies preserved
- No additional function call overhead for hot paths
- Numpy array operations maintained
- Pre-computation strategies intact

