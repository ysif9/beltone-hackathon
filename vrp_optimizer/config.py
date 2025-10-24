"""
Configuration for VRP Optimizer

Defines all tunable parameters for the optimization process.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class OptimizerConfig:
    """Configuration parameters for VRP optimization."""
    
    # Load balancing targets
    min_load_target: float = 0.70  # Minimum vehicle utilization (70%)
    max_load_target: float = 0.85  # Maximum vehicle utilization (85%)
    global_load_target: float = 0.80  # Target average utilization (80%)
    
    # Clustering parameters
    initial_cluster_method: str = 'spatial_sweep'  # 'kmeans', 'spatial_sweep', 'density_based'
    max_stops_per_cluster: Optional[int] = None  # None = auto-calculate from capacity
    min_stops_per_cluster: int = 1
    
    # Rebalancing parameters
    rebalancing_enabled: bool = True
    rebalancing_max_iterations: int = 10
    rebalancing_improvement_threshold: float = 0.01  # 1% improvement to continue
    
    # Route optimization parameters
    route_construction_method: str = 'nearest_neighbor'  # 'insertion', 'nearest_neighbor', 'sweep'
    local_search_enabled: bool = True
    local_search_operators: list = None  # ['2opt', 'or_opt', 'swap']
    local_search_max_iterations: int = 100
    local_search_no_improvement_limit: int = 10
    
    # Time window handling
    time_windows_enabled: bool = False  # Not used in current problem
    time_window_penalty: float = 1000.0  # Penalty for TW violations
    
    # Optimization objective
    objective: str = 'balanced'  # 'distance', 'time', 'balanced', 'utilization'
    distance_weight: float = 0.6
    time_weight: float = 0.2
    utilization_weight: float = 0.2
    
    # Parallelization
    parallel_enabled: bool = True
    num_workers: Optional[int] = None  # None = use all available cores
    batch_size: int = 1000  # Max stops per batch for memory management
    
    # Caching
    cache_enabled: bool = True
    distance_cache_size: int = 10000  # LRU cache size for distance queries
    
    # Performance limits
    max_computation_time: Optional[float] = None  # seconds, None = no limit
    max_iterations: Optional[int] = None  # None = no limit
    
    # Logging
    verbose: bool = True
    log_level: str = 'INFO'  # 'DEBUG', 'INFO', 'WARNING', 'ERROR'
    
    def __post_init__(self):
        """Validate and set defaults."""
        if self.local_search_operators is None:
            self.local_search_operators = ['2opt', 'or_opt', 'swap']
        
        # Validate load targets
        assert 0 < self.min_load_target <= 1.0, "min_load_target must be in (0, 1]"
        assert 0 < self.max_load_target <= 1.0, "max_load_target must be in (0, 1]"
        assert self.min_load_target <= self.max_load_target, "min_load_target must be <= max_load_target"
        assert self.min_load_target <= self.global_load_target <= self.max_load_target, \
            "global_load_target must be between min and max"
        
        # Validate weights
        assert self.distance_weight >= 0, "distance_weight must be >= 0"
        assert self.time_weight >= 0, "time_weight must be >= 0"
        assert self.utilization_weight >= 0, "utilization_weight must be >= 0"
        
        # Validate objective
        valid_objectives = ['distance', 'time', 'balanced', 'utilization']
        assert self.objective in valid_objectives, f"objective must be one of {valid_objectives}"
    
    def get_objective_weights(self) -> dict:
        """Return normalized objective weights."""
        total = self.distance_weight + self.time_weight + self.utilization_weight
        if total == 0:
            total = 1.0
        return {
            'distance': self.distance_weight / total,
            'time': self.time_weight / total,
            'utilization': self.utilization_weight / total,
        }

