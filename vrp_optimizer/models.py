"""
Data models for VRP Optimizer

Defines the core data structures used throughout the optimization pipeline.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import numpy as np


@dataclass
class Package:
    """Represents a package/SKU item to be delivered."""
    sku_id: str
    quantity: int
    weight: float  # kg per unit
    volume: float  # m³ per unit
    
    @property
    def total_weight(self) -> float:
        """Total weight of all units."""
        return self.weight * self.quantity
    
    @property
    def total_volume(self) -> float:
        """Total volume of all units."""
        return self.volume * self.quantity


@dataclass
class Stop:
    """Represents a delivery stop (customer location)."""
    stop_id: str  # order_id in LogisticsEnvironment
    node_id: int  # location node ID
    lat: float
    lon: float
    packages: List[Package]
    time_window_start: Optional[float] = None  # Not used in current problem
    time_window_end: Optional[float] = None
    service_time: float = 0.0  # Time to deliver at this stop
    
    @property
    def total_weight(self) -> float:
        """Total weight of all packages at this stop."""
        return sum(p.total_weight for p in self.packages)
    
    @property
    def total_volume(self) -> float:
        """Total volume of all packages at this stop."""
        return sum(p.total_volume for p in self.packages)
    
    @property
    def coords(self) -> Tuple[float, float]:
        """Return (lat, lon) tuple."""
        return (self.lat, self.lon)


@dataclass
class Vehicle:
    """Represents a delivery vehicle."""
    vehicle_id: str
    vehicle_type: str
    home_warehouse_id: str
    home_node_id: int
    capacity_weight: float  # kg
    capacity_volume: float  # m³
    max_distance: float  # km
    cost_per_km: float
    fixed_cost: float
    
    def can_fit(self, weight: float, volume: float) -> bool:
        """Check if vehicle can fit given weight and volume."""
        return weight <= self.capacity_weight and volume <= self.capacity_volume


@dataclass
class Route:
    """Represents an optimized delivery route for a single vehicle."""
    route_id: str
    vehicle: Vehicle
    stops: List[Stop]  # Ordered sequence of stops
    depot_node_id: int  # Start/end point
    total_distance: float = 0.0
    total_weight: float = 0.0
    total_volume: float = 0.0
    
    @property
    def num_stops(self) -> int:
        """Number of delivery stops (excluding depot)."""
        return len(self.stops)
    
    @property
    def weight_utilization(self) -> float:
        """Weight capacity utilization (0-1)."""
        if self.vehicle.capacity_weight == 0:
            return 0.0
        return self.total_weight / self.vehicle.capacity_weight
    
    @property
    def volume_utilization(self) -> float:
        """Volume capacity utilization (0-1)."""
        if self.vehicle.capacity_volume == 0:
            return 0.0
        return self.total_volume / self.vehicle.capacity_volume
    
    @property
    def utilization(self) -> float:
        """Overall utilization (max of weight and volume)."""
        return max(self.weight_utilization, self.volume_utilization)
    
    def is_feasible(self) -> bool:
        """Check if route respects vehicle capacity constraints."""
        return (self.total_weight <= self.vehicle.capacity_weight and
                self.total_volume <= self.vehicle.capacity_volume and
                self.total_distance <= self.vehicle.max_distance)


@dataclass
class Cluster:
    """Represents a geographic cluster of stops to be served by one vehicle."""
    cluster_id: int
    stops: List[Stop]
    centroid: Tuple[float, float]  # (lat, lon)
    depot_node_id: int
    assigned_vehicle: Optional[Vehicle] = None
    
    @property
    def total_weight(self) -> float:
        """Total weight of all stops in cluster."""
        return sum(s.total_weight for s in self.stops)
    
    @property
    def total_volume(self) -> float:
        """Total volume of all stops in cluster."""
        return sum(s.total_volume for s in self.stops)
    
    @property
    def num_stops(self) -> int:
        """Number of stops in cluster."""
        return len(self.stops)
    
    def get_coords_array(self) -> np.ndarray:
        """Return Nx2 array of (lat, lon) coordinates."""
        return np.array([s.coords for s in self.stops])


@dataclass
class Solution:
    """Complete VRP solution with all routes and metrics."""
    routes: List[Route]
    unassigned_stops: List[Stop] = field(default_factory=list)
    total_distance: float = 0.0
    total_cost: float = 0.0
    computation_time: float = 0.0
    
    @property
    def num_routes(self) -> int:
        """Number of routes in solution."""
        return len(self.routes)
    
    @property
    def num_vehicles_used(self) -> int:
        """Number of vehicles used."""
        return len(self.routes)
    
    @property
    def total_stops_served(self) -> int:
        """Total number of stops served."""
        return sum(r.num_stops for r in self.routes)
    
    @property
    def avg_utilization(self) -> float:
        """Average vehicle utilization across all routes."""
        if not self.routes:
            return 0.0
        return sum(r.utilization for r in self.routes) / len(self.routes)
    
    @property
    def avg_stops_per_route(self) -> float:
        """Average number of stops per route."""
        if not self.routes:
            return 0.0
        return self.total_stops_served / len(self.routes)
    
    def get_metrics(self) -> Dict:
        """Return comprehensive solution metrics."""
        return {
            'num_routes': self.num_routes,
            'num_vehicles_used': self.num_vehicles_used,
            'total_stops_served': self.total_stops_served,
            'unassigned_stops': len(self.unassigned_stops),
            'total_distance_km': self.total_distance,
            'total_cost': self.total_cost,
            'avg_utilization': self.avg_utilization,
            'avg_stops_per_route': self.avg_stops_per_route,
            'computation_time_sec': self.computation_time,
        }

