"""
Distance calculation and caching

Provides fast distance estimation using Haversine formula with LRU caching.
Supports integration with road network distances when available.
"""

import numpy as np
from functools import lru_cache
from typing import Tuple, Optional, Dict, List
import logging

logger = logging.getLogger(__name__)


class DistanceProvider:
    """
    Provides distance calculations with multi-level caching.
    
    Uses Haversine for fast approximations and can integrate with
    road network distances when available.
    """
    
    def __init__(self, cache_size: int = 10000, use_road_network: bool = False):
        """
        Initialize distance provider.
        
        Args:
            cache_size: Size of LRU cache for distance queries
            use_road_network: Whether to use road network distances (if available)
        """
        self.cache_size = cache_size
        self.use_road_network = use_road_network
        self.road_network_func = None
        
        # Statistics
        self.cache_hits = 0
        self.cache_misses = 0
    
    def set_road_network_func(self, func):
        """
        Set a function to compute road network distances.
        
        Args:
            func: Callable that takes (node_id1, node_id2) and returns distance in km
        """
        self.road_network_func = func
        self.use_road_network = True
    
    @staticmethod
    @lru_cache(maxsize=10000)
    def haversine_cached(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """
        Cached Haversine distance calculation.
        
        Args:
            lat1, lon1: First point coordinates
            lat2, lon2: Second point coordinates
            
        Returns:
            Distance in kilometers
        """
        return DistanceProvider.haversine(lat1, lon1, lat2, lon2)
    
    @staticmethod
    def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """
        Calculate great-circle distance between two points using Haversine formula.
        
        Args:
            lat1, lon1: First point coordinates
            lat2, lon2: Second point coordinates
            
        Returns:
            Distance in kilometers
        """
        # Earth radius in kilometers
        R = 6371.0
        
        # Convert to radians
        lat1_rad = np.radians(lat1)
        lon1_rad = np.radians(lon1)
        lat2_rad = np.radians(lat2)
        lon2_rad = np.radians(lon2)
        
        # Haversine formula
        dlat = lat2_rad - lat1_rad
        dlon = lon2_rad - lon1_rad
        
        a = np.sin(dlat / 2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2)**2
        c = 2 * np.arcsin(np.sqrt(a))
        
        return R * c
    
    @staticmethod
    def haversine_vectorized(coords1: np.ndarray, coords2: np.ndarray) -> np.ndarray:
        """
        Vectorized Haversine distance calculation for arrays of coordinates.
        
        Args:
            coords1: Nx2 array of (lat, lon) coordinates
            coords2: Mx2 array of (lat, lon) coordinates
            
        Returns:
            NxM array of distances in kilometers
        """
        # Earth radius in kilometers
        R = 6371.0
        
        # Ensure inputs are numpy arrays
        coords1 = np.asarray(coords1)
        coords2 = np.asarray(coords2)
        
        # Convert to radians
        coords1_rad = np.radians(coords1)
        coords2_rad = np.radians(coords2)
        
        # Broadcast for pairwise distances
        lat1 = coords1_rad[:, 0][:, np.newaxis]  # Nx1
        lon1 = coords1_rad[:, 1][:, np.newaxis]  # Nx1
        lat2 = coords2_rad[:, 0][np.newaxis, :]  # 1xM
        lon2 = coords2_rad[:, 1][np.newaxis, :]  # 1xM
        
        # Haversine formula
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        
        a = np.sin(dlat / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2)**2
        c = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))  # Clip to avoid numerical errors
        
        return R * c
    
    def get_distance(self, lat1: float, lon1: float, lat2: float, lon2: float,
                     node_id1: Optional[int] = None, node_id2: Optional[int] = None) -> float:
        """
        Get distance between two points.
        
        Uses road network if available and node IDs provided, otherwise Haversine.
        
        Args:
            lat1, lon1: First point coordinates
            lat2, lon2: Second point coordinates
            node_id1, node_id2: Optional node IDs for road network lookup
            
        Returns:
            Distance in kilometers
        """
        # Try road network first if enabled and node IDs provided
        if self.use_road_network and self.road_network_func and node_id1 is not None and node_id2 is not None:
            try:
                dist = self.road_network_func(node_id1, node_id2)
                if dist is not None:
                    self.cache_hits += 1
                    return dist
            except Exception as e:
                logger.debug(f"Road network lookup failed: {e}, falling back to Haversine")
        
        # Fall back to cached Haversine
        self.cache_misses += 1
        return self.haversine_cached(lat1, lon1, lat2, lon2)
    
    def get_distance_matrix(self, coords: np.ndarray) -> np.ndarray:
        """
        Compute pairwise distance matrix for a set of coordinates.
        
        Args:
            coords: Nx2 array of (lat, lon) coordinates
            
        Returns:
            NxN symmetric distance matrix in kilometers
        """
        return self.haversine_vectorized(coords, coords)
    
    def get_pairwise_distances(self, coords1: np.ndarray, coords2: np.ndarray) -> np.ndarray:
        """
        Compute pairwise distances between two sets of coordinates.
        
        Args:
            coords1: Nx2 array of (lat, lon) coordinates
            coords2: Mx2 array of (lat, lon) coordinates
            
        Returns:
            NxM distance matrix in kilometers
        """
        return self.haversine_vectorized(coords1, coords2)
    
    def get_cache_stats(self) -> Dict:
        """Return cache statistics."""
        total = self.cache_hits + self.cache_misses
        hit_rate = self.cache_hits / total if total > 0 else 0.0
        return {
            'cache_hits': self.cache_hits,
            'cache_misses': self.cache_misses,
            'hit_rate': hit_rate,
            'total_queries': total,
        }
    
    def reset_stats(self):
        """Reset cache statistics."""
        self.cache_hits = 0
        self.cache_misses = 0

