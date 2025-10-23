#!/usr/bin/env python3
"""
Test script to verify our custom KMeans implementation works correctly
and produces deterministic results.
"""

import numpy as np
from solver import KMeans

def test_kmeans_deterministic():
    """Test that KMeans produces deterministic results with same random_state."""
    # Create some test data
    np.random.seed(42)
    data = np.random.rand(20, 2) * 10
    
    # Test with same random_state
    kmeans1 = KMeans(n_clusters=2, random_state=0, n_init=10)
    labels1 = kmeans1.fit_predict(data)
    
    kmeans2 = KMeans(n_clusters=2, random_state=0, n_init=10)
    labels2 = kmeans2.fit_predict(data)
    
    print("Test 1: Deterministic results with same random_state")
    print(f"Labels 1: {labels1}")
    print(f"Labels 2: {labels2}")
    print(f"Results identical: {np.array_equal(labels1, labels2)}")
    print()
    
    # Test with different random_state
    kmeans3 = KMeans(n_clusters=2, random_state=1, n_init=10)
    labels3 = kmeans3.fit_predict(data)
    
    print("Test 2: Different results with different random_state")
    print(f"Labels 1: {labels1}")
    print(f"Labels 3: {labels3}")
    print(f"Results different: {not np.array_equal(labels1, labels3)}")
    print()
    
    # Test attributes
    print("Test 3: KMeans attributes")
    print(f"Cluster centers shape: {kmeans1.cluster_centers_.shape}")
    print(f"Labels shape: {len(kmeans1.labels_)}")
    print(f"Inertia: {kmeans1.inertia_:.4f}")
    print(f"Number of iterations: {kmeans1.n_iter_}")
    print()
    
    # Test predict method
    new_data = np.array([[0, 0], [10, 10]])
    predictions = kmeans1.predict(new_data)
    print("Test 4: Predict method")
    print(f"New data: {new_data}")
    print(f"Predictions: {predictions}")
    print()

def test_kmeans_edge_cases():
    """Test edge cases."""
    print("Test 5: Edge cases")
    
    # Test with more clusters than data points
    data = np.array([[1, 2], [3, 4]])
    kmeans = KMeans(n_clusters=5, random_state=0)
    labels = kmeans.fit_predict(data)
    print(f"More clusters than data points - Labels: {labels}")
    print(f"Cluster centers shape: {kmeans.cluster_centers_.shape}")
    print()
    
    # Test with single data point
    data = np.array([[1, 2]])
    kmeans = KMeans(n_clusters=2, random_state=0)
    labels = kmeans.fit_predict(data)
    print(f"Single data point - Labels: {labels}")
    print()

if __name__ == "__main__":
    test_kmeans_deterministic()
    test_kmeans_edge_cases()
    print("All tests completed successfully!")
