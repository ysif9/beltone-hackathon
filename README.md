# 🚚 Multi-Warehouse Vehicle Routing Problem (MWVRP) Solver

[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **🏆 Beltone AI Hackathon 2nd Edition**
> 
> **🏅14th Place out of 100+ Teams**

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Hackathon Achievement](#-hackathon-achievement)
- [Problem Statement](#-problem-statement)
- [Key Features](#-key-features)
- [Technology Stack](#-technology-stack)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Solver Architecture](#-solver-architecture)
- [Performance Metrics](#-performance-metrics)
- [Testing](#-testing)
- [Documentation](#-documentation)
- [Team](#-team)

---

## 🎯 Overview

This project implements an advanced **Multi-Warehouse Vehicle Routing Problem (MWVRP)** solver designed to optimize
last-mile delivery logistics. The solver addresses the complex challenge of routing multiple vehicles across distributed
warehouses while managing inventory constraints, vehicle capacities, and road network limitations.

The solution employs a **divide-and-conquer approach** with intelligent clustering, capacity-aware grouping, and
parallel route optimization to achieve near-linear scaling on consumer hardware.

### What Makes This Special?

- **Intelligent Clustering**: Dynamic geographic grouping based on proximity, density, and capacity constraints
- **Multi-Warehouse Coordination**: Sophisticated inventory-aware sourcing across multiple warehouses
- **Adaptive Strategies**: Automatically adjusts optimization approach based on problem characteristics
- **Scalable Architecture**: Handles problems ranging from 10 to 100+ orders efficiently
- **Real-World Constraints**: Respects vehicle capacity (weight & volume), inventory limits, and directed road networks

---

## 🏆 Hackathon Achievement

### Beltone AI Hackathon 2nd Edition

**Powered by: Robin**

- **Final Ranking**: 14th place out of 100+ participating teams
- **Competition Date**: October 2025
- **Challenge**: Design an intelligent optimization solver for multi-warehouse vehicle routing
- **Evaluation**: Tested on private scenarios evaluating cost efficiency and fulfillment rate

The competition required participants to optimize delivery routes that balance:

- ✅ Cost minimization
- ✅ High fulfillment rates (% of orders successfully delivered)
- ✅ Capacity utilization (weight and volume constraints)
- ✅ Multi-warehouse pickup coordination
- ✅ Real-time inventory tracking during routing

---

## 🎯 Problem Statement

Efficient multi-warehouse vehicle routing problems (MWVRP) are a critical challenge in modern logistics. Traditional
algorithms struggle to handle the complexity of:

- **Limited Inventory**: Distributed across multiple warehouses with real-time tracking
- **Directional Road Networks**: Asymmetric travel costs and one-way streets
- **Vehicle Capacity Limits**: Both weight and volume constraints
- **Multi-Warehouse Pickups**: Orders may require items from multiple locations
- **Inventory Coordination**: Dynamic inventory allocation during route planning

### Challenge Characteristics

Typical scenarios include:

- 50+ orders with varying SKU requirements
- 12+ vehicles with different capacity profiles
- 3+ SKU types with weight and volume properties
- 2+ warehouses with limited inventory
- Large-scale road networks (1000+ nodes)

### Scoring Equation

For each scenario:

```
Scenario Score = Your Cost + Benchmark Cost × (100 - Your Fulfillment %)
```

- **Lower is better**
- Missing fulfillment is heavily penalized
- Once fulfillment is high, cost efficiency becomes the differentiator

---

## ✨ Key Features

### 🧠 Intelligent Optimization

1. **Divide-and-Conquer Clustering**
    - K-means, OPTICS, and greedy clustering algorithms
    - Capacity-aware, density-driven grouping
    - Neighbor-aware rebalancing between clusters

2. **Advanced Route Construction**
    - Nearest neighbor heuristics
    - Optimal routing for small batches (brute force for ≤7 orders)
    - Hybrid approaches combining multiple strategies

3. **Local Search Optimization**
    - 2-opt optimization for route improvement
    - Swap and relocate operators
    - Iterative improvement with configurable limits

4. **Adaptive Strategy Selection**
    - Automatically detects problem characteristics
    - Adjusts clustering method based on problem size
    - Switches between fulfillment-focused and cost-focused strategies

### 🔧 Practical Features

- **Multi-Trip Support**: Vehicles can make multiple trips when beneficial
- **Rescue Phase**: Attempts to fulfill unassigned orders with additional routes
- **Inventory Management**: Real-time tracking and smart warehouse selection
- **Validation**: Comprehensive solution validation for connectivity and constraints
- **Caching**: LRU caches for distance queries to improve performance

---

## 🛠 Technology Stack

### Core Dependencies

- **Python 3.13+**: Modern Python with latest features
- **robin-logistics-env (≥3.3.0)**: Official hackathon environment
- **NumPy (≥1.24.0)**: Numerical computations and array operations
- **scikit-learn (≥1.7.2)**: Clustering algorithms (K-means, OPTICS)
- **pandas (≥2.3.3)**: Data manipulation and analysis
- **scipy**: Spatial data structures (KDTree) and optimization

### Development Tools

- **JupyterLab (≥4.4.10)**: Interactive development and analysis
- **uv**: Fast Python package manager

### Visualization & Dashboard

- **Streamlit**: Interactive dashboard (via robin-logistics-env)
- **Folium**: Geographic route visualization
- **Plotly**: Performance metrics visualization

---

## 📁 Project Structure

```
BeltoneHackathon/
├── solver.py                    # Main solver entry point
├── solvers/                     # Solver implementations
├── utils/                       # Utility scripts
├── tests/                       # Test suite
├── test_scenarios/              # Test scenario files
├── results/                     # Solver output results
├── data/                        # Hackathon documentation
├── docs/                        # Project documentation
├── models/                      # Saved models (if any)
├── pyproject.toml              # Project dependencies
└── uv.lock                     # Locked dependencies

```

---

## 🚀 Installation

### Prerequisites

- Python 3.13 or higher
- uv package manager (recommended) or pip

### Using uv (Recommended)

```bash
# Clone the repository
git clone https://github.com/ysif9/beltone-hackathon.git
cd beltone-hackathon

# Install dependencies with uv
uv sync

# Activate the virtual environment
source .venv/bin/activate  # On Unix/macOS
# or
.venv\Scripts\activate  # On Windows
```

---

## 💻 Usage

### Run with Dashboard

```bash
# Launch interactive dashboard
uv run utils/run_dashboard.py
```

The dashboard provides:

- Interactive map visualization
- Real-time route planning
- Performance metrics
- Solution validation

### Test on Multiple Scenarios

```bash
# Run solver on all test scenarios
uv run utils/run_scenario_tests.py
```

### Compare Solver Performance

```bash
# Compare different solver versions
uv run utils/compare_solver_results.py
```

---

## 🏗 Solver Architecture

### High-Level Workflow

```
1. Problem Analysis
   ↓
2. Adaptive Configuration
   ↓
3. Order Clustering (K-means/OPTICS/Greedy)
   ↓
4. Cluster Rebalancing
   ↓
5. Route Construction (per cluster)
   ↓
6. Local Search Optimization (2-opt, swap, relocate)
   ↓
7. Multi-Trip Planning (if beneficial)
   ↓
8. Rescue Phase (unassigned orders)
   ↓
9. Solution Validation
   ↓
10. Return Optimized Routes
```

### Key Algorithms

#### 1. Clustering Methods

- **Greedy Clustering**: Best for small-medium problems (<80 orders)
    - Builds clusters incrementally based on proximity and capacity
    - Excellent fulfillment rates (83%+ average)

- **K-means**: Balanced approach for medium problems
    - Geographic partitioning with configurable cluster count
    - Good balance between speed and quality

- **OPTICS**: Density-based clustering for large problems (80+ orders)
    - Handles noise and varying density
    - Better scalability for complex scenarios

#### 2. Route Construction

- **Nearest Neighbor**: Fast heuristic for initial routes
- **Optimal Small Batch**: Brute force for ≤7 orders
- **Hybrid**: Combines optimal and heuristic approaches
- **Solver21 Method**: Robust first-visit-only construction

#### 3. Local Search

- **2-opt**: Edge swap optimization
- **Or-opt**: Relocate sequence of stops
- **Swap**: Exchange stops between routes

### Adaptive Strategy Selection

The solver automatically adapts based on:

```python
if vehicle_order_ratio < 0.5:
    # TIGHT CAPACITY: Prioritize fulfillment
    strategy = "aggressive_multi_trip"
elif order_count < 80:
    # SMALL-MEDIUM: Balance fulfillment and cost
    strategy = "balanced_greedy"
else:
    # LARGE SCALE: Prioritize scalability
    strategy = "optics_parallel"
```

---

## 📊 Performance Metrics

### Solver Performance Analysis

Based on testing across 23 diverse scenarios:

| Solver        | Avg Fulfillment | Avg Cost      | Avg Speed  | Perfect Scores |
|---------------|-----------------|---------------|------------|----------------|
| **Solver 40** | **98.07%**      | $4,490.11     | 3.092s     | **13/23**      |
| **Solver 18** | 83.05%          | **$2,849.81** | 0.434s     | 12/23          |
| Solver 5      | 81.45%          | $3,099.57     | 0.247s     | 9/23           |
| Solver 13     | 80.58%          | $3,109.14     | **0.111s** | 7/23           |

### Solver Highlights

**Solver 40** (Latest Enhanced Multi-Trip Solver):

- 🏆 **Highest Fulfillment Rate**: 98.07% average - exceptional order completion
- 🏆 **Most Perfect Scores**: 13/23 scenarios with 100% fulfillment
- ⚡ **Multi-Trip Optimization**: Advanced multi-trip planning for maximum coverage
- 🎯 **Robust**: Excellent performance across diverse scenario types
- ⚠️ **Trade-off**: Higher cost and slower execution for better fulfillment

**Solver 18** (Best Cost-Efficiency):

- 💰 **Most Cost Efficient**: $2,849.81 average - best cost-to-fulfillment ratio
- ⚡ **Fast Execution**: 0.434s average - good balance of speed and quality
- 🎯 **Reliable**: 12/23 scenarios with 100% fulfillment
- ⚠️ **Limitation**: Lower fulfillment rate compared to Solver 40

**Solver 13** (Speed Champion):

- 🚀 **Fastest**: 0.111s average execution time
- 📈 **Best Scalability**: 63% on maximal_complexity (100+ orders)
- ⚠️ **Trade-off**: Lower fulfillment for speed

---

## 🧪 Testing

### Test Scenarios

The project includes 23 diverse test scenarios:

**Easy Scenarios**:

- `easy_small.json`: 10 orders, 5 vehicles
- `minimal_orders.json`: Minimal complexity

**Medium Scenarios**:

- `medium_balanced.json`: Balanced workload
- `clustered_dense.json`: Geographic clustering
- `single_warehouse_multi_vehicle.json`: Single depot

**Hard Scenarios**:

- `hard_large.json`: 60+ orders
- `maximal_complexity.json`: 80+ orders, maximum complexity
- `sparse_network.json`: Geographically dispersed
- `tight_capacity.json`: Limited vehicle capacity

**Seed-Based Scenarios**:

- `seed_42.json`, `seed_123.json`, etc.: Reproducible random scenarios

### Validation

All solutions are validated for:

- ✅ Route connectivity (valid paths in road network)
- ✅ Vehicle capacity constraints (weight & volume)
- ✅ Inventory availability
- ✅ Warehouse pickup/delivery logic
- ✅ No duplicate vehicle assignments

---

## 📚 Documentation

Comprehensive documentation is available in the `docs/` directory:

- **[EXECUTIVE_SUMMARY.md](docs/EXECUTIVE_SUMMARY.md)**: Performance analysis across all solvers
- **[VRP_IMPLEMENTATION_SUMMARY.md](docs/VRP_IMPLEMENTATION_SUMMARY.md)**: Technical implementation details
- **[INTEGRATION_SUMMARY.md](docs/INTEGRATION_SUMMARY.md)**: Integration guide and API usage
- **[API_REFERENCE.md](docs/API_REFERENCE.md)**: Complete API documentation
- **[requirements.md](docs/requirements.md)**: Original hackathon requirements
- **[article.md](docs/article.md)**: VRP methodology and research

---

## 👥 Team

**Team Hot Bots**

- Yousif Abdulhafiz - [@ysif9](https://github.com/ysif9)
- Philopater Guirgis - [@Philodoescode](https://github.com/Philodoescode)
- Adham Kandil - [@Kandil122](https://github.com/Kandil122)
- Ahmed Lotfy - [@dark-hunter0](https://github.com/dark-hunter0)

---

## 📄 License

This project was developed for the Beltone AI Hackathon 2nd Edition. Please refer to the hackathon terms and conditions
for usage rights.

---

## 🙏 Acknowledgments

- **Beltone** for organizing the AI Hackathon 2nd Edition
- **Robin** for providing the logistics environment and challenge platform
- The **robin-logistics-env** team for the excellent simulation framework
- All participating teams for the competitive and collaborative spirit

---

## 📞 Contact

For questions or collaboration opportunities, please reach out through the hackathon platform or repository issues.

---

**Built with ❤️ by Team Hot Bots**
