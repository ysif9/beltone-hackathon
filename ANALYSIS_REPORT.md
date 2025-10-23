# Test Results Analysis Report

**Analysis Date:** 2025-10-23  
**Solvers Analyzed:** baseline, solver_5, solver_13, solver_18  
**Total Scenarios:** 23

---

## Executive Summary

### 🏆 Best Overall Solver: **Solver 18**

**Solver 18** emerges as the most promising solver with:
- **Highest average fulfillment rate:** 83.05%
- **Best cost efficiency:** Average cost of 2849.81 (lowest among all solvers)
- **Most 100% fulfillment scenarios:** 12 out of 23 scenarios
- **Reasonable execution time:** 0.434s average (faster than baseline, slower than solver_13)

### Performance Rankings

| Rank | Solver | Avg Fulfillment | Avg Cost | Avg Time | 100% Scenarios |
|------|--------|----------------|----------|----------|----------------|
| 🥇 1 | **Solver 18** | **83.05%** | **2849.81** | 0.434s | **12/23** |
| 🥈 2 | Solver 5 | 81.45% | 3099.57 | 0.247s | 9/23 |
| 🥉 3 | Solver 13 | 80.58% | 3109.14 | **0.111s** | 7/23 |
| 4 | Baseline | 73.00% | 2853.78 | 1.186s | 1/4 |

**Key Insights:**
- Solver 18 wins on **14 out of 23 scenarios** (61%)
- Solver 13 is the **fastest** but sacrifices some fulfillment quality
- Solver 5 provides a good **balance** between speed and quality
- Baseline solver has limited test coverage (only 4 scenarios)

---

## Problematic Scenarios Analysis

### 🔴 Critical Issues (All Solvers Perform Poorly)

#### 1. **sparse_network** - SEVERE FAILURE
- **Best Performance:** 36% fulfillment (solver_5, solver_13)
- **Worst Performance:** 32% fulfillment (solver_18)
- **Problem Type:** Distance constraint handling and route optimization
- **Root Causes:**
  - ⚠️ **Distance constraints:** 25 orders spread across 25 unique nodes
  - ⚠️ **Sparse geographic distribution:** Orders are far from warehouses
  - ⚠️ **Limited routing:** All solvers only create 1 route
  - ✓ Sufficient inventory available
  - ✓ No oversized orders

**Recommendation:** This scenario reveals a fundamental weakness in all solvers' ability to handle geographically dispersed orders. The solvers appear to give up too early when faced with distance constraints.

#### 2. **uniform_spread** - SEVERE FAILURE
- **Best Performance:** 47.5% fulfillment (solver_18)
- **Worst Performance:** 45% fulfillment (solver_5, solver_13)
- **Problem Type:** Geographic optimization and distance minimization
- **Root Causes:**
  - ⚠️ **Uniform distribution:** 40 orders across 40 unique nodes
  - ⚠️ **Distance constraints:** Vehicle max distances (100-200 km) may be limiting
  - ⚠️ **Limited routes:** Only 3 routes created
  - ✓ Sufficient inventory available

**Recommendation:** Similar to sparse_network, this indicates poor handling of uniformly distributed orders. Solvers need better multi-route planning.

#### 3. **maximal_complexity** - HIGH COMPLEXITY FAILURE
- **Best Performance:** 63% fulfillment (solver_13)
- **Worst Performance:** 46% fulfillment (solver_5)
- **Problem Type:** Scalability and performance under high load
- **Root Causes:**
  - ⚠️ **Scale:** 100 orders across 100 unique nodes
  - ⚠️ **Complexity:** Large search space overwhelms solvers
  - ⚠️ **Limited vehicles:** Only 27 vehicles for 100 orders
  - ✓ Sufficient inventory available

**Recommendation:** Solver 13 performs significantly better (63% vs 46-48%), suggesting its algorithm scales better. Other solvers need improved heuristics for large-scale problems.

#### 4. **hard_large** - MODERATE FAILURE
- **Best Performance:** 61.25% fulfillment (solver_18)
- **Worst Performance:** 45% fulfillment (solver_13)
- **Problem Type:** Stress testing and optimization quality
- **Root Causes:**
  - ⚠️ **Scale:** 80 orders across 80 unique nodes
  - ⚠️ **Limited vehicles:** Only 19 vehicles
  - ⚠️ **Distance constraints:** Likely limiting factor
  - ✓ Sufficient inventory available

**Recommendation:** Solver 18 handles this better than others. Solver 13's poor performance (45%) is concerning given its success on maximal_complexity.

---

### 🟡 Moderate Issues (Some Solvers Struggle)

#### 5. **medium_balanced** - SOLVER-SPECIFIC ISSUE
- **Best Performance:** 80% fulfillment (baseline, solver_18)
- **Worst Performance:** 44% fulfillment (solver_5, solver_13)
- **Root Causes:**
  - 🟢 No structural issues
  - ⚠️ **Algorithmic difference:** Solver 5 and 13 fail where baseline and 18 succeed
  - This suggests solver 5 and 13 may have a bug or poor heuristic for this scenario type

**Recommendation:** Investigate why solver_5 and solver_13 perform so poorly on this "balanced" scenario. This is a red flag.

#### 6. **multi_warehouse_coordination** - COORDINATION CHALLENGE
- **Best Performance:** 73.33% fulfillment (solver_18)
- **Worst Performance:** 60% fulfillment (solver_5)
- **Problem Type:** Multi-warehouse allocation and coordination
- **Root Causes:**
  - 🟢 Sufficient inventory across warehouses
  - ⚠️ **Limited vehicles:** Only 11 vehicles for 45 orders
  - ⚠️ **Coordination complexity:** Requires smart warehouse selection

**Recommendation:** Solver 18's superior performance (73% vs 60%) suggests better warehouse coordination logic.

#### 7. **limited_inventory** - INVENTORY MANAGEMENT
- **Best Performance:** 97.5% fulfillment (solver_5, solver_13)
- **Worst Performance:** 65% fulfillment (solver_18)
- **Problem Type:** Inventory management and multi-warehouse coordination
- **Root Causes:**
  - 🟢 Sufficient total inventory
  - ⚠️ **Solver 18 failure:** Unexpected poor performance (65% vs 97.5%)
  - May indicate a bug in solver_18's inventory allocation

**Recommendation:** Investigate solver_18's inventory allocation logic. This is a significant weakness.

---

## Scenario-Specific Insights

### ✅ Scenarios Where All Solvers Excel (100% Fulfillment)

1. **easy_small** - All solvers achieve 100%
2. **minimal_orders** - All solvers achieve 100%
3. **single_warehouse_multi_vehicle** - All solvers achieve 100%
4. **tight_capacity** - Baseline and solver_18 achieve 100%

### 📊 Seed-Based Scenarios (Reproducibility Tests)

Solver 18 dominates seed-based scenarios:
- **7 out of 9 seeds:** Solver 18 achieves 100% fulfillment
- **seed_42:** Only 64% fulfillment (all solvers struggle)
- **Consistency:** Solver 18 shows best overall performance

---

## Root Cause Summary

### Primary Issues Identified

1. **Distance Constraint Handling** (Most Critical)
   - Affects: sparse_network, uniform_spread, maximal_complexity, hard_large
   - All solvers struggle with geographically dispersed orders
   - Solvers create too few routes and give up on distant orders
   - **Impact:** 30-65% of orders unfulfilled in affected scenarios

2. **Scalability Limitations**
   - Affects: maximal_complexity (100 orders), hard_large (80 orders)
   - Solver 13 handles scale better than others
   - Solvers 5, 18, and baseline struggle with large problem instances
   - **Impact:** 37-54% of orders unfulfilled in large scenarios

3. **Multi-Route Planning Deficiency**
   - Solvers create very few routes (1-3) even when more vehicles are available
   - sparse_network: Only 1 route despite 13 vehicles
   - uniform_spread: Only 3 routes despite 15 vehicles
   - **Impact:** Underutilization of available fleet

4. **Algorithmic Inconsistencies**
   - Solver 5 & 13: Fail on medium_balanced (44% vs 80%)
   - Solver 18: Fails on limited_inventory (65% vs 97.5%)
   - Suggests bugs or poor heuristics in specific scenarios

---

## Recommendations

### For Solver 18 (Best Overall)
✅ **Strengths:** Best fulfillment rate, excellent cost efficiency, handles most scenarios well  
❌ **Weaknesses:** Poor inventory management (limited_inventory: 65%), struggles with sparse networks

**Improvements Needed:**
1. Fix inventory allocation logic for multi-warehouse scenarios
2. Improve distance constraint handling for sparse networks
3. Implement better multi-route planning for geographically dispersed orders

### For Solver 13 (Fastest)
✅ **Strengths:** Fastest execution, best scalability (maximal_complexity: 63%)  
❌ **Weaknesses:** Poor on medium_balanced (44%), inconsistent performance

**Improvements Needed:**
1. Debug medium_balanced failure - this should be an easy scenario
2. Improve performance on hard_large (45% is too low)
3. Maintain speed advantage while improving quality

### For Solver 5 (Balanced)
✅ **Strengths:** Good balance of speed and quality, excellent on some scenarios  
❌ **Weaknesses:** Poor on medium_balanced (44%), struggles with sparse networks

**Improvements Needed:**
1. Debug medium_balanced failure
2. Improve distance constraint handling
3. Better multi-route planning

### General Recommendations for All Solvers

1. **Implement Better Distance Heuristics**
   - Use clustering algorithms to group nearby orders
   - Implement route extension strategies for distant orders
   - Consider using multiple smaller routes instead of few large routes

2. **Improve Multi-Route Planning**
   - Utilize more available vehicles
   - Implement parallel route construction
   - Balance load across multiple routes

3. **Add Scalability Optimizations**
   - Implement hierarchical planning for large instances
   - Use divide-and-conquer strategies
   - Add time limits with graceful degradation

4. **Fix Algorithmic Bugs**
   - Investigate medium_balanced failures (solver 5, 13)
   - Investigate limited_inventory failure (solver 18)
   - Add regression tests for these scenarios

---

## Conclusion

**Solver 18** is the recommended solver for production use, with the caveat that it needs improvements in:
- Inventory management scenarios
- Sparse network handling
- Multi-route planning

**Solver 13** should be considered for large-scale scenarios (100+ orders) due to its superior scalability, but needs bug fixes for medium-sized balanced scenarios.

All solvers share a common weakness in handling geographically dispersed orders, which should be the top priority for improvement across the board.

