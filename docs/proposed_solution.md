START
  ↓
SOLUTION INITIALIZATION
  ↓
SOLUTION PERTURBATION
  ↓
SOLUTION IMPROVEMENT
  ↓
STOP? (Decision)
  ├─ NO → SOLUTION SELECTION → back to SOLUTION PERTURBATION
  └─ YES → END

---
# Multi-depot VRP - Metaheuristics Comparison

| Metaheuristics | Initialization | Perturbation | Improvement | Selection |
|---|---|---|---|---|
| **Parallel ITS** [59] | Sweep method | Cluster removal, Greedy insert | Tabu search | Threshold acceptance |
| **ILS-SP** [269] | Insert method | Multiple swap and relocate heuristics | Relocate, Exchange, 2-opt, Swap, 2-opt* | Greedy acceptance |
| **Unified HGS** [293] | Random generation | Ordered crossover, Assignment and insertion crossover | 2-opt, 2-opt*, CROSS, I-CROSS | Population diversity control, Infeasible solution explore |