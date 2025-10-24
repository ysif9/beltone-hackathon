from typing import Dict, Any

from solver import SolverConfig


def select_solution(current: Dict[str, Any], candidate: Dict[str, Any],
                    config: SolverConfig) -> Dict[str, Any]:
    """Select between current and candidate solution.

    Args:
        current: Current solution
        candidate: Candidate solution
        config: Solver configuration

    Returns:
        Selected solution
    """
    if config.acceptance_criteria == 'greedy':
        # Prioritize fulfillment rate first, then cost
        # A solution with higher fulfillment is always better
        if candidate['fulfillment_rate'] > current['fulfillment_rate']:
            return candidate
        elif candidate['fulfillment_rate'] == current['fulfillment_rate']:
            # Same fulfillment, prefer lower cost
            if candidate['cost'] < current['cost']:
                return candidate
            else:
                return current
        else:
            # Lower fulfillment rate
            # Only accept if cost is significantly better (>10% improvement)
            cost_improvement = (current['cost'] - candidate['cost']) / max(1, current['cost'])
            if cost_improvement > 0.1:
                return candidate
            else:
                return current

    elif config.acceptance_criteria == 'threshold':
        # Accept if within threshold
        improvement = (current['cost'] - candidate['cost']) / max(1, current['cost'])
        if improvement > -config.threshold_value:
            return candidate
        else:
            return current

    else:
        # Default: prioritize fulfillment
        if candidate['fulfillment_rate'] > current['fulfillment_rate']:
            return candidate
        elif candidate['fulfillment_rate'] == current['fulfillment_rate']:
            return candidate if candidate['cost'] < current['cost'] else current
        else:
            return current

