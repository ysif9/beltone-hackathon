import json

with open('test_results_final.json', 'r') as f:
    results = json.load(f)

all_results = results['results']
valid_results = [r for r in all_results if r.get('solution_valid', False)]

print(f'Total scenarios tested: {len(all_results)}')
print(f'Valid solutions: {len(valid_results)}/{len(all_results)}')

if valid_results:
    avg_fulfillment = sum(r.get('fulfillment_rate', 0) for r in valid_results) / len(valid_results)
    avg_cost = sum(r.get('total_cost', 0) for r in valid_results) / len(valid_results)
    print(f'\nSummary (valid solutions only):')
    print(f'  Average fulfillment: {avg_fulfillment:.2f}%')
    print(f'  Average cost: ${avg_cost:.2f}')

print(f'\nTop 10 best scenarios:')
sorted_results = sorted(all_results, key=lambda x: x.get('fulfillment_rate', 0), reverse=True)
for r in sorted_results[:10]:
    status = "✅" if r.get('solution_valid', False) else "❌"
    print(f'  {status} {r["scenario_name"]}: {r.get("fulfillment_rate", 0):.1f}%')

print(f'\nBottom 10 worst scenarios:')
for r in sorted_results[-10:]:
    status = "✅" if r.get('solution_valid', False) else "❌"
    print(f'  {status} {r["scenario_name"]}: {r.get("fulfillment_rate", 0):.1f}%')

