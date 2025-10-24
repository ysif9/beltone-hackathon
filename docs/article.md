A Last Mile Optimizer that Outperforms Amazon’s Routes on a Laptop
==================================================================
TL;DR — Massive-Scale Last-Mile Routing on a Laptop
---------------------------------------------------

*   **What it is:** a last-mile route optimizer that runs **entirely on a single laptop** — no cloud, GPUs, or enterprise servers —
*   **Impact (global):** achieves **~15–20% less total distance**, **~10–15% fewer routes**, and **~10–20% higher average vehicle utilization**, while still **meeting vehicle capacity and time-window constraints**.
*   **How it’s measured:** all metrics are **against Amazon’s baselines from the official Last Mile Routing Research Challenge dataset**, recomputed with the same per-leg, multi-engine pipeline and reported as a **blended average** across engines for fair comparison.
    The optimizer uses the **same fleet composition, vehicle capacities, and volumes as Amazon’s plans**.
*   **Scaling behavior:** efficiently handles **massive datasets without theoretical limits** by splitting workloads into **configurable batches** that fit the available hardware. By decomposing the exponential VRP into parallelizable atomic tasks, the system **achieves near-linear runtime** growth on the same machine.
*   **What you can control:** Fleet load targets (e.g., ~80% average capacity), fleet size and types, **per-vehicle limits** (stops/volume/weight), and **time-window** mode with estimated start times.
*   **New paradigm:** **No pre-defined zones**. Stops are grouped dynamically by **true geographic proximity and density**, creating natural and efficient routes without depending on arbitrary areas.
*   **Business takeaway:** predictable runtimes, lower infrastructure cost, and clear reductions in kilometers traveled and fleet size — without compromising operational constraints.

Background & Motivation
-----------------------

Some time ago, I developed a route optimizer for a small client. The goal was simple: organize delivery orders, assign them to vehicles, and minimize travel distance and time. At that stage, the scale was modest — around 15 vehicles and fewer than 12 stops per route. Using standard optimization techniques, I built a solution that performed well and produced results in an acceptable time.

Later, I decided to test how far my solution could scale. I added more vehicles and more stops. At a certain point, my laptop could no longer finish runs within a reasonable time or memory limits. The approach worked for small cases, but it wasn’t scalable.

I introduced concurrency, caching, and other optimizations, yet I still couldn’t handle more than ~10,000 stops without exhausting resources. While searching for benchmarks, I discovered the [**Amazon Last Mile Routing Research Challenge (2021)**](https://routingchallenge.mit.edu/), which features real-world datasets of an entirely different magnitude, where a single depot could manage **1,100+ routes and ~174,000 stops.** A scale that presents a challenge, far beyond what conventional algorithms (or standard hardware) can handle.

That became the new target: to take my initial prototype and make it powerful enough to solve Amazon’s challenge, but on **consumer hardware only (**my personal **MacBook Pro M1 — 16 GB RAM**).

Over time, I built a solution that not only processed the massive dataset but also **outperformed Amazon’s reported routes** — reducing distance and increasing vehicle utilization — while respecting real-world constraints.

> **_1. Part I — Problem & Data Foundations_**

1.1 The Problem: Last-Mile Delivery Complexity
----------------------------------------------

Last-mile delivery — the final stretch from warehouse (depot/station) to customer — accounts for up to 50% of total logistics costs.
The core challenge is solving the **Vehicle Routing Problem (VRP)** with vehicle capacity constraints and delivery time windows, while avoiding typical solutions where processing times grow exponentially with the number of stops. _This variant is technically called_ **_CVRPTW_** _(Capacitated Vehicle Routing Problem with Time Windows)._

1.2 Why Last-Mile Delivery Is So Challenging
--------------------------------------------

At city scale, last-mile routing fails not because the goal is unclear, but because **the search space and the operational constraints explode together:** the combinatorial number of ways to order stops, and real-world constraints.

### 1.2.1 Exponential Complexity

Even in the simplified single-vehicle case, the number of possible tours for `n` stops is `(n-1)!/2`

That means a small increase in stops multiplies the search space enormously. Even with **aggressive parallelism** and **optimistic per-route cost**, exhaustive search becomes impossible after a few dozen stops.

![Figure 1. Exponential explosion of brute-force solution space](https://miro.medium.com/v2/resize:fit:1400/format:webp/1*yN3O_u8wETvOTMz9ZEoD8A.png)

To put this in perspective: A brute-force solution for 100 stops would take **over 10¹²⁹ times longer than the universe has existed** — a number so large it defies practical comprehension.

### **1.2.2 Scale and Infrastructure Challenges: Why Route Optimization Breaks at Scale**

### Hardware Limitations

*   **Distance matrices** grow quadratically (_n² entries: 1,000 stops = 1M distance calculations_). Full city-scale distance matrices exceed memory limits.
*   **Processing time** grows exponentially with problem size.
*   **Traditional algorithms** collapse at large scales on consumer hardware. VRP requires **high-end infrastructure** (64+ CPU cores, GPU acceleration, or distributed computing)

### The Limits of Today’s Routing Solutions

Last-mile large-scale route optimization faces a dual challenge: the combinatorial explosion of NP-hard complexity and the **practical limits of existing solvers**.

*   Specialized tools like **Google’s OR-Tools** face significant limitations: While excellent for moderate-scale solutions (hundreds of stops), problems requiring multiple vehicle assignments for high-demand locations can result in exponential solve times or no solution at all.
*   **Advanced routing solutions** remain typically **proprietary**, developed and maintained by large companies with dedicated infrastructure. Industry leaders like Amazon rely on massive distributed systems running on hundreds of CPU cores in cloud infrastructure.
*   **Commercial SaaS services** impose strict operational limits: most cap requests at **1,000–5,000** stops per optimization run, making them unsuitable for true city-scale logistics (100,000+ stops).

### Workarounds and Their Trade-Offs

Many operators try to “patch” these limitations with shortcuts, but each comes with trade-offs that degrade solution quality.

*   **Splitting stops into smaller groups** breaks route continuity, often resulting in disconnected or inefficient overall solutions.
*   **Standard clustering techniques** ignore real-world vehicle constraints such as package volumes and weight limits.
*   **Artificial stop caps** (e.g., 1,000 per run) **force pre-zoning**, simplifying computation but distorting results by fixing zones in advance rather than emerging from optimization. These approaches make the problem **easier to compute, but at the cost of efficiency and realism**.

1.3 The Amazon Challenge Context
--------------------------------

To benchmark at a realistic scale, this work uses the **Amazon Last Mile Routing Research Challenge (2021)** [dataset](https://registry.opendata.aws/amazon-last-mile-challenges/) and compares against Amazon’s own reported routes. Evaluations focus on: total kilometers traveled, number of routes (fleet efficiency), compliance with delivery time windows, and computational efficiency on consumer hardware.

To compare fairly, I first needed to reconstruct Amazon’s actual routes from the raw files before measuring distances and times.

1.4 Route Reconstruction Methodology: From Raw Amazon Data to Visualized Routes
-------------------------------------------------------------------------------

### 1.4.1 Data Integration

The original dataset comes as multiple disconnected JSON files (`route_data.json`, `actual_sequences.json`, `package_data.json`, `travel_times.json`). All files are merged by their shared identifiers (`route_id`, `stop_id`) to create a unified view of each route.

The complete dataset contains **6,112 historical routes** with 543,485 unique locations **(totaling 1,048,575 stops)** across five major US metropolitan areas:

**Los Angeles:** 2,888 routes, 6 depots
**Seattle:** 1,079 routes, 3 depots
**Chicago:** 1,002 routes, 4 depots
**Boston:** 929 routes, 3 depots
**Austin:** 214 routes, 1 depot

Routes are organized by **17 depot stations** distributed across these cities.
On average, routes in the Amazon dataset contain **around ~148 stops** and **~240–250 packages.**

### 1.4.2 Building the Route JSON

The integrated data is transformed into a single structured JSON for each route, preserving the station code, ordered sequence of stops, and packages assigned to each stop. This allows exact replication of the driver’s actual path:

**_Route -> Ordered Sequence of Stops -> Packages per Stop._**

```
{
  "route_id": "RouteID_04189f85-13a6-47b8-a78e-ec5688be0819",
  "station_code": "DLA9", // Depot identifier for route origin and return point
  "executor_capacity_cm3": 4247527, // Vehicle cargo capacity in cubic centimeters
  "addresses": [    {
      "stop_id": "CR",
      "zone_id": "A-8.3C", // Original Amazon zone encoding for reference (Region-Area.Zone format)
      "lat": 42.34873,
      "lng": -71.074241,
      "packages": [        {
          "package_id": "c1ee7bdc-5846-4931-b8cd-60541780fc94",
          "dimensions": { "length": 30.2, "width": 17.5, "height": 5.3 }, // Package size constraints affecting vehicle loading
          "time_window": { "start": "2018-08-04 05:00", "end": "2018-08-05 04:59", "time_zone": "UTC" } // Customer delivery preferences with timezone data
        }
        // ... more packages
      ]
    }
    // ... more stops in sequence
  ]
}
```

### **1.4.3 Visualization & Analysis**

The unified JSON structure enables direct mapping and route visualization, allowing a clear comparison between optimized routes and Amazon’s actual delivery strategies.

![Figure 2. Actual Amazon delivery routes from the smallest depot (DBO1) in the dataset, containing 60 routes with 8,205 stops.](https://miro.medium.com/v2/resize:fit:1400/format:webp/1*K0epl-xnnUM86ASc_tnciw.png)

> **_2. Part II — Solution (Techniques & Architecture)_**

2.1 The Solution Approach
-------------------------

Instead of chasing mathematically perfect routes, the Optimizer uses **intelligent heuristics and parallelism** to reach near-optimal solutions in minutes.

The key is **not a single algorithm**, but an architecture that runs efficiently on consumer hardware. All computation **runs fully offline** (no third-party APIs or external services for the optimization itself). External engines may be used later for benchmarking/validation, but they do not participate in the optimization process.

2.2 The Core Insight: Divide and Conquer
----------------------------------------

The breakthrough comes from recognizing that you don’t need to solve the entire VRP at once. Instead:

1.  **Cluster addresses** into manageable groups based on proximity and capacity
2.  **Solve smaller VRPs** within each custom cluster using efficient algorithms
3.  **Parallelize processing** across multiple CPU cores
4.  **Cache intermediate results** to avoid redundant calculations
5.  **Aggregate solutions** into a coherent global optimization

2.3 Key Principles That Guide the Solution
------------------------------------------

Based on extensive testing against real-world datasets, these principles form the foundation:

### 2.3.1 Reduce Overlap via Clean, Separated Clusters

Street overlap between vehicles equals wasted resources. The algorithm optimizes **route distribution to minimize redundant street usage**, reducing fuel costs, travel time, and unnecessary traffic while maximizing coverage efficiency.

Below, we compare clustering strategies. Each color represents the route of a single vehicle. While I don’t have specific knowledge of Amazon’s exact algorithmic approach, it is evident that Amazon’s routes exhibit significant overlap, with multiple vehicles traversing the same paths and areas.

![Figure 3. Amazon baseline routes (overlap) — depot DLA9 in the Los Angeles metropolitan area.](https://miro.medium.com/v2/resize:fit:1400/format:webp/1*Z6ctVTZ7l-AddGyNRwU7-g.png)

In contrast, I employ a different strategy focused on creating well-defined, separated clusters. This approach aims to atomize each cluster by maintaining clear boundaries between service areas, thereby minimizing route overlaps and reducing redundancy in vehicle paths.

![Figure 4. Optimizer routes (overlap minimized). Same area clustered and sequenced by the algorithm — depot DLA9 in the Los Angeles metropolitan area](https://miro.medium.com/v2/resize:fit:1400/format:webp/1*35jkjsX50_se6BbATTBKpw.png)

### 2.3.2 Optimize Load Without Sacrificing Performance

The system lets you set minimum and maximum load targets (e.g., 70–90% vehicle capacity). While higher utilization looks efficient on paper, pushing fleets near 100% often backfires: routes become longer, delivery times increase, and time-window violations become more frequent.

The sweet spot is **~75–85%**, which balances efficiency with operational flexibility. In some cases, allowing a few extra routes can actually improve on-time performance without significantly increasing total kilometers.

### 2.3.3 Quality Clusters Beat Perfect Paths

A slightly suboptimal path within a high-quality cluster is better than a “perfect” path in a poorly formed cluster. **Good clustering eliminates zigzags by design**.

### **2.3.4 Density-Driven Consolidation Logic**

The optimizer dynamically adjusts its parameters based on addresses, packages, and geographic density. **Consolidation** refers to how many deliveries are grouped into a single route or vehicle:

**• High density** → more consolidation: fewer routes, fuller vehicles, higher efficiency.
**• Low density** → less consolidation: more routes, lighter loads, greater flexibility.

Efficiency targets can be tuned: conservative ratios (e.g., 70%) leave slack, while aggressive ones (e.g., 90%) push for maximum consolidation. This density-aware logic allocates resources according to **real geography and package distribution**, not static parameters.

Although the optimizer can start from a user-defined fleet size, it calculates the **optimal distribution of routes and vehicles** based on stops, density, packages per stop, and fleet availability.

2.4 How It Works: The Technical Flow
------------------------------------

The system transforms raw address data into optimized routes through five efficient steps:

### **Step 1: Data Ingestion, Validation, and Preprocessing**

Large-scale requests (100k+ addresses) are loaded and validated early. To stay memory-efficient, the data is batched into subsets, geocoded, and paired with fast initial distance estimates (via haversine or cached OSM legs). Distance matrices are cached on demand, cutting recomputation by ~90%. At this stage, the system also **detects geographic density patterns,** an early hint of how stops will later be grouped into clusters.

### Step 2: Intelligent Clustering

Delivery stops are clustered based on proximity and density, but also guided by package volumes and vehicle capacity. This creates balanced, ready-to-route groups that are both spatially coherent and logistically feasible, with **sizes aligned to vehicle capacity and efficiency targets**.

![Figure 5. Each circle represents a delivery stop requiring service. All stops must be distributed among three vehicles, with the initial clustering to create a preliminary route assignment.](https://miro.medium.com/v2/resize:fit:1400/format:webp/1*-Oth770-D-JS5g6Qotq-Kg.png)![Figure 6. Initial clustering results show delivery points organized into three zones, utilizing geographic proximity and enhanced with package volume estimates.](https://miro.medium.com/v2/resize:fit:1400/format:webp/1*SZH5qG_lWCz97LBoxlNlJw.png)

### Step 3: Rebalancing

Clusters are iteratively adjusted by redistributing stops to smooth out imbalances. Each cluster maintains awareness of neighboring clusters and can negotiate package transfers with adjacent zones, ensuring that no vehicle is overloaded or underutilized. This adjustment respects capacity, volume, and stop limits while producing a more balanced workload across the fleet and higher overall route efficiency.

![Figure 7. The initial clustering results show unbalanced workload distribution. Arrows indicate delivery stops that need to be redistributed from overloaded clusters to achieve better balance.](https://miro.medium.com/v2/resize:fit:1400/format:webp/1*eWFCNdrwcqci98RmTMdJTw.png)![Figure 8. After rebalancing, the clusters achieve a more balanced distribution. The algorithm has successfully redistributed delivery stops between neighboring clusters, improving workload balance while maintaining geographic coherence and satisfying vehicle capacity constraints](https://miro.medium.com/v2/resize:fit:1400/format:webp/1*yBFQGSg0ftO4yEEH0aE1DA.png)

### Step 4: Atomic Route Processing

The system breaks down clusters into independent tasks and pulls them one by one into isolated CPU processes. At this stage, each cluster of delivery points **is converted into a true delivery route**: a sequential, ordered path that a driver could follow.

Routes are optimized independently, **without shared state or dependencies**. When a process finishes, it pulls the next task, keeping all cores busy and enabling true parallel optimization.

![Figure 9. Clusters are decomposed into independent tasks placed in a central queue. Each CPU core pulls the next available task, ensuring full parallelization and continuous workload utilization.](https://miro.medium.com/v2/resize:fit:1400/format:webp/1*z2NQf4a0NW1xEi0MI4HCSw.png)

### Step 5: Route Integration and Metrics Calculation

All independently processed routes are **merged into a unified solution**. Metrics such as total distance, delivery time efficiency, vehicle utilization, and constraint compliance are then aggregated to provide a complete picture of network performance. This final step transforms route-level outputs into actionable, system-wide insights.

2.5 Key Techniques That Enable Linear Scale
-------------------------------------------

### Parallel Atomic Tasks

Break computations into small, independent tasks, **enabling concurrency without shared state**. The pipeline is divided into ingest → cluster → rebalance → route → aggregate (see 2.4).

This **architectural approach** enables **near-linear scaling**: more routes create more atomic tasks, and processing time increases proportionally on the same hardware. While additional CPUs or memory can accelerate performance, it isn’t mandatory, since workloads are automatically batched to fit available resources regardless of dataset size.

![Figure 10. The plot compares how processing time increases as the number of delivery stops grows. It highlights how scaling to tens of thousands of stops drives computation time upwards, but still within feasible ranges](https://miro.medium.com/v2/resize:fit:1400/format:webp/1*vwfesFakQ1YySQecS27bgg.png)![Figure 11. The plot compares how execution time scales with the number of optimized routes. The runtime grows linearly with the number of routes](https://miro.medium.com/v2/resize:fit:1400/format:webp/1*UOZLQa4LHRV5rYktgwu2VA.png)

### Key advantages

**Hardware-adaptive batching**: Large datasets are divided into batches that adapt to CPU and RAM limits (Full utilization without overload).

**Memory-efficient processing**: Technically, it can handle **unlimited stop counts** by processing data in optimized chunks.

**In practice:** whether routing 100 or 100K delivery points, the same hardware can handle both — the only difference is processing time.

2.6 Intelligent Caching
-----------------------

To eliminate redundant calculations, the system implements multi-level caching:

**In-Memory Graph & Matrix Caching**: Optimized graphs, distance matrices, and precalculated files are loaded directly into memory, avoiding repeated recomputation (typically a few MB per graph). This lets the Optimizer reuse results instantly instead of rebuilding them every time, making them lightweight enough to cache efficiently.

**Distance Query Caching:** Frequently used distance queries are cached, cutting computation overhead dramatically.

**Route-Specific Graph Creation**: Instead of loading one massive graph for an entire region (which could consume **GBs of memory**), the system generates small, focused mini-graphs (**25–50 MB each**) around the active service area. These localized files become the inputs later cached in memory, ensuring that ~70–90% of route calculations can reuse existing graphs while minimizing memory use and maintaining full routing accuracy.

![Figure 12. Relationship between calculated routes (red rectangles) and cached graphs (blue rectangles). On average, each cached graph handles approximately 10x individual routes.](https://miro.medium.com/v2/resize:fit:1400/format:webp/1*-uVOAgULQG-uOMnRkFLZRg.png)

These mini-graphs also follow a **dynamic lifecycle**: created on demand for each route request, stored in memory with a location-based key, reused when areas overlap, and cleaned up once inactive. This guarantees bounded memory usage, faster startup (no need to preload entire regions), and scalability that grows with active routes rather than with the total dataset size.

2.7 Complete System Parameterization
------------------------------------

The system is highly configurable, and outcomes can vary significantly depending on the chosen setup. For example:

Prioritizing **time windows** may require adding extra routes to guarantee punctuality. Pushing for **maximum vehicle load** reduces fleet size but can increase travel inefficiency.

By default, the Optimizer pursues a balanced objective targeting high fleet utilization, minimal kilometers, and on-time service. When required, the system can be configured to enforce specific strategies (maximizing fleet load) even at the expense of other metrics.

### 2.7.1 Smart Load Balancing

**Per-vehicle**: minimum/maximum load percentages to prevent both underfilled and overloaded trips (e.g., 60–85%).
**System-wide**: a global load target (e.g., ~80%) toward which average utilization converges across routes and batches.

### 2.7.2 Routing & Time Windows

**Optimization criteria**: length vs. travel time vs. balanced approach
**Time window handling**: enable/disable time window optimization

Increasing load targets typically reduces route count but tends to lengthen routes and increase time-window pressure. Prioritizing time over distance protects punctuality at the cost of a few additional routes. In dense areas, consolidation can be more aggressive; in sparse regions, prefer smaller routes and slightly lower load targets to avoid zigzags.

2.8 On-Demand Routing
---------------------

Beyond static planning, the optimizer also supports inserting new stops **on demand** into an already optimized solution. When extra stops appear after the initial plan is set, the system evaluates each new stop and assigns it to the most suitable route, respecting vehicle capacities, time-window constraints, and existing workloads. This allows the solution to **reorganize routes in real time**, ensuring late-arriving orders can still be delivered efficiently.

While today this runs as a service that accepts new stops and rebalances them within existing routes, **the design is forward-looking**: it lays the foundation for a future **dynamic routing system** capable of continuous adjustments during the delivery day, reacting to traffic, cancellations, urgent new requests, or mixed delivery and pickup operations.