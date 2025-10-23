4 Overview of the DRI
Our approach is a three-step procedure that decomposes and solves a routing problem, and improves its solution. In
the decomposition phase, we split I based on spatial, temporal, and demand features of its vertices and edges of the
underlying graph structure. An unsupervised clustering method groups the customer vertices into subsets. Each cluster
represents a sub-VRPTW Pp of the same type as I by adding fleet and depot data. The depot is duplicated for every
Pp, and vehicles are initially allocated based on the customer demands of the clusters in relation to the overall demand.
In the routing phase, the resulting subproblems are solved independently by a suitable method. Subsequently, in
the improvement phase, the set of the individual route plans {R1, . . . , Rq} are improved using LS. Here, we focus
on resolving unfavorable clustering decisions at the perimeters of the subproblems. The framework is built to solve
large-scale variants of VRPTW, but its modular and generic design may enable its application to other related routing
problems. The process flow of the algorithmic framework is illustrated in Figure 1.
4
VRPTW
I
decomposition
customer-based
clustering
P1 solving R1
... solving ...
Pq solving Rq
routing
data-based
local search RI
improvement
Figure 1: Overview of algorithmic framework: Decompose first, route second, improve third
4.1 Decomposition phase
The number of possible routing options increases exponentially with the number of customers involved. To achieve
scalability, the DRI disregards edges that are not contributing to a good solution (i.e., are associated with high
transportation costs) or can be omitted because of capacity and temporal constraints by allocating customers into
separate sub-VRPTWs. In clustering, similar objects are grouped together, and dissimilar objects are allocated to
different clusters. Objects are represented by features, and a clustering metric measures their similarity. In the following,
we introduce these concepts in the context of the VRPTW.
4.1.1 Similarity metric:
In the DRI, the objects to be clustered are customers. A vertex i ∈ Vc is represented by its spatial, temporal, and
demand data (7).
τi = (xi
, yi
, θi
, ei
, li
, si
, di) (7)
Spatial feature data are the geographical coordinates in R
2
(xi
, yi) and the polar coordinate angle θi with respect to w.
This allows us to include information on the relative position of customers to the depot in clustering, even when the
depot is excluded from the decomposition procedure. In accordance with Gillett and Miller (1974), we calculate θi for
every customer vertex using (8) in its range (9).
θi = arctan( yi − yw
xi − xw
) (8)
θi =

(−π, 0) if yi − yw < 0
[0, π] if yi − yw ≥ 0
(9)
Temporal features are [ei
, li
] and si
. The demand feature is di
. Clustering metrics measure similarity of objects to
be clustered. In the context of routing problems, a customer pair i, j should be considered similar if ci,j is small and
dissimilar if transportation costs are high. Let Ss
i,j (10) be the pairwise similarity of the spatial features of customers
i and j. Then, assuming that transportation costs positively correlate with the spatial distance between i and j, F(·)
approximates the underlying cost function C(ei,j ).
Ss
i,j = F(xi
, yi
, θi
, xj , yj , θj ) (10)
If temporal and demand information are present, the exclusive consideration of spatial data to measure pairwise
similarity may be delusive as the constraints of a VRP drive feasibility and quality of a solution. For the VRPTW,
temporal and capacity restrictions limit flexibility in routing. In particular, the likelihood of employing an edge ei,j in
a route R is influenced by its flexibility in terms of scheduling within R. The longer period fi,j , as defined in (11),
between the closing time at j and the latest possible departure from vertex i - i.e., the sum of the opening and service
time at i and travel time needed if edge ei,j is used - the more likely ei,j fits into the sequence of R. A negative value of
fi,j indicates that ei,j is infeasible. It will not appear in a feasible solution as the vehicle can only serve both customers
by violating one of their time windows. Figure 2 illustrates the maximum scheduling flexibility fi,j .
fi,j = lj − (ei + si + ti,j ) (11)
5
ei li
ej lj
fi,j si + ti,j
Figure 2: Illustration of the maximum arrival flexibility fi,j in [ei
, li
]
With increasing fi,j , the possibility of waiting at a customer location before starting service increases. In (12), the
minimum waiting time hi,j that occurs for ei,j is defined as the time difference between the earliest possible start
date of service at j and the sum of the latest possible arrival time and the time required to fulfill service at i plus the
time needed to travel from i to j. The smaller hi,j , the less time a vehicle spends waiting at j. Figure 3 illustrates the
minimum waiting time hi,j .
hi,j = max{ej − (li + si + ti,j ), 0} (12)
ei li
ej lj
si + ti,j hi,j
Figure 3: Minimum required waiting time hi,j when traveling from i to j
The decision of which customers to be routed in sequence also depends on the capacity consumption as available choices
for sequencing a customer-pair into a route decrease when the loading volume utilized by its demands increases. The
spatial-temporal-demand (STD) distance Sstd
i,j defined in (13) is the pairwise spatial distance Ss
i,j that is proportionally
penalized based on depletion of temporal and capacity resources. The lower the maximum scheduling flexibility or the
higher the minimum waiting time, and the more loading capacity is utilized, the higher the penalization of the spatial
distance of a customer-pair. If the relative capacity consumption of customer demands is insignificant (i.e., di+dj
Q ≃ 0),
both time windows [ei
, li
] and [ej , lj ] are not restrictive, and the travel time ti,j between the two vertices is short (i.e.,
hi,j = 0 and fi,j ≃ lw − ew), then Sstd
i,j ≈ Ss
i,j ≈ C(ei,j ).
Sstd
i,j = Ss
i,j · (2 −
fi,j − hi,j
lw − ew
+
di + dj
Q
) (13)
4.1.2 Clustering algorithms:
Based on τi where i ∈ Vc and Sstd
i,j , Vc is split into q different subsets Vc = {Vp} where p = 1, . . . , q. The number
of clusters q is set so that the number of customers is within the range the chosen solution algorithm performs most
efficiently in each subset. We define q as a hyperparameter, as no evaluation metric exists that can be used to optimize
q in the context of vehicle routing. As our similarity measure is directional, i.e., Sstd
i,j ̸= Sstd
j,i , but in clustering a
symmetric similarity score is required, we take the minimum (14) as clustering metric. By taking the minimum, we
ensure that the similarity measure always represents the arc of a pair of vertices contributing best to the underlying
routing problem.
S
std
i,j = min{Sstd
i,j , Sstd
j,i } (14)
For illustration of the DRI, we test three different clustering algorithms: partitional k-medoids and fuzzy c-medoids,
and hierarchical agglomerative clustering. The well-known k-medoids clustering is used as a baseline. The fuzzy
c-medoids approach is chosen, as it generates more relational data between subproblems from which the improvement
phase can leverage. We use the medoids versions (i.e., the clusters are represented by an actual customer) as they allow
for better interpretability of similarities between vertices based on S
std
i,j . We implement agglomerative clustering as it
mimics the NN heuristic. The algorithms and their suitability for the decomposition phase of the DRI are discussed in
the following.
K-medoids (Park and Jun 2009) minimizes the sum of distances from the customers of each cluster to the cluster
medoid mp - i.e., the customer vertex most centrally located in the cluster.
minXq
p=1
X
i∈Vp
S
std
i,mp
(15)
6
Initially, q cluster medoids are defined that are most similar to all other vertices (16).
vi =
X
j∈Vc
S
std
i,j
P
l∈Vc S
std
j,l
∀ i ∈ Vc (16)
Subsequently, customers are assigned to clusters. A vertex i forms the cluster Vp with all vertices most similar to mp
based on S
std
i,mp
. Then, the cluster medoids are updated following (17). This procedure is repeated until no medoid
changes between two consecutive iterations.
mp = arg min
i∈Vp
(
X
j∈Vp
S
std
i,j ), p = 1, . . . , q (17)
The pseudocode of the k-medoids clustering is presented in Algorithm 1 in the Appendix. It is a straightforward and
efficient partitional clustering approach. However, as the proposed algorithm is a local heuristic, allocating customers
into subsets may vary if an alternative strategy for the initial medoids selection is chosen. We address this limitation in
the improvement phase by refining customer allocations to routes in the overall solution.
Fuzzy c-medoids is based on fuzzy c-means of Bezdek (1981) and calculates the degree of membership µi,Vp
between all a vertex-cluster combination (18).
µi,Vp =
1
Pq
g=1(
S
std
i,mp
S
std
i,mg
)
2
κ−1
(18)
The matrix U = (µi,Vp
) where i = 1, . . . , n and p = 1, . . . , q holds all µi,Vp
. The objective in fuzzy c-medoids
clustering is minimizing the variance of vertex features within clusters (19). Like in k-medoids, clusters are represented
by their medoids. However, in fuzzy c-medoids, the vertices are not assigned to a specific cluster. The membership
degree merely indicates a customer vertex’s relative similarity to the cluster medoids. The parameter κ controls this
fuzziness of clusters. For κ ≃ 1, each vertex would be assigned exactly to one cluster.
min Xq
p=1
X
i∈Vc
µ
κ
i,Vp
· S
std
i,mp
(19)
s.t.
Xq
p=1
µi,Vp = 1 ∀ i ∈ Vc (20)
1 ≤
Xn
i=1
µi,Vp ≤ n − 1, p = 1, . . . , q (21)
µi,Vp ∈ [0, 1], i ∈ Vc, p = 1, . . . , q (22)
(20) ensures that the sum of all degrees of memberships of a vertex i is equal to 1. (21) prevents the cluster Vp from
being empty or containing all vertices of Vc. The range of the degree of membership is given in (22). First, U
0
is
initialized with random values. Then, each cluster’s feature vector τp is calculated based on the weighted customer
feature vectors. The q cluster medoids are selected from all customers based on the STD similarity metric to the clusters’
feature vector. Subsequently, µi,Vp
is updated based on S
std
i,mp
. The algorithm terminates if no changes are larger
than a given ϵ in U between two consecutive iterations. The pseudocode of the fuzzy c-medoids method is presented
in Algorithm 2 in the Appendix. Different to k-medoids, fuzzy c-medoids performs a soft assignment of customers
to clusters. In the improvement phase, this is beneficial to identify potential routing improvements faster. Since U
determines the similarity of each customer to every cluster with regards to S
std
i,mp
, in LS, moves can be more efficiently
chosen based on the proximity data of customer vertices to other sub-routing problems. In the routing phase, customers
must be allocated to distinct subsets to create a sub-VRPTW Pp. Therefore, we assign each vertex in Vc to cluster Vp∗
where p
∗ = arg maxp
(µi,Vp
) and p = 1, . . . , q.
7
Agglomerative clustering (Anderberg 1973) is a bottom-up hierarchical clustering approach. Initially, each customer
i ∈ Vc represents its own cluster Vp where p = 1, . . . , n, i.e., |Vp| = 1. Then, larger customer subsets are created
by iteratively combining clusters until all vertices of Vc are allocated to q clusters. In every iteration, the cluster-pair
(Vp,Vg) is merged that is most similar with regards to the STD similarity metric (23). In case of a tie, (Vp, Vg) is chosen
randomly with equal probability.
(Vp, Vg) = arg min
p,g
(S
std
Vp,Vg
), p = 1, . . . , q, g = 1, . . . , q, p ̸= g (23)
Here, S
std
Vp,Vg
depends on the linkage method that determines the customer vertices representing the clusters. In single
linkage (24), the STD similarity of Vp and Vg equals the most similar vertex-pair i ∈ Vp and j ∈ Vg.
S
std
Vp,Vg = min
i∈Vp,j∈Vg
(S
std
i,j ) (24)
Conversely, in complete linkage (25), S
std
Vp,Vg
is equal to the similarity value of the most dissimilar vertex-pair i ∈ Vp
and j ∈ Vg between the Vp and Vg.
S
std
Vp,Vg = max
i∈Vp,j∈Vg
(S
std
i,j ) (25)
In average linkage (26), the average of S
std
i,j between all vertex-pair combinations i ∈ Vp and j ∈ Vg is defined as
S
std
Vp,Vg
.
S
std
Vp,Vg =
1
|Vp| · |Vg|
X
i∈Vp
X
j∈Vg
S
std
i,j (26)
The pseudocode of agglomerative clustering is presented in Algorithm 3 in the Appendix. Unlike k-medoid and fuzzy
c-medoids clustering, agglomerative clustering does not depend on any initialization strategy. The formation of clusters
solely depends on the chosen linkage method for the hierarchical approach. Single linkage shares similarities with
the NN heuristic for routing. However, this greedy approach may unevenly allocate customers to clusters, and thus,
sub-routing problems would vary significantly in size. We address this issue by adjusting the runtime limit for the
different sub-VRPTWs based on the number of customers included.
4.2 Routing phase
The stand-alone routing problems Pp (p = 1, . . . , q) are created by duplicating the depot w for every subproblem and
adding a customer subset Vp to each Pp. The total number of available vehicles m of I is split across the subproblems
in relation to the ratio of their demands and the total demand of the complete problem. A fleet Kp assigned to Pp is
calculated using the ceiling function (27). This fleet allocation strategy is most natural, assuming K is larger than the
minimum required fleet.
Kp = ⌈K ·
P
i∈Vp
di
P
i∈Vc
di
⌉ (27)
In the routing phase, each Pp is solved separately. Ultimately, any suitable solution algorithm can be applied to generate
a tour plan Rp. The overarching goal is to find near-optimal solutions with minimum required runtime. Thus, we use a
state-of-the-art metaheuristics in terms of solution quality and convergence rate for small and mid-size instances of
the VRPTW Let Θ be the overall runtime limit of the DRI and ν be the time needed to create the set of subproblems
{P1, . . . , Pq}. Then, the remaining time ∆ in (28) is split between the routing (29) and improvement phase (30) based
on the hyperparameter α.
∆ = Θ − ν (28)
Ω = α · ∆ (29)
Υ = (1 − α) · ∆ (30)
When solved sequentially, we allocate Ω to the subproblems in relation to the ratio of their size, i.e., the number of
customers in the subset p, and the size of the overall problem n using the floor function (31). Thus, the more customers
in a subproblem, the more computation time is assigned in the routing phase.
Ωp = ⌊Ω ·
Vp
n
⌋ (31)
8
4.3 Improvement phase
In the final step of the DRI, the improvement phase, we apply LS to efficiently eradicate potential inefficient routes
caused by the split of the customers in the decomposition phase.
4.3.1 Evaluating the subproblems solution quality:
We indicate whether a customer subset was solved efficiently separate from the others and which may improve when
routing decisions are reconsidered by combining the route plans of the subproblems by the following measurements.
Let ZRp
(32) be the total travel costs of route set Rp and let ZRp
(33) be the average travel costs per route of Pp.
Further, let uR be the utilization of a route R ∈ Rp (34).
ZRp =
X
R∈Rp
X
ei,j∈R
ci,j (32)
ZRp =
1
|Rp|
ZRp
(33)
uR =
P
i∈R di
Q
(34)
The higher the average route costs of a solution, the more customers are involved or the longer the distances between
customers. Therefore, it is less likely that the separate solution of the subproblem is efficiently contributing to the
overall solution. The lower a route’s utilization, the more likely it can be removed when its customers are assigned to
other vehicles. Thus, LS tries to improve R ∈ Rp with arg maxp
(ZRp
) first. The routes are ordered ascendingly based
on uR. Subsequently, all routes of Rp with the next highest value of ZRp
are similarly ordered. Consequently, the last
route LS is applied on is R = arg maxR(uR) of Rp with arg minp
(ZRp
).
4.3.2 Relational data of subproblems and customers:
Assuming that the routing phase yields individual near-optimal solutions for all Pp, LS should focus on inter-route
improvements between subproblems. Inter-route operators move a customer or a sequence of customers from one route
to another, i.e., multiple routes are modified simultaneously. We prune LS moves to potentially unfavorable routing
decisions between similar subproblems based on relational data obtained in the decomposition phase. An inter-route
operation is only applied on a route pair (R, R′
) where R ∈ Rp and R′ ∈ Rg and p ̸= g. Further, Pg must lay in the
vicinity Φp of Pp. Here, Φp is defined as the set of the ϕ nearest subproblems to Pp, i.e., Φp = {Pp, g = 1, .., ϕ}. The
distance between two subproblems Pp and Pg is measured based on S
std
Vp,Vg
. On the customer level, the vicinity Φi
is
a set of the φ most similar vertices of i based on S
std
i,j . If fuzzy c-medoids is used in the decomposition phase, LS is
also educated based on the degree of membership µi,Vp where i ∈ Vp, p = 1, . . . , q. A vertex i ∈ R is only applicable
for an inter-route move if µi,Vp ≤ ρ where ρ = [0, 1]. Consequently, moves are more focused on the borderlines of
subproblems.
4.3.3 Local search:
For inter-route operations, we exemplary use cross-over, relocate, swap, and the 2opt-heuristic. These operators have
proven their effectiveness in previous studies (e.g., Vidal et al. 2012, Arnold et al. 2019). Cross-over cuts the route-pair
at a certain position and swaps the tails of the routes. The relocate operator removes a vertex from one route and
inserts it at a specific position into another. In a swap move, two customer vertices of different routes switch places.
If an improvement is found, routes will be updated as their vertex assignment and sequencing have changed. After
every successful application of an inter-route operator, an intra-route operation is applied on each updated route R∗
.
Intra-route operators improve a single route by modifying the sequence of the customer vertices within a route. The
following intra-route operators are applicable in the DRI: swap and the 2opt-heuristic. The two search strategies
first-descent and steepest-descent are available for all LS operations. The first strategy accepts the first improvement
of a LS operation, returns the changes in the routing, and continues with another operation until it finds no further
improvement. The latter evaluates all available moves of an operation and returns the overall best before continuing
with another LS operation in the next iteration. LS either stops if no further improvement can be found for all possible
moves or its runtime limit Υ is reached. At the end of the improvement phase, all routes of the former subproblems are
combined to the final tour plan of the overall problem, i.e., RI = {R∗
1
, . . . , R∗
q }.
9
Figure 4 illustrates an inter-route operation for a fuzzy vertex i in R of P4. Its subproblem’s vicinity Φ4 includes the
sub-VRPTWs P1 and P2, i.e., ϕ = 2. Node j of route R′
lays within both vicinities Φ4 and Φi where φ = 2. Thus an
inter-route move between R ∈ P4 and R′ ∈ P2 is performed to evaluate the routing if a vertex j would have been
assigned to P4 rather than P2.

# Code reference

Algorithm 1 k-medoids
1: Initialization: Select q customer vertices following (16) as initial medoids.
2: repeat
3: Assign each vertex i to the closest cluster Vp∗ , where p
∗ = arg minp
(S
std
i,mp
).
4: Set customer i that is most similar to all customers of that cluster as new medoid following (17).
5: until {mp, p = 1, . . . , q}t = {mp, p = 1, . . . , q}t+1
6: return set of customer clusters {Vp}, p = 1, . . . , q
Algorithm 2 fuzzy c-medoids
1: Initialization: U
0
2: while U
r − U
r−1 < ϵ do ▷ Convergence of the degrees of membership
3: τp =
Pn
i=1 µi,Vp
· τi
, p = 1, . . . , q
4: mp = arg mini∈Vc
(S
std
i,p ), p = 1, . . . , q
5: updated µi,Vp ∀ i ∈ Vc, p = 1, . . . , q following (18)
6: return U
r
, {mp, p = 1, . . . , q}
Algorithm 3 agglomerative clustering
1: Let Vp = i ∀ i = 1, . . . , n and let V = {Vp} where p = 1, . . . , n
2: while |V| ≥ q do
3: Select cluster-pair (Vp, Vg) based on (23)
4: Vp∗ = Vp ∪ Vg
5: V∗ = V ∪ Vp∗ \ {Vp, Vg}
6: return set of customer clusters V∗