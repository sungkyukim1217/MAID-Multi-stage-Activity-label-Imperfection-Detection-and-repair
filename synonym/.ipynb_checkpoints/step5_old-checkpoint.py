import networkx as nx

def run_step5(step4_output):
    """
    Merge Step 4's confirmed synonym pairs into clusters using a CLIQUE rule:
    a set of activities forms a cluster only if EVERY pair among them is a
    confirmed synonym pair (a fully-connected subgraph). This is stricter than
    transitive (Union-Find) merging: A=B and A=C do NOT group {A,B,C} unless
    B=C is also present.

    Behavior:
    - Finds ALL maximal cliques. A large group that fails (one missing pair)
      naturally falls back to its smaller fully-connected subgroups.
    - Overlap is ALLOWED: if an activity belongs to more than one maximal clique
      (e.g. {A,B,C} and {A,D,E}), it appears in BOTH clusters. A later step is
      expected to disambiguate these.
    - Only clusters of size >= 2 are returned.
    """
    pairs = [tuple(p) for p in step4_output]

    # Undirected graph: nodes = activities, edges = confirmed synonym pairs.
    G = nx.Graph()
    G.add_edges_from(pairs)

    # All maximal cliques (every pair inside is connected); keep size >= 2.
    clusters = [sorted(c) for c in nx.find_cliques(G) if len(c) >= 2]

    # Optional: stable ordering (largest first, then alphabetical) for readability.
    clusters.sort(key=lambda c: (-len(c), c))

    print(">>> Final synonym clusters (overlap allowed):")
    for c in clusters:
        print("   ", c)
    return clusters