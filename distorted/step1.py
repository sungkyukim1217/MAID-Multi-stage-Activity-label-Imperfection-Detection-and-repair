import math
from rapidfuzz.distance import DamerauLevenshtein as DL
import pandas as pd


# ==========================================================================
# 1) Candidate near-duplicate label pairs (distortion candidates)
# ==========================================================================
def distorted_candidates(df, base, act_col='activity'):
    """Near-duplicate activity label pairs.
       budget (allowed edit distance) = max(1, round(log_base(max(len_a, len_b))))
       - Logarithmic scale: the budget grows slowly with length, so short labels are not
         over-connected while long labels are still allowed several edits.
       - Clamped to at least 1.
       Returns columns: a, n_a, b, n_b, dist, sim
         a/b   = the label pair,  n_a/n_b = occurrence count of each label
         dist  = Damerau-Levenshtein edit distance,  sim = normalized similarity (0-1)"""
    vc    = df[act_col].value_counts()
    names = vc.index.tolist()
    lens  = [len(n) for n in names]
    rows = []
    for i, a in enumerate(names):
        la = lens[i]
        for j in range(i + 1, len(names)):
            b, lb  = names[j], lens[j]
            budget = max(1, round(math.log(max(la, lb, 1), base)))   # log_base(longer label length), floored at 1
            d = DL.distance(a, b, score_cutoff=budget)          # early exit once the budget is exceeded
            if d <= budget:
                rows.append((a, vc[a], b, vc[b], d, round(DL.normalized_similarity(a, b), 3)))
    cand = pd.DataFrame(rows, columns=['a', 'n_a', 'b', 'n_b', 'dist', 'sim'])
    return cand.sort_values(['dist', 'sim'], ascending=[True, False]).reset_index(drop=True)


# ==========================================================================
# 2) Candidate pairs -> groups (overlap-permitting, no merging)
# ==========================================================================
def build_overlapping_groups(pairs):
    """Chain near-duplicate pairs into groups.
       - (A,B),(B,C),(B,D) -> {A,B,C,D}
       - Groups sharing a node are NOT merged; a new node is added to every group that
         already holds one of its endpoints:
         given {A,B,C,D},{D,E,F,G}, the pair (D,H) -> {A,B,C,D,H},{D,E,F,G,H}"""
    groups = []                                         # list of sets
    for x, y in pairs:
        hit = [g for g in groups if (x in g) or (y in g)]   # every group already holding x or y
        if hit:
            for g in hit:                               # add x and y to all of them
                g.add(x); g.add(y)
        else:
            groups.append({x, y})                       # unseen pair -> start a new group
    out = []                                             # drop exact duplicates only
    for g in groups:
        if g not in out:
            out.append(g)
    return out


# ==========================================================================
# Run: build candidate pairs -> overlap-permitting grouping
# ==========================================================================
def run_step1(current_df, base=1.5, act_col='activity'):
    """Step 1: generate distortion candidate pairs and chain them into overlapping groups.
       budget = max(1, round(log_base(longer label length))), base=1.5.
       Returns: groups (list of sets) - each set is a bundle of labels linked by near-duplicate
       spelling; a label may appear in several groups."""
    print(">>> Running Step 1 (edit-distance candidate pairing under a length-adaptive budget)")
    cand   = distorted_candidates(current_df, base=base, act_col=act_col)
    pairs  = list(zip(cand['a'], cand['b']))
    groups = build_overlapping_groups(pairs)
    print(f"    - candidate pairs: {len(cand):,}  |  groups: {len(groups):,}")
    return groups
