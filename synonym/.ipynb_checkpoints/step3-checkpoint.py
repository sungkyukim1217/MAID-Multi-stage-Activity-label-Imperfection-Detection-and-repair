import numpy as np
import pandas as pd
import pm4py
from collections import defaultdict


# ==========================================================================
# Predecessor / successor distributions (frequency, pct) per activity, from the DFG of a
# heuristics net
# ==========================================================================
def get_pred_succ(df, case_col='case_id', time_col='timestamp', act_col='activity'):
    """Compute, for every activity, its predecessor and successor distribution from the DFG
       ({(src,dst): freq}) of a pm4py heuristics net.
       Returns: (pred_flow, succ_flow)
         pred_flow[act] = {pred: {'frequency': f, 'pct': p}}   (p = share of that act's inflow, %)
         succ_flow[act] = {succ: {'frequency': f, 'pct': p}}   (p = share of that act's outflow, %)"""
    d = df[[case_col, time_col, act_col]].copy()
    d.rename(columns={case_col: "case:concept:name",
                      time_col: "time:timestamp",
                      act_col: "concept:name"}, inplace=True)
    d["time:timestamp"] = pd.to_datetime(d["time:timestamp"], errors="coerce")

    heu_net = pm4py.discover_heuristics_net(d)

    pred_c = defaultdict(dict)                     # dst -> {src: freq}
    succ_c = defaultdict(dict)                     # src -> {dst: freq}
    for (src, dst), freq in heu_net.dfg.items():
        pred_c[dst][src] = pred_c[dst].get(src, 0) + freq
        succ_c[src][dst] = succ_c[src].get(dst, 0) + freq

    def _to_pct(counter):
        total = sum(counter.values())
        if not total:
            return {}
        items = sorted(counter.items(), key=lambda kv: -kv[1])
        return {k: {'frequency': v, 'pct': round(v / total * 100, 1)} for k, v in items}

    acts = set(df[act_col].astype(str).unique()) | set(pred_c) | set(succ_c)
    pred_flow = {a: _to_pct(pred_c.get(a, {})) for a in acts}
    succ_flow = {a: _to_pct(succ_c.get(a, {})) for a in acts}
    return pred_flow, succ_flow


def _cos(d1, d2):
    """Cosine similarity of two sparse dicts (only shared neighbours contribute to the numerator)."""
    if not d1 or not d2:
        return 0.0
    dot = sum(v * d2.get(k, 0.0) for k, v in d1.items())
    n1 = np.sqrt(sum(v * v for v in d1.values()))
    n2 = np.sqrt(sum(v * v for v in d2.values()))
    return dot / (n1 * n2) if n1 and n2 else 0.0


def ctx_sim(a, b, P, S):
    """Mean of the predecessor cosine and the successor cosine (0-1)."""
    return 0.5 * _cos(P.get(a, {}), P.get(b, {})) + 0.5 * _cos(S.get(a, {}), S.get(b, {}))


# ==========================================================================
# Run: filter pairs by pred/succ context similarity (1 = identical context; below threshold is
#      dropped)
# ==========================================================================
def run_step3(current_df, res_s2, threshold=0.35,
              case_col='case_id', time_col='timestamp', act_col='activity'):
    """Drop every pair of res_s2 (pair list) whose two activities have a pred/succ distribution
       similarity below the threshold. Two names for one activity are used INSTEAD of one another,
       so cases traverse the same position under either name and their neighbour distributions
       overlap; two different activities that merely sound alike sit elsewhere in the flow.
       Returns: list[list[str]] - the surviving pairs"""
    print(">>> Running Step 3 (directly-follows context filter on candidate pairs)")
    pf, sf = get_pred_succ(current_df, case_col, time_col, act_col)
    P = {a: {n: v['pct'] for n, v in d.items()} for a, d in pf.items()}
    S = {a: {n: v['pct'] for n, v in d.items()} for a, d in sf.items()}

    kept = [[a, b] for a, b in res_s2 if ctx_sim(a, b, P, S) >= threshold]
    print(f"    - pairs: {len(res_s2):,} -> {len(kept):,}  |  context sim >= {threshold}")
    return kept
