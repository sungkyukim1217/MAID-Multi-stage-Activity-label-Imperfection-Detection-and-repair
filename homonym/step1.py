import pm4py
import pandas as pd
from collections import defaultdict

def get_neighbors_counts(df, case_col='case_id', time_col='timestamp', act_col='activity'):
    df_pm4py = df[[case_col, time_col, act_col]].copy()
    df_pm4py.rename(columns={
        case_col: "case:concept:name",
        time_col: "time:timestamp",
        act_col: "concept:name"
    }, inplace=True)
    df_pm4py["time:timestamp"] = pd.to_datetime(df_pm4py["time:timestamp"], errors="coerce")

    # discover the heuristics net
    heu_net = pm4py.discover_heuristics_net(df_pm4py)
    
    # predecessor / successor sets per activity
    pred_count = defaultdict(set)
    succ_count = defaultdict(set)
    
    # heu_net.dfg is a dict of the form {(source, destination): frequency}
    for (src, dst), freq in heu_net.dfg.items():
        pred_count[dst].add(src)   # from dst's point of view, src is a predecessor
        succ_count[src].add(dst)   # from src's point of view, dst is a successor
        
    return pred_count, succ_count


def get_predecessor_counts(df, case_col='case_id', time_col='timestamp', act_col='activity'):
    df_pm4py = df[[case_col, time_col, act_col]].copy()
    df_pm4py.rename(columns={
        case_col: "case:concept:name",
        time_col: "time:timestamp",
        act_col: "concept:name"
    }, inplace=True)
    df_pm4py["time:timestamp"] = pd.to_datetime(df_pm4py["time:timestamp"], errors="coerce")

    heu_net = pm4py.discover_heuristics_net(df_pm4py)
    pred_count = defaultdict(set)
    for (src, dst), freq in heu_net.dfg.items():
        pred_count[dst].add(src)
    return pred_count
    
def get_arc_counts(pred_count, succ_count):
    """Number of distinct incoming (predecessor) / outgoing (successor) arcs per activity,
       together with the log averages."""
    all_activities = set(pred_count.keys()) | set(succ_count.keys())
    in_counts = {act: len(pred_count[act]) for act in all_activities}
    out_counts = {act: len(succ_count[act]) for act in all_activities}
    avg_in = sum(in_counts.values()) / len(all_activities)
    avg_out = sum(out_counts.values()) / len(all_activities)
    return in_counts, out_counts, avg_in, avg_out


def get_multi_neighbors(pred_count, succ_count):
    """Activities whose incoming OR outgoing arc count exceeds the log average."""
    in_counts, out_counts, avg_in, avg_out = get_arc_counts(pred_count, succ_count)
    multi = {act for act in in_counts
             if in_counts[act] > avg_in or out_counts[act] > avg_out}
    return multi#, avg_in, avg_out


    
def run_step1(df, case_col='case_id', time_col='timestamp', act_col='activity'):
    print(">>> Running Step 1 (structural screening by control-flow arc diversity)")

    # arc diversity -> a label is a homonym candidate when its in- or out-degree is above average
    pred_count, succ_count = get_neighbors_counts(df, case_col, time_col, act_col)
    multi_neighbors = get_multi_neighbors(pred_count, succ_count)

    all_acts = set(df[act_col].unique())
    candidate_homonym_list = sorted(all_acts & multi_neighbors)   # homonym candidates

    print(f"    - activities: {len(all_acts):,}")
    print(f"    - homonym candidates: {len(candidate_homonym_list):,}  (arc diversity above log average)")
    return candidate_homonym_list
