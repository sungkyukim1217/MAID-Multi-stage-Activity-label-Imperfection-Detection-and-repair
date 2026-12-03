import pandas as pd
from collections import defaultdict, Counter


def get_flow(df, target_list=None, case_col='case_id', time_col='timestamp', act_col='activity'):
    df_sorted = df.sort_values([case_col, time_col])
    pair_counter = defaultdict(Counter)
    for cid, grp in df_sorted.groupby(case_col):
        acts = grp[act_col].tolist()
        for i, a in enumerate(acts):
            pred = acts[i-1] if i > 0 else 'START'
            succ = acts[i+1] if i < len(acts)-1 else 'END'
            pair_counter[a][(pred, succ)] += 1
    target_set = set(target_list) if target_list is not None else None
    flow_data = {}
    for act in sorted(df[act_col].unique()):
        if target_set is not None and act not in target_set:
            continue
        pairs = pair_counter[act]
        total = sum(pairs.values())
        if not total:
            flow_data[act] = {}
            continue
        kept = {}
        for (pred, succ), f in pairs.most_common():
            kept[(pred, succ)] = {'frequency': f, 'pct': round(f / total * 100, 1)}
        flow_data[act] = kept
    return flow_data


def compare_weighted(homo_ctx, org_ctx):
    """Summed pct that the (pred, succ) pairs shared by homo and org take up in each of their
       own context distributions."""
    shared = set(homo_ctx) & set(org_ctx)
    homo_covered = sum(homo_ctx[k]['pct'] for k in shared)
    org_covered  = sum(org_ctx[k]['pct'] for k in shared)
    return {'shared': len(shared),
            'homo_covered_pct': round(homo_covered, 1),
            'org_covered_pct': round(org_covered, 1)}


def run_step2(current_df, cand_homonyms,
              org_covered_min=20, homo_covered_min=5, cut_num=30, act_col='activity'):
    """Take cand_homonyms (the step-1 candidate list) and, for each homonym, narrow its candidate
       originals (initially every label of the log) by shared (pred, succ) context."""
    print(">>> Running Step 2 (context-overlap filter on shared pred/succ pairs)")
    df = current_df
    all_acts = list(df[act_col].unique())              # candidate originals = every label of the log
    flow = get_flow(df)

    step2_output = {}
    for homo_act in cand_homonyms:
        homo_ctx = flow.get(homo_act, {})
        matched = []
        for org_act in all_acts:                       # test every label of the log as a candidate
            if org_act == homo_act:
                continue
            m = compare_weighted(homo_ctx, flow.get(org_act, {}))
            if (m['shared'] > 0
                    and m['org_covered_pct'] >= org_covered_min
                    and m['homo_covered_pct'] >= homo_covered_min):
                matched.append((org_act, m['org_covered_pct']))
        matched.sort(key=lambda x: x[1], reverse=True)
       # matched = matched[:cut_num]
        if len(matched) > 1:
            step2_output[homo_act] = [org for org, _ in matched]   # activity names only

    print(f"    - homonyms: {len(step2_output):,}  |  candidate originals: {sum(len(v) for v in step2_output.values()):,}")
    return step2_output
