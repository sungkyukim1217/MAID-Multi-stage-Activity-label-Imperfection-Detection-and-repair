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
    """homo와 org가 공유하는 (pred,succ)가 각자의 context에서 차지하는 pct 합."""
    shared = set(homo_ctx) & set(org_ctx)
    homo_covered = sum(homo_ctx[k]['pct'] for k in shared)
    org_covered  = sum(org_ctx[k]['pct'] for k in shared)
    return {'shared': len(shared),
            'homo_covered_pct': round(homo_covered, 1),
            'org_covered_pct': round(org_covered, 1)}


def run_step2(current_df, res_s1, act_list,
              org_covered_min=20, homo_covered_min=5, cut_num=30):
    """res_s1 = {homonym: [candidate original 후보들]} (step1 출력) 를 받아,
    각 homonym 의 후보 originals 를 문맥(pred,succ) 겹침 기준으로 줄여서 반환."""
    print(">>> Running Step 2")
    df = current_df[current_df['activity'].isin(act_list)]   # ← 이 줄 추가
    need = set(res_s1) | {v for vs in res_s1.values() for v in vs}
    flow = get_flow(df, need)

    step2_output = {}
    for homo_act, org_candidates in res_s1.items():
        homo_ctx = flow.get(homo_act, {})
        matched = []
        for org_act in org_candidates:                 # 이 homonym 의 후보들만 검사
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
            step2_output[homo_act] = [org for org, _ in matched]   # activity 이름만

    print(f"    - homonym candidates: {len(step2_output)}")
    return step2_output
