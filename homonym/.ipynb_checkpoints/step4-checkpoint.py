from collections import defaultdict, Counter
import pandas as pd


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


def total_covered(key_pairs_pct, members, flow_data):
    """members가 덮는 (pred,succ) 합집합의 homonym pct 합."""
    covered = set()
    for m in members:
        if m in flow_data:
            covered |= (set(flow_data[m]) & set(key_pairs_pct))
    return sum(key_pairs_pct[p] for p in covered)
    


def run_step4(current_df, step3_output, act_list, total_min=50):
    print(">>> Running Step 4")
    current_df = current_df[current_df['activity'].isin(act_list)]   # ← 이 줄 추가
    flow_data = get_flow(current_df)
    step4_output = {}                     # defaultdict → 일반 dict
    homo_org_dict = {k: list(v) for k, v in step3_output.items()}
    # --- (1) 합계 커버리지가 total_min 미만인 key 삭제 ---
    to_delete = []
    for key, values in homo_org_dict.items():
        if key not in flow_data:
            to_delete.append(key)
            continue
        k_flow = flow_data[key]
        k_pairs = set(k_flow)
        used = set()
        total = 0.0
        for v in values:
            if v not in flow_data:
                continue
            shared = set(flow_data[v]) & k_pairs
            new = shared - used
            used |= new
            total += sum(k_flow[p]['pct'] for p in new)
        if total < total_min:
            to_delete.append(key)

    for k in to_delete:
        del homo_org_dict[k]

    for key, values in homo_org_dict.items():
        key_pairs_pct = {p: info['pct'] for p, info in flow_data[key].items()}
        members = [v for v in values if v in flow_data]
    
        # homonym_covered 오름차순 정렬 (작게 기여하는 애가 앞)
        def homo_cov(v):
            shared = set(flow_data[v]) & set(key_pairs_pct)
            return sum(key_pairs_pct[p] for p in shared)
        members.sort(key=homo_cov)
    
        base_total = total_covered(key_pairs_pct, members, flow_data)
        changed = True
        while changed and len(members) > 2:
            changed = False
            for v in members:                      # 이미 오름차순
                remaining = [x for x in members if x != v]
                if len(remaining) < 2:
                    continue
                if total_covered(key_pairs_pct, remaining, flow_data) >= base_total - 1e-9:
                    members = remaining
                    changed = True
                    break
        step4_output[key] = members
        
    print(f"    - remaining homonyms: {len(step4_output)}")
    return step4_output