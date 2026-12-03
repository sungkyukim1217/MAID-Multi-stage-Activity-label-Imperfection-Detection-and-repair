def check_values_or(df, homo_org_pairs, case_col='case_id', act_col='activity'):
    case_acts = df.groupby(case_col)[act_col].agg(set)
    all_cases = list(case_acts.index)
    result = {}
    for key, values in homo_org_pairs.items():
        rows = {}
        for v in values:
            union  = [c for c in all_cases if key in case_acts[c] or v in case_acts[c]]  # H 또는 V
            wo_key = [c for c in union if key not in case_acts[c]]     # 그중 H 없음 (= V만)
            n_union = len(union)
            pct = len(wo_key) / n_union * 100 if n_union else 0
            rows[v] = {'n_union': n_union, 'c': len(wo_key), 'pct': pct}
        result[key] = rows
    return result


def run_step3(current_df, step2_output, pct_min=10):
    print(">>> Running Step 3")
    stats = check_values_or(current_df, step2_output)   # 기존 함수 재사용
    step3_output = {}
    for key, values in step2_output.items():
        kept = [v for v in values if stats[key][v]['pct'] >= pct_min]   # pct_min 미만 value 제거
        if len(kept) > 1:                                              # value 1개 이하 key 제외
            step3_output[key] = kept
    print(f"    - remaining homonyms: {len(step3_output)}")
    return step3_output