def check_values_or(df, homo_org_pairs, case_col='case_id', act_col='activity'):
    case_acts = df.groupby(case_col)[act_col].agg(set)
    all_cases = list(case_acts.index)
    result = {}
    for key, values in homo_org_pairs.items():
        rows = {}
        for v in values:
            union  = [c for c in all_cases if key in case_acts[c] or v in case_acts[c]]  # H or V
            wo_key = [c for c in union if key not in case_acts[c]]     # of those, without H (= V only)
            n_union = len(union)
            pct = len(wo_key) / n_union * 100 if n_union else 0
            rows[v] = {'n_union': n_union, 'c': len(wo_key), 'pct': pct}
        result[key] = rows
    return result


def run_step3(current_df, step2_output, pct_min=10):
    print(">>> Running Step 3 (independent-existence filter: the original also occurs without H)")
    stats = check_values_or(current_df, step2_output)   # reuse the shared statistic
    step3_output = {}
    for key, values in step2_output.items():
        kept = [v for v in values if stats[key][v]['pct'] >= pct_min]   # drop values below pct_min
        if len(kept) > 1:                                              # a key needs 2+ originals
            step3_output[key] = kept
    print(f"    - homonyms: {len(step3_output):,}  |  candidate originals: {sum(len(v) for v in step3_output.values()):,}")
    return step3_output