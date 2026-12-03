# ==========================================================================
# Step 3: boiler-plate root → polluted 변형 매칭 (부분문자열 포함, LLM 불필요)
# ==========================================================================
def run_step3(res_s2, current_df, act_col='activity'):
    """res_s2 (step2의 boiler-plate root 리스트)의 각 root 를 key 로 만들고,
       current_df 의 activity 중 그 root 를 '형태를 유지한 채' 부분문자열로 포함하는
       (앞/중간/뒤 어디든) activity 들을 polluted 변형으로 value 에 매칭.
       단, root 와 정확히 일치하는 activity 는 제외한다.
       반환: {root: [polluted activity, ...]}  (변형이 하나도 없는 root 는 제외)."""
    print(">>> Running Step 3 (root → polluted variants by substring containment)")
    acts = current_df[act_col].astype(str).unique().tolist()
    result = {}
    for root in dict.fromkeys(str(r) for r in res_s2):        # 중복 root 제거(순서 유지)
        if not root:
            continue
        variants = sorted(a for a in acts if root in a and a != root)  # 포함하되 완전일치 제외
        if variants:                                          # 변형이 있는 root 만 pollution 으로
            result[root] = variants
    print(f"    - polluted roots matched: {len(result)}")
    return result
