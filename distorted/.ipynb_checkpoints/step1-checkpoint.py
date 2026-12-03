import math
from rapidfuzz.distance import DamerauLevenshtein as DL
import pandas as pd


# ==========================================================================
# 1) 오타(distortion) 후보 near-duplicate 라벨 쌍 생성
# ==========================================================================
def distorted_candidates(df, base, act_col='activity'):
    """near-duplicate activity 라벨 쌍 후보.
       budget(편집거리 허용치) = max(1, round(log_base(max(len_a, len_b))))
       - 로그 스케일: 길이가 늘어도 budget 은 천천히 증가 → 짧은 라벨이 과하게 연결되는 것 방지.
       - 결과가 1 미만이면 1 로.
       반환 컬럼: a, n_a, b, n_b, dist, sim
         a/b   = 라벨 쌍,  n_a/n_b = 각 라벨 등장 횟수(빈도)
         dist  = Damerau-Levenshtein 편집거리,  sim = 정규화 유사도(0~1)"""
    vc    = df[act_col].value_counts()
    names = vc.index.tolist()
    lens  = [len(n) for n in names]
    rows = []
    for i, a in enumerate(names):
        la = lens[i]
        for j in range(i + 1, len(names)):
            b, lb  = names[j], lens[j]
            budget = max(1, round(math.log(max(la, lb, 1), base)))   # log_base(긴 라벨 길이), <1이면 1
            d = DL.distance(a, b, score_cutoff=budget)          # budget 초과 시 조기 종료
            if d <= budget:
                rows.append((a, vc[a], b, vc[b], d, round(DL.normalized_similarity(a, b), 3)))
    cand = pd.DataFrame(rows, columns=['a', 'n_a', 'b', 'n_b', 'dist', 'sim'])
    return cand.sort_values(['dist', 'sim'], ascending=[True, False]).reset_index(drop=True)


# ==========================================================================
# 2) 후보 쌍 → 그룹핑 (병합 없이 겹침 허용)
# ==========================================================================
def build_overlapping_groups(pairs):
    """near-duplicate 쌍들을 그룹으로 묶음.
       - (A,B),(B,C),(B,D) → {A,B,C,D}
       - 노드를 여러 그룹이 공유해도 병합하지 않고, 새 노드를 그 그룹들 전부에 추가:
         {A,B,C,D},{D,E,F,G} 상태에서 (D,H) → {A,B,C,D,H},{D,E,F,G,H}"""
    groups = []                                         # list of sets
    for x, y in pairs:
        hit = [g for g in groups if (x in g) or (y in g)]   # x나 y를 품은 모든 그룹
        if hit:
            for g in hit:                               # 그 그룹들 전부에 x, y 추가
                g.add(x); g.add(y)
        else:
            groups.append({x, y})                       # 처음 보는 쌍 → 새 그룹
    out = []                                             # 완전히 같은 그룹만 중복 제거
    for g in groups:
        if g not in out:
            out.append(g)
    return out


# ==========================================================================
# Run: 후보 쌍 생성 → 겹침 허용 그룹핑
# ==========================================================================
def run_step1(current_df, base=1.5, act_col='activity'):
    """Step 1: 오타 후보 쌍 생성 + 겹침 허용 그룹핑.
       budget = max(1, round(log_base(긴 라벨 길이))), base=1.5.
       반환: groups (list of sets) — 각 set = 서로 오타 관계로 묶인 라벨 무리"""
    print(">>> Running Step 1 (distortion candidate pairing + grouping)")
    cand   = distorted_candidates(current_df, base=base, act_col=act_col)
    pairs  = list(zip(cand['a'], cand['b']))
    groups = build_overlapping_groups(pairs)
    print(f"    - candidate pairs: {len(cand)},  groups: {len(groups)}")
    return groups
