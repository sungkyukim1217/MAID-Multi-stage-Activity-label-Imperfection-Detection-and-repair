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

    # 휴리스틱스 넷 도출
    heu_net = pm4py.discover_heuristics_net(df_pm4py)
    
    # 각 액티비티별 선행(predecessor) 및 후행(successor) 셋 초기화
    pred_count = defaultdict(set)
    succ_count = defaultdict(set)
    
    # heu_net.dfg는 {(source, destination): frequency} 형태의 딕셔너리입니다.
    for (src, dst), freq in heu_net.dfg.items():
        pred_count[dst].add(src)   # dst 입장에서는 src가 선행 액티비티
        succ_count[src].add(dst)   # src 입장에서는 dst가 후행 액티비티
        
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
    """각 activity 의 incoming(pred 종류)/outgoing(succ 종류) arc 수와 그 평균 계산."""
    all_activities = set(pred_count.keys()) | set(succ_count.keys())
    in_counts = {act: len(pred_count[act]) for act in all_activities}
    out_counts = {act: len(succ_count[act]) for act in all_activities}
    avg_in = sum(in_counts.values()) / len(all_activities)
    avg_out = sum(out_counts.values()) / len(all_activities)
    return in_counts, out_counts, avg_in, avg_out


def get_multi_neighbors(pred_count, succ_count):
    """incoming 또는 outgoing 이 로그 평균보다 큰 activity 집합."""
    in_counts, out_counts, avg_in, avg_out = get_arc_counts(pred_count, succ_count)
    multi = {act for act in in_counts
             if in_counts[act] > avg_in or out_counts[act] > avg_out}
    return multi#, avg_in, avg_out


    
def run_step1(df, min_case_ratio=0.00, case_col='case_id', time_col='timestamp', act_col='activity'):
    print(">>> Running Step 1")

    # 필터 1: 전체 케이스의 min_case_ratio 이상 케이스에 등장 (rare activity 제거)
    n_cases = df[case_col].nunique()
    case_cov = df.groupby(act_col)[case_col].nunique()
    common_enough = set(case_cov[case_cov >= n_cases * min_case_ratio].index)

    # rare activity 제거한 로그로 neighbor 계산 (rare 가 이웃으로 카운트되지 않도록)
    df_common = df[df[act_col].isin(common_enough)].copy()
    pred_count, succ_count = get_neighbors_counts(df_common, case_col, time_col, act_col)
    # 필터 2: 한 케이스에 2번 이상 등장
    #counts = df.groupby([case_col, act_col]).size().reset_index(name='count')
    #appearing_twice = set(counts[counts['count'] >= 2][act_col].unique())

    # 필터 2: predecessor or successors 2개 이상
  #  multi_pred = {act for act, preds in pred_count.items() if len(preds) >= 2}
    #all_activities = set(pred_count.keys()) | set(succ_count.keys())
   # multi_neighbors = {
    #    act for act in all_activities 
    #    if len(pred_count[act]) >= 2 or len(succ_count[act]) >= 2
   # }

    # 필터 2: incoming 또는 outgoing 이 로그 평균 초과
    multi_neighbors = get_multi_neighbors(pred_count, succ_count)

    # 필터 1만 통과 (original 후보)
    common_act_list = sorted(common_enough)
    # 둘 다 통과 (homonym 후보)
    candidate_homonym_list = sorted(common_enough & multi_neighbors)

    # step1_output: 각 homonym 후보(key)에 common_act_list 를 값으로 매핑
    # list(...) 로 key 마다 독립 복사본 부여 (downstream 에서 리스트를 mutate 해도 서로 간섭 X)
    step1_output = {homonym: list(common_act_list) for homonym in candidate_homonym_list}

    print(f"    - Total activities: {df[act_col].nunique()}")
    print(f"    - common activities (>={min_case_ratio:.1%}): {len(common_act_list)}")
    print(f"    - homonym candidates: {len(step1_output)}")
    return step1_output, common_act_list, candidate_homonym_list
