import json
import pandas as pd
import pm4py
from collections import defaultdict


# ==========================================================================
# 1) heuristics net 의 DFG 로 각 activity 의 pred / succ 분포(frequency, pct) 계산
# ==========================================================================
def get_pred_succ(df, case_col='case_id', time_col='timestamp', act_col='activity'):
    """pm4py heuristics net 의 DFG({(src,dst): freq})로 각 activity 의
       pred 분포 / succ 분포를 계산.
       반환: (pred_flow, succ_flow)
         pred_flow[act] = {pred: {'frequency': f, 'pct': p}}   (p = 그 act 의 전체 입력 중 비중 %)
         succ_flow[act] = {succ: {'frequency': f, 'pct': p}}   (p = 그 act 의 전체 출력 중 비중 %)"""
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


# ==========================================================================
# 2) 클러스터 하나의 LLM 입력 payload 구성 (pred/succ 각각 상위 top_k 만)
# ==========================================================================
def build_cluster_payload(cluster, pred_flow, succ_flow, top_k=10):
    """클러스터의 각 activity 에 대해 pred / succ 를 비중(pct) 내림차순 top_k 개까지만 담은 payload.
       반환: [{'activity':..., 'predecessors':[{'activity','frequency','pct'},...],
                                 'successors':[...]}, ...]"""
    def _top(flow, act):
        items = list(flow.get(act, {}).items())[:top_k]        # 이미 pct 내림차순 정렬됨
        return [{'activity': k, 'frequency': v['frequency'], 'pct': v['pct']} for k, v in items]

    return [{'activity': a,
             'predecessors': _top(pred_flow, a),
             'successors':   _top(succ_flow, a)} for a in cluster]


def format_payload(payload):
    """payload 를 사람이 읽기 좋은 텍스트로 (프롬프트 삽입용 미리보기)."""
    lines = []
    for item in payload:
        lines.append(f"- Activity: {item['activity']}")
        for side, key in (("Predecessors", 'predecessors'), ("Successors", 'successors')):
            if item[key]:
                inner = ", ".join(f"{p['activity']} ({p['frequency']}, {p['pct']}%)" for p in item[key])
            else:
                inner = "(none)"
            lines.append(f"    {side}: {inner}")
    return "\n".join(lines)


# ==========================================================================
# 미리보기: 한 로그의 특정 클러스터에 대한 LLM 입력 정보 확인
# ==========================================================================
def preview_cluster_input(current_df, clusters, idx=0, top_k=10,
                          case_col='case_id', time_col='timestamp', act_col='activity',
                          as_json=False):
    """clusters[idx] 에 대해 LLM 에 들어갈 pred/succ 정보를 만들어 출력.
       반환: payload (list[dict])"""
    print(f">>> Step 2 input preview (cluster #{idx}, top_k={top_k})")
    pred_flow, succ_flow = get_pred_succ(current_df, case_col, time_col, act_col)
    cluster = list(clusters[idx])
    print(f"    - cluster size: {len(cluster)}\n")
    payload = build_cluster_payload(cluster, pred_flow, succ_flow, top_k=top_k)
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(format_payload(payload))
    return payload
