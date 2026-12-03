from util import llm_gen
import pm4py
import pandas as pd
from collections import defaultdict
from itertools import combinations
import json
from tqdm import tqdm

def get_cluster_context(df: pd.DataFrame,
                        cluster: list,
                        dfg_thres: float = 0.00,
                        case_col: str = 'case_id',
                        time_col: str = 'timestamp',
                        act_col: str = 'activity',
                        include_terminals: bool = True
                       ):
    """
    For each activity in ONE cluster, extract:
      - the activity and its occurrence frequency (event count),
      - its immediate predecessors with their directly-follows frequencies,
      - its immediate successors with their directly-follows frequencies.
    Unlike get_synonym_context (which drops counts and returns bare name lists),
    this keeps every frequency so the LLM can weigh dominant vs. minor neighbors.
    """

    # 1) pm4py-compatible frame -> discover DFG (raw counts + start/end counts)
    df_pm4py = df[[case_col, time_col, act_col]].copy()
    df_pm4py.rename(columns={
        case_col: "case:concept:name",
        time_col: "time:timestamp",
        act_col:  "concept:name"
    }, inplace=True)
    df_pm4py["time:timestamp"] = pd.to_datetime(df_pm4py["time:timestamp"], errors="coerce")
    dfg, start_activities, end_activities = pm4py.discover_dfg(df_pm4py)

    # 2) per-activity occurrence count straight from the raw log
    act_counts = df[act_col].value_counts().to_dict()

    def get_activity_context(activity):
        # incoming arcs (X -> activity) and outgoing arcs (activity -> Y)
        predecessors = {src: cnt for (src, tgt), cnt in dfg.items() if tgt == activity}
        successors   = {tgt: cnt for (src, tgt), cnt in dfg.items() if src == activity}

        # treat trace start/end as pseudo-neighbors so boundary behavior is visible
        if include_terminals:
            if activity in start_activities:
                predecessors['[START]'] = start_activities[activity]
            if activity in end_activities:
                successors['[END]'] = end_activities[activity]

        total_pred = sum(predecessors.values())
        total_succ = sum(successors.values())

        def to_list(dist, total):
            out = []
            for name, cnt in dist.items():
                share = (cnt / total) if total else 0.0
                if share >= dfg_thres:
                    out.append({'activity': name,
                                'frequency': cnt,
                                'ratio': round(share, 3)})
            out.sort(key=lambda x: x['frequency'], reverse=True)
            return out

        return to_list(predecessors, total_pred), to_list(successors, total_succ)

    flow_data_list = []
    for act in cluster:                      # cluster 순서 그대로 유지 (첫 원소=canonical 가정)
        pred, succ = get_activity_context(act)
        flow_data_list.append({
            'activity': act,
            'frequency': act_counts.get(act, 0),
            'predecessors': pred,
            'successors': succ
        })

    return json.dumps(flow_data_list, indent=2, ensure_ascii=False)

def run_step4(llm, model_, llm_repetition, step3_output, df, sys_prompt, user_prompt_tmpl):
    print(f">>> Running Step 4 (pairwise re-verification) with {llm_repetition} repetitions...")
    candidate_pairs = json.loads(step3_output) if isinstance(step3_output, str) else step3_output
    candidate_pairs = [tuple(p) for p in candidate_pairs]

    activities = sorted({act for pair in candidate_pairs for act in pair})
    ctx_by_act = {e['activity']: e for e in json.loads(get_cluster_context(df, activities))}

    threshold = llm_repetition / 2
    synonym_pairs = []

    pbar = tqdm(candidate_pairs, desc="Verifying pairs", unit="pair")
    for a, b in pbar:
        pbar.set_postfix_str(f"{a} ~ {b}")
        ctx_a = json.dumps(ctx_by_act[a], indent=2, ensure_ascii=False)
        ctx_b = json.dumps(ctx_by_act[b], indent=2, ensure_ascii=False)
        user_prompt = user_prompt_tmpl.format(SYNONYM_STEP4_INPUT_A=ctx_a, SYNONYM_STEP4_INPUT_B=ctx_b)
        prompt = [{"role": "system", "content": sys_prompt},
                  {"role": "user", "content": user_prompt}]

        votes = 0
        for i in range(llm_repetition):
            result = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
            if isinstance(result, dict) and result.get('is_synonym') is True:
                votes += 1

            remaining = llm_repetition - (i + 1)
            if votes >= threshold:           # 통과 확정 → 조기 종료
                break
            if votes + remaining < threshold:  # 탈락 확정 → 조기 종료
                break

        if votes >= threshold:
            synonym_pairs.append([a, b])

    print(f">>> Confirmed {len(synonym_pairs)} pairs:", synonym_pairs)
    return synonym_pairs
