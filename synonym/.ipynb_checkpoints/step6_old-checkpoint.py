import json
from itertools import combinations
from collections import defaultdict
import pandas as pd
import pm4py
from collections import Counter
from util import llm_gen


def get_cluster_context(df, cluster, dfg_thres=0.0,
                        case_col='case_id', time_col='timestamp', act_col='activity'):
    df_pm4py = df[[case_col, time_col, act_col]].copy()
    df_pm4py.rename(columns={case_col: "case:concept:name",
                             time_col: "time:timestamp",
                             act_col:  "concept:name"}, inplace=True)
    df_pm4py["time:timestamp"] = pd.to_datetime(df_pm4py["time:timestamp"], errors="coerce")
    dfg, start_activities, end_activities = pm4py.discover_dfg(df_pm4py)
    act_counts = df[act_col].value_counts().to_dict()

    def ctx(activity):
        predecessors = {src: cnt for (src, tgt), cnt in dfg.items() if tgt == activity}
        successors   = {tgt: cnt for (src, tgt), cnt in dfg.items() if src == activity}
        if activity in start_activities:
            predecessors['[START]'] = start_activities[activity]
        if activity in end_activities:
            successors['[END]'] = end_activities[activity]

        def to_list(dist):
            total = sum(dist.values())
            out = [{'activity': k, 'frequency': v, 'ratio': round(v / total, 3) if total else 0.0}
                   for k, v in dist.items() if (v / total if total else 0) >= dfg_thres]
            out.sort(key=lambda x: x['frequency'], reverse=True)
            return out

        return to_list(predecessors), to_list(successors)

    flow = []
    for act in cluster:
        pred, succ = ctx(act)
        flow.append({'activity': act, 'frequency': act_counts.get(act, 0),
                     'predecessors': pred, 'successors': succ})
    return json.dumps(flow, indent=2, ensure_ascii=False)


def get_group_context(df, group, exclude=None, dfg_thres=0.0,
                      case_col='case_id', time_col='timestamp', act_col='activity'):
    """Sum the per-member pred/succ counts of a group, merged by label."""
    exclude = set(exclude or [])
    members = [m for m in group if m not in exclude]

    df_pm4py = df[[case_col, time_col, act_col]].copy()
    df_pm4py.rename(columns={case_col: "case:concept:name",
                             time_col: "time:timestamp",
                             act_col:  "concept:name"}, inplace=True)
    df_pm4py["time:timestamp"] = pd.to_datetime(df_pm4py["time:timestamp"], errors="coerce")
    dfg, start_activities, end_activities = pm4py.discover_dfg(df_pm4py)
    act_counts = df[act_col].value_counts().to_dict()

    pred_sum, succ_sum = {}, {}
    for m in members:
        for (src, tgt), cnt in dfg.items():
            if tgt == m:
                pred_sum[src] = pred_sum.get(src, 0) + cnt
            if src == m:
                succ_sum[tgt] = succ_sum.get(tgt, 0) + cnt
        if m in start_activities:
            pred_sum['[START]'] = pred_sum.get('[START]', 0) + start_activities[m]
        if m in end_activities:
            succ_sum['[END]'] = succ_sum.get('[END]', 0) + end_activities[m]

    def to_list(dist):
        total = sum(dist.values())
        out = [{'activity': k, 'frequency': v, 'ratio': round(v / total, 3) if total else 0.0}
               for k, v in dist.items() if (v / total if total else 0) >= dfg_thres]
        out.sort(key=lambda x: x['frequency'], reverse=True)
        return out

    return {"group": list(members),
            "frequency": sum(act_counts.get(m, 0) for m in members),
            "predecessors": to_list(pred_sum), "successors": to_list(succ_sum)}


def run_step6(llm, model_, llm_repetition, step5_output, df, sys_prompt, user_prompt_tmpl):
    clusters = [list(c) for c in step5_output]

    # ---- overlap detection ----
    sets = [set(c) for c in clusters]
    act_to_clusters = defaultdict(list)
    for idx, c in enumerate(sets):
        for act in c:
            act_to_clusters[act].append(idx)
    shared_activities = {act: idxs for act, idxs in act_to_clusters.items() if len(idxs) > 1}

    if not shared_activities:
        print(">>> No shared activities across clusters.")
        return clusters      # ← 정제할 게 없으면 원본 클러스터 그대로 반환

    shared_profiles = {p['activity']: p
                       for p in json.loads(get_cluster_context(df, list(shared_activities)))}

    assignments = {}     # shared activity -> chosen cluster_index (majority vote)
    tasks = []
    threshold = llm_repetition / 2
    shared_set = set(shared_activities.keys())
    for act, idxs in shared_activities.items():
        blocks = []
        for ci in idxs:
            grp = get_group_context(df, clusters[ci], exclude=shared_set)
            ctx = json.dumps(grp, indent=2, ensure_ascii=False)
            blocks.append(f"### CANDIDATE CLUSTER (cluster_index={ci}, members={grp['group']})\n{ctx}")

        input1 = json.dumps(shared_profiles[act], indent=2, ensure_ascii=False)
        input2 = "\n\n".join(blocks)
        user_prompt = user_prompt_tmpl.format(
            SYNONYM_STEP6_INPUT_1=input1, SYNONYM_STEP6_INPUT_2=input2)
        prompt = [{"role": "system", "content": sys_prompt},
                  {"role": "user", "content": user_prompt}]

        votes = Counter()
        for i in range(llm_repetition):
            print(f"    '{act}' — rep {i+1}/{llm_repetition}", end="\r")
            result = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
            if isinstance(result, dict) and "response" in result:
                votes[result["response"]] += 1

        chosen = votes.most_common(1)[0][0] if votes else None
        assignments[act] = chosen
        tasks.append({"shared_activity": act, "cluster_indices": idxs,
                      "votes": dict(votes), "chosen": chosen})
        print(f"    '{act}': votes={dict(votes)} -> cluster {chosen}" + " " * 10)

        # chosen이 아닌 클러스터들에서 공유 activity 제거
        if chosen is not None and chosen in idxs:
            for ci in idxs:
                if ci != chosen and act in clusters[ci]:
                    clusters[ci].remove(act)
        else:
            print(f"    [warn] '{act}' not reassigned (chosen={chosen}); kept in all clusters")

    return clusters      # 정제된 이중 리스트를 그대로 반환
