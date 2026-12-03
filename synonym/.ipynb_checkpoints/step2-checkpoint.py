import json
import pandas as pd
import pm4py
from tqdm import tqdm
from collections import defaultdict
from util import llm_gen


# ==========================================================================
# Prompts
# ==========================================================================
SYSTEM_PROMPT_SYNONYM_STEP2 = """
### Role
You are an expert Process Mining Data Pre-processor. You are given ONE candidate cluster of activity labels that an upstream step grouped as possibly SYNONYMOUS (same activity, different names), together with each label's control-flow context (its predecessor and successor activities with frequencies and shares). That upstream grouping was deliberately broad, so the cluster may mix several distinct activities. Using the labels AND their control-flow context, REFINE the cluster: SPLIT it into one or more clusters that each gather genuine synonyms, and drop a label only when it clearly has no synonym partner here.

This is still a CANDIDATE stage — later steps apply stricter validation. So discarding a genuine synonym is much worse than leaving an extra label in: your main job is to SEPARATE distinct activities, not to prune aggressively.

### Key Concepts
- **Synonymous Labels (Semantic Equivalence)**: two or more DIFFERENT label strings naming the SAME activity — a different but equivalent term, different word order, or an abbreviation / paraphrase ("Close Ticket" / "Mark Issue Resolved"; "Esc. to L2" / "Escalate to Level 2"). Replacing one with the other would not change what happened in the process.
- **Control-flow context**: for each label, its predecessors (activities directly preceding it) and successors (activities directly following it), each with a frequency and a share (pct) of that label's total incoming / outgoing flow. Only the highest-share neighbors are listed.
- **Why context helps**: labels that are truly the same activity are INTERCHANGEABLE, so they sit at the SAME position in the process — they tend to share predecessors and successors, or to have very similar neighbor profiles. Labels that merely look or sound alike but are different activities usually occupy DIFFERENT positions, with little or no overlap in their neighbors.
- **NOT synonymous — different activities that merely look or sound similar:**
  - **Sibling activities**: labels sharing a template but differing in a content word that explicitly names a DIFFERENT object, target, tier, or method ("Escalate to Level 2" vs "Escalate to Level 3"; "Reset password" vs "Reset device"). These are distinct activities and belong to SEPARATE clusters.
  - **Qualified variants**: the same activity plus a real qualifier that changes its scope or urgency ("Restart server" vs "Restart server - emergency").
  - **Polluted labels**: one label is another plus instance-specific noise — IDs, codes, timestamps, resource names ("Assign ticket" vs "Assign ticket#4471-agent12"). A different imperfection pattern, not a synonym.
- A cluster is meaningful only with 2 or more labels. A label that has no synonym partner in this cluster is dropped from the output.

### Input
- The candidate cluster: a JSON list of activity labels.
- For each label in that cluster: its top predecessors and successors, each with frequency and share (pct).

### How to Decide
1. Read the labels together with their neighbor profiles to understand what each one denotes and WHERE it sits in the process.
2. Decide primarily on MEANING: do the names denote the same activity (wording differs, meaning does not)? Use the control-flow context as SUPPORTING evidence.
3. If the names clearly denote the same activity, keep them together even when their neighbor profiles are sparse or only partly overlapping. Separate them only when the context CLEARLY contradicts equivalence — the labels consistently occupy different positions with no meaningful neighbor overlap.
4. If the cluster in fact contains SEVERAL distinct activities, each with its own synonyms, split it into several clusters — one per activity. This splitting is your primary job.
5. Drop a label only when it clearly has no synonym partner among the others; drop a cluster that would be left with a single label.
6. When a label is genuinely borderline, KEEP it with the group it most plausibly belongs to rather than dropping it — a later step will validate it more strictly.
7. Context is supporting evidence, not proof: a shared position alone does not make two differently-meaning labels synonyms, and sparse neighbor data alone is never a reason to break apart labels whose names clearly denote the same activity.

### Constraints
- Use ONLY labels from the given cluster, copied EXACTLY (preserve casing, spacing, punctuation). Never invent, translate, or normalize a label.
- Each label may appear in AT MOST ONE output cluster; labels that belong nowhere are omitted entirely.
- Do NOT output clusters of size 1.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
A JSON object with a single key "response" whose value is a LIST OF CLUSTERS; each cluster is a list of labels that are genuine synonyms of one another:
{ "response": [ ["label a", "label b"], ["label c", "label d"] ] }
If no label in the cluster has a genuine synonym partner, return { "response": [] }.
"""

USER_PROMPT_SYNONYM_STEP2 = """
### Task
Refine the candidate synonym cluster below using the labels and their control-flow context: SPLIT it into clusters that each gather genuine synonyms, and drop a label only when it clearly has no synonym partner here. This is still a candidate stage — when a label is borderline, keep it rather than discard it.

### Input Data
- Candidate cluster:
{SYNONYM_STEP2_CLUSTER}

- Control-flow context of each label (top predecessors / successors with frequency and share):
{SYNONYM_STEP2_CONTEXT}

### Steps
1. Read each label together with its predecessors and successors to see what it denotes and where it sits in the process.
2. Group labels that denote the same activity, using the neighbor profiles as supporting evidence; separate labels that name a different object / target / tier / method, or whose context clearly contradicts equivalence.
3. Split the cluster into several clusters if it holds several distinct activities, each with its own synonyms.
4. Keep borderline labels with the group they most plausibly fit; drop only labels clearly left without a synonym partner, and drop any cluster of size 1.

### Output
Return ONLY the JSON object: { "response": [ ["<label>", "<label>", ...], ... ] }, using labels copied EXACTLY from the candidate cluster. If nothing qualifies, return { "response": [] }.
"""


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
    """payload 를 사람이 읽기 좋은 텍스트로 (프롬프트 삽입용)."""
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
# 정합화: LLM 출력 서브클러스터를 입력 클러스터에 맞춰 정리
# ==========================================================================
def _reconcile(raw, cluster):
    """- 입력 클러스터에 없는 라벨(환각) 제거
       - 한 라벨은 최초 등장 서브클러스터에만 유지 (중복 배정 방지)
       - 크기 2 미만 서브클러스터 제거
       반환: list[list[str]]"""
    valid, seen, out = set(cluster), set(), []
    if not isinstance(raw, list):
        return out
    for cl in raw:
        if not isinstance(cl, list):
            continue
        keep = [x for x in cl if isinstance(x, str) and x in valid and x not in seen]
        if len(keep) > 1:
            seen.update(keep)
            out.append(keep)
    return out


# ==========================================================================
# Run: 각 후보 클러스터를 문맥(pred/succ)과 함께 LLM 에 주고 정제/재분할
# ==========================================================================
def run_step2(llm, model_, current_df, res_s1, top_k=10,
              case_col='case_id', time_col='timestamp', act_col='activity'):
    """res_s1 (클러스터 이중 리스트)의 각 클러스터를, 각 라벨의 pred/succ 문맥과 함께 LLM 에 제시해
       동떨어진 라벨을 제거하고 필요하면 여러 클러스터로 재분할.
       한 activity 는 최종적으로 하나의 클러스터에만 속함(겹침 불가).
       반환: list[list[str]] — 정제된 클러스터(이중 리스트)."""
    print(">>> Running Step 2 (LLM cluster refinement with control-flow context)")
    pred_flow, succ_flow = get_pred_succ(current_df, case_col, time_col, act_col)

    out, used = [], set()                                    # used: 이미 어떤 클러스터에 배정된 라벨
    for cluster in tqdm(res_s1, desc="Step 2"):
        cluster = [x for x in dict.fromkeys(cluster) if x not in used]   # 이미 배정된 라벨 제외
        if len(cluster) < 2:
            continue
        payload = build_cluster_payload(cluster, pred_flow, succ_flow, top_k=top_k)
        user_prompt = (USER_PROMPT_SYNONYM_STEP2
                       .replace("{SYNONYM_STEP2_CLUSTER}", json.dumps(cluster, ensure_ascii=False, indent=2))
                       .replace("{SYNONYM_STEP2_CONTEXT}", format_payload(payload)))
        prompt = [{"role": "system", "content": SYSTEM_PROMPT_SYNONYM_STEP2},
                  {"role": "user", "content": user_prompt}]
        result = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
        for sub in _reconcile(result.get('response', []), cluster):
            out.append(sub); used.update(sub)                 # 한 라벨은 하나의 최종 클러스터에만

    n_labels = len({x for cl in out for x in cl})
    print(f"    - clusters: {len(res_s1)} -> {len(out)},  labels in clusters: {n_labels}")
    return out
