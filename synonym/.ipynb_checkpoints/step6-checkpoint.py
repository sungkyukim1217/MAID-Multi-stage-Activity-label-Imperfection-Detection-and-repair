import json
from collections import defaultdict
from tqdm import tqdm
from util import llm_gen
from synonym.step5 import build_context, _win, cluster_reps


# ==========================================================================
# Prompts
# ==========================================================================
SYSTEM_PROMPT_SYNONYM_STEP6 = """
### Role
You are an expert Process Mining Data Pre-processor. You are given ONE cluster of activity labels that an upstream step grouped as SYNONYMOUS — supposedly different names recording the SAME activity — together with representative PROCESS VARIANTS of each label. The cluster may contain intruders: labels that record a DIFFERENT activity. Identify every label in the cluster that does NOT belong.

### Key Concepts
- **Synonymous Labels**: DIFFERENT label strings recording the SAME activity. Being interchangeable names for one step, they occupy the SAME position in the process: a case passes through that position under one name or another, surrounded by the same kind of steps.
- **Process variant**: a window around ONE occurrence of the label — up to {W} activities before -> the CENTER (the label itself) -> up to {W} after; a single `<START>` or `<END>` marks a case boundary. Several representative windows are shown per label, so together they describe where that label typically sits.
- **How to read a position from the variants**: infer it from (i) which activities typically PRECEDE and FOLLOW the center, (ii) where the center sits relative to `<START>`/`<END>` (early / middle / late in the case), and (iii) which stage of the overall workflow those surroundings belong to.
- **Neighbour names are unreliable as strings**: the surrounding activities carry the same imperfection, so ONE real step may appear under SEVERAL different neighbour names. Do not require identical neighbour strings — interpret what each neighbour DENOTES and compare the positions at that level.
- **Two labels recording the same activity rarely share a case**: since one is used instead of the other, they usually appear in DIFFERENT cases. Finding another cluster member sitting right next to the center, as a normal step of the same flow, is evidence that the two are different activities.
- **NOT synonymous — different activities that merely look or sound similar:**
  - Labels differing in a content word that names a different object, target, tier, or method.
  - The same activity plus a real qualifier that changes its scope or urgency.
  - One label being another plus instance-specific noise (IDs, codes, timestamps, resource names).

### Input
- The cluster: a JSON list of activity labels said to be synonymous.
- Representative process variants centered on each label of the cluster.

### How to Decide
1. For each label, read its variants and characterise the position it occupies in the process — what precedes and follows it, and where it sits in the case.
2. Read the labels together and judge which activity the cluster as a whole is about — the position shared by most of its members.
3. Return every label whose meaning or position clearly does NOT match that shared activity.
4. Keep a label (do not return it) when the evidence is thin or ambiguous; only name the labels that clearly stand apart.
5. Returning several labels is valid, and so is returning none when the whole cluster is coherent.

### Constraints
- Return names copied EXACTLY from the given cluster; never invent labels.
- Base the decision on the provided variants and the label names; do not invent context.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
A JSON object with a single key "response" holding the labels that are NOT synonymous with the rest:
{ "response": ["label a", "label b"] }   -> these do not belong
{ "response": [] }                        -> the whole cluster is coherent
"""

USER_PROMPT_SYNONYM_STEP6 = """
### Task
The activity labels below were grouped as synonyms of one another. Using their process variants, identify every label that does NOT belong — one that records a different activity from the rest.

### Input Data
- Cluster:
{CLUSTER}

- Process variants of each label (each = up to {W} activities before -> the label -> up to {W} after; a single `<START>`/`<END>` marks a case boundary):
{VARIANTS}

### Steps
1. For each label, read its variants and note where it sits in the process — its predecessors, successors and position in the case.
2. Decide which activity the cluster as a whole is about, from the position most of its members share.
3. Return the labels whose meaning or position clearly departs from that shared activity; keep the rest.

### Output
Return ONLY the JSON object: { "response": ["<label>", ...] }, using labels copied EXACTLY from the cluster. Return { "response": [] } if every label belongs.
"""


# ==========================================================================
# variant payload
# ==========================================================================
def _fmt_cluster_variants(cluster, reps_of):
    """클러스터의 각 라벨과 그 대표 variant 를 블록으로."""
    blocks = []
    for a in cluster:
        reps = reps_of(str(a))
        body = "\n".join(f"    - {r}" for r in reps) if reps else "    (none)"
        blocks.append(f"- {a}\n{body}")
    return "\n\n".join(blocks)


def _build_user_prompt(cluster, reps_of, W):
    return (USER_PROMPT_SYNONYM_STEP6
            .replace("{W}", str(W))
            .replace("{CLUSTER}", json.dumps(list(cluster), ensure_ascii=False, indent=2))
            .replace("{VARIANTS}", _fmt_cluster_variants(cluster, reps_of)))


def _make_reps_of(current_df, W, k_max, k_min, case_col, time_col, act_col):
    """라벨별 대표 variant 계산기 (캐시 포함)."""
    case_seq, occ = build_context(current_df, case_col, time_col, act_col)
    cache = {}
    def reps_of(a):
        if a not in cache:
            cache[a] = cluster_reps(_win(a, case_seq, occ, W), k_max=k_max, k_min=k_min)
        return cache[a]
    return reps_of


# ==========================================================================
# 미리보기: 특정 클러스터에 대한 LLM 입력 확인 (LLM 호출 없음)
# ==========================================================================
def preview_step6_input(current_df, clusters, idx=0, W=5, k_max=5, k_min=2,
                        case_col='case_id', time_col='timestamp', act_col='activity',
                        show_system=False):
    """clusters[idx] 에 대한 user prompt 를 출력. 반환: user_prompt 문자열."""
    print(">>> Step 6 input preview")
    print(f"    - 클러스터 수: {len(clusters)}")
    if not clusters:
        return None
    cluster = list(clusters[idx])
    print(f"    - 클러스터 #{idx} (라벨 {len(cluster)}개): {cluster}")
    print(f"    - W={W}, k_max={k_max}, k_min={k_min}\n")

    reps_of = _make_reps_of(current_df, W, k_max, k_min, case_col, time_col, act_col)
    up = _build_user_prompt(cluster, reps_of, W)
    if show_system:
        print("=" * 30, "SYSTEM", "=" * 30)
        print(SYSTEM_PROMPT_SYNONYM_STEP6.replace("{W}", str(W)))
    print("=" * 30, "USER", "=" * 30)
    print(up)
    return up


# ==========================================================================
# Run: 클러스터별로 synonym 이 아닌 라벨을 LLM 이 지목 → 그 라벨 제거
# ==========================================================================
def run_step6(llm, model_, current_df, clusters, W=5, k_max=5, k_min=2,
              case_col='case_id', time_col='timestamp', act_col='activity'):
    """clusters (이중 리스트)의 각 클러스터를 대표 process variant 와 함께 LLM 에 제시해
       'synonym 이 아닌 라벨'을 지목받고 제거. 남은 라벨이 2개 미만이면 그 클러스터는 드롭.
       반환: (정제된 클러스터 이중 리스트, {클러스터 인덱스: [제거된 라벨...]})"""
    print(">>> Running Step 6 (drop non-synonym members from each cluster)")
    system_content = SYSTEM_PROMPT_SYNONYM_STEP6.replace("{W}", str(W))
    reps_of = _make_reps_of(current_df, W, k_max, k_min, case_col, time_col, act_col)

    out, removed = [], {}
    for i, cluster in enumerate(tqdm(clusters, desc="Step 6")):
        cluster = list(dict.fromkeys(cluster))
        if len(cluster) < 2:
            continue
        prompt = [{"role": "system", "content": system_content},
                  {"role": "user", "content": _build_user_prompt(cluster, reps_of, W)}]
        res = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
        resp = res.get('response', [])
        drop = {x for x in resp if isinstance(x, str) and x in set(cluster)} \
            if isinstance(resp, list) else set()
        kept = [x for x in cluster if x not in drop]
        if drop:
            removed[i] = sorted(drop)
        if len(kept) > 1:
            out.append(kept)

    n_removed = sum(len(v) for v in removed.values())
    print(f"    - clusters: {len(clusters)} -> {len(out)},  removed labels: {n_removed}")
    return out, removed
