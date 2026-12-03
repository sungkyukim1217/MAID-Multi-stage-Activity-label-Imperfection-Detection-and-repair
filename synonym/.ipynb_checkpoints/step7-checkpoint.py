import json
from collections import defaultdict
from tqdm import tqdm
from util import llm_gen
from synonym.step5 import build_context, _win, cluster_reps


# ==========================================================================
# Prompts
# ==========================================================================
SYSTEM_PROMPT_SYNONYM_STEP7 = """
### Role
You are an expert Process Mining Data Pre-processor. You are given ONE cluster of activity labels that were grouped as SYNONYMOUS — supposedly different names recording the SAME activity — and, for each label, how often it occurs in the log together with representative PROCESS VARIANTS showing where it sits. The cluster may contain intruders: labels that record a DIFFERENT activity. Identify every label in the cluster that does NOT belong.

### Key Concepts
- **Synonymous Labels**: DIFFERENT label strings recording the SAME activity. Being interchangeable names for one step, they play the SAME role in the process: whichever name is used, the work being done is the same and the surrounding steps serve the same purpose.
- **Process variant**: a window around ONE occurrence of the label — up to {W} activities before -> the CENTER -> up to {W} after; a single `<START>` or `<END>` marks a case boundary. The CENTER is the label itself and is written in [square brackets]; everything else in the window is a surrounding step. Each label is introduced by its name and how often it occurs in the log, followed by its representative windows, so together they describe where that label typically sits.
- **How to read a label's role from the variants**: read the surrounding steps as context and work out what role the label plays in the process — which part of the work it carries out, and what the steps around it are doing. That inferred role is what you compare across labels.
- **How to read the occurrence count**: it tells you how much evidence a label carries. A frequent label with many varied windows gives a reliable picture of its position; a rare label may show only one or two windows, which is thin evidence — so do not exclude a rare label merely because its few windows differ from the rest. Counts also hint at the naming split: synonyms of one activity often divide its occurrences between them.
- **Neighbour names are unreliable as strings**: the surrounding activities carry the same imperfection, so ONE real step may appear under SEVERAL different neighbour names. Do not require identical neighbour strings — interpret what each neighbour DENOTES and compare the roles at that level.
- **NOT synonymous — different activities that merely look or sound similar:**
  - Labels differing in a content word that names a different object, target, tier, or method.
  - The same activity plus a real qualifier that changes its scope or urgency.
  - One label being another plus instance-specific noise (IDs, codes, timestamps, resource names).

### Input
- The cluster: a JSON list of activity labels said to be synonymous.
- For each label of the cluster: its name, its occurrence count, and its representative process variants (the CENTER shown in [square brackets]).

### How to Decide
1. For each label, read its variants — the CENTER in [square brackets] is the label itself — and infer from the surrounding steps what role it plays in the process.
2. Read the labels together and judge which activity the cluster as a whole is about — the role shared by most of its members, weighing the frequent labels more since they carry more evidence.
3. Return every label whose meaning or role clearly does NOT match that shared activity.
4. Keep a label (do not return it) when the evidence is thin or ambiguous — in particular when its occurrence count is low and its few windows cannot settle the question. Only name the labels that clearly stand apart.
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

USER_PROMPT_SYNONYM_STEP7 = """
### Task
The activity labels below were grouped as synonyms of one another. Using their process variants to infer what role each label plays in the process, identify every label that does NOT belong — one that records a different activity from the rest.

### Input Data
- Cluster:
{CLUSTER}

- For each label: its occurrence count and representative process variants (each = up to {W} activities before -> [CENTER] -> up to {W} after; the CENTER in [square brackets] is the label itself; a single `<START>`/`<END>` marks a case boundary):
{VARIANTS}

### Steps
1. For each label, read its variants — the CENTER in [square brackets] is the label itself — and infer from the surrounding steps what role it plays in the process.
2. Decide which activity the cluster as a whole is about, from the role most of its members share, giving more weight to labels with a high occurrence count.
3. Return the labels whose meaning or role clearly departs from that shared activity; keep the rest, including rare labels whose few windows are inconclusive.

### Output
Return ONLY the JSON object: { "response": ["<label>", ...] }, using labels copied EXACTLY from the cluster. Return { "response": [] } if every label belongs.
"""


# ==========================================================================
# variant payload
# ==========================================================================
def _mark_center(rep, activity):
    """variant 문자열에서 CENTER(그 라벨)를 [대괄호]로 표시."""
    parts = [p.strip() for p in rep.split(' -> ')]
    a = str(activity)
    out, marked = [], False
    for p in parts:
        if p == a and not marked:                     # 첫 등장만 CENTER 로 표시
            out.append(f"[{p}]"); marked = True
        else:
            out.append(p)
    return " -> ".join(out)


def _fmt_cluster_variants(cluster, reps_of, freq=None):
    """클러스터의 각 라벨과 그 대표 variant 를 블록으로.
       헤더에 라벨명(+빈도), 각 variant 는 CENTER 를 [대괄호]로 표시."""
    blocks = []
    for a in cluster:
        reps = reps_of(str(a))
        n = f" (occurs {int(freq.get(a, 0))}x)" if freq is not None else ""
        head = f'Activity: "{a}"{n}  — process variants (CENTER = [{a}]):'
        body = "\n".join(f"    - {_mark_center(r, a)}" for r in reps) if reps else "    (none)"
        blocks.append(f"{head}\n{body}")
    return "\n\n".join(blocks)


def _build_user_prompt(cluster, reps_of, W, freq=None):
    return (USER_PROMPT_SYNONYM_STEP7
            .replace("{W}", str(W))
            .replace("{CLUSTER}", json.dumps(list(cluster), ensure_ascii=False, indent=2))
            .replace("{VARIANTS}", _fmt_cluster_variants(cluster, reps_of, freq)))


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
def preview_step7_input(current_df, clusters, idx=0, W=5, k_max=5, k_min=2,
                        case_col='case_id', time_col='timestamp', act_col='activity',
                        show_system=False):
    """clusters[idx] 에 대한 user prompt 를 출력. 반환: user_prompt 문자열."""
    print(">>> Step 7 input preview")
    print(f"    - 클러스터 수: {len(clusters)}")
    if not clusters:
        return None
    cluster = list(clusters[idx])
    print(f"    - 클러스터 #{idx} (라벨 {len(cluster)}개): {cluster}")
    print(f"    - W={W}, k_max={k_max}, k_min={k_min}\n")

    reps_of = _make_reps_of(current_df, W, k_max, k_min, case_col, time_col, act_col)
    freq = current_df[act_col].astype(str).value_counts()
    up = _build_user_prompt(cluster, reps_of, W, freq)
    if show_system:
        print("=" * 30, "SYSTEM", "=" * 30)
        print(SYSTEM_PROMPT_SYNONYM_STEP7.replace("{W}", str(W)))
    print("=" * 30, "USER", "=" * 30)
    print(up)
    return up


# ==========================================================================
# Run: 클러스터별로 synonym 이 아닌 라벨을 LLM 이 지목 → 그 라벨 제거
# ==========================================================================
def run_step7(llm, model_, current_df, clusters, W=5, k_max=5, k_min=2,
              case_col='case_id', time_col='timestamp', act_col='activity'):
    """clusters (이중 리스트)의 각 클러스터를 대표 process variant 와 함께 LLM 에 제시해
       'synonym 이 아닌 라벨'을 지목받고 제거. 남은 라벨이 2개 미만이면 그 클러스터는 드롭.
       반환: (정제된 클러스터 이중 리스트, {클러스터 인덱스: [제거된 라벨...]})"""
    print(">>> Running Step 7 (drop non-synonym members from each cluster)")
    system_content = SYSTEM_PROMPT_SYNONYM_STEP7.replace("{W}", str(W))
    reps_of = _make_reps_of(current_df, W, k_max, k_min, case_col, time_col, act_col)
    freq = current_df[act_col].astype(str).value_counts()

    out, removed = [], {}
    for i, cluster in enumerate(tqdm(clusters, desc="Step 7")):
        cluster = list(dict.fromkeys(cluster))
        if len(cluster) < 2:
            continue
        prompt = [{"role": "system", "content": system_content},
                  {"role": "user", "content": _build_user_prompt(cluster, reps_of, W, freq)}]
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
