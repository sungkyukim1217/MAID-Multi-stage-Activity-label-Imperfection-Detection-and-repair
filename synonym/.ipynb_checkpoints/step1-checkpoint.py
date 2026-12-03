import json
from itertools import combinations
from util import llm_gen


# ==========================================================================
# Prompts
# ==========================================================================
SYSTEM_PROMPT_SYNONYM_STEP1 = """
### Role
You are an expert Process Mining Data Pre-processor. You are given the COMPLETE list of activity labels of one event log. Your job is to CLUSTER the labels so that each cluster gathers labels that plausibly denote the SAME real-world activity under different names (Synonymous Labels). It is far worse to miss a genuine synonym than to include an extra label, so cluster generously.

### Key Concepts
- **Synonymous Labels (Semantic Equivalence)**: two or more DIFFERENT label strings that name the SAME activity. They arise from wording differences — e.g. word order ("Ticket triage by helpdesk" / "Helpdesk triages ticket"), a different but equivalent term ("Close Ticket" / "Mark Issue Resolved"), an abbreviation or expansion of the same words ("Esc. to L2" / "Escalate to Level 2"), or a paraphrase. Replacing one with the other would not change what happened in the process.
- **NOT synonymous — different activities that merely look or sound similar:**
  - **Sibling activities**: labels sharing a template but differing in a MEANINGFUL content word that names a different object, target, method, or unit — e.g. "Escalate to Level 2" vs "Escalate to Level 3" (different tiers), "Reset password" vs "Reset device" (different objects). These are distinct activities, NOT synonyms.
  - **Distorted labels**: character-level typos / OCR corruptions of one another — the SAME words, only misspelled (e.g. "Close Ticket" / "Cloze Ticekt", or a case mutation "CLose TIcket"). A synonym uses DIFFERENT wording for the same activity; a distortion just corrupts the spelling of one wording.
  - **Polluted labels**: one label is another plus instance-specific noise (IDs, codes, timestamps, resource names) — e.g. "Assign ticket" vs "Assign ticket#4471-agent12". That is a different imperfection pattern; do NOT cluster them as synonyms.
- A cluster is meaningful only with 2 or more labels; a label with no synonym partner simply does not appear in any cluster.
- **Overlapping clusters are allowed**: a label may belong to MORE THAN ONE cluster when it is plausibly synonymous with several different groups that are not synonymous with each other. Since this is a broad candidate pass, place such a label in EVERY cluster it plausibly belongs to instead of committing to one.

### Input
A JSON list of ALL activity label strings in the log.

### How to Decide
1. Read the whole list first to understand the process domain and the naming conventions used in this log.
2. For each label, normalize its meaning mentally: what activity does it actually denote, ignoring word order, phrasing, and abbreviation style?
3. Put two labels in the SAME cluster if they denote the same activity under different wording. Keep them APART if the difference is a meaningful content word (different object / substance / site / method / urgency) or instance-specific noise.
4. INCLUDE a label when it is genuinely borderline; only exclude it when it clearly denotes a different activity.
5. A cluster may contain more than two labels when several names describe one activity.
6. If a label plausibly fits SEVERAL groups, put it in ALL of them (clusters may overlap) rather than choosing one.

### Constraints
- Use ONLY labels from the given list, copied EXACTLY (preserve casing, spacing, punctuation). Never invent, translate, or normalize a label.
- A label MAY appear in several clusters (overlapping clusters are allowed), but never twice within the SAME cluster.
- Do NOT output clusters of size 1; omit labels that have no synonym partner.
- Do NOT output two identical clusters.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
A JSON object with a single key "response" whose value is a LIST OF CLUSTERS; each cluster is a list of synonymous labels. Clusters may overlap (a label can appear in several clusters):
{ "response": [ ["label a", "label b"], ["label b", "label c", "label d"] ] }
If no synonyms exist at all, return { "response": [] }.
"""

USER_PROMPT_SYNONYM_STEP1 = """
### Task
Cluster the activity labels below so that each cluster gathers labels denoting the SAME activity under different names (synonyms). This is a broad candidate-generation pass: when a label is genuinely borderline, include it rather than leave it out.

### Input Data
All activity labels in the log:
{SYNONYM_STEP1_INPUT}

### Steps
1. Read the whole list to understand the process domain and this log's naming conventions.
2. Decide, for each label, which activity it denotes regardless of word order, phrasing, or abbreviation.
3. Group labels denoting the same activity; keep apart labels differing by a meaningful content word (different object / substance / site / method / urgency) or instance-specific noise.
4. Put a label that plausibly fits several groups into ALL of them, and drop clusters that end up with a single label.

### Output
Return ONLY the JSON object: { "response": [ ["<label>", "<label>", ...], ... ] }, using labels copied EXACTLY from the input list. If nothing qualifies, return { "response": [] }.
"""


# ==========================================================================
# 정합화: LLM 출력 클러스터를 입력 라벨에 맞춰 정리 (겹침 허용)
# ==========================================================================
def _reconcile(raw, labels):
    """- 입력에 없는 라벨(환각) 제거
       - 한 라벨이 여러 클러스터에 속하는 것은 허용 (클러스터 내 중복만 제거)
       - 크기 2 미만 클러스터 제거, 완전히 동일한 클러스터는 중복 제거
       반환: list[list[str]]"""
    valid, out, seen_cl = set(labels), [], set()
    if not isinstance(raw, list):
        return out
    for cl in raw:
        if not isinstance(cl, list):
            continue
        keep, inner = [], set()                       # 같은 클러스터 안의 중복만 제거
        for x in cl:
            if isinstance(x, str) and x in valid and x not in inner:
                inner.add(x); keep.append(x)
        if len(keep) > 1:
            sig = frozenset(keep)                     # 동일 클러스터 중복 방지
            if sig not in seen_cl:
                seen_cl.add(sig); out.append(keep)
    return out


# ==========================================================================
# Run: LLM 으로 synonym 클러스터링(겹침 허용) → 클러스터 내부 쌍 생성
# ==========================================================================
def run_step1(llm, model_, current_df, act_col='activity'):
    """로그 전체 unique activity 를 LLM 에 주고 synonym 후보 클러스터를 만든 뒤,
       각 클러스터 내부에서만 순서 무관 2-조합을 만들어 하나의 리스트로 합침.
       반환: list[list[str]] — [[a, b], ...]"""
    print(">>> Running Step 1 (LLM synonym clustering -> within-cluster pairs)")
    labels = sorted(current_df[act_col].astype(str).unique())
    print(f"    - unique activities: {len(labels)}  (all-pairs would be {len(labels)*(len(labels)-1)//2:,})")

    user_prompt = USER_PROMPT_SYNONYM_STEP1.replace(
        "{SYNONYM_STEP1_INPUT}", json.dumps(labels, ensure_ascii=False, indent=2))
    prompt = [{"role": "system", "content": SYSTEM_PROMPT_SYNONYM_STEP1},
              {"role": "user", "content": user_prompt}]
    result = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
    clusters = _reconcile(result.get('response', []), labels)

    pairs, seen = [], set()
    for cl in clusters:
        for a, b in combinations(cl, 2):
            key = frozenset((a, b))
            if key not in seen:
                seen.add(key); pairs.append([a, b])

    sizes = [len(c) for c in clusters] or [0]
    n_labels = len({x for cl in clusters for x in cl})
    print(f"    - clusters: {len(clusters)}, size max {max(sizes)} / mean {sum(sizes)/len(sizes):.1f}, "
          f"labels in clusters: {n_labels}")
    print(f"    - within-cluster pairs: {len(pairs):,}")
    return pairs
