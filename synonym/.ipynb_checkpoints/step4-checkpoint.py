import json
from tqdm import tqdm
from util import llm_gen
from synonym.step3 import get_pred_succ


# ==========================================================================
# Prompts
# ==========================================================================
SYSTEM_PROMPT_SYNONYM_STEP4 = """
### Role
You are an expert Process Mining Data Pre-processor. You are given the COMPLETE list of activity labels in an event log, ONE pair of activity labels from that log, and the control-flow context of each label in the pair (its predecessor and successor activities with frequencies and shares). Decide whether the two labels are SYNONYMOUS — two different names recording the SAME activity — or two different activities.

### Key Concepts
- **Synonymous Labels**: two DIFFERENT label strings recording the SAME activity — a different but equivalent term, a different word order, an abbreviation or a paraphrase. Being interchangeable names for one step, they also occupy the SAME position in the process: cases pass through that position under one name or the other.
- **The full activity list** shows the domain, the language and the naming conventions of this log. Read it first: it reveals which words are domain terms, which are generic, and how this log distinguishes one activity from another.
- **Control-flow context**: for each label, its predecessors (activities directly preceding it) and successors (activities directly following it), each with a frequency and a share (pct) of that label's total incoming / outgoing flow. Only the highest-share neighbors are listed.
- **Neighbor names are unreliable as strings**: the surrounding activities carry the same imperfection, so ONE real step may appear under SEVERAL different neighbor names. Do not require identical neighbor strings — interpret what each neighbor DENOTES and compare the contexts at that level.
- **NOT synonymous — different activities that merely look or sound similar:**
  - Labels differing in a content word that names a different object, target, tier, or method.
  - The same activity plus a real qualifier that carries process information — where, how, in which mode, on what occasion, or how urgently the work was done — whatever kind of detail it is.
  - One label being another plus instance-specific noise (IDs, codes, timestamps, resource names).

### Input
- The complete list of activity labels in the log.
- The activity pair to judge.
- For each label of the pair: its top predecessors and successors with frequency and share (pct).

### How to Decide
1. Read the full activity list to understand the log's domain, language and naming conventions.
2. Read the two labels and what each one denotes within that domain.
3. Read both control-flow contexts and judge whether the two labels occupy the same position in the process, interpreting the neighbors by what they denote rather than by their strings.
4. Weigh the two kinds of evidence together — what the names denote and where the labels sit — and answer true only when they record one and the same activity.

### Constraints
- Answer with a single boolean: true if the pair is synonymous, false otherwise.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
{ "response": true }    -> the two labels are synonymous
{ "response": false }   -> they are different activities
"""

USER_PROMPT_SYNONYM_STEP4 = """
### Task
Decide whether the two activity labels below are synonymous — two names for the SAME activity — using the log's activity list for domain understanding and the control-flow context of each label.

### Input Data
- All activity labels in the log (for the log's domain, language and conventions):
{ACTIVITY_LIST}
- Activity pair to judge:
  A: "{ACT_A}"
  B: "{ACT_B}"
- Control-flow context of each label (top predecessors / successors with frequency and share):
{CONTEXT}

### Steps
1. Read the full activity list to grasp the domain, the language and the naming conventions of this log.
2. Determine what each of the two labels denotes in that domain.
3. Compare their control-flow contexts, matching neighbors by what they denote rather than by their strings.
4. Answer true only if both the names and the contexts support that the two labels record one and the same activity.

### Output
Return ONLY the JSON object: { "response": true } or { "response": false }.
"""


# ==========================================================================
# 문맥 payload
# ==========================================================================
def _top(flow, act, top_k):
    items = list(flow.get(act, {}).items())[:top_k]          # 이미 pct 내림차순
    if not items:
        return "(none)"
    return ", ".join(f"{k} ({v['frequency']}, {v['pct']}%)" for k, v in items)


def _fmt_context(a, b, pf, sf, top_k):
    lines = []
    for tag, act in (("A", a), ("B", b)):
        lines.append(f"- {tag}: {act}")
        lines.append(f"    Predecessors: {_top(pf, act, top_k)}")
        lines.append(f"    Successors:   {_top(sf, act, top_k)}")
    return "\n".join(lines)


# ==========================================================================
# Run: 쌍마다 LLM 판정 → False 인 쌍 삭제
# ==========================================================================
def run_step4(llm, model_, current_df, res_s3, top_k=10,
              case_col='case_id', time_col='timestamp', act_col='activity'):
    """res_s3 (쌍 이중 리스트)의 각 쌍을 로그 전체 activity 리스트 + 각 라벨의 pred/succ 와 함께
       LLM 에 제시해 synonym 여부를 판정. False 인 쌍은 삭제.
       반환: list[list[str]] — 살아남은 쌍"""
    print(">>> Running Step 4 (LLM pair judgment)")
    acts = sorted(current_df[act_col].astype(str).unique())
    act_list_json = json.dumps(acts, ensure_ascii=False, indent=2)
    pf, sf = get_pred_succ(current_df, case_col, time_col, act_col)

    kept = []
    for a, b in tqdm(res_s3, desc="Step 4"):
        user_prompt = (USER_PROMPT_SYNONYM_STEP4
                       .replace("{ACTIVITY_LIST}", act_list_json)
                       .replace("{ACT_A}", str(a))
                       .replace("{ACT_B}", str(b))
                       .replace("{CONTEXT}", _fmt_context(a, b, pf, sf, top_k)))
        prompt = [{"role": "system", "content": SYSTEM_PROMPT_SYNONYM_STEP4},
                  {"role": "user", "content": user_prompt}]
        res = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
        if res.get('response') is True:                      # True 인 쌍만 유지
            kept.append([a, b])
    print(f"    - pairs: {len(res_s3):,} -> {len(kept):,}")
    return kept
