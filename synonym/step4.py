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
- **Synonymous Labels**: two or more DIFFERENT label strings recording the SAME activity — a different but equivalent term, a different word order, an abbreviation or expansion, or a paraphrase. Being interchangeable names for one step, they play the SAME role in the process: whichever name is used, the work being done is the same and the surrounding steps serve the same purpose.
- **The full activity list** shows the domain, the language and the naming conventions of this log. Read it first: it reveals which words are domain terms, which are generic, and how this log distinguishes one activity from another.
- **Control-flow context**: for each label, its predecessors (activities directly preceding it) and successors (activities directly following it), each with a frequency and a share (pct) of that label's total incoming / outgoing flow. Only the highest-share neighbors are listed.
- **Neighbor names are unreliable as strings**: the surrounding activities carry the same imperfection, so ONE real step may appear under SEVERAL different neighbor names. Do not require identical neighbor strings — interpret what each neighbor DENOTES and compare the roles at that level.
- **A word-level difference is a synonym only when the differing words are equivalent terms** ("Verify Stock" / "Check Stock"). If the difference carries information — a different value in the same slot ("Escalate to Level 2" vs "Level 3"), or a word present on one side only ("Pack Order" vs "Pack Order for pickup") — the two labels are different activities.
- **Distorted labels (NOT synonymous)**: character-level typos / OCR corruptions of one another — the SAME words, only misspelled ("Close Ticket" / "Cloze Ticekt", or a case mutation "CLose TIcket"). A synonym uses DIFFERENT wording for the same activity; a distortion just corrupts the spelling of one wording.
- **Instance-specific noise (NOT synonymous)**: one label is another plus an ID, code, timestamp, or resource name ("Assign ticket" vs "Assign ticket#4471-agent12").

### Input
- The complete list of activity labels in the log.
- The activity pair to judge.
- For each label of the pair: its top predecessors and successors with frequency and share (pct).

### How to Decide
1. Read the full activity list to understand the log's domain, language and naming conventions.
2. Read the two labels and what each one denotes within that domain.
3. Read both control-flow contexts and judge whether the two labels play the same role in the process, interpreting the neighbors by what they denote rather than by their strings.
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
# Context payload
# ==========================================================================
def _top(flow, act, top_k):
    items = list(flow.get(act, {}).items())[:top_k]          # already sorted by pct, descending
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
# Run: judge every pair with the LLM -> drop the pairs answered False
# ==========================================================================
def run_step4(llm, model_, current_df, res_s3, top_k=10,
              case_col='case_id', time_col='timestamp', act_col='activity'):
    """Present every pair of res_s3 (pair list) to the LLM together with the log's complete
       activity list and each label's top predecessors / successors, and let it decide whether the
       two labels are synonymous. Pairs answered False are dropped. The full activity list is
       needed because terse or coded labels reveal little in isolation: the model must infer the
       domain before it can judge equivalence within it.
       Returns: list[list[str]] - the surviving pairs"""
    print(">>> Running Step 4 (LLM pair judgment on control-flow context)")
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
        if res.get('response') is True:                      # keep only the pairs answered True
            kept.append([a, b])
    print(f"    - pairs: {len(res_s3):,} -> {len(kept):,}")
    return kept
