import json
import numpy as np
from tqdm import tqdm
from util import llm_gen


# ==========================================================================
# Prompts
# ==========================================================================
SYSTEM_PROMPT_STEP12 = """
### Role
You are a Process Mining Data Analyst. A HOMONYM is one activity label that has been used for SEVERAL distinct real-world activities, so every occurrence of it hides which activity actually happened. You are given one case to repair, the homonym label, the list of its original (specific) activities, and a set of reference traces from the same log. Decide, for EACH occurrence of the homonym in the case to repair, which original activity it stands for.

### Key Concepts
- **Homonym**: an over-broad label covering several distinct activities; the same string appears at different points of a process for different real activities.
- **Original activities**: the specific activities the homonym merges. Exactly one of them is what actually happened at each occurrence.
- **Position decides**: which original an occurrence stands for is determined by WHERE it sits — the activities before and after it inside its case, and how far along the case it appears. The same homonym string may map to a DIFFERENT original at each of its occurrences within one case.
- **Reference traces**: activity sequences of other cases from the same process, shown to reveal the normal ordering — where each original activity usually appears, and which steps surround it. In these traces an original activity is written as [activity] and an unresolved occurrence of the homonym as {activity}, so you can see at a glance where each original sits. Learn the position of each original from the [bracketed] steps; the {braced} ones are still ambiguous and carry no position evidence.

### Input
- The homonym label and its original activities.
- Reference traces from the log, each a time-ordered activity sequence with originals marked [like this] and unresolved homonym occurrences marked {like this}.
- The case to repair, a time-ordered list of '<event_id>: <activity>' lines; the occurrences to resolve are marked '<-- resolve'.

### How to Decide
1. From the reference traces, learn where each original activity normally sits — read the [bracketed] steps and note what precedes them, what follows them, and at which stage of the trace they occur. Ignore the {braced} occurrences: they are unresolved homonyms.
2. In the case to repair, take each line marked '<-- resolve' one at a time and read its surrounding lines.
3. Assign the original activity whose learned position best matches that occurrence.
4. Resolve every occurrence, even when the evidence is weak: choose the most plausible original rather than leaving it unassigned.

### Constraints
- Assign an original activity to EVERY event whose activity is the homonym, and to no other event.
- Use event ids exactly as given, and choose activities ONLY from the listed original activities, copied EXACTLY.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
A JSON object with a single key "response" mapping each homonym event id to the original activity it stands for:
{ "response": {"<event_id>": "<original activity>", "<event_id>": "<original activity>"} }
"""

USER_PROMPT_STEP12 = """
### Task
In the case to repair below, decide for each occurrence of the homonym which of its original activities actually happened, using the reference traces to learn where each original normally sits.

### Input Data
- Homonym label: "{HOMONYM}"
- Its original activities: {ORIGINALS}
- Reference traces (time-ordered; [original activity], {unresolved homonym}):
{REFERENCE_CASES}
- Case to repair ('<event_id>: <activity>', time-ordered; resolve the lines marked '<-- resolve'):
{TARGET_CASE}

### Steps
1. Read the reference traces and note, from the [bracketed] steps, the usual position of each original activity — what comes before it and after it.
2. For each line marked '<-- resolve', read its neighbouring lines in the case to repair.
3. Pick the original activity whose usual position best matches that occurrence.

### Output
Return ONLY the JSON object: { "response": {"<event_id>": "<original activity>", ...} }, covering every event id to resolve, using activities copied EXACTLY from the original list.
"""


# ==========================================================================
# Case serialization / reference-case selection
# ==========================================================================
def _case_events(g, act_col, id_col):
    """Case group -> [{'event_id': ..., 'activity': ...}, ...] in time order."""
    return [{'event_id': str(e), 'activity': str(a)}
            for e, a in zip(g[id_col], g[act_col])]


def _fmt_trace(acts, originals, homonym):
    """Render a reference trace as 'a -> b -> ...', marking originals in [square brackets] and
       unresolved homonym occurrences in {curly braces}."""
    org, H = set(originals), str(homonym)
    out = []
    for a in acts:
        a = str(a)
        if a in org:
            out.append(f"[{a}]")
        elif a == H:
            out.append(f"{{{a}}}")
        else:
            out.append(a)
    return " -> ".join(out)


def _fmt_target(events, homonym):
    """Render the target case as one '<event_id>: <activity>' line per event, marking the homonym
       occurrences that have to be resolved."""
    return "\n".join(
        f"{e['event_id']}: {e['activity']}" + ("    <-- resolve" if e['activity'] == str(homonym) else "")
        for e in events)


def _jaccard(a, b):
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def _pick_reference_cases(target_acts, case_acts, case_seq, originals,
                          exclude=None, per_original=5):
    """For each original, pick the per_original cases most similar to the target case among those
       containing that original (each original is served independently, so none is left without
       references). Similarity = Jaccard of the activity sets.
       A case whose activity sequence duplicates one already picked is skipped, so the references
       show distinct usages rather than repetitions of one trace.
       case_acts: {cid: activity set}, case_seq: {cid: activity sequence}, exclude: the target case id
       Returns: (chosen cids by similarity, {original: [cid...]}, originals with no case at all)."""
    sim = {cid: _jaccard(target_acts, s) for cid, s in case_acts.items() if cid != exclude}
    by_org, missing, chosen = {}, [], []
    seen_seq = set()                                                     # sequences already used
    for o in originals:
        cands = [cid for cid, s in case_acts.items() if cid != exclude and o in s]
        if not cands:
            by_org[o] = []; missing.append(o); continue
        picked = []
        for c in sorted(cands, key=lambda c: (-sim[c], c)):
            if len(picked) >= per_original:
                break
            seq = case_seq[c]
            if seq in seen_seq:                                          # duplicate trace -> skip
                continue
            seen_seq.add(seq); picked.append(c)
            if c not in chosen:
                chosen.append(c)
        by_org[o] = picked
    chosen.sort(key=lambda c: (-sim[c], c))                              # most similar first
    return chosen, by_org, missing


def _build_context(current_df, case_col, time_col, act_col):
    """Per-case groups, activity sets and activity sequences."""
    d = current_df.sort_values([case_col, time_col])
    groups = {cid: g for cid, g in d.groupby(case_col, sort=False)}
    case_acts = {cid: set(g[act_col].astype(str)) for cid, g in groups.items()}
    case_seq = {cid: tuple(str(a) for a in g[act_col]) for cid, g in groups.items()}
    return groups, case_acts, case_seq


def _build_user_prompt(H, originals, cid, groups, case_acts, case_seq,
                       per_original, act_col, id_col):
    """Build the user prompt for ONE (homonym, case) pair, plus the bookkeeping it needs.
       Reference traces = for each original, the per_original cases most similar to the target
       (de-duplicated across originals).
       Returns: (user_prompt, target_ids, ref_cids, by_org, missing);
                (None, [], [], {}, []) when the case holds no occurrence to resolve."""
    g = groups[cid]
    events = _case_events(g, act_col, id_col)
    target_ids = [e['event_id'] for e in events if e['activity'] == str(H)]
    if not target_ids:
        return None, [], [], {}, []
    ref_cids, by_org, missing = _pick_reference_cases(
        case_acts[cid] | set(originals) | {str(H)}, case_acts, case_seq, originals,
        exclude=cid, per_original=per_original)
    ref_block = "\n".join(
        f"- Reference trace {i}: {_fmt_trace(groups[c][act_col], originals, H)}"
        for i, c in enumerate(ref_cids, 1)) or "  (none)"
    user_prompt = (USER_PROMPT_STEP12
                   .replace("{HOMONYM}", str(H))
                   .replace("{ORIGINALS}", json.dumps(originals, ensure_ascii=False))
                   .replace("{REFERENCE_CASES}", ref_block)
                   .replace("{TARGET_CASE}", _fmt_target(events, H))
                   )
    return user_prompt, target_ids, ref_cids, by_org, missing


# ==========================================================================
# Run: per homonym -> per case containing it -> let the LLM assign an original to each occurrence
# ==========================================================================
def run_step12(llm, model_, current_df, res_s11, per_original=5,
               case_col='case_id', time_col='timestamp', act_col='activity',
               id_col='event_id'):
    """For every homonym of res_s11 ({homonym: [original activities]}), walk the cases containing it
       one at a time and let the LLM assign each occurrence to one of the originals.
       Reference traces: for each original, the cases whose activity set is most similar to the
       target case (per_original of them, chosen independently per original, then de-duplicated).
       Returns: {event_id: original activity} - the substitution map."""
    print(">>> Running Step 12 (LLM per-case resolution of each homonym occurrence)")
    groups, case_acts, case_seq = _build_context(current_df, case_col, time_col, act_col)

    fix_map = {}
    for H, originals in tqdm(res_s11.items(), desc="Step 12"):
        originals = [str(o) for o in originals]
        target_cids = [cid for cid, acts in case_acts.items() if str(H) in acts]

        for cid in target_cids:
            user_prompt, target_ids, _, _, _ = _build_user_prompt(
                H, originals, cid, groups, case_acts, case_seq,
                per_original, act_col, id_col)
            if user_prompt is None:
                continue
            prompt = [{"role": "system", "content": SYSTEM_PROMPT_STEP12},
                      {"role": "user", "content": user_prompt}]
            res = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
            resp = res.get('response', {})
            if not isinstance(resp, dict):
                continue
            valid_ids, valid_acts = set(target_ids), set(originals)
            for eid, act in resp.items():                        # drop hallucinated ids / labels
                if str(eid) in valid_ids and str(act) in valid_acts:
                    fix_map[str(eid)] = str(act)

    print(f"    - resolved homonym events: {len(fix_map):,}")
    return fix_map


# ==========================================================================
# Apply: write {event_id: original} into the activity column
# ==========================================================================
def apply_step12(current_df, fix_map, act_col='activity', id_col='event_id'):
    """Return a new df with fix_map({event_id: original}) applied (the input df is left untouched)."""
    out = current_df.copy()
    ids = out[id_col].astype(str)
    out[act_col] = [fix_map.get(i, a) for i, a in zip(ids, out[act_col].astype(str))]
    n = int((out[act_col].values != current_df[act_col].astype(str).values).sum())
    print(f"    - rewritten events: {n:,}")
    return out
