import json
from tqdm import tqdm
from util import llm_gen


# ==========================================================================
# Prompts
# ==========================================================================
SYSTEM_PROMPT_DISTORTED_STEP2 = """
### Role
You are an expert Process Mining Data Pre-processor. You are given a GROUP of activity labels that an upstream step flagged as roughly spelling-similar (grouped by string edit distance). Because that grouping used a LOOSE distance threshold, a single group can mix together labels that are actually DIFFERENT activities. Your job is to PARTITION the group into clusters so that each cluster contains only labels that are character-level DISTORTIONS of one and the same underlying (canonical) activity label.

### Key Concepts
**Distorted Labels (Character-Level Corruption) — YOUR TARGET:**
A label is a distortion when it is a mechanical typo / OCR corruption of a canonical form. The corruption may consist of ONE OR MORE character-level errors — it is NOT limited to a single character, and several may co-occur in one label. Error types include:
- **Case Mutation**: same spelling, different capitalization ("Open" / "open" / "OPEN").
- **Character Omission**: one or more missing characters ("Invoce", "Invce" <- "Invoice").
- **Character Insertion**: one or more extra characters ("Innvoice", "Invooice" <- "Invoice").
- **Character Transposition**: adjacent characters swapped ("Ivnoice" <- "Invoice").
- **Character Substitution**: characters replaced by QWERTY-neighbor or visually / OCR-similar ones ("Invoicr", "1nvo1ce" <- "Invoice").
These may combine — e.g., "edcision permittng" <- "decision permitting" (a transposition AND an omission across two words).

Two other imperfection patterns can look superficially similar. They are described so you do NOT mistake them for distortion — labels related in these ways belong to DIFFERENT clusters:

**Synonymous Labels (Semantic Equivalence) — NOT a distortion:**
Labels that name the SAME activity with DIFFERENT wording — a different but equivalent term, different word order, or an abbreviation / paraphrase ("Close Ticket" vs "Mark Issue Resolved"; "Esc. to L2" vs "Escalate to Level 2"). A distortion corrupts the spelling of ONE wording; a synonym uses ANOTHER wording. Also here: a label plus a real qualifier that changes its scope or urgency ("Restart server" vs "Restart server - emergency") is a different activity, not a typo.

**Polluted Labels (Mutable Qualifiers) — NOT a distortion:**
One label is another plus instance-specific noise — IDs, codes, timestamps, or resource names, usually next to a delimiter ("Assign ticket" vs "Assign ticket#4471-agent12"). The extra text is appended data, not a corrupted character.

- **Word-level differences**: a distortion corrupts the spelling of a word; it does not add, drop, or replace a whole word. If one label has a word the other lacks, or a word is replaced by a different word (including a different form of the same word), the two are different activities even when their edit distance is small — "Pack Order" vs "Pack Partial Order" (an added word), "Pack Order" vs "Packing Order" (a different word form), "Verify Stock" vs "Verify Batch" (a different word). This concerns whole words only: a word whose own spelling is corrupted still counts as a distortion, even when the corruption is severe enough that the word merges into its neighbour or nearly disappears ("ack Order" <- "Pack Order", "PackO rder" <- "Pack Order").

### Input
A JSON list of activity label strings (one group).

### How to Decide
1. For each label, mentally normalize it by correcting obvious character-level typos to recover the intended sequence of words.
2. Put two labels in the SAME cluster if and only if they normalize to the SAME canonical form (identical words, differing only by character-level corruption).
3. Put labels that normalize to DIFFERENT word sequences into DIFFERENT clusters (they are different activities).
4. A label that shares its canonical form with no other label in the group forms its own SINGLETON cluster.
   - **Anti-Acronym Bias**: do NOT assume ALL-CAPS strings are valid acronyms / proper nouns; an ALL-CAPS string can itself be a distortion. Apply the checks equally.

### Constraints
- The output clusters MUST be a PARTITION of the input: every input label appears in EXACTLY ONE cluster; never drop, duplicate, merge-away, or invent a label.
- Preserve each label EXACTLY as written (casing, spacing, punctuation).
- Base clustering on the labels only; do not invent external context.
- Output ONLY the JSON object. No markdown fences, no explanation.

### Output Format
A JSON object with a single key "response" whose value is a list of clusters; each cluster is a list of input labels that are distortions of one shared canonical form:
{ "response": [ ["label a", "label b"], ["label c"] ] }
"""

USER_PROMPT_DISTORTED_STEP2 = """
### Task
Partition the activity-label group below into clusters, where each cluster contains ONLY labels that are character-level DISTORTIONS (one or more typos / OCR faults) of one and the same canonical activity. If labels in the group belong to different activities (differ by an actual word, not just a typo), put them in separate clusters.

### Input Data
Activity label group:
{DISTORTED_STEP2_INPUT}

### Steps
1. Normalize each label by correcting character-level typos to recover its intended words.
2. Cluster labels that normalize to the SAME canonical form; separate those that normalize to different forms.
3. Keep singletons for labels with no distortion partner. Apply the Anti-Acronym Bias rule.

### Output
Return ONLY the JSON object with the single key "response" mapping to a list of clusters (each a list of input labels copied EXACTLY). The clusters must partition the input: every label appears in exactly one cluster.
"""


# ==========================================================================
# 정합화: LLM 출력 클러스터를 입력 라벨에 맞춰 partition 보장
# ==========================================================================
def _reconcile(raw, labels):
    """LLM 출력 클러스터를 입력 라벨에 맞춰 정리:
       - 입력에 없는 라벨(환각) 제거, 각 라벨은 최초 등장 클러스터에만 유지(중복 배정 방지)
       - 어느 클러스터에도 안 들어간 입력 라벨은 각자 singleton 으로 추가
       → 입력의 완전한 partition 보장."""
    valid, seen, out = set(labels), set(), []
    for cl in raw:
        if not isinstance(cl, list):
            continue
        keep = [x for x in cl if x in valid and x not in seen]
        seen.update(keep)
        if keep:
            out.append(keep)
    for x in labels:                    # 누락된 라벨은 singleton 으로
        if x not in seen:
            out.append([x]); seen.add(x)
    return out


# ==========================================================================
# Run: 각 그룹(set)을 LLM 으로 distortion 서브클러스터로 분할
# ==========================================================================
def run_step2(llm, model_, res_s1):
    """res_s1 (list of sets = step1 그룹들)의 각 그룹을 LLM 으로 partition 한 뒤 후처리.
       각 클러스터 = 같은 canonical 의 character-level distortion 변형들.
       step1 그룹은 서로 겹칠 수 있으므로, 이미 배정된 라벨은 다음 그룹에서 제외해
       한 activity 가 최종적으로 하나의 클러스터에만 속하도록 한다(겹침 불가).
       후처리: 길이 1 이하(오타 짝 없는) 클러스터 제거.
       반환: list of clusters (list[list[str]]) — 오타 변형이 2개 이상인 distortion family 들."""
    print(">>> Running Step 2 (LLM distortion sub-clustering)")
    all_clusters, used = [], set()                  # used: 이미 어떤 클러스터에 배정된 라벨
    for group in tqdm(res_s1, desc="Step 2"):
        labels = sorted(x for x in group if x not in used)      # 이미 배정된 라벨 제외
        if len(labels) <= 1:                        # 쪼갤 게 없음
            continue
        user_prompt = USER_PROMPT_DISTORTED_STEP2.replace(
            "{DISTORTED_STEP2_INPUT}", json.dumps(labels, ensure_ascii=False, indent=2))
        prompt = [{"role": "system", "content": SYSTEM_PROMPT_DISTORTED_STEP2},
                  {"role": "user", "content": user_prompt}]
        result = llm_gen(model_version=model_, model_instance=llm, prompt=prompt)
        for cl in _reconcile(result.get('response', []), labels):
            if len(cl) > 1:                         # 길이 1 이하(오타 짝 없음) 제거
                all_clusters.append(sorted(cl)); used.update(cl)

    all_clusters.sort(key=lambda c: (-len(c), c[0]))            # 큰 family 부터 (결정적 순서)
    print(f"    - clusters after drop-singletons: {len(all_clusters)}")
    return all_clusters
