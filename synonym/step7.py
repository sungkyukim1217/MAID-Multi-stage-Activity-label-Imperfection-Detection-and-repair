import pandas as pd


# ==========================================================================
# Clusters -> {canonical: [synonym, ...]}  (the most frequent label of the log is the canonical)
# ==========================================================================
def build_keymap(clusters, current_df, act_col='activity'):
    """Build {canonical: [synonym, ...]} by taking, in each cluster, the label with the highest
       occurrence count as the key (the clean form) and the rest as its synonymous variants.
       This rests on how the pattern arises: a synonym is introduced by recording a share of an
       existing activity's occurrences under a new name, so the original name keeps the largest
       share. Clusters are processed largest-first and a label already assigned is withheld from
       later clusters, so the overlap permitted upstream cannot produce two conflicting
       substitutions for one label.
       Returns: {canonical: [synonym, ...]}"""
    freq = current_df[act_col].astype(str).value_counts()
    used, km = set(), {}
    for cl in sorted(clusters, key=len, reverse=True):          # largest cluster first
        members = sorted({str(x) for x in cl},
                         key=lambda x: (-int(freq.get(x, 0)), x))
        members = [m for m in members if m not in used]
        if len(members) < 2:
            continue
        canon, syns = members[0], members[1:]
        km[canon] = syns
        used.update(members)
    return km


# ==========================================================================
# Apply: replace every synonym by its canonical
# ==========================================================================
def apply_keymap(current_df, keymap, act_col='activity'):
    """Return a new df with {canonical: [synonym...]} applied to the activity column
       (the input df is left untouched)."""
    rep = {s: c for c, syns in keymap.items() for s in syns}
    out = current_df.copy()
    out[act_col] = out[act_col].astype(str).map(lambda a: rep.get(a, a))
    n = int((out[act_col].values != current_df[act_col].astype(str).values).sum())
    print(f"    - repaired events: {n:,}")
    return out


# ==========================================================================
# Run: clusters -> keymap -> repaired log
# ==========================================================================
def run_step7(current_df, res_s6, act_col='activity'):
    """Read the repair mapping {canonical: [synonym...]} off res_s6 (list of clusters) and apply
       it to the log's activity column.
       Returns: (repaired_df, keymap)"""
    print(">>> Running Step 7 (repair: canonical = most frequent member of each cluster)")
    keymap = build_keymap(res_s6, current_df, act_col=act_col)
    n_syn = sum(len(v) for v in keymap.values())
    print(f"    - clusters: {len(res_s6):,} -> canonicals: {len(keymap):,}  |  synonyms: {n_syn:,}")
    fixed = apply_keymap(current_df, keymap, act_col=act_col)
    return fixed, keymap
