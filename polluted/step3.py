# ==========================================================================
# Step 3: match each boiler-plate root to its polluted variants by verbatim substring
#         containment (deterministic, no LLM call)
# ==========================================================================
def run_step3(res_s2, current_df, act_col='activity'):
    """Turn every root of res_s2 (the step-2 boiler-plate roots) into a key, and collect as its
       variants all activities of current_df that contain the root VERBATIM as a substring,
       wherever it sits (start, middle, or end); the root itself is excluded.
       This step is intentionally maximal-recall - it also collects labels that merely contain
       the root while being a different activity - and defers the precision decision to step 4.
       Returns: {root: [polluted activity, ...]} (roots with no variant are dropped)."""
    print(">>> Running Step 3 (root -> variants by verbatim substring containment)")
    acts = current_df[act_col].astype(str).unique().tolist()
    result = {}
    for root in dict.fromkeys(str(r) for r in res_s2):        # de-duplicate the roots, preserving order
        if not root:
            continue
        variants = sorted(a for a in acts if root in a and a != root)  # contains the root, but is not the root itself
        if variants:                                          # keep only roots that actually have variants
            result[root] = variants
    print(f"    - roots with variants: {len(result):,}  |  candidate variants: {sum(len(v) for v in result.values()):,}")
    return result
