def run_fix1(df, mapping_dict):
    print(">>> Starting Activity Correction (synonym)...")
    synonym_to_clean = {}
    for clean_label, variants in mapping_dict.items():
        for var in variants:
            synonym_to_clean[var] = clean_label
    df_fixed = df.copy()
    df_fixed['restored_activity'] = df_fixed['activity'].map(synonym_to_clean)
    print(f">>> Correction complete. # of events: {df_fixed['restored_activity'].notna().sum()}")
    return df_fixed
