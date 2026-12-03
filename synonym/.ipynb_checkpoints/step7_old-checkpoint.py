import pandas as pd

def run_step7(step6_output, df, act_col='activity'):
    """
    Turn synonym clusters into a {clean_label: [variants]} dict.
    - Skips clusters with fewer than 2 members.
    - clean_label = the most frequent activity in the cluster (by event count in df).
    - variants = the remaining members (sorted), excluding the clean_label.
    """
    clusters = [list(c) for c in step6_output]
    activity_counts = df[act_col].value_counts().to_dict()

    prediction = {}
    for cluster in clusters:
        if len(cluster) < 2:
            continue
        clean_label = max(cluster, key=lambda x: activity_counts.get(x, 0))
        variants = sorted([label for label in cluster if label != clean_label])
        prediction[clean_label] = variants

    return prediction
