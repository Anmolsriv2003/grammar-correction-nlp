def load_dataset(src_path, ref_paths):
    with open(src_path, "r", encoding="utf-8") as f:
        sources = f.read().strip().split("\n")

    targets = []
    for ref_path in ref_paths:
        with open(ref_path, "r", encoding="utf-8") as f:
            ref_lines = f.read().strip().split("\n")
        targets.append(ref_lines)

    expanded_sources, expanded_targets = [], []
    for i in range(len(sources)):
        for j in range(len(ref_paths)):
            expanded_sources.append(sources[i])
            expanded_targets.append(targets[j][i])

    return expanded_sources, expanded_targets
