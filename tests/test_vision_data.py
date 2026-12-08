from eval.vision_data import _remove_leakage_and_duplicates


def test_fer_duplicate_filter_drops_cross_split_and_conflicting_labels():
    records = [
        {"source_sha256": "same-train", "split": "train", "label": "happy", "input": "b.jpg"},
        {"source_sha256": "same-train", "split": "train", "label": "happy", "input": "a.jpg"},
        {"source_sha256": "leak", "split": "train", "label": "anger", "input": "train.jpg"},
        {"source_sha256": "leak", "split": "test", "label": "anger", "input": "test.jpg"},
        {"source_sha256": "conflict", "split": "train", "label": "fear", "input": "fear.jpg"},
        {"source_sha256": "conflict", "split": "train", "label": "sad", "input": "sad.jpg"},
        {"source_sha256": "independent", "split": "test", "label": "disgust", "input": "unique.jpg"},
    ]

    kept, report = _remove_leakage_and_duplicates(records)

    assert [record["input"] for record in kept] == ["unique.jpg", "a.jpg"]
    assert report["excluded_hash_groups"] == 2
    assert report["excluded_files"] == 4
    assert report["same_split_same_label_duplicate_files_removed"] == 1
