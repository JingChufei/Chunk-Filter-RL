"""
Preprocess expert-labeled chunk relevance dataset to parquet format for verl validation.

This dataset uses the SAME reward function as b8_qc_chunk_relevance (F1 score),
but with a distinct data_source name so metrics are tracked separately in TensorBoard.

Usage:
    python examples/data_preprocess/expert_labeled_chunk_relevance.py \
        --input_file /mnt/data/LLM/jingchufei/TCL_Search_Agent/data/only_pos_chunk/labeled_reranker_dataset.jsonl \
        --local_save_dir /mnt/data/LLM/jingchufei/b8_qc_chunk_relevance
"""

import argparse
import json
import os

import datasets

# Reuse the same SYSTEM_PROMPT from b8_qc_msg.py
from b8_qc_msg import SYSTEM_PROMPT, build_user_prompt

POSITIVE_LABELS = {"fully_answer", "partially_answer"}
NEGATIVE_LABELS = {"cannot_answer"}


def process_single_item(item: dict) -> dict | None:
    """Convert a single expert-labeled item to verl format.

    Expert data already has chunk_id and label per chunk, no shuffling needed
    since these are evaluation-only (no position bias concern for val set).

    Args:
        item: A single line from labeled_reranker_dataset.jsonl parsed as dict.

    Returns:
        Dict with verl-compatible fields, or None if invalid.
    """
    query = item["query"]
    raw_chunks = item.get("chunks", [])

    if len(raw_chunks) == 0:
        return None

    # Build chunks and ground_truth using original chunk_ids
    chunks = []
    ground_truth = {}
    for chunk in raw_chunks:
        cid = chunk["chunk_id"]
        label_str = chunk["label"].strip().lower()

        if label_str in POSITIVE_LABELS:
            ground_truth[cid] = 1
        elif label_str in NEGATIVE_LABELS:
            ground_truth[cid] = 0
        else:
            # Unknown label → skip this chunk
            continue

        chunks.append({"chunk_id": cid, "text": chunk["text"]})

    if len(chunks) == 0:
        return None

    # Build prompt (same format as training data)
    user_prompt = build_user_prompt(query, chunks)
    prompt = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    num_pos = sum(1 for v in ground_truth.values() if v == 1)
    num_neg = sum(1 for v in ground_truth.values() if v == 0)

    return {
        "data_source": "expert_chunk_relevance",
        "prompt": prompt,
        "ability": "retrieval",
        "reward_model": {"style": "rule", "ground_truth": json.dumps(ground_truth, ensure_ascii=False)},
        "extra_info": {
            "num_chunks": len(chunks),
            "num_pos": num_pos,
            "num_neg": num_neg,
            "question_id": item.get("question_id", ""),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Preprocess expert-labeled data for verl validation")
    parser.add_argument(
        "--input_file",
        type=str,
        default="/mnt/data/LLM/jingchufei/TCL_Search_Agent/data/only_pos_chunk/labeled_reranker_dataset.jsonl",
        help="Path to labeled_reranker_dataset.jsonl",
    )
    parser.add_argument(
        "--local_save_dir",
        type=str,
        default="/mnt/data/LLM/jingchufei/b8_qc_chunk_relevance",
        help="Output directory for parquet file",
    )
    args = parser.parse_args()

    # Read input
    print(f"Reading {args.input_file}...")
    with open(args.input_file, "r", encoding="utf-8") as f:
        raw_items = [json.loads(line) for line in f]
    print(f"Total raw items: {len(raw_items)}")

    # Process each item
    processed = []
    skipped = 0
    for item in raw_items:
        result = process_single_item(item)
        if result is not None:
            processed.append(result)
        else:
            skipped += 1

    print(f"Processed: {len(processed)}, Skipped: {skipped}")

    # Save as parquet (validation only, no train/val split)
    os.makedirs(args.local_save_dir, exist_ok=True)

    val_dataset = datasets.Dataset.from_list(processed)
    val_path = os.path.join(args.local_save_dir, "expert_val.parquet")
    val_dataset.to_parquet(val_path)

    print(f"Saved expert validation set to {val_path}")

    # Print statistics
    chunk_counts = [d["extra_info"]["num_chunks"] for d in processed]
    pos_counts = [d["extra_info"]["num_pos"] for d in processed]
    neg_counts = [d["extra_info"]["num_neg"] for d in processed]
    print(f"\n=== Expert Validation Dataset Statistics ===")
    print(f"Total samples: {len(processed)}")
    print(
        f"Chunks per sample: min={min(chunk_counts)}, max={max(chunk_counts)}, "
        f"avg={sum(chunk_counts)/len(chunk_counts):.1f}"
    )
    print(
        f"Pos per sample: min={min(pos_counts)}, max={max(pos_counts)}, "
        f"avg={sum(pos_counts)/len(pos_counts):.1f}"
    )
    print(
        f"Neg per sample: min={min(neg_counts)}, max={max(neg_counts)}, "
        f"avg={sum(neg_counts)/len(neg_counts):.1f}"
    )


if __name__ == "__main__":
    main()
