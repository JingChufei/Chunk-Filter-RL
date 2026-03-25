"""
Preprocess the b8_qc_msg.jsonl dataset to parquet format for verl RL training.

Usage:
    python examples/data_preprocess/b8_qc_msg.py \
        --input_file /mnt/data/LLM/hhh/raft_sftrl/process_cls/cls_query/b8_qc_msg.jsonl \
        --local_save_dir /mnt/data/LLM/jingchufei/b8_qc_chunk_relevance \
        --seed 42
"""

import argparse
import json
import os
import random

import datasets


# fmt: off
SYSTEM_PROMPT = """你是一位半导体显示技术领域的资深信息评估专家。
你的任务是：针对给定的[查询]，逐一评估每个[检索切片]能否被安全地用于构建回答。

## 评估方法：三问决策树
对每个切片，请依次回答以下三个问题。一旦某个问题的答案为"否"，直接判定 cannot_answer，不再继续。

**Q1 - 技术对象是否一致？**
查询讨论的具体技术/材料/工艺/器件，与切片讨论的是否是同一个？
- LCD vs OLED → 不一致
- LTPS vs IGZO → 不一致
- RGB蒸镀 vs WOLED蒸镀 → 不一致
- 刚性封装 vs 柔性封装 → 不一致
→ 不一致 = cannot_answer（即使两者都属于"显示技术"大类）

**Q2 - 是否在回答查询提出的具体问题？**
不是"与查询话题沾边"，而是切片中是否包含对查询所问问题的直接分析、数据或结论？
- 查询问"良率瓶颈是什么" → 切片只提到"良率"但讲的是测试方法 → 否 → cannot_answer
- 查询问"A和B的对比" → 切片只讲了A → 要看Q3
→ 否 = cannot_answer

**Q3 - 回答的完整程度？**
- 切片充分覆盖了查询的核心问题 → fully_answer
- 切片仅覆盖了部分方面，但确实提供了有用的事实/数据/结论 → partially_answer

## 输出格式
请严格输出 JSON：
{
  "evaluations": [
    {
      "chunk_id": "C001",
      "label": "fully_answer" | "partially_answer" | "cannot_answer",
      "reasoning": "Q1:一致/不一致(具体说明) → Q2:是/否(具体说明) → Q3:完整/部分"
    }
  ]
}

## 注意
- 对每个切片都必须给出判断，不能跳过
- 切片编号必须与输入一一对应
- reasoning 必须体现三问决策路径，即使在 Q1 就被排除也要写明原因
- 判断有犹豫时，选择 cannot_answer"""
# fmt: on


def build_user_prompt(query: str, chunks: list[dict]) -> str:
    """Build the user prompt with query and chunks.

    Args:
        query: The user query string.
        chunks: List of dicts with 'chunk_id' and 'text' keys.

    Returns:
        Formatted user prompt string.
    """
    chunks_text = ""
    for chunk in chunks:
        cid = chunk["chunk_id"]
        chunks_text += f"\n--- 切片 {cid} ---\n{chunk['text']}\n"
    return (
        f'[查询]：\n"{query}"\n\n'
        f"[待评估的检索切片] (共 {len(chunks)} 个)：\n"
        f"{chunks_text}\n"
        f"[任务]：\n请逐一评估上述每个切片与子查询的相关程度，输出严格 JSON。"
    )


def process_single_item(item: dict, rng: random.Random) -> dict | None:
    """Convert a single b8_qc_msg item to verl training format.

    Each item keeps ALL its positive and negative chunks (original ratio).
    Chunks are shuffled to eliminate position bias.

    Args:
        item: A single line from b8_qc_msg.jsonl parsed as dict.
        rng: Random instance for reproducible shuffling.

    Returns:
        Dict with verl-compatible fields, or None if invalid.
    """
    query = item["messages"][0]["content"]
    pos_messages = item.get("positive_messages", [])
    neg_messages = item.get("negative_messages", [])

    if len(pos_messages) == 0 and len(neg_messages) == 0:
        return None

    # Build chunks list with labels
    chunks_with_labels = []
    for pm in pos_messages:
        chunks_with_labels.append({"text": pm[0]["content"], "label": 1})
    for nm in neg_messages:
        chunks_with_labels.append({"text": nm[0]["content"], "label": 0})

    # Shuffle to eliminate position bias
    rng.shuffle(chunks_with_labels)

    # Assign chunk IDs after shuffling
    chunks = []
    ground_truth = {}
    for i, cl in enumerate(chunks_with_labels):
        cid = f"C{i + 1:03d}"
        chunks.append({"chunk_id": cid, "text": cl["text"]})
        ground_truth[cid] = cl["label"]

    # Build prompt
    user_prompt = build_user_prompt(query, chunks)
    prompt = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    num_pos = sum(1 for v in ground_truth.values() if v == 1)
    num_neg = sum(1 for v in ground_truth.values() if v == 0)

    return {
        "data_source": "b8_qc_chunk_relevance",
        "prompt": prompt,
        "ability": "retrieval",
        "reward_model": {"style": "rule", "ground_truth": json.dumps(ground_truth, ensure_ascii=False)},
        "extra_info": {
            "num_chunks": len(chunks),
            "num_pos": num_pos,
            "num_neg": num_neg,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Preprocess b8_qc_msg.jsonl for verl RL training")
    parser.add_argument(
        "--input_file",
        type=str,
        default="/mnt/data/LLM/hhh/raft_sftrl/process_cls/cls_query/b8_qc_msg.jsonl",
        help="Path to b8_qc_msg.jsonl",
    )
    parser.add_argument(
        "--local_save_dir",
        type=str,
        default="/mnt/data/LLM/jingchufei/b8_qc_chunk_relevance",
        help="Output directory for parquet files",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling and splitting")
    parser.add_argument("--train_ratio", type=float, default=0.95, help="Train/val split ratio")
    args = parser.parse_args()

    rng = random.Random(args.seed)

    # Read input
    print(f"Reading {args.input_file}...")
    with open(args.input_file, "r", encoding="utf-8") as f:
        raw_items = [json.loads(line) for line in f]
    print(f"Total raw items: {len(raw_items)}")

    # Process each item
    processed = []
    skipped = 0
    for item in raw_items:
        result = process_single_item(item, rng)
        if result is not None:
            processed.append(result)
        else:
            skipped += 1

    print(f"Processed: {len(processed)}, Skipped: {skipped}")

    # Shuffle and split
    rng.shuffle(processed)
    split_idx = int(len(processed) * args.train_ratio)
    train_data = processed[:split_idx]
    val_data = processed[split_idx:]
    print(f"Train: {len(train_data)}, Val: {len(val_data)}")

    # Convert to HuggingFace Dataset and save as parquet
    os.makedirs(args.local_save_dir, exist_ok=True)

    train_dataset = datasets.Dataset.from_list(train_data)
    val_dataset = datasets.Dataset.from_list(val_data)

    train_path = os.path.join(args.local_save_dir, "train.parquet")
    val_path = os.path.join(args.local_save_dir, "test.parquet")

    train_dataset.to_parquet(train_path)
    val_dataset.to_parquet(val_path)

    print(f"Saved train to {train_path}")
    print(f"Saved val to {val_path}")

    # Print statistics
    chunk_counts = [d["extra_info"]["num_chunks"] for d in processed]
    pos_counts = [d["extra_info"]["num_pos"] for d in processed]
    neg_counts = [d["extra_info"]["num_neg"] for d in processed]
    print(f"\n=== Dataset Statistics ===")
    print(f"Total samples: {len(processed)}")
    print(f"Chunks per sample: min={min(chunk_counts)}, max={max(chunk_counts)}, avg={sum(chunk_counts)/len(chunk_counts):.1f}")
    print(f"Pos per sample: min={min(pos_counts)}, max={max(pos_counts)}, avg={sum(pos_counts)/len(pos_counts):.1f}")
    print(f"Neg per sample: min={min(neg_counts)}, max={max(neg_counts)}, avg={sum(neg_counts)/len(neg_counts):.1f}")


if __name__ == "__main__":
    main()
