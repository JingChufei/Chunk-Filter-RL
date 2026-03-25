"""
Reward function for chunk relevance evaluation.

Computes F1 score based on model's classification of chunks as
fully_answer/partially_answer (positive) vs cannot_answer (negative),
compared against ground truth labels.

Also returns additional monitoring metrics:
- precision, recall
- rejection_rate: fraction of chunks predicted as negative
- miss_rate: fraction of true positives missed (= 1 - recall)
- false_accept_rate: fraction of true negatives incorrectly accepted (= FPR)
- format_valid: whether the model output was valid JSON
"""

import json
import logging
import re

logger = logging.getLogger(__name__)

# Labels that count as "relevant" (positive)
POSITIVE_LABELS = {"fully_answer", "partially_answer"}
# Labels that count as "not relevant" (negative)
NEGATIVE_LABELS = {"cannot_answer"}


def _parse_json_robust(text: str, source: str = "") -> dict:
    """Robustly parse JSON from model output, handling various edge cases.

    Handles:
    - <think>...</think> blocks (Qwen3 thinking mode)
    - Markdown code block wrappers (```json ... ```)
    - Trailing commas
    - Mismatched quotes

    Args:
        text: Raw model output text.
        source: Optional source identifier for logging.

    Returns:
        Parsed JSON as dict.

    Raises:
        json.JSONDecodeError: If JSON cannot be parsed after all fixes.
    """
    try:
        s = text
        if "</think>" in s:
            s = s.split("</think>")[-1]
        s = s.strip()
        for prefix, suffix in [("```json", "```"), ("`json", "`"), ("```", "```")]:
            if s.startswith(prefix):
                s = s[len(prefix) :]
                if s.endswith(suffix):
                    s = s[: -len(suffix)]
                s = s.strip()
                break

        start = s.find("{")
        end = s.rfind("}")
        if start == -1:
            raise json.JSONDecodeError("未找到 '{'", s, 0)
        s = s[start : end + 1] if end > start else s[start:] + "}"
        s = re.sub(r",\s*([\]\}])", r"\1", s)

        try:

            def fix_q(m):
                return f'{m.group(1)}"{m.group(2).replace(chr(34), chr(39))}"{m.group(3)}'

            s = re.sub(r'("[^"]+"\s*:\s*)"(.*?)"(\s*[,}\n])', fix_q, s)
        except Exception:
            pass

        return json.loads(s, strict=False)
    except Exception as e:
        logger.debug(f"{source} JSON 解析失败（模型输出非法JSON，属预期情况）: {e}")
        raise


def parse_model_output(solution_str: str, ground_truth_keys: set) -> dict | None:
    """Parse model output into chunk_id → predicted_label (0 or 1) mapping.

    Args:
        solution_str: Raw model output text.
        ground_truth_keys: Set of expected chunk_id strings (e.g., {"C001", "C002"}).

    Returns:
        Dict mapping chunk_id to 0 or 1, or None if parsing fails entirely.
    """
    try:
        parsed = _parse_json_robust(solution_str, source="chunk_relevance")
    except Exception:
        return None

    evaluations = parsed.get("evaluations", [])
    if not isinstance(evaluations, list) or len(evaluations) == 0:
        return None

    predictions = {}
    for eval_item in evaluations:
        if not isinstance(eval_item, dict):
            continue
        chunk_id = eval_item.get("chunk_id", "")
        label = eval_item.get("label", "").strip().lower()

        if chunk_id not in ground_truth_keys:
            continue

        if label in POSITIVE_LABELS:
            predictions[chunk_id] = 1
        elif label in NEGATIVE_LABELS:
            predictions[chunk_id] = 0
        else:
            # Unknown label → treat as negative (conservative)
            predictions[chunk_id] = 0

    return predictions if len(predictions) > 0 else None


def compute_score(solution_str, ground_truth, data_source=None, extra_info=None, **kwargs):
    """Compute F1 reward and monitoring metrics for chunk relevance evaluation.

    Args:
        solution_str: Model output text (may contain <think> blocks).
        ground_truth: Dict mapping chunk_id (str) → label (int, 0 or 1).
            Example: {"C001": 1, "C002": 0, "C003": 1}
        data_source: Unused, kept for API compatibility.
        extra_info: Unused, kept for API compatibility.

    Returns:
        Dict with:
            - score: F1 score ∈ [0, 1] (used as reward)
            - precision: TP / (TP + FP)
            - recall: TP / (TP + FN)
            - rejection_rate: fraction of chunks predicted as negative
            - miss_rate: FN / total_pos (漏杀比例)
            - false_accept_rate: FP / total_neg (误采比例)
            - format_valid: 1.0 if JSON parsed, 0.0 otherwise
    """
    # Handle ground_truth format: could be dict or JSON string
    if isinstance(ground_truth, str):
        try:
            ground_truth = json.loads(ground_truth)
        except json.JSONDecodeError:
            return {
                "score": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "rejection_rate": 0.0,
                "miss_rate": 1.0,
                "false_accept_rate": 0.0,
                "format_valid": 0.0,
            }

    gt_keys = set(ground_truth.keys())
    predictions = parse_model_output(solution_str, gt_keys)

    total_pos = sum(1 for v in ground_truth.values() if v == 1)
    total_neg = sum(1 for v in ground_truth.values() if v == 0)
    total_chunks = len(ground_truth)

    if predictions is None:
        # JSON parsing failed completely
        return {
            "score": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "rejection_rate": 1.0,  # treated as all rejected
            "miss_rate": 1.0 if total_pos > 0 else 0.0,
            "false_accept_rate": 0.0,
            "format_valid": 0.0,
        }

    # Compute confusion matrix
    tp = fp = fn = 0
    for cid, gt_label in ground_truth.items():
        pred = predictions.get(cid, 0)  # Missing predictions default to negative
        if gt_label == 1 and pred == 1:
            tp += 1
        elif gt_label == 0 and pred == 1:
            fp += 1
        elif gt_label == 1 and pred == 0:
            fn += 1

    pred_neg = sum(1 for cid in ground_truth if predictions.get(cid, 0) == 0)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "score": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "rejection_rate": float(pred_neg / total_chunks) if total_chunks > 0 else 0.0,
        "miss_rate": float(fn / total_pos) if total_pos > 0 else 0.0,
        "false_accept_rate": float(fp / total_neg) if total_neg > 0 else 0.0,
        "format_valid": 1.0,
    }
