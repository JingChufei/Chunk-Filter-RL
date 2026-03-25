#!/bin/bash
# RL Training for Chunk Relevance Classification using GRPO
# Base model: Qwen3-8B (test run), later switch to Qwen3-32B SFT domain model
# Task: Given query + N chunks, model outputs JSON evaluations (fully_answer/partially_answer/cannot_answer)
# Reward: F1 score of chunk classification

set -x

export RAY_memory_monitor_refresh_ms=0
export VLLM_MAX_MODEL_LEN=26624  # 18000 prompt + 8192 response + buffer (expert val max=17195)

# --- LOGGING ---
LOG_DIR="/mnt/workspace/LLM/jingchufei/logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
EXPERIMENT_NAME="qwen3_8b_chunk_relevance_f1_${TIMESTAMP}"
LOG_FILE="${LOG_DIR}/train_log_${EXPERIMENT_NAME}.log"
mkdir -p "$LOG_DIR"

# --- Clear stale Ray address ---
unset RAY_ADDRESS

# --- MODEL & DATA ---
MODEL_PATH="/mnt/storage/models/Qwen3/Qwen3-8B"
TRAIN_DATA="/mnt/data/LLM/jingchufei/b8_qc_chunk_relevance/train.parquet"
VAL_DATA="/mnt/data/LLM/jingchufei/b8_qc_chunk_relevance/test.parquet"
EXPERT_VAL_DATA="/mnt/data/LLM/jingchufei/b8_qc_chunk_relevance/expert_val.parquet"

# --- CHECKPOINT ---
CKPTS_DIR="/mnt/storage/LLM/jingchufei/upo/${EXPERIMENT_NAME}"
mkdir -p "$CKPTS_DIR"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$TRAIN_DATA \
    data.val_files="[$VAL_DATA,$EXPERT_VAL_DATA]" \
    data.train_batch_size=128 \
    data.max_prompt_length=18000 \
    data.max_response_length=8192 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.9 \
    actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=true \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.enable_chunked_prefill=true \
    actor_rollout_ref.rollout.max_num_batched_tokens=26624 \
    actor_rollout_ref.rollout.max_model_len=26624 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console","tensorboard"]' \
    trainer.default_local_dir="${CKPTS_DIR}" \
    trainer.project_name='RL-ChunkRelevance' \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=5 \
    trainer.test_freq=5 \
    trainer.total_epochs=15 \
    $@ 2>&1 | tee "$LOG_FILE"
