#!/bin/bash
set -x

# export NCCL_TIMEOUT=7200  # 设置为 1小时 (默认通常是 600秒)
# export TORCH_DISTRIBUTED_TIMEOUT=7200

# 强制通过 Ray 传递环境变量 (尝试解决 600s 限制)
export RAY_runtime_env='{"env_vars": {"NCCL_TIMEOUT": "7200", "TORCH_DISTRIBUTED_TIMEOUT": "7200"}}'

# --- 1. USER CONFIGURATION ---
export RAY_memory_monitor_refresh_ms=0 
# 限制 vLLM 上下文长度, 防止分配过多显存导致 OOM (对应 2k+20k)
export VLLM_MAX_MODEL_LEN=10240 

LOG_DIR="/mnt/workspace/LLM/jingchufei/logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# EXPERIMENT_NAME="qwen3_8b_gspo_avg_empo_${TIMESTAMP}"
EXPERIMENT_NAME="qwen3_4b_gspo_ref_sum_dapo8020_${TIMESTAMP}"
# EXPERIMENT_NAME="qwen3_8b_dapo_ref_avg_dapo8020_${TIMESTAMP}"

LOG_FILE="${LOG_DIR}/train_log_${EXPERIMENT_NAME}.log"
mkdir -p "$LOG_DIR"

MODEL_PATH="/mnt/storage/models/Qwen3/Qwen3-4B-Thinking-2507"
# GSM8K_TRAIN="/mnt/data/MLLM/zz/verl_train/data/gsm8k_kp/train.parquet"
# GSM8K_TRAIN="/mnt/storage/MLLM/zyf/verl/data/empo_training_data/NM_20K_1010.parquet"
GSM8K_TRAIN="/mnt/storage/MLLM/zyf/datasets/dapo-17k-trainingset.parquet"
GSM8K_TEST="/mnt/data/MLLM/zz/verl_train/data/gsm8k_kp/test.parquet"

# --- 2. CORE PARAMETERS ---
# [CRITICAL UPDATE] Memory Safety
# offload=false  # 8k Context 建议开启
actor_param_offload=false
actor_optimizer_offload=false
ref_param_offload=false

ppo_micro_batch_size_per_gpu=4 # 从 8 降到 1, 防止 OOM

# [CRITICAL UPDATE] Algorithm (GSPO)
project_name='RL-GSPO'
loss_mode=gspo
loss_agg_mode="seq-mean-token-mean"
adv_estimator=grpo

# [CRITICAL UPDATE] Clipping (Corrected Values)
# 修正为非对称截断的实际偏移量或绝对值 (取决于代码实现, 通常配合 clamp使用绝对值范围)
# clip_ratio_low=0.2   # 意味着下界 1-0.2 = 0.8
# clip_ratio_high=0.27 # 意味着上界 1+0.27 = 1.27
clip_ratio_low=0.0003
clip_ratio_high=0.0004

# Data & Training
train_batch_size=512 # Global Batch (Samples)
ppo_mini_batch_size=128
n_resp_per_prompt=16  # 稍微调小 N 以加快单步迭代速度 (可选)
total_epochs=50      # PPO Epochs (Inner Loop)
total_training_steps=5000

# Context
max_prompt_length=2048
max_response_length=8192 # 16384 # 24576 # 8192

# Ref-LogProb Reward Hack Settings
use_kl_in_reward=false # 必须开启以激活 Ref Worker, 好像也不一定, 如果开启 use_kl_loss 一样可以激活 Ref Worker
kl_coef=0.0           # 系数设为 0 以禁用原生 KL

# Paths
CKPTS_DIR="/mnt/storage/LLM/jingchufei/upo/${EXPERIMENT_NAME}"
mkdir -p "$CKPTS_DIR"

# Performance
sp_size=1
# 增加 Buffer 防止 Token 溢出
actor_ppo_max_token_len=$(((max_prompt_length + max_response_length) * 4)) 

# --- 3. EXECUTION ---
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=${adv_estimator} \
    actor_rollout_ref.actor.policy_loss.loss_mode=${loss_mode} \
    data.train_files="['$GSM8K_TRAIN']" \
    data.val_files="['$GSM8K_TEST']" \
    data.train_batch_size=${train_batch_size} \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    algorithm.use_kl_in_reward=${use_kl_in_reward} \
    algorithm.kl_ctrl.kl_coef=${kl_coef} \
    actor_rollout_ref.actor.use_kl_loss=true \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.model.use_remove_padding=true \
    actor_rollout_ref.actor.use_dynamic_bsz=true \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=sync \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_mini_batch_size} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${ppo_micro_batch_size_per_gpu} \
    actor_rollout_ref.actor.fsdp_config.param_offload=${actor_param_offload} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${actor_optimizer_offload} \
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.enable_chunked_prefill=true \
    actor_rollout_ref.rollout.max_num_batched_tokens=$((max_prompt_length + max_response_length)) \
    actor_rollout_ref.rollout.max_model_len=$((max_prompt_length + max_response_length)) \
    actor_rollout_ref.ref.fsdp_config.param_offload=${ref_param_offload} \
    trainer.logger='["console","tensorboard"]' \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.test_freq=10 \
    trainer.total_epochs="${total_epochs}" \
    trainer.total_training_steps="${total_training_steps}" \
    trainer.default_local_dir="${CKPTS_DIR}" \
    $@ 2>&1 | tee "$LOG_FILE"