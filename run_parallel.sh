#!/usr/bin/env bash
# 同时运行 learnable 和 seqTransf 两种时间编码配置。
# Checkpoints 保存到 checkpoints/<name>_<timestamp>/，日志保存到 logs/train_<name>_<timestamp>.log

set -euo pipefail

# ====================== 修改1：设置脚本自身进程名为 agc ======================
printf "agc" > /proc/self/comm
# ==========================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

LEARNABLE_NAME="learnable_${TIMESTAMP}"
SEQTRANSF_NAME="seqTransf_${TIMESTAMP}"

echo "[$(date '+%H:%M:%S')] 启动 learnable  (run_name=${LEARNABLE_NAME})"
# ====================== 修改2：给Python进程指定名称 agc ======================
exec -a agc python "${SCRIPT_DIR}/train.py" \
    --config "${SCRIPT_DIR}/configs/default_agc.yaml" \
    --run_name "${LEARNABLE_NAME}" \
    --overrides "agc.temporal_encoding=learnable" \
    > "${SCRIPT_DIR}/logs/train_${LEARNABLE_NAME}.stdout" 2>&1 &
PID_LEARNABLE=$!

echo "[$(date '+%H:%M:%S')] 启动 seqTransf (run_name=${SEQTRANSF_NAME})"
# ====================== 修改2：给Python进程指定名称 agc ======================
exec -a agc python "${SCRIPT_DIR}/train.py" \
    --config "${SCRIPT_DIR}/configs/default_agc.yaml" \
    --run_name "${SEQTRANSF_NAME}" \
    --overrides "agc.temporal_encoding=seqTransf" \
    > "${SCRIPT_DIR}/logs/train_${SEQTRANSF_NAME}.stdout" 2>&1 &
PID_SEQTRANSF=$!

echo ""
echo "  learnable  PID: ${PID_LEARNABLE}  → checkpoints/${LEARNABLE_NAME}/"
echo "  seqTransf  PID: ${PID_SEQTRANSF}  → checkpoints/${SEQTRANSF_NAME}/"
echo ""
echo "等待两个任务结束..."

EXIT_LEARNABLE=0
EXIT_SEQTRANSF=0

wait "${PID_LEARNABLE}" || EXIT_LEARNABLE=$?
wait "${PID_SEQTRANSF}" || EXIT_SEQTRANSF=$?

echo ""
echo "========================================"
echo "全部任务结束"
echo "  learnable  exit code: ${EXIT_LEARNABLE}"
echo "  seqTransf  exit code: ${EXIT_SEQTRANSF}"
echo ""
echo "日志:"
echo "  ${SCRIPT_DIR}/logs/train_${LEARNABLE_NAME}.log  (主日志)"
echo "  ${SCRIPT_DIR}/logs/train_${LEARNABLE_NAME}.stdout (stdout/stderr)"
echo "  ${SCRIPT_DIR}/logs/train_${SEQTRANSF_NAME}.log  (主日志)"
echo "  ${SCRIPT_DIR}/logs/train_${SEQTRANSF_NAME}.stdout (stdout/stderr)"
echo "========================================"

if [[ ${EXIT_LEARNABLE} -ne 0 || ${EXIT_SEQTRANSF} -ne 0 ]]; then
    exit 1
fi