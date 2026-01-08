#!/bin/bash
# GPU Monitor 启动脚本
# 使用 tmuxinator 创建分屏会话

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION_NAME="gpu-monitor"

echo "=========================================="
echo "  GPU Monitor 启动脚本"
echo "=========================================="

# 检查是否已存在同名会话
if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "会话 '$SESSION_NAME' 已存在"
    echo "选项:"
    echo "  1. 附加到现有会话: tmux attach -t $SESSION_NAME"
    echo "  2. 终止现有会话: tmux kill-session -t $SESSION_NAME"
    echo ""
    read -p "是否终止现有会话并重新启动? [y/N]: " choice
    if [[ "$choice" =~ ^[Yy]$ ]]; then
        tmux kill-session -t "$SESSION_NAME"
        echo "已终止现有会话"
    else
        echo "附加到现有会话..."
        tmux attach -t "$SESSION_NAME"
        exit 0
    fi
fi

# 检查 tmuxinator 是否安装
if command -v tmuxinator &> /dev/null; then
    echo "使用 tmuxinator 启动..."
    cd "$SCRIPT_DIR"
    tmuxinator start -p .tmuxinator.yml
else
    echo "tmuxinator 未安装，使用原生 tmux 启动..."
    
    # 创建新会话并运行 GPU 监控脚本
    tmux new-session -d -s "$SESSION_NAME" -c "$SCRIPT_DIR"
    
    # 重命名窗口
    tmux rename-window -t "$SESSION_NAME:0" "monitor"
    
    # 左侧面板: GPU 监控脚本
    tmux send-keys -t "$SESSION_NAME:0" "source .venv/bin/activate && echo '=== GPU 显存监控程序 ===' && python main.py" C-m
    
    # 垂直分割窗口
    tmux split-window -h -t "$SESSION_NAME:0" -c "$SCRIPT_DIR"
    
    # 右侧面板: nvidia-smi 实时监控
    tmux send-keys -t "$SESSION_NAME:0.1" "echo '=== NVIDIA GPU 状态监控 ===' && watch -n 1 nvidia-smi" C-m
    
    # 调整面板大小为 50:50
    tmux select-layout -t "$SESSION_NAME:0" even-horizontal
    
    # 选择左侧面板
    tmux select-pane -t "$SESSION_NAME:0.0"
    
    echo "会话已创建: $SESSION_NAME"
    echo ""
    echo "附加到会话..."
    tmux attach -t "$SESSION_NAME"
fi
