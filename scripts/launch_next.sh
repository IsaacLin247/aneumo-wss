#!/usr/bin/env bash
cd /workspace/aneumo-wss
tmux kill-session -t scale 2>/dev/null; tmux new-session -d -s scale "bash scripts/scale_geometries.sh"
tmux kill-session -t qnext 2>/dev/null; tmux new-session -d -s qnext "bash scripts/queue_next.sh"
sleep 3; tmux ls
