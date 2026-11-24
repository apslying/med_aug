#!/bin/bash
# Launch the coding agent in a detachable tmux session on the current login node.
set -euo pipefail
SESSION=med_aug
CLAUDE_BIN=$(ls -d ~/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary/claude | sort -V | tail -1)
cd ~/med_aug
echo "Login node: $(hostname)  (reattach on THIS node: ssh $(hostname) then tmux attach -t $SESSION)"
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "Session exists; attaching."; exec tmux attach -t "$SESSION"
fi
tmux new-session -d -s "$SESSION" -c ~/med_aug \
  "\"$CLAUDE_BIN\" --permission-mode auto --name med_aug \"\$(cat AGENT_KICKOFF.md)\"; exec bash"
exec tmux attach -t "$SESSION"
