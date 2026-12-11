#!/usr/bin/env bash
set -e
cd /home/math/stock
[ -d ".git" ] || exit 0
git remote get-url origin >/dev/null 2>&1 || { echo "ℹ️ 尚未設定 GitHub origin"; exit 0; }
export GIT_SSH_COMMAND="ssh -i /home/math/stock/.ssh_deploy/id_ed25519 -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
git add -f README.md .gitignore sync_to_github.sh app.py quant_engine.py 2>/dev/null || true
git add report/ models/ 2>/dev/null || true
git diff --cached --quiet && { echo "ℹ️ 無新變更"; exit 0; }
git commit -m "${1:-chore(auto): update model & qc report $(date +'%Y-%m-%d %H:%M:%S')}"
if git ls-remote --exit-code --heads origin main >/dev/null 2>&1; then
    git fetch origin main || true
    git merge -s ours --allow-unrelated-histories origin/main -m "chore: align main" >/dev/null 2>&1 || true
fi
git push -u origin main
echo "✅ 已推送至 GitHub！"
