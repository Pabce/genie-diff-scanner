#!/usr/bin/env bash
# From the Mac: test docs/INSTALL.md as a new user would, in clean Ubuntu containers on lxplus.
#
#     bash scripts/ubuntu-check/check.sh [ssh-host=lxplus]
#
# Packs what a clone gives (the tracked files; audit/ is a separate repository), builds the data
# bundle, and runs student.sh in Ubuntu 24.04 (system Python, venv, full: smoke + tune channel tests, ~15 min) and
# Ubuntu 22.04 (Python 3.10, so uv; quick: smoke + fast tests, ~5 min). Results come back to out/ubuntu/.
set -euo pipefail
host="${1:-lxplus}"
remote="${UBUNTU_CHECK_HOME:-/eos/user/p/pbarhama/genie-diff-scanner-ubuntu}"
repo="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

cd "$repo"
{
    git ls-files --cached --others --exclude-standard | grep -v '^audit/' | while read -r f; do [ -e "$f" ] && echo "$f"; done
} > "$work/tree.list"
flags=()
tar --version 2>/dev/null | grep -q bsdtar && flags=(--no-mac-metadata --no-xattrs)
COPYFILE_DISABLE=1 tar ${flags[@]+"${flags[@]}"} -czf "$work/genie-diff-scanner-tree.tar.gz" -T "$work/tree.list"
bash scripts/make_data_bundle.sh "$work/genie-diff-scanner-data.tar.gz"

ssh "$host" "mkdir -p '$remote' && rm -rf '$remote/results'"
rsync -a scripts/ubuntu-check/ "$work/genie-diff-scanner-tree.tar.gz" "$work/genie-diff-scanner-data.tar.gz" "$host:$remote/"
ssh "$host" "bash '$remote/build.sh'"
# One ssh session: the drives stage on the login node's local /tmp.
ssh "$host" "bash '$remote/drive.sh' 24.04 venv full; a=\$?; bash '$remote/drive.sh' 22.04 uv quick; b=\$?; exit \$((a|b))" \
    && status=0 || status=$?
mkdir -p out/ubuntu
rsync -a "$host:$remote/results/" out/ubuntu/
echo "check: exit $status; results in out/ubuntu/"
exit $status
