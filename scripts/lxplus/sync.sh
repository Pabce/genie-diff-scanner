#!/usr/bin/env bash
# Push this checkout and the pinned GENIE config/data to lxplus, then build or refresh the venv there.
#
#     scripts/lxplus/sync.sh [ssh-host] [remote-home]
#
# Defaults: host lxplus, remote home /eos/user/p/pbarhama/diff-xsec (the AFS work volume is full; EOS has room).
# Sends the tracked files except audit/ (22 GB), plus the three audit files the tune channels read at run time,
# and data/local/ from the main checkout when present. GENIE comes from DIFF_XSEC_GENIE_ROOT, default the local
# genie-dev checkout; its commit is written to genie-ref/GENIE_COMMIT.
set -euo pipefail

host="${1:-lxplus}"
remote="${2:-/eos/user/p/pbarhama/diff-xsec}"
repo="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
genie="${DIFF_XSEC_GENIE_ROOT:-/Users/pbarham/opt/genie-dev}"
list="$(mktemp)"
trap 'rm -f "$list"' EXIT

cd "$repo"
{
    git ls-files --cached --others --exclude-standard | grep -v '^audit/'
    # Runtime inputs of tunes/channels/small.py and coherent_rein_sehgal.py.
    echo audit/full-port-execution-2026-10-31/coherent-rs/pilot-v3/fixture.json
    echo audit/full-port-execution-2026-10-31/coherent-bs/source/pion-inputs.json
    echo audit/full-port-execution-2026-10-31/diffractive/standalone-integrals-tau-v1/inputs.json
} > "$list"

ssh "$host" "mkdir -p '$remote/repo/data' '$remote/genie-ref/data'"
echo "sync: repository ($(wc -l < "$list") files)"
rsync -a --files-from="$list" ./ "$host:$remote/repo/"
main="$(git rev-parse --path-format=absolute --git-common-dir)/.."
if [ -d "$main/data/local" ]; then
    echo "sync: data/local"
    rsync -a "$main/data/local/" "$host:$remote/repo/data/local/"
fi
if [ -d "$main/out/tune-census" ]; then
    # Reduced official GENIE splines (about 1 MB); tests/test_tune_channels.py skips its spline check without them.
    echo "sync: out/tune-census spline references"
    rsync -a --include='*/' --include='spline_*.json' --exclude='*' --prune-empty-dirs \
        "$main/out/tune-census" "$host:$remote/repo/out/"
fi

echo "sync: GENIE config and data/evgen from $genie"
rsync -a "$genie/config" "$host:$remote/genie-ref/"
rsync -a "$genie/data/evgen" "$host:$remote/genie-ref/data/"
commit="$(git -C "$genie" rev-parse HEAD)"
dirty="$(git -C "$genie" status --porcelain -- config data | head -c1)"
ssh "$host" "echo '$commit${dirty:+ (dirty)}' > '$remote/genie-ref/GENIE_COMMIT'"

echo "sync: venv"
ssh "$host" "bash '$remote/repo/scripts/lxplus/install.sh' '$remote'"
