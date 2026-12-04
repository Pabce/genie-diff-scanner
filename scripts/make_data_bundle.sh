#!/usr/bin/env bash
# Pack the inputs a fresh checkout lacks into one tarball, for installing genie-diff-scanner on another machine:
#
#     bash scripts/make_data_bundle.sh [--with-local-data] [out.tar.gz]   (default out/genie-diff-scanner-data.tar.gz)
#
# Unpack it at the top of the checkout (tar -xzf genie-diff-scanner-data.tar.gz). It holds
#     genie-ref/config, genie-ref/data/evgen   the pinned GENIE tree; genie_diff_scanner.genie_paths finds it there
#     genie-ref/GENIE_COMMIT                   the GENIE commit it came from
#     out/tune-census/**/spline_*.json         reduced official GENIE splines used by the tune tests (git-ignored)
#     BUNDLE_INFO                              genie-diff-scanner commit and date
# With --with-local-data it also holds data/local/ (comparison data, git-ignored). That is third-party data whose
# terms do not allow redistribution, so the published bundle is made without it.
# GENIE comes from GENIE_DIFF_SCANNER_GENIE_ROOT, default the local genie-dev checkout. data/local and out/ come from the
# main checkout when this runs in a worktree.
set -euo pipefail

repo="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
main="$(cd "$(git -C "$repo" rev-parse --path-format=absolute --git-common-dir)/.." && pwd)"
genie="${GENIE_DIFF_SCANNER_GENIE_ROOT:-/Users/pbarham/opt/genie-dev}"
local_data=
if [ "${1:-}" = --with-local-data ]; then local_data=1; shift; fi
out="${1:-$repo/out/genie-diff-scanner-data.tar.gz}"
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT

[ -d "$genie/config" ] && [ -d "$genie/data/evgen" ] || { echo "make_data_bundle: no GENIE tree at $genie" >&2; exit 1; }
mkdir -p "$stage/genie-ref/data" "$stage/out"
rsync -a "$genie/config" "$stage/genie-ref/"
rsync -a "$genie/data/evgen" "$stage/genie-ref/data/"
dirty="$(git -C "$genie" status --porcelain -- config data | head -c1)"
echo "$(git -C "$genie" rev-parse HEAD)${dirty:+ (dirty)}" > "$stage/genie-ref/GENIE_COMMIT"

if [ -n "$local_data" ]; then
    for src in "$repo" "$main"; do
        [ -d "$src/data/local" ] && { rsync -a "$src/data/local" "$stage/data/"; break; }
    done
fi
for src in "$repo" "$main"; do
    if [ -d "$src/out/tune-census" ]; then
        rsync -a --include='*/' --include='spline_*.json' --exclude='*' --prune-empty-dirs \
            "$src/out/tune-census" "$stage/out/"
        break
    fi
done
printf 'genie-diff-scanner %s\ncreated %s\nGENIE %s\n' "$(git -C "$repo" rev-parse HEAD)" "$(date -u +%FT%TZ)" \
    "$(cat "$stage/genie-ref/GENIE_COMMIT")" > "$stage/BUNDLE_INFO"

mkdir -p "$(dirname "$out")"
# On macOS, keep resource forks and extended attributes out: GNU tar warns about them on Linux.
flags=()
tar --version 2>/dev/null | grep -q bsdtar && flags=(--no-mac-metadata --no-xattrs)
COPYFILE_DISABLE=1 tar ${flags[@]+"${flags[@]}"} -C "$stage" -czf "$out" BUNDLE_INFO genie-ref out ${local_data:+data}
echo "make_data_bundle: $out ($(du -h "$out" | cut -f1))"
for part in genie-ref out/tune-census ${local_data:+data/local}; do
    [ -e "$stage/$part" ] && echo "  $part: $(du -sh "$stage/$part" | cut -f1)" || echo "  $part: absent" >&2
done
