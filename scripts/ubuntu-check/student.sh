#!/bin/bash
# Runs inside the Ubuntu container as a fresh user, following docs/INSTALL.md. Args: mode (venv|uv) level (quick|full).
set -euo pipefail
mode="$1"; level="$2"
. /etc/os-release
out="/inputs/results/ubuntu$VERSION_ID-$mode"; mkdir -p "$out"
log() { echo "student: $(date +%T) $*"; }
log "$PRETTY_NAME, system $(python3 --version), mode $mode, level $level, cores $(nproc)"
cd "$HOME"; rm -rf genie-diff-scanner .cache; mkdir genie-diff-scanner; cd genie-diff-scanner
tar -xzf /inputs/genie-diff-scanner-tree.tar.gz
tar -xzf /inputs/genie-diff-scanner-data.tar.gz          # step 2
log "checkout $(du -sh . | cut -f1); GENIE $(cat genie-ref/GENIE_COMMIT)"
t0=$SECONDS
if [ "$mode" = venv ]; then                       # step 3, Ubuntu 24.04
    python3 -m venv .venv
    . .venv/bin/activate
    pip -q install -e '.[test]'
else                                              # step 3, uv (uv itself from PyPI here, not the curl installer)
    python3 -m venv "$HOME/uvtool"
    "$HOME/uvtool/bin/pip" -q install uv
    export PATH="$HOME/uvtool/bin:$PATH"
    uv --version
    uv sync --python 3.12 --extra test
    . .venv/bin/activate
fi
log "installed in $((SECONDS - t0)) s: $(python --version), $(python -c 'import jax,numpy;print("jax",jax.__version__,"numpy",numpy.__version__)')"
export JAX_COMPILATION_CACHE_DIR="$HOME/.cache/genie-diff-scanner-jax" JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0   # step 5
for run in cold warm; do
    t0=$SECONDS
    python scripts/memguard.py --limit-gb 8 -- python scripts/smoke.py > "$out/smoke-$run.json" 2> "$out/smoke-$run.err"
    log "smoke $run: $((SECONDS - t0)) s, $(tail -1 "$out/smoke-$run.err")"
done
python scripts/memguard.py --limit-gb 8 -- pytest -q tests/test_genie_paths.py tests/test_tune_resolve.py 2>&1 | tail -3 | tee "$out/pytest-quick.txt"
if [ "$level" = full ]; then
    t0=$SECONDS
    python scripts/memguard.py --limit-gb 8 --timeout 3600 -- pytest -q tests/test_tune_channels.py 2>&1 | tail -15 | tee "$out/pytest-channels.txt"
    log "test_tune_channels: $((SECONDS - t0)) s"
fi
log done
