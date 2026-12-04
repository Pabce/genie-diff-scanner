#!/bin/bash
# Run a command in the genie-diff-scanner environment, under the memory guard. Usable interactively on lxplus and as an
# HTCondor executable (see condor.sub):
#
#     $GENIE_DIFF_SCANNER_HOME/repo/scripts/lxplus/run.sh python my_fit.py --args
#
# GENIE_DIFF_SCANNER_LIMIT_GB (default 12) caps the job's memory; GENIE_DIFF_SCANNER_TIMEOUT (default 86400 s) its wall-clock.
set -eo pipefail
# Next to this script, or under GENIE_DIFF_SCANNER_HOME when HTCondor runs a copy of it from the job's scratch directory.
env_sh="$(cd "$(dirname "$0")" && pwd)/env.sh"
_user="$(id -un)"   # HTCondor jobs need not have $USER
[ -f "$env_sh" ] || env_sh="${GENIE_DIFF_SCANNER_HOME:-/eos/user/${_user:0:1}/$_user/genie-diff-scanner}/repo/scripts/lxplus/env.sh"
# shellcheck disable=SC1091
source "$env_sh"
echo "run.sh: $(hostname) $(date -Is) cores=$(nproc) cache=$JAX_COMPILATION_CACHE_DIR" >&2
cd "$GENIE_DIFF_SCANNER_HOME/repo"
exec python scripts/memguard.py --limit-gb "${GENIE_DIFF_SCANNER_LIMIT_GB:-12}" --timeout "${GENIE_DIFF_SCANNER_TIMEOUT:-86400}" -- "$@"
