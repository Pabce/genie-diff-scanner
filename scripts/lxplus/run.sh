#!/bin/bash
# Run a command in the diff-xsec environment, under the memory guard. Usable interactively on lxplus and as an
# HTCondor executable (see condor.sub):
#
#     $DIFF_XSEC_HOME/repo/scripts/lxplus/run.sh python my_fit.py --args
#
# DIFF_XSEC_LIMIT_GB (default 12) caps the job's memory; DIFF_XSEC_TIMEOUT (default 86400 s) its wall-clock.
set -eo pipefail
# Next to this script, or under DIFF_XSEC_HOME when HTCondor runs a copy of it from the job's scratch directory.
env_sh="$(cd "$(dirname "$0")" && pwd)/env.sh"
_user="$(id -un)"   # HTCondor jobs need not have $USER
[ -f "$env_sh" ] || env_sh="${DIFF_XSEC_HOME:-/eos/user/${_user:0:1}/$_user/diff-xsec}/repo/scripts/lxplus/env.sh"
# shellcheck disable=SC1091
source "$env_sh"
echo "run.sh: $(hostname) $(date -Is) cores=$(nproc) cache=$JAX_COMPILATION_CACHE_DIR" >&2
cd "$DIFF_XSEC_HOME/repo"
exec python scripts/memguard.py --limit-gb "${DIFF_XSEC_LIMIT_GB:-12}" --timeout "${DIFF_XSEC_TIMEOUT:-86400}" -- "$@"
