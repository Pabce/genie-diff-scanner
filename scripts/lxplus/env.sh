# Source this on lxplus (or an HTCondor node) before using diff-xsec:
#
#     source /eos/user/${USER:0:1}/$USER/diff-xsec/repo/scripts/lxplus/env.sh
#
# It expects the layout made by scripts/lxplus/install.sh:
#     $DIFF_XSEC_HOME/repo        this repository
#     $DIFF_XSEC_HOME/venv        Python 3.12 venv with the package installed editable
#     $DIFF_XSEC_HOME/genie-ref   config/ and data/ of the pinned GENIE checkout
#     $DIFF_XSEC_HOME/jax-cache   persistent XLA compilation cache, one folder per CPU type

if [ -n "${BASH_SOURCE:-}" ] && [ "${BASH_SOURCE[0]}" = "$0" ]; then
    echo "source this file; running it does nothing" >&2
    exit 1
fi

_here="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export DIFF_XSEC_HOME="${DIFF_XSEC_HOME:-$(cd "$_here/../../.." && pwd)}"
unset _here

# The pinned GENIE tree, never $GENIE (a different release changes the physics).
export DIFF_XSEC_GENIE_ROOT="${DIFF_XSEC_GENIE_ROOT:-$DIFF_XSEC_HOME/genie-ref}"

# Compiled XLA programs are reused across runs. lxplus and batch nodes mix CPU generations, and XLA:CPU code is
# compiled for the host's instruction set, so each CPU model and flag set gets its own cache folder.
_cpu_key="$( (grep -m1 '^model name' /proc/cpuinfo; grep -m1 '^flags' /proc/cpuinfo) 2>/dev/null | md5sum | cut -c1-12)"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$DIFF_XSEC_HOME/jax-cache/$_cpu_key}"
# Every program, not only those over JAX's 1 s default: measured 84 s against 94 s for a warm scripts/smoke.py.
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="${JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS:-0}"
export JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES="${JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES:-0}"
mkdir -p "$JAX_COMPILATION_CACHE_DIR" 2>/dev/null
unset _cpu_key

export JAX_ENABLE_X64=1
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"

# shellcheck disable=SC1091
. "$DIFF_XSEC_HOME/venv/bin/activate"
