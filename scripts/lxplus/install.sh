#!/usr/bin/env bash
# Build (or refresh) the Python venv for genie-diff-scanner on lxplus. Run on lxplus:
#
#     bash scripts/lxplus/install.sh [/eos/user/<initial>/<user>/genie-diff-scanner]
#
# Needs $home/repo (this repository) and $home/genie-ref (from scripts/lxplus/sync.sh). The interpreter is LCG's
# Python 3.12 on CVMFS, which lxplus and the HTCondor batch nodes both mount. The EL9 default python3 is 3.9, too
# old for the package, and /usr/bin/python3.12 exists on lxplus but not on batch nodes, so a venv built from it
# fails there with "python: not found". FORCE=1 rebuilds an existing venv.
set -euo pipefail

user="$(id -un)"
home="${1:-/eos/user/${user:0:1}/$user/genie-diff-scanner}"
python="${PYTHON:-/cvmfs/sft.cern.ch/lcg/releases/Python/3.12.11-531c6/x86_64-el9-gcc13-opt/bin/python3.12}"

if [ "${FORCE:-0}" = 1 ] || [ ! -x "$home/venv/bin/python" ] || [ "$(readlink -f "$home/venv/bin/python")" != "$(readlink -f "$python")" ]; then
    rm -rf "$home/venv"
    echo "install: creating $home/venv with $python"
    "$python" -m venv "$home/venv"
    "$home/venv/bin/pip" -q install --upgrade pip
fi
# Editable: the channels read config/ and three audit files relative to the checkout.
"$home/venv/bin/pip" -q install -e "$home/repo[test]"

for path in genie-ref/config genie-ref/data/evgen; do
    [ -d "$home/$path" ] || { echo "install: missing $home/$path (run scripts/lxplus/sync.sh)" >&2; exit 1; }
done
# shellcheck disable=SC1091
. "$home/repo/scripts/lxplus/env.sh"
python - <<'EOF'
import jax, numpy
from genie_diff_scanner.genie_paths import genie_config_root, genie_data_root
print("install: jax", jax.__version__, "numpy", numpy.__version__, "x64", jax.config.jax_enable_x64)
print("install: GENIE config", genie_config_root(), "data", genie_data_root())
print("install: XLA cache", jax.config.jax_compilation_cache_dir)
EOF
