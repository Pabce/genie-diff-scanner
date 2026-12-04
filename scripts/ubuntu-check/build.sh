#!/bin/bash
# Build the two Ubuntu images on an lxplus login node (unprivileged, --fakeroot); images land on EOS.
set -euo pipefail
here="${UBUNTU_CHECK_HOME:-/eos/user/p/pbarhama/genie-diff-scanner-ubuntu}"
export APPTAINER_TMPDIR=/tmp/pbarhama-apptainer APPTAINER_CACHEDIR=/tmp/pbarhama-apptainer/cache
mkdir -p "$APPTAINER_CACHEDIR"
for v in 24.04 22.04; do
    [ -s "$here/ubuntu$v.sif" ] && { echo "build: ubuntu$v.sif exists"; continue; }
    echo "build: ubuntu$v $(date -Is)"
    apptainer build --fakeroot "$APPTAINER_TMPDIR/ubuntu$v.sif" "$here/ubuntu$v.def" 2>&1 | tail -5
    cp "$APPTAINER_TMPDIR/ubuntu$v.sif" "$here/"
done
for v in 24.04 22.04; do apptainer exec "$here/ubuntu$v.sif" bash -c '. /etc/os-release; echo "$PRETTY_NAME $(python3 --version) $(git --version)"'; done
