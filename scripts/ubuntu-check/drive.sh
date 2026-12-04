#!/bin/bash
# On an lxplus login node: run student.sh in a clean Ubuntu container (own HOME, no host environment).
# EOS needs the host's Kerberos ticket, which --cleanenv drops, so inputs and the image are staged on node-local
# /tmp and the results copied back to EOS. --containall makes /tmp a small tmpfs; bind node-local disk instead, as on
# a desktop. Args: version mode level.
set -uo pipefail
here="${UBUNTU_CHECK_HOME:-/eos/user/p/pbarhama/genie-diff-scanner-ubuntu}"
v="$1"; mode="$2"; level="$3"
stage="/tmp/pbarhama-ubuntu/$v-$mode"; rm -rf "$stage"; mkdir -p "$stage/home" "$stage/inputs" "$stage/tmp"
cp "$here/student.sh" "$here/genie-diff-scanner-tree.tar.gz" "$here/genie-diff-scanner-data.tar.gz" "$stage/inputs/"
cp "$here/ubuntu$v.sif" "$stage/"
echo "drive: $(hostname) $(date -Is) ubuntu$v $mode $level"
apptainer exec --containall --cleanenv --home "$stage/home:/home/student" --bind "$stage/inputs:/inputs" --bind "$stage/tmp:/tmp" \
    "$stage/ubuntu$v.sif" bash /inputs/student.sh "$mode" "$level"
status=$?
echo "drive: exit $status $(date -Is)"
mkdir -p "$here/results" && cp -r "$stage/inputs/results/." "$here/results/" 2>/dev/null
rm -rf "$stage"
exit $status
