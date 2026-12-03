#!/usr/bin/env python3
"""Run a command under a memory cap and report its peak.

    scripts/memguard.py [--limit-gb 6] [--min-free-pct N] [--timeout 900] -- command args...

The command runs in its own process group. Twice a second the resident memory
of the whole group is summed; if it exceeds the limit, or the machine's free
memory percentage falls below the floor, the group is killed and the exit
status is 137. The peak is printed to stderr at the end either way.

The free-memory floor defaults to 30% on macOS, where it is memory_pressure's
free percentage, and 10% on Linux, where it is MemAvailable over MemTotal: a
shared login node or a desktop with a browser open often sits under 30%
available while having ample room for one job.

This machine has 48 GB. Run heavy jobs one at a time through this.
"""
import argparse
import os
import signal
import subprocess
import sys
import time


def group_rss_gb(pgid):
    out = subprocess.run(["ps", "-axo", "pgid=,rss="], capture_output=True, text=True).stdout
    total = 0
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == str(pgid):
            total += int(parts[1])
    return total / 1048576.0


def free_percent():
    if os.path.exists("/proc/meminfo"):  # Linux (lxplus, batch nodes): available over total
        try:
            info = {}
            with open("/proc/meminfo") as lines:
                for line in lines:
                    key, value = line.split(":", 1)
                    info[key] = float(value.split()[0])
            return 100.0 * info["MemAvailable"] / info["MemTotal"]
        except Exception:
            return 100.0
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=5).stdout
        for line in out.splitlines():
            if "free percentage" in line:
                return float(line.rsplit(":", 1)[1].strip().rstrip("%"))
    except Exception:
        pass
    return 100.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit-gb", type=float, default=6.0)
    ap.add_argument("--min-free-pct", type=float, default=10.0 if os.path.exists("/proc/meminfo") else 30.0)
    ap.add_argument("--timeout", type=float, default=900.0, help="seconds of wall-clock")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        ap.error("no command given")

    start_free = free_percent()
    if start_free < args.min_free_pct:
        print(f"memguard: not starting, only {start_free:.0f}% memory free", file=sys.stderr)
        return 75
    child = subprocess.Popen(command, start_new_session=True)
    started, peak, reason, ticks = time.time(), 0.0, None, 0
    while child.poll() is None:
        time.sleep(0.5)
        ticks += 1
        used = group_rss_gb(child.pid)
        peak = max(peak, used)
        if used > args.limit_gb:
            reason = f"group memory {used:.1f} GB over the {args.limit_gb:.1f} GB limit"
        elif time.time() - started > args.timeout:
            reason = f"over the {args.timeout:.0f} s time limit"
        elif ticks % 4 == 0 and free_percent() < args.min_free_pct:
            reason = f"machine free memory under {args.min_free_pct:.0f}%"
        if reason:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            break
    elapsed = time.time() - started
    print(f"memguard: peak {peak:.2f} GB, {elapsed:.0f} s" + (f", KILLED: {reason}" if reason else ""),
          file=sys.stderr)
    return 137 if reason else child.returncode


if __name__ == "__main__":
    sys.exit(main())
