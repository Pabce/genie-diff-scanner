#!/usr/bin/env python3
"""Safety net: kill any matching process that grows past a memory limit.

    scripts/memwatch.py [--limit-gb 6] [--min-free-pct 35] [--hours 6] [--match genie-diff-scanner]

memguard.py caps a job you launch yourself. This watches the whole machine
instead, for jobs launched by something else (an agent, a forgotten shell):
every two seconds it looks at this project's processes and kills any single one
above the limit. If the machine's free memory falls below the floor it kills
the largest of them. Every kill is printed.

Only compute jobs are candidates: Python, pytest or gmkspl processes whose
command line contains the match string or whose working directory is inside
the repository (jobs are often started as ``.venv/bin/python ...`` after a
``cd``). Editors, agents, shells and everything else are never touched.
"""
import argparse
import os
import signal
import subprocess
import time


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CWD = {}


def in_repo(pid):
    """True if the process's working directory is inside the repository."""
    if pid not in _CWD:
        out = subprocess.run(["lsof", "-a", "-p", str(pid), "-d", "cwd", "-Fn"], capture_output=True, text=True).stdout
        cwd = next((line[1:] for line in out.splitlines() if line.startswith("n")), "")
        _CWD[pid] = cwd == REPO or cwd.startswith(REPO + os.sep)
    return _CWD[pid]


def processes(match, floor_gb=0.5):
    out = subprocess.run(["ps", "-axo", "pid=,rss=,command="], capture_output=True, text=True).stdout
    found = []
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) != 3 or "memwatch.py" in parts[2] or int(parts[0]) == os.getpid():
            continue
        pid, rss, command = int(parts[0]), int(parts[1]) / 1048576.0, parts[2]
        lowered = command.lower()
        job = any(word in lowered for word in ("python", "pytest", "gmkspl"))
        if not job or any(word in lowered for word in ("claude", "codex", "memguard.py")):
            continue
        if match in command or (rss > floor_gb and in_repo(pid)):
            found.append((pid, rss, command))
    return found


def free_percent():
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=5).stdout
        for line in out.splitlines():
            if "free percentage" in line:
                return float(line.rsplit(":", 1)[1].strip().rstrip("%"))
    except Exception:
        pass
    return 100.0


def kill(pid, why, command):
    print(f"[{time.strftime('%H:%M:%S')}] memwatch killed {pid}: {why}: {command[:140]}", flush=True)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit-gb", type=float, default=6.0)
    ap.add_argument("--min-free-pct", type=float, default=35.0)
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--match", default="genie-diff-scanner")
    args = ap.parse_args()
    end, peak, tick = time.time() + 3600 * args.hours, 0.0, 0
    print(f"memwatch: limit {args.limit_gb} GB per process matching {args.match!r}, "
          f"free-memory floor {args.min_free_pct}%", flush=True)
    while time.time() < end:
        found = processes(args.match)
        total = sum(rss for _, rss, _ in found)
        peak = max(peak, total)
        for pid, rss, command in found:
            if rss > args.limit_gb:
                kill(pid, f"{rss:.1f} GB over the {args.limit_gb} GB limit", command)
        tick += 1
        if tick % 3 == 0 and found and free_percent() < args.min_free_pct:
            pid, rss, command = max(found, key=lambda item: item[1])
            kill(pid, f"machine free memory under {args.min_free_pct}% (this process {rss:.1f} GB)", command)
        if tick % 150 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] memwatch: {len(found)} matching, {total:.1f} GB now, "
                  f"{peak:.1f} GB peak", flush=True)
        time.sleep(2)


if __name__ == "__main__":
    main()
