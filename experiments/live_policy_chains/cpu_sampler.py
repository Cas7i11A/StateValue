"""Sample CPU use of a process tree once per second (diagnostic for the tier-on stall).

Usage: python cpu_sampler.py ROOT_PID OUT_CSV
Writes one row per second and process: time, node load average, pid, command,
process CPU % (100 = one core), thread count and the four busiest threads.
Stops when ROOT_PID exits.
"""
import os
import sys
import time

TICK = os.sysconf("SC_CLK_TCK")


def descendants(root):
    children = {}
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            ppid = int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(pid))
    out, stack = [], [root]
    while stack:
        pid = stack.pop()
        out.append(pid)
        stack.extend(children.get(pid, []))
    return out


def ticks(path):
    fields = open(path).read().rsplit(")", 1)[1].split()
    return int(fields[11]) + int(fields[12])  # utime + stime


def snapshot(pids):
    snap = {}
    for pid in pids:
        try:
            comm = open(f"/proc/{pid}/cmdline").read().replace("\0", " ")[:60] or open(f"/proc/{pid}/comm").read().strip()
            total = ticks(f"/proc/{pid}/stat")
            threads = {}
            for tid in os.listdir(f"/proc/{pid}/task"):
                try:
                    name = open(f"/proc/{pid}/task/{tid}/comm").read().strip()
                    threads[(int(tid), name)] = ticks(f"/proc/{pid}/task/{tid}/stat")
                except OSError:
                    pass
            snap[pid] = (comm, total, threads)
        except OSError:
            pass
    return snap


def main(root, out):
    root = int(root)
    with open(out, "w") as f:
        f.write("time,load1,pid,command,cpu_pct,threads,top_threads\n")
        prev, prev_t = snapshot(descendants(root)), time.monotonic()
        while os.path.exists(f"/proc/{root}"):
            time.sleep(1)
            cur, now = snapshot(descendants(root)), time.monotonic()
            dt = now - prev_t
            load = open("/proc/loadavg").read().split()[0]
            for pid, (comm, total, threads) in cur.items():
                if pid not in prev:
                    continue
                pct = 100 * (total - prev[pid][1]) / TICK / dt
                if pct < 1:
                    continue
                busy = sorted(((100 * (t - prev[pid][2].get(k, t)) / TICK / dt, k[1]) for k, t in threads.items()), reverse=True)[:4]
                top = " ".join(f"{name}:{p:.0f}" for p, name in busy if p >= 1)
                f.write(f"{time.strftime('%H:%M:%S')},{load},{pid},\"{comm.strip()}\",{pct:.0f},{len(threads)},{top}\n")
            f.flush()
            prev, prev_t = cur, now


if __name__ == "__main__":
    main(*sys.argv[1:3])
