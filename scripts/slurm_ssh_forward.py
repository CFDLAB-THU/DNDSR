#!/usr/bin/env python3
"""Forward a Slurm job's compute-node loopback port through its login host."""

import argparse
from pathlib import Path
import select
import shlex
import signal
import subprocess
import sys


def ssh_options():
    return [
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=10",
        "-o", "ControlPath=none",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=20",
        "-o", "ServerAliveCountMax=3",
        "-o", "StrictHostKeyChecking=yes",
    ]


def forwarding(listen, destination):
    return f"127.0.0.1:{listen}:127.0.0.1:{destination}"


def job_allocation(job):
    result = subprocess.run(
        ["squeue", "--noheader", f"--jobs={job}", "--format=%i|%T|%N|%S"],
        text=True, capture_output=True, timeout=20,
    )
    if result.returncode and "Invalid job id specified" not in result.stderr:
        raise RuntimeError(
            f"could not query Slurm job {job}: {result.stderr.strip()}")
    for line in result.stdout.splitlines():
        job_id, state, nodes, start = line.strip().split("|")
        if job_id == job and state == "RUNNING":
            return nodes, start
    return None


def stop_child(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def run_relay(job, node, remote_port, relay_port, poll_seconds, expected_start):
    allocation = job_allocation(job)
    if allocation is None or (expected_start and expected_start != allocation[1]):
        raise RuntimeError(
            f"Slurm job {job} is not running with the requested start time")
    hostnames = subprocess.check_output(
        ["scontrol", "show", "hostnames", allocation[0]], text=True, timeout=20,
    ).splitlines()
    if node not in hostnames:
        raise RuntimeError(f"{node} is not in Slurm job {job}'s allocation")
    child = subprocess.Popen(
        ["ssh", "-NT", *ssh_options(), "-L", forwarding(relay_port,
                                                        remote_port), "--", node],
        stdin=subprocess.DEVNULL,
    )
    print(
        f"Watching Slurm job {job} on {node} for tunnel shutdown", flush=True)
    try:
        while True:
            readable, _, _ = select.select(
                [sys.stdin.buffer], [], [], poll_seconds)
            if readable and not sys.stdin.buffer.read1(1):
                print("Workstation connection closed", flush=True)
                return 0
            if child.poll() is not None:
                raise RuntimeError(
                    f"compute-node SSH exited with code {child.returncode}")
            if job_allocation(job) != allocation:
                print(
                    f"Slurm job {job} stopped or changed allocation. Closing tunnel", flush=True)
                return 0
    finally:
        stop_child(child)


def port(value):
    number = int(value)
    if not 1 <= number <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return number


def run_workstation():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("login", help="SSH alias of the Slurm login")
    parser.add_argument("job", help="exact Slurm job ID")
    parser.add_argument("node", help="allocated node that owns the service")
    parser.add_argument("--remote-port", required=True,
                        type=port, help="compute-node port")
    parser.add_argument("--relay-port", required=True,
                        type=port, help="free port on the login")
    parser.add_argument("--local-port", required=True,
                        type=port, help="free workstation port")
    parser.add_argument("--poll-seconds", type=int, default=20)
    parser.add_argument("--start-time", default="",
                        help="expected Slurm start time if known")
    args = parser.parse_args()
    if args.poll_seconds < 1:
        parser.error("--poll-seconds must be positive")
    if not args.job.isascii() or any(not part.isdecimal() for part in args.job.split("_")):
        parser.error("job must be a numeric ID or an exact array task ID")
    remote_command = shlex.join([
        "python3", "-u", "-c", Path(__file__).read_text(encoding="utf-8"),
        "--relay", args.job, args.node, str(
            args.remote_port), str(args.relay_port),
        str(args.poll_seconds), args.start_time,
    ])
    child = subprocess.Popen(
        ["ssh", "-T", *ssh_options(), "-L", forwarding(args.local_port, args.relay_port),
         "--", args.login, remote_command],
        stdin=subprocess.PIPE,
    )
    try:
        return child.wait()
    finally:
        child.stdin.close()
        stop_child(child)


def stop_on_signal(signum, _frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop_on_signal)
    signal.signal(signal.SIGHUP, stop_on_signal)
    try:
        if sys.argv[1:2] == ["--relay"]:
            job, node, remote, relay, seconds, start = sys.argv[2:]
            raise SystemExit(run_relay(job, node, int(remote),
                             int(relay), int(seconds), start))
        raise SystemExit(run_workstation())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (RuntimeError, OSError, subprocess.SubprocessError) as error:
        print(f"SSH forwarding failed: {error}", file=sys.stderr)
        raise SystemExit(1)
