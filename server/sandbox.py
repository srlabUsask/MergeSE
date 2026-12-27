"""Runs in the new process of a job, before the command: sets limits, then turns into the command.

    python -I -S sandbox.py <server pid> <cpu seconds> <largest file> <processes> <memory> <command...>   (0 = no limit)

A small program instead of subprocess's `preexec_fn`, which can deadlock in a server with threads.
Uses only the standard library and none of the server's modules.
"""
import ctypes
import os
import resource
import signal
import sys

PR_SET_PDEATHSIG = 1


def main() -> None:
    server, cpu, file_size, processes, memory = (int(n) for n in sys.argv[1:6])
    if sys.platform == "linux":
        # If the server dies, this job must not go on alone.
        ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
        if os.getppid() != server:
            sys.exit(1)             # it died before the line above
        try:
            # When memory runs out, the system should end this job, not the server.
            with open("/proc/self/oom_score_adj", "w") as f:
                f.write("1000")
        except OSError:
            pass
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))    # a crash must not fill the disk
    for kind, limit in ((resource.RLIMIT_CPU, cpu), (resource.RLIMIT_FSIZE, file_size),
                        (resource.RLIMIT_NPROC, processes), (resource.RLIMIT_AS, memory)):
        hard = resource.getrlimit(kind)[1]
        if limit > 0 and (hard == resource.RLIM_INFINITY or limit < hard):
            resource.setrlimit(kind, (limit, hard))
    os.execvp(sys.argv[6], sys.argv[6:])


if __name__ == "__main__":
    main()
