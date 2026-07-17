"""SSH execution layer. ssh_argv() is a pure builder (tested offline);
run() shells out to the OpenSSH client that ships with Windows/Git.

Every remote command is a single string executed by the box's shell. Convention:
remote commands use single quotes only — Windows CreateProcess re-quoting of
double quotes inside arguments is not worth debugging.
"""
import subprocess
from pathlib import Path

CONNECT_TIMEOUT = 10  # seconds, ssh-level


def ssh_argv(server, remote_cmd):
    """argv list for `ssh <server> <remote_cmd>`. Pure — no side effects."""
    argv = [
        "ssh",
        "-o", "StrictHostKeyChecking=accept-new",  # rented boxes: new host key every rental
        "-o", f"ConnectTimeout={CONNECT_TIMEOUT}",
        "-o", "BatchMode=yes",                     # never hang on a password prompt
    ]
    if server.get("ssh_port"):
        argv += ["-p", str(server["ssh_port"])]
    if server.get("ssh_key"):
        argv += ["-i", str(Path(str(server["ssh_key"])).expanduser())]
    user = server.get("ssh_user") or "root"
    argv.append(f"{user}@{server['ssh_host']}")
    argv.append(remote_cmd)
    return argv


def run(server, remote_cmd, timeout=30):
    """Execute remotely. Returns {rc, out, err}; never raises."""
    if not server or not server.get("ssh_host"):
        return {"rc": -1, "out": "", "err": "no server selected or ssh_host empty"}
    try:
        p = subprocess.run(ssh_argv(server, remote_cmd), capture_output=True,
                           text=True, timeout=timeout)
        return {"rc": p.returncode, "out": p.stdout, "err": p.stderr}
    except subprocess.TimeoutExpired:
        return {"rc": -1, "out": "", "err": f"ssh timed out after {timeout}s"}
    except FileNotFoundError:
        return {"rc": -1, "out": "", "err": "ssh client not found on PATH"}
    except OSError as e:
        return {"rc": -1, "out": "", "err": f"ssh failed to start: {e}"}
