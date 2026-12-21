"""Stop only this simulator's process group when training reports an exception."""
from __future__ import annotations
import argparse, json, os, signal, subprocess, time
from datetime import datetime, timezone
from pathlib import Path

def write_status(path, status, child_pid, exit_code=None):
    payload={"status":status,"technical_status":"fail" if status=="failed" else "pending",
             "child_pid":child_pid,"exit_code":exit_code,
             "timestamp_utc":datetime.now(timezone.utc).isoformat()}
    paths=list(path.parent.glob("training_progress_*.json"))+list(path.parent.glob("ntk_worker_progress_*.json"))
    if paths:
        latest=max(paths,key=lambda p:p.stat().st_mtime)
        try:
            record=json.loads(latest.read_text())
            payload["observed_progress"]={k:record.get(k) for k in ("stage","worker_id","step","batch","round_index","timestamp_utc")}
            payload["seconds_since_training_progress"]=round(time.time()-latest.stat().st_mtime,2)
        except (OSError,ValueError):
            pass
    tmp=path.with_name(path.name+f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload,indent=2)+"\n");tmp.replace(path)

def stop_group(child, grace=2.0):
    # The child was created with start_new_session=True. Never signal a name,
    # another job, the supervisor's process group, or an inherited group.
    if child.pid==os.getpgrp():
        raise RuntimeError("refusing to terminate an inherited process group")
    try: os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError: return
    deadline=time.monotonic()+grace
    while time.monotonic()<deadline:
        child.poll()
        time.sleep(0.05)
    try: os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError: pass
    try: child.wait(timeout=2)
    except subprocess.TimeoutExpired: pass

def fatal_child_exit(process_group, proc_root=Path("/proc"), stop_file=None):
    """Inspect only this new session's zombie exits, not command lines/data."""
    if not proc_root.is_dir():
        return None
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        # A reported failure takes precedence over an expensive host-wide scan.
        if stop_file is not None and stop_file.exists():
            return None
        try:
            text = (entry / "stat").read_text()
            fields = text[text.rfind(")") + 2:].split()
            if fields[0] == "Z" and int(fields[2]) == process_group:
                code = int(fields[49])
                if code & 127 or code >> 8:
                    return {"pid": int(entry.name), "wait_status": code}
        except (OSError, ValueError, IndexError):
            continue
    return None

def progress_stalled(directory, timeout):
    if timeout <= 0:
        return False
    paths = list(directory.glob("ntk_worker_progress_*.json"))
    paths.extend(directory.glob("training_progress_*.json"))
    if not paths:
        return False
    return time.time() - max(p.stat().st_mtime for p in paths) > timeout

def publish_supervisor_failure(path, stage, details):
    payload = {"status": "failed", "technical_status": "fail", "stage": stage,
               "timestamp_utc": datetime.now(timezone.utc).isoformat(), **details}
    path.write_text(json.dumps(payload, indent=2) + "\n")

def supervise(command, failure_file):
    failure_file=Path(failure_file)
    failure_file.parent.mkdir(parents=True,exist_ok=True)
    if failure_file.exists():
        raise RuntimeError("refusing to reuse a directory containing a training failure")
    status_path=failure_file.parent/"training_runtime_status.json"
    child=subprocess.Popen(command,start_new_session=True)
    stopped=[]
    def interrupted(signum, frame):
        stopped.append(signum)
    previous={sig:signal.signal(sig,interrupted) for sig in (signal.SIGTERM,signal.SIGINT)}
    last_status=0.0
    last_child_check=0.0
    progress_timeout=float(os.environ.get("TRAIN_PROGRESS_TIMEOUT_SECONDS",
                                           os.environ.get("NTK_PROGRESS_TIMEOUT_SECONDS", "0")))
    startup_timeout=float(os.environ.get("TRAIN_STARTUP_TIMEOUT_SECONDS", "0"))
    started=time.monotonic()
    code=1
    try:
        while True:
            if stopped:
                code=128+stopped[0];break
            if failure_file.exists():
                print("[training-supervisor] simulator reported failure; terminating its process group",flush=True)
                code=1;break
            if time.monotonic()-last_child_check >= 2:
                fatal=fatal_child_exit(child.pid, stop_file=failure_file)
                if failure_file.exists():
                    code=1
                    break
                if fatal:
                    publish_supervisor_failure(failure_file, "child_process_exit", fatal)
                    print("[training-supervisor] child exited abnormally; terminating only its simulator group", flush=True)
                    code=1;break
                progress_exists = any(failure_file.parent.glob("*training_progress_*.json")) or any(
                    failure_file.parent.glob("ntk_worker_progress_*.json"))
                if startup_timeout > 0 and not progress_exists and time.monotonic()-started > startup_timeout:
                    publish_supervisor_failure(failure_file, "training_startup_timeout",
                                               {"timeout_seconds": startup_timeout})
                    code=1;break
                if progress_stalled(failure_file.parent, progress_timeout):
                    publish_supervisor_failure(failure_file, "training_progress_timeout",
                                               {"timeout_seconds": progress_timeout})
                    print("[training-supervisor] training or surrogate progress stalled; terminating only its simulator group", flush=True)
                    code=1;break
                last_child_check=time.monotonic()
            result=child.poll()
            if result is not None:
                code=result if result>=0 else 128-result
                break
            if time.monotonic()-last_status>=15:
                write_status(status_path,"running",child.pid)
                last_status=time.monotonic()
            time.sleep(0.2)
    finally:
        stop_group(child)
        write_status(status_path,"completed" if code==0 else "failed",child.pid,code)
        for sig,handler in previous.items():signal.signal(sig,handler)
    return code

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--failure-file",required=True)
    parser.add_argument("command",nargs=argparse.REMAINDER)
    args=parser.parse_args()
    command=args.command[1:] if args.command[:1]==["--"] else args.command
    if not command:parser.error("simulator command required")
    raise SystemExit(supervise(command,args.failure_file))
