#!/usr/bin/env python3
"""Guarded, resumable queue for items 2.5 (rpv-restore1x-film) and 3.3 (rpv-restore2x-anime-v3).

  phase9-v10-queue.py run      advance the queue until done (0), yielded/paused (0), fault (3), or failure (1)
  phase9-v10-queue.py status   print state JSON, active latch/pause flags, and recent log lines

CPU steps always run through scripts/cpu-proof-guard.py --heavy with CUDA_VISIBLE_DEVICES=.
GPU steps always run through scripts/phase9-lab.py (DPMS dark, no player, no timing proof, no Xid).
Guard state, queue lock, state JSON, logs, outputs, and blind-vote packs live under the main checkout.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXIT_YIELD = 75
EXIT_FAULT = 3
STOP_GRACE_SECONDS = 20.0
TIMER_UNIT = "rpv-phase9-v10-queue.timer"
PYTHON_SYS = "/usr/bin/python3"
VENV_PY = ROOT / "lab/nn/.venv/bin/python"
FILM_ROOT = Path("/media/SSD/IA/rpv-nn/film")
V3_ROOT = Path("/media/SSD/IA/rpv-nn/anime-v3")
TEACHER_WEIGHTS = Path("/media/SSD/IA/rpv-nn/teacher/realesr-animevideov3.pth")

STEPS = (
    "film_prep",
    "anime_v3_cut",
    "train_F1P",
    "train_F1G",
    "finalize_film1x",
    "anime_v3_teacher",
    "train_R2V3p",
    "train_R2V3g",
    "finalize_anime_v3",
    "done",
)


def main_checkout() -> Path:
    common = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()
    return Path(common).parent


MAIN = main_checkout()
LAB_STATE_DIR = MAIN / "target/phase9/lab"
LOCK_FILE = LAB_STATE_DIR / "v10-queue.lock"
STATE_FILE = LAB_STATE_DIR / "v10-queue-state.json"
LOG_FILE = LAB_STATE_DIR / "v10-queue.log"
PAUSE_FILE = LAB_STATE_DIR / "PAUSE"
LATCHES = (
    MAIN / "target/GPU-XID-STOP",
    Path.home() / ".local/share/hypr-isolado/run/XID-ALERT",
)
FILM_OUT = MAIN / "target/phase9/film1x"
V3_OUT = MAIN / "target/phase9/v3"
VOTE_FILM_DIR = MAIN / ".preview/vote-film-1x"
VOTE_V3_DIR = MAIN / ".preview/vote-anime-v3"

ACTIVE_CHILD: subprocess.Popen | None = None
CANCELLED: list[int] = []


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with open(part, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, path)


def log_line(message: str, log_path: Path = LOG_FILE) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{now_iso()}] {message}\n"
    with open(log_path, "a") as f:
        f.write(line)
        f.flush()
    print(line, end="", flush=True)


def load_state(state_path: Path = STATE_FILE) -> dict:
    if state_path.is_file():
        try:
            data = json.loads(state_path.read_text())
            if isinstance(data, dict):
                return data
        except (OSError, ValueError):
            pass
    return {"state": "idle", "step": STEPS[0], "completed": [], "summaries": {}, "updated_at": now_iso()}


def save_state(state: dict, state_path: Path = STATE_FILE) -> None:
    state["updated_at"] = now_iso()
    write_json_atomic(state_path, state)


def active_latches(latches=LATCHES) -> list[str]:
    return [str(p) for p in latches if Path(p).exists()]


def run_child(cmd: list[str], cwd: Path = ROOT, log_path: Path = LOG_FILE) -> int:
    global ACTIVE_CHILD
    log_line(f"exec: {' '.join(cmd)}", log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "ab") as lf:
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        ACTIVE_CHILD = proc
        try:
            while True:
                rc = proc.poll()
                if rc is not None:
                    return rc
                if CANCELLED:
                    log_line(f"signal {CANCELLED[0]} received; forwarding SIGTERM to pid {proc.pid}", log_path)
                    try:
                        proc.send_signal(signal.SIGTERM)
                    except ProcessLookupError:
                        return proc.wait()
                    deadline = time.monotonic() + STOP_GRACE_SECONDS
                    while time.monotonic() < deadline:
                        rc = proc.poll()
                        if rc is not None:
                            return rc
                        time.sleep(0.5)
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                    return proc.wait()
                time.sleep(0.5)
        finally:
            ACTIVE_CHILD = None


def cpu_cmd(*args: str) -> list[str]:
    return [
        PYTHON_SYS,
        str(ROOT / "scripts/cpu-proof-guard.py"),
        "--heavy",
        "--lock-root",
        str(MAIN / "target/cpu-proof-arbitration"),
        "--",
        "env",
        "CUDA_VISIBLE_DEVICES=",
        *args,
    ]


def lab_cmd(*args: str) -> list[str]:
    return [PYTHON_SYS, str(ROOT / "scripts/phase9-lab.py"), *args]


def _mark_done(state: dict, step_name: str, summary: dict | None = None) -> None:
    if step_name not in state["completed"]:
        state["completed"].append(step_name)
    if summary is not None:
        state["summaries"][step_name] = summary


def _gate_verdict(json_path: Path, exit_code: int) -> dict:
    info: dict = {"exit_code": exit_code, "json": str(json_path)}
    if json_path.is_file():
        try:
            data = json.loads(json_path.read_text())
            info["gates"] = data.get("gates")
            info["pass"] = all(v is not False for v in (data.get("gates") or {}).values())
        except (OSError, ValueError):
            info["parse_error"] = True
    return info


def _step_film_prep(exec_fn) -> tuple[str, str, dict | None]:
    verify_cmd = [str(VENV_PY), str(ROOT / "lab/nn/prep_film.py"), "--verify-manifest"]
    if (FILM_ROOT / "manifest.json").is_file() and exec_fn(verify_cmd, ROOT) == 0:
        return "done", "film manifest already verified", {"skipped": True}
    rc = exec_fn(cpu_cmd(str(VENV_PY), str(ROOT / "lab/nn/prep_film.py"), "--workers", "2"), ROOT)
    if rc == EXIT_YIELD:
        return "waiting_guard", "film_prep yielded by CPU guard", None
    if rc != 0:
        return "failed", f"prep_film exited {rc}", None
    vrc = exec_fn(verify_cmd, ROOT)
    if vrc != 0:
        return "failed", f"prep_film --verify-manifest exited {vrc}", None
    return "done", "film dataset ready and verified", {"manifest": str(FILM_ROOT / "manifest.json")}


def _step_anime_v3_cut(exec_fn) -> tuple[str, str, dict | None]:
    marker = V3_ROOT / "cut-complete.json"
    if marker.is_file():
        return "done", "cut-complete.json already present", {"skipped": True}
    rc = exec_fn(cpu_cmd(str(VENV_PY), str(ROOT / "lab/nn/prep_anime_v3.py"), "--stage", "cut", "--workers", "2"), ROOT)
    if rc == EXIT_YIELD:
        return "waiting_guard", "anime_v3_cut yielded by CPU guard", None
    if rc != 0:
        return "failed", f"prep_anime_v3 --stage cut exited {rc}", None
    if not marker.is_file():
        return "failed", f"cut finished without {marker}", None
    return "done", "anime-v3 CPU cut complete", {"marker": str(marker)}


def _step_train(model: str, exec_fn) -> tuple[str, str, dict | None]:
    rc = exec_fn(lab_cmd("train", model), ROOT)
    if rc == EXIT_YIELD:
        return "waiting_dark_displays", f"train {model} yielded", None
    if rc == EXIT_FAULT:
        return "fault", f"GPU fault during train {model}", None
    if rc != 0:
        return "failed", f"train {model} exited {rc}", None
    return "done", f"train {model} complete", {"model": model}


def _step_anime_v3_teacher(exec_fn) -> tuple[str, str, dict | None]:
    man = V3_ROOT / "manifest.json"
    verify_cmd = [str(VENV_PY), str(ROOT / "lab/nn/prep_anime_v3.py"), "--verify-manifest"]
    prov_cmd = [str(VENV_PY), str(ROOT / "lab/nn/provenance.py"), "--manifest", str(man)]
    if man.is_file() and exec_fn(verify_cmd, ROOT) == 0 and exec_fn(prov_cmd, ROOT) == 0:
        return "done", "anime-v3 manifest already verified and FOSS-clean", {"skipped": True}
    rc = exec_fn(lab_cmd("teacher-v3", "--weights", str(TEACHER_WEIGHTS)), ROOT)
    if rc == EXIT_YIELD:
        return "waiting_dark_displays", "teacher-v3 yielded", None
    if rc == EXIT_FAULT:
        return "fault", "GPU fault during teacher-v3", None
    if rc != 0:
        return "failed", f"teacher-v3 exited {rc}", None
    if exec_fn(verify_cmd, ROOT) != 0:
        return "failed", "prep_anime_v3 --verify-manifest failed after teacher-v3", None
    if exec_fn(prov_cmd, ROOT) != 0:
        return "failed", "provenance.py --manifest failed after teacher-v3", None
    return "done", "teacher-v3 complete and FOSS-audited", {"manifest": str(man)}


def _step_finalize_film1x(exec_fn) -> tuple[str, str, dict | None]:
    done_marker = FILM_OUT / "DONE.json"
    if done_marker.is_file():
        return "done", "film1x DONE.json already present", {"skipped": True}
    FILM_OUT.mkdir(parents=True, exist_ok=True)
    ckpt = ROOT / "lab/nn/trainer/experiments/rpv-F1G/models/net_g_ema_30000.safetensors"
    cfg = ROOT / "lab/nn/configs/F1G.yml"
    model_out = FILM_OUT / "rpv-restore1x-film-v1.rpvnn"
    base_model = ROOT / "packaging/models/rpv-restore1x-anime-v1.rpvnn"
    base_json = FILM_OUT / "gates-baseline-anime-v1.json"
    cand_json = FILM_OUT / "gates-film-v1.json"

    if not model_out.is_file():
        rc = exec_fn(
            cpu_cmd(
                str(VENV_PY),
                str(ROOT / "lab/nn/export.py"),
                str(ckpt),
                str(cfg),
                str(model_out),
                "--manifest",
                str(FILM_ROOT / "manifest.json"),
                "--dataset",
                str(FILM_ROOT / "train"),
            ),
            ROOT,
        )
        if rc == EXIT_YIELD:
            return "waiting_guard", "film1x export yielded by CPU guard", None
        if rc != 0:
            return "failed", f"film1x export exited {rc}", None

    if not base_json.is_file():
        brc = exec_fn(
            cpu_cmd(str(VENV_PY), str(ROOT / "lab/nn/gates.py"), str(base_model), "--targets", "film1x", "--json", str(base_json)),
            ROOT,
        )
        if brc == EXIT_YIELD:
            return "waiting_guard", "film1x baseline gates yielded by CPU guard", None
        if brc not in (0, 1):
            return "failed", f"film1x baseline gates exited {brc}", None
    else:
        brc = 0

    if not cand_json.is_file():
        crc = exec_fn(
            cpu_cmd(
                str(VENV_PY),
                str(ROOT / "lab/nn/gates.py"),
                str(model_out),
                "--targets",
                "film1x",
                "--baseline",
                str(base_json),
                "--json",
                str(cand_json),
            ),
            ROOT,
        )
        if crc == EXIT_YIELD:
            return "waiting_guard", "film1x candidate gates yielded by CPU guard", None
        if crc not in (0, 1):
            return "failed", f"film1x candidate gates exited {crc}", None
    else:
        crc = 0

    if not (VOTE_FILM_DIR / "index.html").is_file() or not (VOTE_FILM_DIR / "key.json").is_file():
        vrc = exec_fn(
            cpu_cmd(str(VENV_PY), str(ROOT / "lab/nn/vote_film.py"), "build", "--model", str(model_out), "--out", str(VOTE_FILM_DIR)),
            ROOT,
        )
        if vrc == EXIT_YIELD:
            return "waiting_guard", "vote_film yielded by CPU guard", None
        if vrc != 0:
            return "failed", f"vote_film exited {vrc}", None

    summary = {
        "model": str(model_out),
        "baseline_gates": _gate_verdict(base_json, brc),
        "candidate_gates": _gate_verdict(cand_json, crc),
        "vote_dir": str(VOTE_FILM_DIR),
        "completed_at": now_iso(),
    }
    write_json_atomic(done_marker, summary)
    return "done", "film1x exported, gated, and blind vote built", summary


def _step_finalize_anime_v3(exec_fn) -> tuple[str, str, dict | None]:
    done_marker = V3_OUT / "DONE.json"
    if done_marker.is_file():
        return "done", "anime-v3 DONE.json already present", {"skipped": True}
    V3_OUT.mkdir(parents=True, exist_ok=True)
    ckpt = ROOT / "lab/nn/trainer/experiments/rpv-R2V3g/models/net_g_ema_40000.safetensors"
    cfg_p = ROOT / "lab/nn/configs/R2V3p.yml"
    cfg_g = ROOT / "lab/nn/configs/R2V3g.yml"
    man = V3_ROOT / "manifest.json"
    model_out = V3_OUT / "rpv-restore2x-anime-v3.rpvnn"
    sidecar = V3_OUT / "rpv-restore2x-anime-v3.provenance.json"
    base_model = ROOT / "packaging/models/rpv-restore2x-anime-v2.rpvnn"
    base_json = V3_OUT / "gates-baseline-v2.json"
    cand_json = V3_OUT / "gates-v3.json"

    if not model_out.is_file() or not sidecar.is_file():
        rc = exec_fn(
            cpu_cmd(
                str(VENV_PY),
                str(ROOT / "lab/nn/export.py"),
                str(ckpt),
                str(cfg_g),
                str(model_out),
                "--manifest",
                str(man),
                "--dataset",
                str(V3_ROOT / "train"),
                "--provenance-out",
                str(sidecar),
            ),
            ROOT,
        )
        if rc == EXIT_YIELD:
            return "waiting_guard", "anime-v3 export yielded by CPU guard", None
        if rc != 0:
            return "failed", f"anime-v3 export exited {rc}", None

    for prov_args in (
        ["--config", str(cfg_p)],
        ["--config", str(cfg_g)],
        ["--manifest", str(man), "--model", str(model_out), "--sidecar", str(sidecar)],
    ):
        prc = exec_fn([str(VENV_PY), str(ROOT / "lab/nn/provenance.py"), *prov_args], ROOT)
        if prc != 0:
            return "failed", f"provenance audit failed ({' '.join(prov_args)})", None

    if not base_json.is_file():
        brc = exec_fn(
            cpu_cmd(str(VENV_PY), str(ROOT / "lab/nn/gates.py"), str(base_model), "--targets", "v3", "--json", str(base_json)),
            ROOT,
        )
        if brc == EXIT_YIELD:
            return "waiting_guard", "anime-v3 baseline gates yielded by CPU guard", None
        if brc not in (0, 1):
            return "failed", f"anime-v3 baseline gates exited {brc}", None
    else:
        brc = 0

    if not cand_json.is_file():
        crc = exec_fn(
            cpu_cmd(
                str(VENV_PY),
                str(ROOT / "lab/nn/gates.py"),
                str(model_out),
                "--targets",
                "v3",
                "--baseline",
                str(base_json),
                "--json",
                str(cand_json),
            ),
            ROOT,
        )
        if crc == EXIT_YIELD:
            return "waiting_guard", "anime-v3 candidate gates yielded by CPU guard", None
        if crc not in (0, 1):
            return "failed", f"anime-v3 candidate gates exited {crc}", None
    else:
        crc = 0

    if not (VOTE_V3_DIR / "index.html").is_file() or not (VOTE_V3_DIR / "key.json").is_file():
        vrc = exec_fn(
            cpu_cmd(str(VENV_PY), str(ROOT / "lab/nn/vote_v3.py"), "build", "--v3", str(model_out), "--out", str(VOTE_V3_DIR)),
            ROOT,
        )
        if vrc == EXIT_YIELD:
            return "waiting_guard", "vote_v3 yielded by CPU guard", None
        if vrc != 0:
            return "failed", f"vote_v3 exited {vrc}", None

    summary = {
        "model": str(model_out),
        "provenance_sidecar": str(sidecar),
        "baseline_gates": _gate_verdict(base_json, brc),
        "candidate_gates": _gate_verdict(cand_json, crc),
        "vote_dir": str(VOTE_V3_DIR),
        "completed_at": now_iso(),
    }
    write_json_atomic(done_marker, summary)
    return "done", "anime-v3 exported, FOSS-audited, gated, and blind vote built", summary


def _disable_timer() -> None:
    try:
        subprocess.run(["systemctl", "--user", "disable", "--now", TIMER_UNIT], capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        pass


def execute_step(step: str, exec_fn=run_child) -> tuple[str, str, dict | None]:
    if step == "film_prep":
        return _step_film_prep(exec_fn)
    if step == "anime_v3_cut":
        return _step_anime_v3_cut(exec_fn)
    if step == "train_F1P":
        return _step_train("F1P", exec_fn)
    if step == "train_F1G":
        return _step_train("F1G", exec_fn)
    if step == "finalize_film1x":
        return _step_finalize_film1x(exec_fn)
    if step == "anime_v3_teacher":
        return _step_anime_v3_teacher(exec_fn)
    if step == "train_R2V3p":
        return _step_train("R2V3p", exec_fn)
    if step == "train_R2V3g":
        return _step_train("R2V3g", exec_fn)
    if step == "finalize_anime_v3":
        return _step_finalize_anime_v3(exec_fn)
    return "done", "all queue steps complete", None


def run_queue(
    state_path: Path = STATE_FILE,
    pause_path: Path = PAUSE_FILE,
    latches=LATCHES,
    exec_fn=run_child,
    log_path: Path = LOG_FILE,
    disable_timer_fn=_disable_timer,
) -> int:
    state = load_state(state_path)
    if state.get("state") == "done":
        log_line("queue already done", log_path)
        return 0
    for step in STEPS:
        if CANCELLED:
            state["state"] = "paused"
            state["step"] = step
            state["detail"] = f"cancelled by signal {CANCELLED[0]}"
            save_state(state, state_path)
            log_line(state["detail"], log_path)
            return 0
        found_latches = active_latches(latches)
        if found_latches:
            state["state"] = "fault"
            state["step"] = step
            state["detail"] = "latch present: " + ", ".join(found_latches)
            save_state(state, state_path)
            log_line(state["detail"], log_path)
            return EXIT_FAULT
        if Path(pause_path).exists():
            state["state"] = "paused"
            state["step"] = step
            state["detail"] = f"pause file present: {pause_path}"
            save_state(state, state_path)
            log_line(state["detail"], log_path)
            return 0
        if step in state.get("completed", []):
            continue
        if step == "done":
            _mark_done(state, "done")
            state["state"] = "done"
            state["step"] = "done"
            state["detail"] = "all steps complete"
            save_state(state, state_path)
            log_line("queue complete; disabling timer", log_path)
            disable_timer_fn()
            return 0

        state["state"] = "running"
        state["step"] = step
        state["detail"] = f"running {step}"
        save_state(state, state_path)
        log_line(f"starting step: {step}", log_path)

        outcome, detail, summary = execute_step(step, exec_fn=exec_fn)
        state["detail"] = detail
        if outcome == "done":
            _mark_done(state, step, summary)
            save_state(state, state_path)
            log_line(f"finished step: {step} ({detail})", log_path)
            continue
        if outcome in ("waiting_guard", "waiting_dark_displays"):
            state["state"] = outcome
            save_state(state, state_path)
            log_line(f"yielding at {step}: {detail}", log_path)
            return 0
        if outcome == "fault":
            state["state"] = "fault"
            save_state(state, state_path)
            log_line(f"FAULT at {step}: {detail}", log_path)
            return EXIT_FAULT
        state["state"] = "failed"
        save_state(state, state_path)
        log_line(f"FAILED at {step}: {detail}", log_path)
        return 1
    return 0


def cmd_run() -> int:
    LAB_STATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOCK_FILE, "a+") as lock_f:
        try:
            fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log_line("another queue instance holds the lock; exiting 0")
            return 0
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda n, _frame: CANCELLED.append(n))
        return run_queue()


def cmd_status() -> int:
    state = load_state()
    print(json.dumps(state, indent=2))
    print("paused:", PAUSE_FILE.exists())
    print("latches:", active_latches())
    if LOG_FILE.is_file():
        lines = LOG_FILE.read_text(errors="replace").splitlines()[-15:]
        print("--- recent log ---")
        for line in lines:
            print(line)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "status"))
    args = ap.parse_args(argv)
    if args.cmd == "status":
        return cmd_status()
    return cmd_run()


if __name__ == "__main__":
    raise SystemExit(main())
