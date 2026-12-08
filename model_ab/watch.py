"""Straznik E-005 na Macu: co 15 min czyta status poda (SSH) i stan instancji (vastai), zapisuje linie do watch.log.

KONCZY SIE kodem != 0 (zeby obudzic koordynatora), nigdy nie niszczy instancji. Kody wyjscia:
  10 faza done (wyniki gotowe do odbioru)   2 instancja zniknela / nie dziala   3 blad SSH 2 razy z rzedu
  4 bezczynnosc kart z przebiegiem (< 10% przez 2 odczyty w fazie GPU)   5 status.json albo postep treningu stoi > 20 min
  6 koszt > 90% limitu   7 faza failed/stopped albo guard STOP na podzie   8 faza data trwa za dlugo (> 90 min)
Logika decyzji (`decide`) jest czysta i testowana na atrapie (tests/test_model_ab.py); wejscie sieciowe w `RealSource`.
Uzycie: model_ab/watch.sh <instance_id> <usd_limit> <usd_per_h>   (opakowuje w caffeinate -i)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

GPU_PHASES = {"calib", "pilot", "train"}
IDLE_UTIL = 10.0
STALE_S = 20 * 60
DATA_MAX_S = int(os.environ.get("E005_DATA_MAX_MIN", "90")) * 60   # E-008 (4,4 GB, ok. 3x E-007): ok. 35-45 min wg skalowania, 90 nadal wystarcza
COST_FRAC = 0.90


@dataclass
class State:
    idle_reads: int = 0
    ssh_fail: int = 0
    last_progress_sig: str = ""
    last_progress_ts: float = 0.0
    last_status_ts: float = 0.0
    data_since: float = 0.0
    start_wall: float = field(default_factory=time.time)


def progress_sig(st: dict) -> str:
    runs = st.get("active_runs") or []
    return json.dumps([(r.get("run"), r.get("step")) for r in runs]) + f"|{st.get('phase')}|{st.get('done_runs')}"


def decide(state: State, now: float, inst: dict | None, status: dict | None, ssh_err: str, usd_limit: float, usd_per_h: float,
           started_epoch: float | None = None) -> tuple[int | None, str]:
    """Zwraca (kod_wyjscia | None, opis). Modyfikuje `state`."""
    if inst is None or inst.get("actual_status") not in (None, "running", "loading"):
        return 2, f"instancja zniknela albo nie dziala: {None if inst is None else inst.get('actual_status')}"
    spent = ((now - (started_epoch or state.start_wall)) / 3600.0) * usd_per_h
    if spent > COST_FRAC * usd_limit:
        return 6, f"koszt {spent:.2f} USD > {COST_FRAC:.0%} limitu {usd_limit}"
    if status is None:
        state.ssh_fail += 1
        if state.ssh_fail >= 2:
            return 3, f"blad SSH/odczytu status.json 2 razy z rzedu: {ssh_err}"
        return None, f"UWAGA odczyt nieudany ({state.ssh_fail}/2): {ssh_err}"
    state.ssh_fail = 0
    phase = status.get("phase", "?")
    if phase == "done":
        return 10, "faza done: wyniki gotowe do odbioru"
    if phase in ("failed", "stopped") or str(status.get("guard", "")).startswith("STOP"):
        return 7, f"faza {phase}, guard {status.get('guard')}, blad: {status.get('last_error')}"
    # swiezosc statusu (demon pisze co minute)
    if status.get("ts"):
        state.last_status_ts = float(status["ts"])
    if state.last_status_ts and now - state.last_status_ts > STALE_S:
        return 5, f"status.json nieswiezy: ostatni zapis {int((now - state.last_status_ts) / 60)} min temu"
    sig = progress_sig(status)
    if sig != state.last_progress_sig:
        state.last_progress_sig, state.last_progress_ts = sig, now
    if phase in GPU_PHASES:
        if now - state.last_progress_ts > STALE_S and phase in ("train", "pilot"):
            return 5, f"brak postepu kroku od {int((now - state.last_progress_ts) / 60)} min"
        util = status.get("gpu_util_busy_mean", status.get("gpu_util_mean"))  # srednia po kartach z aktywnym przebiegiem (puste karty w ogonie kolejki to norma)
        if util is not None and util < IDLE_UTIL:
            state.idle_reads += 1
            if state.idle_reads >= 2 and phase != "calib":
                return 4, f"bezczynnosc GPU: util {util}% w {state.idle_reads} odczytach (faza {phase})"
        else:
            state.idle_reads = 0
    if phase == "data":
        state.data_since = state.data_since or now
        if now - state.data_since > DATA_MAX_S:
            return 8, f"faza data trwa {int((now - state.data_since) / 60)} min (> {DATA_MAX_S // 60})"
    else:
        state.data_since = 0.0
    return None, "ok"


def line(now: float, status: dict | None, inst: dict | None, msg: str, usd_per_h: float, started: float | None, st: State) -> str:
    s = status or {}
    spent = ((now - (started or st.start_wall)) / 3600.0) * usd_per_h
    cards = " ".join(f"g{c['gpu']}:{(c.get('run') or '-')}@{c.get('step')}/{c.get('steps')}" for c in s.get("cards", []))
    return (f"{time.strftime('%F %T', time.localtime(now))} phase={s.get('phase')} cards=[{cards}] "
            f"gpu_util_busy={s.get('gpu_util_busy_mean')} done={s.get('done_runs')}/{s.get('planned_runs')} "
            f"eta_h={s.get('eta_h')} spent~${spent:.2f} proj=${s.get('usd_projected_total')} guard={s.get('guard')} err={s.get('last_error') or '-'} | {msg}")


class RealSource:
    def __init__(self, instance: int, key_file: str, ssh_key: str):
        self.instance, self.key_file, self.ssh_key = instance, key_file, ssh_key

    def _vast(self, *args: str) -> str:
        key = Path(self.key_file).expanduser().read_text().strip()
        return subprocess.run(["vastai", *args, "--api-key", key, "--raw"], capture_output=True, text=True, timeout=60).stdout

    def instance_info(self) -> dict | None:
        try:
            d = json.loads(self._vast("show", "instance", str(self.instance)))
            return d if isinstance(d, dict) and d.get("id") else None
        except Exception:
            return None

    def status(self, inst: dict) -> tuple[dict | None, str]:
        try:
            r = subprocess.run(["ssh", "-i", str(Path(self.ssh_key).expanduser()), "-p", str(inst["ssh_port"]), "-o", "BatchMode=yes",
                                "-o", "ConnectTimeout=20", "-o", "StrictHostKeyChecking=accept-new", f"root@{inst['ssh_host']}",
                                f"cat /workspace/{os.environ.get('E005_TAG', 'e005')}/status.json"], capture_output=True, text=True, timeout=60)
            if r.returncode != 0:
                return None, (r.stderr.strip()[-200:] or f"ssh rc={r.returncode}")
            return json.loads(r.stdout), ""
        except Exception as e:
            return None, repr(e)[:200]


def main() -> None:
    instance, usd_limit, usd_per_h = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
    interval = int(os.environ.get("E005_WATCH_INTERVAL_S", "900"))
    log = Path(os.environ.get("E005_WATCH_LOG", Path(__file__).resolve().parent.parent / "artifacts/e005-run/watch.log"))
    log.parent.mkdir(parents=True, exist_ok=True)
    src = RealSource(instance, os.environ.get("E005_VAST_KEY", "~/.config/vast_ai_fabryka.key"), os.environ.get("E005_SSH_KEY", "~/.config/vast_pod_fabryka"))
    state = State()
    while True:
        now = time.time()
        inst = src.instance_info()
        started = float(inst["start_date"]) if inst and inst.get("start_date") else None
        status, err = (None, "brak instancji") if inst is None else src.status(inst)
        code, msg = decide(state, now, inst, status, err, usd_limit, usd_per_h, started)
        ln = line(now, status, inst, msg, usd_per_h, started, state)
        with open(log, "a") as f:
            f.write(ln + "\n")
        print(ln, flush=True)
        if code is not None:
            print(f"WATCH KONIEC kod={code}: {msg}", flush=True)
            raise SystemExit(code)
        time.sleep(interval)


if __name__ == "__main__":
    main()
