"""rps-dog: show a hand gesture to the Grove camera; the dog does the matching move.

uv run rps-dog --mock --open                       # recorded test photos, simulated dog
uv run flybrain-bittle ble-run -- uv run rps-dog --ble Bittle61 --address ADDR --open

rock -> sit, paper -> str (stretch), scissors -> hi, no hand -> stand (up). A move is made as
soon as the last N recognised poses are all the same gesture (N: a slider on the page, 3 to
10), and not again while the same gesture is still shown. While the dog is busy (a trick
cannot be interrupted), only the newest gesture is kept and done right after. The page toggles
between the fly mushroom body and a standard neural net, both trained at startup.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
import webbrowser
from collections import deque
from importlib import resources
from pathlib import Path

import numpy as np
from camera_view.cli import mjpeg_route
from camera_view.feeds import CameraFeed, SerialCamera
from flybrain_demo_api import status
from flybrain_demo_api.web import DashboardServer, FrameHub
from flybrain_edge.bittle import Bittle, BleTransport, MockBittle, MockTransport, open_transport
from flybrain_edge.bittle import protocol as P

from . import connectome
from .models import CLASSES, MLP, MushroomBody, load, prep

PROG = "rps-dog"
DATA = Path("~/Code/Drosophila/datasets/rps_grove_upright").expanduser()  # right side up
if not DATA.is_dir():
    DATA = DATA.with_name("rps_grove")  # the originals (auto-orientation turns them anyway)
EXTRA = DATA.with_name("rps_grove_session2")  # photos in other light, trained on too
MOVES = {"rock": "sit", "paper": "str", "scissors": "hi", "none": "up"}  # none: stand
DOING = {"rock": "sitting", "paper": "stretching", "scissors": "saying hi", "none": "standing"}
EMOJI = {"rock": "✊", "paper": "✋", "scissors": "✌️", "none": "—"}
# Smoothing: the last 3 predictions; a gesture counts when at least 2 of them agree.
# A gesture counts only when the last N recognised poses are all the same; N is a slider on
# the page (3 to 10; at 8 frames a second, 3 is about 0.4 s and 10 about 1.2 s).
AGREE_MIN, AGREE_MAX, AGREE_DEFAULT = 3, 10, 3
# The slider and the model toggle are remembered between runs (not with --mock).
SETTINGS = Path("~/.config/rps-dog/settings.json").expanduser()


def load_settings() -> dict:
    try:
        return json.loads(SETTINGS.read_text())
    except (OSError, ValueError):
        return {}


def save_settings(values: dict) -> None:
    try:
        SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS.write_text(json.dumps(values))
    except OSError as e:
        print(f"{PROG}: cannot save settings: {e}", file=sys.stderr)


BUTTON_PAUSE_S = 4.0  # after a command button, gestures wait this long (the move is seen)
MODES = {
    "fly": "Fly brain",
    "conn": "Fly brain (FlyWire wiring)",
    "mlp": "Standard neural net",
}
# Each model with the setup that recognised gestures best in evening light (held-out photos,
# 2026-12-05): the fly brain at 16x16 with 6000 Kenyon cells and a scaled readout (rock 35% ->
# 65%, all 71% -> 81%); the neural net on a sharper 32x32 picture (55% -> 82%, empty scene 100%).
SETUP = {
    "fly": (16, lambda n: MushroomBody(n, n_kc=6000, unit=True), "16x16, 6000 Kenyon cells"),
    "mlp": (32, lambda n: MLP(n), "32x32, 64 hidden units"),
}
# The third toggle: the real projection neuron -> Kenyon cell synapses of both mushroom bodies
# (FlyWire FAFB v783, built from the release files on this computer; see connectome.py).
# Measured 2026-12-05 (docs/connectome_eval.py): less accurate than the random wiring here.
CONN_SIDE = 16
TRICKS = {"hi", "pee"}  # acknowledged by the firmware only when finished, several seconds later
# Buttons on the page: the firmware's built-in postures and tricks (no gaits: they walk off).
MANUAL = [
    ("up", "Stand", "standing"),
    ("sit", "Sit", "sitting"),
    ("rest", "Rest", "resting"),
    ("str", "Stretch", "stretching"),
    ("hi", "Say hi", "saying hi"),
    ("pee", "Pee", "peeing"),
    ("buttUp", "Butt up", "butt up"),
    ("balance", "Balance", "balancing"),
]
MANUAL_DOING = {k: d for k, _, d in MANUAL}
FAILS_LOST = 2  # this many failed commands in a row: the link is treated as lost


def link_ok(bot) -> bool:
    """Bittle.connected stays True when Bluetooth drops (writes fail, reads just go quiet),
    so also ask the Bluetooth client itself."""
    if bot is None or not bot.connected:
        return False
    client = getattr(getattr(bot, "transport", None), "_client", None)
    return bool(getattr(client, "is_connected", True))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog=PROG, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    link = ap.add_mutually_exclusive_group()
    link.add_argument("--mock", action="store_true", help="simulated dog + recorded test photos")
    link.add_argument("--port", metavar="PATH", help="the dog's USB serial port")
    link.add_argument(
        "--ble", nargs="?", const="", default=None, metavar="NAME", help="Bluetooth, e.g. Bittle61"
    )
    link.add_argument("--no-robot", action="store_true", help="camera and models only")
    ap.add_argument(
        "--address",
        metavar="ADDR",
        help="the dog's Bluetooth address (several dogs can share a name; "
        "find it with: uv run python -m camera_view.find_robot)",
    )
    ap.add_argument("--camera-port", metavar="PATH", help="the Grove camera's port (default: find)")
    ap.add_argument("--data", type=Path, default=DATA, help="dataset folder with train/ and test/")
    ap.add_argument(
        "--fafb",
        type=Path,
        default=connectome.FAFB,
        help="FlyWire FAFB v783 files, for the FlyWire-wiring fly brain (default: %(default)s)",
    )
    ap.add_argument(
        "--extra",
        type=Path,
        action="append",
        default=None,
        help=f"more photos to train on (train/ and test/; default {EXTRA.name} if it exists)",
    )
    ap.add_argument(
        "--train-on",
        choices=("all", "train"),
        default="all",
        help="all: train + test photos (default); train: the 160 training photos only",
    )
    ap.add_argument(
        "--rotate",
        type=int,
        choices=(0, 90, 180, 270),
        default=0,
        help="turn live frames before classifying (camera mounted differently "
        "from the training photos; 180 = upside down)",
    )
    ap.add_argument(
        "--no-normalize",
        action="store_true",
        help="skip the per-photo brightness normalisation (as in the benchmark)",
    )
    ap.add_argument("--http-port", type=int, default=8797)
    ap.add_argument("--open", action="store_true")
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--duration", type=float, default=None, help="stop after N seconds")
    return ap


def fail(code: int, message: str) -> int:
    print(f"{PROG}: {message}", file=sys.stderr)
    status.failed(message)
    return code


class Recorded(threading.Thread):
    """--mock camera: the test photos, each class held for about 2 s, about 8 frames a second."""

    def __init__(self, folder: Path, feed: CameraFeed, fps: float = 8.0, hold: int = 16):
        super().__init__(daemon=True)
        self.feed, self.fps, self.halt = feed, fps, threading.Event()
        per = [sorted((folder / c).glob("*.jpg")) for c in CLASSES]
        self.frames = [
            p.read_bytes()
            for i in range(max(map(len, per)))
            for ps in per
            if i < len(ps)
            for p in [ps[i]] * hold
        ]

    def run(self) -> None:
        self.feed.set_state("connecting", "recorded photos", port="mock")
        i = 0
        while not self.halt.is_set() and self.frames:
            self.feed.put(self.frames[i % len(self.frames)])
            i += 1
            self.halt.wait(1 / self.fps)

    def stop(self) -> None:
        self.halt.set()


def connect_robot(a) -> Bittle | None:
    if a.no_robot:
        return None
    if a.mock:
        transport = MockTransport(MockBittle())
    elif a.ble is not None and a.address:
        transport = BleTransport(name=a.ble or None, address=a.address)
    elif a.ble is not None:
        transport = open_transport(ble=a.ble or True)
    else:
        transport = open_transport(port=a.port)
    bot = Bittle(transport)
    bot.connect(boot_timeout=0.5 if a.mock else 12.0)
    return bot


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    train_dir = a.data / "train"
    if not train_dir.is_dir():
        return fail(3, f"training photos not found: {train_dir}")

    # ---- train both models -------------------------------------------------------------
    from . import models as _m

    _m.NORMALIZE = not a.no_normalize
    turned = _m.fit_orientation(a.data)  # photos and live frames to one orientation
    print(f"{PROG}: auto-orientation on ({turned} empty-scene photos were upside down)", flush=True)
    folders = [train_dir]
    if a.train_on == "all" and (a.data / "test").is_dir():  # every photo: train + test
        folders.append(a.data / "test")
    extras = a.extra if a.extra is not None else ([EXTRA] if EXTRA.is_dir() and not a.mock else [])
    for folder in extras:  # e.g. the same scene in evening light
        folders += [folder / s for s in ("train", "test") if (folder / s).is_dir()]

    def gather(side: int):
        parts = [load(f, side) for f in folders]
        parts = [p for p in parts if len(p[0])]
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    for f in folders[1:]:
        if f.parent != a.data:
            print(f"{PROG}: + photos from {f.parent.name}/{f.name}", flush=True)
    setup = dict(SETUP)
    if connectome.available(a.fafb):
        try:
            wiring = connectome.load_wiring(a.fafb)
            probe = connectome.FlyConnectome(768, wiring)
            setup = {
                "fly": SETUP["fly"],
                "conn": (
                    CONN_SIDE,
                    lambda n: connectome.FlyConnectome(n, wiring),
                    f"FlyWire v783: {probe.n_pn} projection neurons, {probe.n_kc} Kenyon cells, "
                    f"{probe.n_syn} connections",
                ),
                "mlp": SETUP["mlp"],
            }
        except Exception as e:  # noqa: BLE001 - the other two models still run
            print(f"{PROG}: FlyWire wiring not available: {e}", file=sys.stderr)
    else:
        print(f"{PROG}: FlyWire files not found in {a.fafb}: two models only", flush=True)
    modes = {k: MODES[k] for k in setup}
    models, info = {}, {}
    for key, (side, make, what) in setup.items():
        X, y = gather(side)
        t = time.perf_counter()
        models[key] = (make(X.shape[1]).fit(X, y), side)
        info[key] = {
            "name": modes[key],
            "train_ms": round((time.perf_counter() - t) * 1000, 1),
            "photos": len(X),
            "setup": what,
        }
    print(
        f"{PROG}: trained on {len(X)} photos: "
        + ", ".join(f"{v['name']} {v['train_ms']} ms" for v in info.values()),
        flush=True,
    )

    stop = threading.Event()

    def on_signal(*_):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        stop.set()

    previous = signal.signal(signal.SIGINT, on_signal), signal.signal(signal.SIGTERM, on_signal)

    # ---- robot: connect once, keep it -------------------------------------------------
    status.state("connecting")
    try:
        bot = connect_robot(a)
    except Exception as e:  # noqa: BLE001 - not found, refused, Bluetooth off
        signal.signal(signal.SIGINT, previous[0])
        signal.signal(signal.SIGTERM, previous[1])
        return fail(4, f"cannot connect to the dog: {e}")

    # ---- camera -------------------------------------------------------------------------
    hub = FrameHub()
    feed = CameraFeed("grove")
    camera = (
        Recorded(a.data / "test", feed)
        if a.mock
        else SerialCamera("grove", feed, port=a.camera_port)
    )

    link = {
        "bot": bot,
        "state": "connected" if bot else "none",
        "busy": False,
        "fails": 0,
        "job": None,
    }

    def reconnect() -> None:
        """The link dropped: close what is left, connect again (3 tries), keep the camera on."""
        old = link["bot"]
        try:
            if old is not None:
                old.close(rest=False)
        except Exception:  # noqa: BLE001, S110 - the old link is gone anyway
            pass
        for attempt in (1, 2, 3):
            if stop.is_set():
                break
            link["state"] = f"link lost: reconnecting (try {attempt} of 3)"
            print(f"{PROG}: {link['state']}", flush=True)
            try:
                link["bot"] = connect_robot(a)
                link["state"], link["fails"], link["job"] = "connected", 0, None
                print(f"{PROG}: reconnected", flush=True)
                with st["lock"]:
                    st["acted"], st["doing"] = None, "lying down (reconnected)"
                break
            except Exception as e:  # noqa: BLE001
                link["state"] = f"reconnect failed: {e}"
                stop.wait(2.0)
        else:
            link["state"] = "not connected: is the dog switched on? (restart rps-dog)"
        link["busy"] = False

    link_lock = threading.Lock()  # never taken while waiting for st["lock"]

    def submit_now(skill: str) -> None:
        job = link["job"]
        if job is not None and job.done.is_set() and job.result is None:
            link["fails"] += 1  # the last command got no answer (or failed to send)
        elif job is not None and job.done.is_set():
            link["fails"] = 0
        link["job"] = link["bot"].submit(
            P.encode_skill(skill), echo="k", timeout=15.0 if skill in TRICKS else 6.0
        )
        link["sent"] = skill

    def send(skill: str) -> str | None:
        """'sent' now, or 'queued' while the dog is still busy with the last command: a trick
        such as hi cannot be interrupted (the firmware reads the next command only when the
        trick has finished; measured 2026-12-05: sit written 1 s into hi was read at 4.65 s).
        Only the latest queued command is kept, so gestures shown meanwhile are skipped, and
        it is sent the moment the dog has finished. None: no dog, or reconnecting."""
        with link_lock:
            if link["bot"] is None or link["busy"]:
                return None
            job = link["job"]
            if job is not None and not job.done.is_set():
                link["pending"] = skill
                return "queued"
            link["pending"] = None
            submit_now(skill)
            return "sent"

    def dispatch() -> None:
        """Send the queued command once the dog has finished the last one."""
        with link_lock:
            skill, job = link.get("pending"), link["job"]
            if not skill or link["bot"] is None or link["busy"]:
                return
            if job is not None and not job.done.is_set():
                return
            link["pending"] = None
            submit_now(skill)
        with st["lock"]:
            if st["next"]:
                st["doing"] = st["next"]
            st["next"] = None

    def ack() -> str | None:
        job = link["job"]
        if job is None:
            return None
        if not job.done.is_set():
            return f"{link.get('sent')}: sent, waiting for the dog"
        if job.result is None:
            return f"{link.get('sent')}: no answer from the dog"
        return f"{link.get('sent')}: done (the dog answered)"

    saved = {} if a.mock else load_settings()
    st = {
        "mode": saved.get("mode") if saved.get("mode") in modes else "fly",
        "pred": None,
        "ms": None,
        "move": None,
        "votes": deque(maxlen=AGREE_MAX),
        "agree": max(AGREE_MIN, min(AGREE_MAX, int(saved.get("agree", AGREE_DEFAULT)))),
        "raw": None,
        "confirm": None,
        "acted": None,
        "doing": "lying down (connected)" if bot is not None else "no robot",
        "next_ok": 0.0,
        "next": None,  # what the dog does as soon as the current move ends
        "stopped": False,
        "lock": threading.Lock(),
    }

    def remember() -> None:
        if not a.mock:
            save_settings({"mode": st["mode"], "agree": st["agree"]})

    def on_command(cmd: dict) -> dict:
        if cmd.get("action") == "mode" and cmd.get("mode") in modes:
            with st["lock"]:
                st["mode"] = cmd["mode"]
                st["votes"].clear()
            remember()
            return {"ok": True}
        if cmd.get("action") == "agree":
            try:
                n = int(cmd.get("n"))
            except (TypeError, ValueError):
                return {"ok": False, "error": "n must be a number"}
            with st["lock"]:
                st["agree"] = max(AGREE_MIN, min(AGREE_MAX, n))
            remember()
            return {"ok": True, "agree": st["agree"]}
        if cmd.get("action") == "skill" and cmd.get("skill") in MANUAL_DOING:
            name = cmd["skill"]
            if link["bot"] is None:
                return {"ok": False, "error": "no robot connected"}
            if link["busy"]:
                return {"ok": False, "error": "reconnecting to the dog"}
            r = send(name)
            if not r:
                return {"ok": False, "error": "could not send"}
            with st["lock"]:  # gestures wait a moment, so the button's move is seen
                st["move"] = f"button → {name}"
                if r == "queued":
                    st["next"] = MANUAL_DOING[name]
                else:
                    st["doing"], st["next"] = MANUAL_DOING[name], None
                st["next_ok"] = time.monotonic() + BUTTON_PAUSE_S
            return {"ok": True}
        if cmd.get("action") == "stop":
            with st["lock"]:
                st["stopped"] = not st["stopped"] if cmd.get("toggle") else True
                st["move"] = "rest (stopped)" if st["stopped"] else None
                st["doing"] = "resting (stopped)" if st["stopped"] else st["doing"]
                st["acted"] = None  # on resume: act on what is shown now
                st["next"] = None
            if link["bot"] is not None and st["stopped"]:
                send("rest")  # replaces any queued move
            return {"ok": True, "stopped": st["stopped"]}
        return {"ok": False, "error": "unknown action"}

    page = resources.files("rps_dog").joinpath("static/index.html").read_bytes()
    try:
        server = DashboardServer(
            hub,
            on_command,
            port=a.http_port,
            page=page,
            routes={"/camera.mjpg": mjpeg_route(feed, hub)},
        ).start()
    except OSError as e:
        if bot is not None:
            bot.close()
        return fail(5, f"dashboard port {a.http_port} unavailable ({e})")
    camera.start()
    print(f"{PROG}: dashboard at {server.url}", flush=True)
    if a.open and not a.no_open:
        webbrowser.open(server.url)

    def publish() -> None:
        with st["lock"]:
            hub.publish(
                {
                    "mode": st["mode"],
                    "modes": modes,
                    "pred": st["pred"],
                    "emoji": EMOJI.get(st["pred"], ""),
                    "raw": st["raw"],
                    "confirm": st["confirm"],
                    "need": st["agree"],
                    "agree_range": [AGREE_MIN, AGREE_MAX],
                    "ms": st["ms"],
                    "move": st["move"],
                    "doing": st["doing"],
                    "next": st["next"],
                    "flipped": _m.LAST_FLIPPED,
                    "stopped": st["stopped"],
                    "models": info,
                    "camera": feed.snapshot(),
                    "robot": None
                    if link["bot"] is None
                    else f"{link['bot'].model} {link['bot'].version}",
                    "link": link["state"],
                    "ack": ack(),
                    "skills": [[k, label] for k, label, _ in MANUAL],
                }
            )

    code, seq, t0 = 0, 0, time.monotonic()
    try:
        status.ready(server.url)
        status.state("running")
        while not stop.is_set():
            if a.duration is not None and time.monotonic() - t0 >= a.duration:
                break
            b = link["bot"]
            if (
                b is not None
                and not link["busy"]
                and (not link_ok(b) or link["fails"] >= FAILS_LOST)
            ):
                link["busy"] = True
                with st["lock"]:
                    st["doing"] = "not reachable (link lost)"
                threading.Thread(target=reconnect, name="reconnect", daemon=True).start()
            dispatch()  # a queued move goes out as soon as the dog has finished
            new, jpeg = feed.wait(seq, timeout=0.1)
            if new != seq and jpeg:
                seq = new
                with st["lock"]:
                    model, side = models[st["mode"]]
                t = time.perf_counter()
                pred = CLASSES[int(model.predict(prep(jpeg, a.rotate, side))[0])]
                ms = (time.perf_counter() - t) * 1000
                now = time.monotonic()
                with st["lock"]:
                    st["votes"].append(pred)
                    run = 0  # how many of the latest poses in a row equal this one
                    for v in reversed(st["votes"]):
                        if v != pred:
                            break
                        run += 1
                    top = pred
                    st["raw"], st["ms"], st["confirm"] = pred, round(ms, 2), [top, run]
                    steady = run >= st["agree"]  # the last N are all the same
                    if steady:
                        st["pred"] = top  # the confirmed gesture
                    linked = link["bot"] is None or (link["state"] == "connected")
                    if steady and top != st["acted"] and now >= st["next_ok"] and linked:
                        if not st["stopped"]:
                            skill = MOVES[top]  # at once: no pause after the last move
                            st["acted"] = top
                            st["move"] = f"{top} → {skill}"
                            if send(skill) == "queued":  # the dog is still busy (a trick)
                                st["next"] = DOING[top]
                            else:
                                st["doing"], st["next"] = DOING[top], None
            publish()
    except Exception as e:  # noqa: BLE001 - the dog must still rest
        status.failed(f"error: {e}")
        print(f"{PROG}: error: {e!r}", file=sys.stderr)
        code = 1
    finally:
        camera.stop()
        feed.close()
        if link["bot"] is not None:
            try:
                link["bot"].close()  # always rests
            except Exception as e:  # noqa: BLE001
                print(f"{PROG}: closing the dog: {e}", file=sys.stderr)
        server.stop()
        signal.signal(signal.SIGINT, previous[0])
        signal.signal(signal.SIGTERM, previous[1])
    print(f"{PROG}: done; dog resting", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
