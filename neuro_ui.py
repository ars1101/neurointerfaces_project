"""Окно для наблюдения, калибровки и управления машинкой."""

import asyncio
from collections import deque
from contextlib import AsyncExitStack
import math
from itertools import islice
from queue import SimpleQueue
import threading
import time
import tkinter as tk
from tkinter import ttk
from types import SimpleNamespace

import neuro_car as core
import numpy as np


class DoubleBlink:
    DEFAULT_INTERVAL = (0.20, 0.85)
    MIN_PULSE = 0.04
    MAX_PULSE = 0.40
    QUIET_TIME = 0.05
    MAX_GAP = 0.15
    COOLDOWN = 1.0

    def __init__(self, interval=DEFAULT_INTERVAL):
        self.interval = interval
        self.armed = False
        self.quiet_since = None
        self.pulse_start = None
        self.first = None
        self.last_sample = -math.inf
        self.last_switch = -math.inf
        self.last_interval = None

    def update(self, now, value, threshold):
        if value is None or now - self.last_sample > self.MAX_GAP:
            self.armed = False
            self.quiet_since = None
            self.pulse_start = None
            self.first = None
        self.last_sample = now
        if value is None:
            return False

        if value <= 0.7 * threshold:
            if self.quiet_since is None:
                self.quiet_since = now
            if self.pulse_start is None:
                return False
            onset = self.pulse_start
            self.pulse_start = None
            if self.MIN_PULSE <= now - onset <= self.MAX_PULSE:
                return self.accept_pulse(onset, now)
            self.first = None
            return False

        if self.quiet_since is not None:
            self.armed = now - self.quiet_since >= self.QUIET_TIME
            self.quiet_since = None
        if value >= threshold and self.armed:
            self.pulse_start = now
            self.armed = False
        return False

    def accept_pulse(self, onset, now):
        if now - self.last_switch < self.COOLDOWN:
            return False
        if self.first is None:
            self.first = onset
            return False
        interval = onset - self.first
        if not self.interval[0] <= interval <= self.interval[1]:
            self.first = onset
            return False
        self.last_interval = interval
        self.first = None
        self.last_switch = now
        return True


def fit_blink_threshold(rest, trials):
    """Проверяем каждый порог тем же детектором, который управляет машинкой."""
    def matches(samples, threshold, interval=DoubleBlink.DEFAULT_INTERVAL):
        detector = DoubleBlink(interval)
        return [detector.last_interval for stamp, uv in samples if detector.update(stamp, uv, threshold)]

    default_interval = DoubleBlink.DEFAULT_INTERVAL
    levels = [uv for trial in trials for _, uv in trial if uv is not None]
    if not levels or max(levels) < 1:
        return None, 0, default_interval
    candidates = np.geomspace(1, max(levels), 180)
    passing = []
    best = 0
    for threshold in candidates:
        if matches(rest, threshold):
            continue
        counts = [len(matches(trial, threshold)) for trial in trials]
        hits = counts.count(1)
        if max(counts) > 1:
            continue
        if hits > best:
            best, passing = hits, []
        if hits == best:
            passing.append(threshold)
    if best < 4:
        return None, best, default_interval
    threshold = float(passing[len(passing) // 2])
    intervals = [gap for trial in trials for gap in matches(trial, threshold)]
    # Оставляем запас около 100 мс с каждой стороны измеренного темпа.
    interval = (max(default_interval[0], min(intervals) - 0.10),
                min(default_interval[1], max(intervals) + 0.10))
    counts = [len(matches(trial, threshold, interval)) for trial in trials]
    if matches(rest, threshold, interval) or counts.count(1) != best or max(counts) > 1:
        interval = default_interval
    return threshold, best, interval


class Session:
    """SDK и Bluetooth работают в одном цикле, независимо от отрисовки окна."""

    def __init__(self):
        self.events = SimpleQueue()
        self.tasks = {}
        self.band = None
        self.car = None
        self.stopped = asyncio.Event()
        self.stopped.set()
        self.alpha = 3e-10
        self.blink_uv = 40
        self.speed = 35
        self.blink_mode = True
        self.uv = None
        self.blink_samples = deque(maxlen=1500)
        self.blink_interval = DoubleBlink.DEFAULT_INTERVAL
        self.gesture = DoubleBlink(self.blink_interval)
        self.direction = "F"
        self.alpha_change_at = None
        self.driving = False
        self.heartbeat = time.monotonic()
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.run)
        self.thread.start()

    def run(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()
        self.loop.run_until_complete(self.loop.shutdown_default_executor())
        self.loop.close()

    def emit(self, key, *values):
        self.events.put((key, values))

    def stop(self):
        self.driving = False
        self.emit("drive", False)

    def cancel(self, key):
        if key in self.tasks:
            self.tasks[key].cancel()

    def toggle(self, key, *args):
        self.stop()
        if key in self.tasks:
            self.cancel(key)
            return
        actions = {"band": self.connect_band, "car": self.connect_car, "cal": self.calibration}
        task = self.loop.create_task(actions[key](*args))
        self.tasks[key] = task
        self.emit(key, "busy")
        task.add_done_callback(lambda done: self.finished(key, done))

    def finished(self, key, task):
        self.tasks.pop(key, None)
        self.stop()
        self.emit(key, "off")
        if not task.cancelled() and task.exception():
            error = task.exception()
            self.emit("message", str(error) or type(error).__name__)

    async def close(self):
        self.stop()
        tasks = list(self.tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.loop.stop()

    async def connect_band(self, serial, noise):
        self.noise = noise
        self.uv = None
        self.blink_samples.clear()
        self.gesture = DoubleBlink(self.blink_interval)
        args = SimpleNamespace(serial=None if noise else serial, noise=noise, blink_uv=None)
        try:
            await core.main(args, self.stream)
        finally:
            self.stop()
            self.cancel("cal")
            self.band = None
            self.emit("sample", None, None, None)

    async def stream(self, band, locator, serial):
        self.band = band
        self.serial = serial
        samples = band.blink.samples
        window = max(2, round(samples.maxlen * 0.12 / core.BLINK_WINDOW))
        self.emit("band", "on", "Генератор" if self.noise else serial)
        while True:
            band.update(locator)
            now = time.monotonic()
            self.uv = None
            if len(samples) >= window and now - band.blink.received_at <= core.BLINK_WINDOW:
                recent = list(islice(samples, len(samples) - window, None))
                uv = float(np.ptp(recent, axis=0).max()) * 1e6
                if math.isfinite(uv):
                    self.uv = uv
            if "cal" in self.tasks and self.blink_mode:
                self.blink_samples.append((now, self.uv))
            power = self.power(now)
            self.update_direction(now, power)
            value = self.uv if self.blink_mode else power
            self.emit("sample", power, self.uv, self.direction if value is not None else None)
            await asyncio.sleep(0.025)

    def power(self, now):
        if self.band and now - self.band.received_at <= core.SIGNAL_TIMEOUT:
            value = self.band.power
            if value is not None and math.isfinite(value) and value >= 0:
                return value
        return None

    def update_direction(self, now, power):
        if self.blink_mode:
            if self.gesture.update(now, self.uv, self.blink_uv):
                self.direction = "B" if self.direction == "F" else "F"
            return
        # Зона вокруг порога и выдержка подавляют частые реверсы от шума.
        crossed = power is not None and (
            power < self.alpha * 0.9 if self.direction == "F" else power > self.alpha * 1.1
        )
        if not crossed:
            self.alpha_change_at = None
        elif self.alpha_change_at is None:
            self.alpha_change_at = now
        elif now - self.alpha_change_at >= 0.45:
            self.direction = "B" if self.direction == "F" else "F"
            self.alpha_change_at = None

    def configure(self, alpha, uv, speed, blink_mode):
        self.stop()
        self.alpha, self.blink_uv = alpha, uv
        self.speed, self.blink_mode = speed, blink_mode
        self.gesture = DoubleBlink(self.blink_interval)
        self.alpha_change_at = None

    def start(self):
        if not self.band or not self.car or self.noise or "cal" in self.tasks:
            self.emit("message", "Для поездки подключи повязку и машинку.")
            return
        if self.blink_mode:
            self.gesture = DoubleBlink(self.blink_interval)
        self.stopped.clear()
        self.driving = True
        self.emit("drive", True)

    async def connect_car(self, name):
        try:
            async with AsyncExitStack() as cleanup:
                car = await core.connect_car(name, cleanup)
                self.car = car
                self.emit("car", "on", name)
                self.emit("sent", "S")
                previous, last_send = "S", time.monotonic()
                while car.is_connected:
                    now = time.monotonic()
                    if self.driving:
                        value = self.uv if self.blink_mode else self.power(now)
                        if not self.band or value is None or now - self.heartbeat > 1:
                            self.stop()
                            self.emit("message", "Поездка остановлена. Проверь сигнал и снова нажми «Поехать».")
                    command = f"{self.direction},{self.speed}" if self.driving else "S"
                    if command != previous or (command != "S" and now - last_send >= core.RESEND_SECONDS):
                        await core.write_command(car, command)
                        self.emit("sent", command)
                        previous, last_send = command, now
                    if not self.driving and previous == "S":
                        self.stopped.set()
                    await asyncio.sleep(0.03)
                raise RuntimeError("Связь с машинкой потеряна.")
        finally:
            self.car = None
            self.stopped.set()
            self.emit("sent", "—")

    async def calibration(self):
        value = self.uv if self.blink_mode else self.power(time.monotonic())
        if not self.band or value is None:
            raise RuntimeError("Дождись данных ЭЭГ.")
        if self.noise:
            raise RuntimeError("Для личной калибровки подключи повязку.")
        if self.car:
            await asyncio.wait_for(self.stopped.wait(), timeout=5)
            if not self.car:
                raise RuntimeError("Связь с машинкой прервалась до начала калибровки.")
        if self.blink_mode:
            await self.calibrate_blink()
            return

        def progress(index, closed, seconds):
            label = "Закрой глаза" if closed else "Открой глаза"
            self.emit("cue", f"{label}   ·   {seconds} с" if seconds else label,
                      (min(index, 4) * 2 + int(closed) + (7 - seconds) / 7) / 8 if seconds else 1)

        def report(index, opened, closed):
            self.emit("pair", f"Повтор {index}   ·   открыты {opened:.2e}   ·   закрыты {closed:.2e} В²")

        threshold, opened, closed = await core.calibrate(self.band, None, self.serial, progress, report)
        if threshold is not None:
            self.alpha = threshold
        self.emit("result", threshold, opened, closed)

    async def record_blinks(self, title, seconds, signal=False):
        self.blink_samples.clear()
        deadline = time.monotonic() + seconds
        self.emit("cue", title, 0)
        if signal:
            await asyncio.to_thread(core.play_cue, True)
        while time.monotonic() < deadline:
            remaining = max(0, deadline - time.monotonic())
            self.emit("cue", f"{title}   ·   {math.ceil(remaining)} с", 1 - remaining / seconds)
            await asyncio.sleep(0.1)
        samples = list(self.blink_samples)
        if len(samples) < seconds * 20 or any(uv is None for _, uv in samples):
            raise RuntimeError("Во время калибровки пропал сигнал ЭЭГ. Повтори попытку.")
        return samples

    async def calibrate_blink(self):
        self.emit("blink_help", "Моргай как обычно. После каждого звука моргни дважды с паузой около 0,4 с.")
        rest = await self.record_blinks("Спокойно смотри перед собой", 8)
        trials = []
        for i in range(1, 6):
            trials.append(await self.record_blinks(f"{i}/5   ·   Моргни дважды", 3, signal=True))
            if i < 5:
                rest.extend(await self.record_blinks("Пауза", 2))
        threshold, hits, interval = await asyncio.to_thread(fit_blink_threshold, rest, trials)
        if threshold is not None:
            self.blink_uv = threshold
            self.blink_interval = interval
            self.gesture = DoubleBlink(interval)
        self.emit("blink_result", threshold, hits, interval)


BG, CARD, TEXT, MUTED = "#eff3f8", "#ffffff", "#15253b", "#52657b"
BLUE, TEAL, RED = "#2458cc", "#007a72", "#bc3544"
FONT = "Segoe UI"


def label(parent, text, size=10, color=TEXT, bold=False, **options):
    return tk.Label(parent, text=text, fg=color, bg=parent["bg"], anchor="w",
                    font=(FONT, size, "bold" if bold else "normal"), **options)


def button(parent, title, action, color=BLUE):
    return tk.Button(parent, text=title, command=action, bg=color, fg="white",
                     activebackground="#243953", activeforeground="white",
                     font=(FONT, 10, "bold"), relief="flat", bd=0, padx=12, pady=7,
                     disabledforeground="#bac8df", cursor="hand2")


class Chart(tk.Frame):
    def __init__(self, parent, title, unit, color):
        super().__init__(parent, bg=CARD, padx=16, pady=10)
        self.unit, self.color = unit, color
        self.history = deque(maxlen=300)
        top = tk.Frame(self, bg=CARD)
        top.pack(fill="x")
        label(top, title, 12, bold=True).pack(side="left")
        self.value = label(top, "—", 16, color, True)
        self.value.pack(side="right")
        self.plot = tk.Canvas(self, bg=CARD, highlightthickness=0, height=105, width=300)
        self.plot.pack(fill="both", expand=True)

    def draw(self, now, value, threshold):
        self.history.append((now, value))
        while self.history and now - self.history[0][0] > 20:
            self.history.popleft()
        self.value.config(text="—" if value is None else f"{value:.3g} {self.unit}")
        c = self.plot
        c.delete("all")
        right, bottom = c.winfo_width() - 10, c.winfo_height() - 23
        if bottom < 30:
            return
        left = 76
        high = max([threshold] + [v for _, v in self.history if v is not None]) * 1.2
        def y(v):
            return bottom - (bottom - 14) * (v / high)

        for n in range(3):
            v = high * n / 2
            c.create_line(left, y(v), right, y(v), fill="#dfe7f0")
            c.create_text(left - 7, y(v), text=f"{v:.2g}", anchor="e", fill=MUTED, font=(FONT, 9))
        for sec in (20, 15, 10, 5, 0):
            x = right - sec / 20 * (right - left)
            c.create_text(x, bottom + 12, text=f"−{sec} с" if sec else "0", fill=MUTED, font=(FONT, 9))
        c.create_line(left, y(threshold), right, y(threshold), fill="#cc7115", dash=(6, 4), width=2)
        points = []
        for stamp, v in self.history:
            if v is None:
                if len(points) >= 4:
                    c.create_line(points, fill=self.color, width=2)
                points = []
            else:
                points.extend([right - (now - stamp) / 20 * (right - left), y(v)])
        if len(points) >= 4:
            c.create_line(points, fill=self.color, width=2)
        if value is None:
            c.create_text((left + right) / 2, bottom / 2, text="Ждём сигнал", fill=MUTED, font=(FONT, 11))


class Window:
    def __init__(self, root):
        self.root = root
        root.title("NeuroCar  •  Управление по ЭЭГ")
        root.geometry("1120x760")
        root.minsize(950, 660)
        root.configure(bg=BG)
        self.session = Session()
        self.states = dict(band="off", car="off", cal="off")
        self.power = self.uv = None
        self.direction = None
        self.driving = self.closing = False
        self.thresholds = (3e-10, 40)
        self.visible_mode = None
        self.applied_mode = True
        self.calibration_details = {
            True: "После каждого звука моргни дважды с паузой около 0,4 с.",
            False: "Два высоких сигнала — открой глаза. Один низкий — закрой.",
        }
        self.noise = tk.BooleanVar()
        self.blink = tk.BooleanVar(value=True)
        self.speed = tk.IntVar(value=35)
        header = tk.Frame(root, bg="#15253b", padx=20, pady=10)
        header.pack(fill="x")
        label(header, "NeuroCar", 18, "white", True).pack(side="left")
        self.mode = label(header, "Наблюдение", 12, "#a6d1ff", True)
        self.mode.pack(side="left", padx=25)
        button(header, "СТОП   ·   Esc", self.stop, RED).pack(side="right")
        self.status = label(root, "Подключи повязку или выбери тестовый сигнал.", 10, MUTED)
        self.status.pack(side="bottom", fill="x", padx=20, pady=7)
        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True, padx=16, pady=(14, 0))
        side = tk.Frame(body, bg=CARD, padx=15, pady=10)
        side.pack(side="left", fill="y", padx=(0, 14))
        self.inputs, self.buttons, self.indicators = {}, {}, {}
        for key, name, default in [("band", "Повязка Neiry", "822589"), ("car", "Машинка", "neuro_car_red")]:
            row = tk.Frame(side, bg=CARD)
            row.pack(fill="x", pady=(5, 3))
            label(row, name, 11, bold=True).pack(side="left")
            self.indicators[key] = label(row, "Отключена", 9, MUTED)
            self.indicators[key].pack(side="right")
            self.inputs[key] = self.entry(side, default)
            if key == "band":
                self.demo = tk.Checkbutton(side, text="Тестовый сигнал Capsule", variable=self.noise,
                                           bg=CARD, font=(FONT, 10), fg=TEXT, command=self.refresh)
                self.demo.pack(anchor="w")
            self.buttons[key] = button(side, "Подключить", lambda k=key: self.connect(k))
            self.buttons[key].pack(fill="x", pady=(4, 8))
        tk.Frame(side, bg=BG, height=2).pack(fill="x", pady=5)
        label(side, "Управление", 12, bold=True).pack(fill="x")
        modes = tk.Frame(side, bg=CARD)
        modes.pack(fill="x")
        for title, flag in [("Два моргания", True), ("Альфа-ритм", False)]:
            tk.Radiobutton(modes, text=title, variable=self.blink, value=flag, bg=CARD,
                           fg=TEXT, font=(FONT, 10), command=self.apply).pack(side="left")
        self.scale = tk.Scale(side, from_=1, to=100, orient="horizontal", variable=self.speed,
                              label="Мощность моторов, %", bg=CARD, fg=TEXT, font=(FONT, 9),
                              highlightthickness=0, troughcolor=BG, bd=0)
        self.scale.pack(fill="x")
        self.apply_button = button(side, "Применить настройки", self.apply, "#465b75")
        self.apply_button.pack(fill="x", pady=6)
        self.go = button(side, "Поехать", self.start, TEAL)
        self.go.pack(fill="x")
        main = tk.Frame(body, bg=BG)
        main.pack(side="left", fill="both", expand=True)
        direction_card = tk.Frame(main, bg="#e4edff", padx=18, pady=10)
        direction_card.pack(fill="x")
        self.sent = label(direction_card, "Машинка отключена", 10, MUTED)
        self.sent.pack(side="right")
        self.preview = label(direction_card, "—", 23, BLUE, True)
        self.preview.pack(side="left")
        self.direction_hint = label(direction_card, "", 10, MUTED)
        self.direction_hint.pack(side="left", padx=18)

        panel = tk.Frame(main, bg=CARD, padx=16, pady=12)
        panel.pack(fill="x")
        panel.pack_configure(pady=(10, 0))
        actions = tk.Frame(panel, bg=CARD)
        actions.pack(side="right", padx=(12, 0))
        self.cal = button(actions, "Калибровать", self.calibrate)
        self.cal.pack(fill="x")
        self.fields = {}
        for key, title, default in [("alpha", "Порог, В²", "3e-10"), ("uv", "Порог, мкВ", "40")]:
            box = tk.Frame(actions, bg=CARD)
            self.fields[key] = box
            label(box, title, 9, MUTED).pack(fill="x")
            self.inputs[key] = self.entry(box, default, 13)
            self.inputs[key].bind("<Return>", lambda e: self.apply())
        self.controls = [*modes.winfo_children(), self.inputs["alpha"], self.inputs["uv"],
                         self.scale, self.apply_button]
        self.prompt = label(panel, "Калибровка морганий", 16, bold=True)
        self.prompt.pack(fill="x")
        self.detail = label(panel, "", 10, MUTED, wraplength=420, justify="left")
        self.detail.pack(fill="x", pady=(4, 8))
        self.progress = ttk.Progressbar(panel, maximum=1)
        self.progress.pack(fill="x")
        self.charts = [Chart(main, "Альфа-мощность   ·   8–13 Гц", "В²", BLUE),
                       Chart(main, "Размах ЭЭГ   ·   0,12 с", "мкВ", TEAL)]
        self.legend = label(main, "", 9, MUTED)
        self.legend.pack(side="bottom", fill="x", pady=(5, 0))
        root.bind("<Escape>", lambda e: self.stop())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh()
        self.tick()

    def entry(self, parent, value, width=28):
        field = tk.Entry(parent, width=width, bg=BG, relief="flat", fg=TEXT, font=(FONT, 11))
        field.insert(0, value)
        field.pack(fill="x", ipady=4)
        return field

    def call(self, action, *args):
        if not self.closing:
            self.session.loop.call_soon_threadsafe(action, *args)

    def connect(self, key):
        name = self.inputs[key].get().strip()
        if key == "car" and not name:
            self.status.config(text="Введи Bluetooth-имя машинки.")
            return
        args = (name, self.noise.get()) if key == "band" else (name,)
        self.status.config(text="")
        self.call(self.session.toggle, key, *args)

    def stop(self):
        self.call(self.session.stop)
        self.call(self.session.cancel, "cal")

    def apply(self):
        self.call(self.session.stop)
        blink = self.blink.get()
        key = "uv" if blink else "alpha"
        try:
            threshold = float(self.inputs[key].get().replace(",", "."))
            if not math.isfinite(threshold) or threshold <= 0:
                raise ValueError
        except ValueError:
            self.blink.set(self.applied_mode)
            self.status.config(text="Введи положительный порог.")
            return False
        values = list(self.thresholds)
        values[int(blink)] = threshold
        self.thresholds = tuple(values)
        self.applied_mode = blink
        self.call(self.session.configure, *values, self.speed.get(), blink)
        self.status.config(text="Настройки применены.")
        return True

    def start(self):
        if self.apply():
            self.call(self.session.start)

    def calibrate(self):
        if self.states["cal"] == "off":
            if not self.apply():
                return
            self.detail.config(text=self.calibration_details[self.blink.get()])
            self.progress["value"] = 0
        self.call(self.session.toggle, "cal")

    def refresh(self):
        calibrating = self.states["cal"] == "busy"
        for key in ("band", "car"):
            state = self.states[key]
            self.buttons[key].config(text={"off":"Подключить", "busy":"Отменить поиск", "on":"Отключить"}[state])
            self.indicators[key].config(text={"off":"Отключена", "busy":"Поиск…", "on":"На связи"}[state],
                                        fg=TEAL if state == "on" else MUTED)
            self.inputs[key].config(state="normal" if state == "off" else "disabled")
        self.demo.config(state="normal" if self.states["band"] == "off" else "disabled")
        self.buttons["car"].config(state="disabled" if calibrating else "normal")
        ready = self.uv is not None if self.blink.get() else self.power is not None
        can_calibrate = ready and not self.noise.get() and self.states["car"] != "busy"
        self.cal.config(text="Прервать" if calibrating else "Калибровать",
                        state="normal" if calibrating or can_calibrate else "disabled")
        for widget in self.controls:
            widget.config(state="disabled" if calibrating else "normal")
        can_drive = ready and self.states["car"] == "on" and not self.noise.get() and not calibrating
        self.go.config(state="normal" if can_drive and not self.driving else "disabled")
        mode = "Поездка" if self.driving else "Наблюдение"
        if calibrating:
            mode = "Калибровка"
        self.mode.config(text=mode + ("   ·   Тестовый сигнал" if self.noise.get() else ""))
        blink = self.blink.get()
        hint = "Два моргания меняют направление" if blink else "Открыты — назад · Закрыты — вперёд"
        self.direction_hint.config(text=hint)
        if self.visible_mode != blink:
            self.visible_mode = blink
            key = "uv" if blink else "alpha"
            for field in self.fields.values():
                field.pack_forget()
            self.fields[key].pack(fill="x", pady=(6, 0))
            for chart in self.charts:
                chart.pack_forget()
            self.charts[int(blink)].pack(fill="both", expand=True, pady=(10, 0))
            self.detail.config(text=self.calibration_details[blink])
            self.progress["value"] = 0
        if calibrating and not self.progress.winfo_manager():
            self.progress.pack(fill="x")
        elif not calibrating and self.progress.winfo_manager():
            self.progress.pack_forget()
        if not calibrating:
            title = "Калибровка морганий" if self.blink.get() else "Калибровка альфа-ритма"
            self.prompt.config(text=title)

    def tick(self):
        if self.closing:
            if self.session.thread.is_alive():
                self.root.after(50, self.tick)
            else:
                self.root.destroy()
            return
        now = time.monotonic()
        self.session.heartbeat = now
        while not self.session.events.empty():
            key, data = self.session.events.get()
            if key in self.states:
                self.states[key] = data[0]
                if key == "cal" and data[0] == "off":
                    self.progress["value"] = 0
                if key == "band" and data[0] == "off":
                    for chart in self.charts:
                        chart.history.clear()
                if data[0] == "on":
                    self.status.config(text=f"На связи · {data[1]}")
            elif key == "sample":
                self.power, self.uv, self.direction = data
            elif key == "message":
                self.status.config(text=data[0])
            elif key == "sent":
                command = data[0]
                if command.startswith(("F,", "B,")):
                    label_text = "Вперёд" if command[0] == "F" else "Назад"
                    self.sent.config(text=f"Машинка · {label_text} · {command[2:]}%", fg=TEAL)
                else:
                    self.sent.config(text="Машинка · Стоп" if command == "S" else "Машинка отключена", fg=MUTED)
            elif key == "drive":
                self.driving = data[0]
            elif key == "cue":
                self.prompt.config(text=data[0])
                self.progress["value"] = data[1]
            elif key == "blink_help":
                self.detail.config(text="Два моргания после каждого звука, с паузой около 0,4 с.")
                self.status.config(text=data[0])
            elif key == "blink_result":
                threshold, hits, interval = data
                result = f"Распознано пар морганий   {hits}/5"
                if threshold is not None:
                    result += f"   ·   Интервал {interval[0]:.2f}–{interval[1]:.2f} с"
                self.detail.config(text=result)
                if threshold is None:
                    self.status.config(text="Устойчивого порога нет. Сохранён прежний порог моргания.")
                    continue
                field = self.inputs["uv"]
                field.config(state="normal")
                field.delete(0, "end")
                field.insert(0, f"{threshold:.8g}")
                self.thresholds = self.thresholds[0], threshold
                self.status.config(text=f"Порог моргания {threshold:.1f} мкВ применён. Проверь реверс в наблюдении.")
            elif key == "pair":
                self.detail.config(text=data[0])
            elif key == "result":
                threshold, opened, closed = data
                self.detail.config(text=f"Открыты → назад {opened:.0%}   ·   Закрыты → вперёд {closed:.0%}")
                if threshold is None:
                    self.status.config(text="Слабое разделение. Сохранён прежний порог. Сравни повторы в терминале.")
                    continue
                field = self.inputs["alpha"]
                field.config(state="normal")
                field.delete(0, "end")
                field.insert(0, f"{threshold:.8g}")
                self.thresholds = threshold, self.thresholds[1]
                self.status.config(text="Порог применён. Проверь команды в наблюдении.")
        self.refresh()
        direction = {"F": "↑  Вперёд", "B": "↓  Назад", None: "—"}[self.direction]
        self.preview.config(text=direction)
        threshold = f"{self.thresholds[1]:.4g} мкВ" if self.blink.get() else f"{self.thresholds[0]:.4g} В²"
        self.legend.config(text=f"Пунктир — действующий порог {threshold}")
        for chart, value, limit in zip(self.charts, (self.power, self.uv), self.thresholds):
            chart.draw(now, value, limit)
        self.root.after(100, self.tick)

    def close(self):
        if not self.closing:
            self.call(self.session.loop.create_task, self.session.close())
            self.closing = True
            self.mode.config(text="Отключение…")


if __name__ == "__main__":
    root = tk.Tk()
    Window(root)
    root.mainloop()
