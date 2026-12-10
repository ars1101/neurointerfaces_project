"""Управление машинкой ESP32 по альфа-мощности ЭЭГ или по морганию."""

import argparse
import asyncio
from collections import deque
from contextlib import AsyncExitStack, suppress
import math
import io
import wave
from pathlib import Path
import sys
import time

import numpy as np
from bleak import BleakClient, BleakScanner

from CapsuleSDK.Capsule import Capsule, Capsule_Log_Level
from CapsuleSDK.Device import Device, Device_Connection_Status
from CapsuleSDK.DeviceLocator import DeviceLocator
from CapsuleSDK.DeviceType import DeviceType
from lesson_2.eeg_progressbar_control import (
    ALPHA_LOW_HZ, ALPHA_HIGH_HZ, ALPHA_THRESHOLD, calculate_alpha_power,
)


RX_UUID = "6E400002-B5A3-F393-E0A9-E50E24DCCA9E"
SIGNAL_TIMEOUT = 2.0
RESEND_SECONDS = 0.8
BLINK_WINDOW = 0.5
BLINK_DRIVE_SECONDS = 0.5


class BlinkSignal:
    def __init__(self, sample_rate, threshold_uv):
        self.samples = deque(maxlen=max(2, round(sample_rate * BLINK_WINDOW)))
        self.threshold_uv = threshold_uv
        self.received_at = 0.0
        self.armed = False
        self.drive_until = 0.0

    def add_packet(self, eeg, now):
        n = eeg.get_samples_count()
        channels = eeg.get_channels_count()
        if not n or not channels:
            return
        if now - self.received_at > BLINK_WINDOW:
            self.samples.clear()
            self.armed = False
            self.drive_until = 0.0
        for i in range(n):
            self.samples.append([eeg.get_processed_value(ch, i) for ch in range(channels)])
        self.received_at = now

    def read(self, now):
        if len(self.samples) < self.samples.maxlen or now - self.received_at > BLINK_WINDOW:
            self.armed = False
            self.drive_until = 0.0
            return None, False
        # Размах каждого канала за полсекунды, затем максимум, как в lesson_3.
        uv = float(np.ptp(self.samples, axis=0).max()) * 1e6
        if not math.isfinite(uv):
            self.armed = False
            self.drive_until = 0.0
            return None, False
        if uv <= 0.8 * self.threshold_uv:
            self.armed = True
        elif self.armed and uv >= self.threshold_uv:
            self.drive_until = now + BLINK_DRIVE_SECONDS
            self.armed = False
        return uv, now < self.drive_until


class Headband:
    def __init__(self):
        self.serials = None
        self.connected = False
        self.power = None
        self.alpha_packets = deque(maxlen=4096)
        self.received_at = 0.0
        self.error = None
        self.blink = None

    def on_devices(self, locator, devices, reason):
        try:
            self.serials = [devices[i].get_serial() for i in range(len(devices))]
        except Exception as error:
            self.error = str(error)

    def on_connection(self, device, status):
        connected = status == Device_Connection_Status.Device_ConnectionState_Connected
        if self.connected and not connected:
            self.error = "Потеряна связь с нейроинтерфейсом."
        self.connected = connected

    def on_psd(self, device, psd):
        # Capsule рассчитывает спектр ЭЭГ. Из него берём мощность 8–13 Гц.
        try:
            n = psd.get_frequencies_count()
            frequencies = np.array([psd.get_frequency(i) for i in range(n)])
            bins = np.flatnonzero((frequencies >= ALPHA_LOW_HZ) & (frequencies <= ALPHA_HIGH_HZ))
            spectra = [np.array([psd.get_psd(ch, int(i)) for i in bins])
                       for ch in range(psd.get_channels_count())]
            self.power = calculate_alpha_power(frequencies[bins], spectra) if spectra else None
            self.received_at = time.monotonic()
            self.alpha_packets.append((self.received_at, self.power))
        except Exception as error:
            self.error = f"Ошибка чтения спектра ЭЭГ: {error}"

    def on_eeg(self, device, eeg):
        try:
            self.blink.add_packet(eeg, time.monotonic())
        except Exception as error:
            self.error = f"Ошибка чтения ЭЭГ: {error}"

    def update(self, locator):
        locator.update()
        if self.error is not None:
            raise RuntimeError(self.error)


async def wait_for(headband, locator, ready, seconds, message):
    deadline = time.monotonic() + seconds
    while not ready():
        if time.monotonic() >= deadline:
            raise RuntimeError(message)
        headband.update(locator)
        await asyncio.sleep(0.02)


async def write_command(car, command):
    if car is not None:
        await asyncio.wait_for(
            car.write_gatt_char(RX_UUID, command.encode("ascii"), response=True), 2
        )


async def stop_car(car):
    if car.is_connected:
        await write_command(car, "S")


async def drive(headband, car, threshold, speed):
    last_command = None
    last_send = 0.0
    last_logged = None
    if headband.blink:
        print(f"Моргание: порог {headband.blink.threshold_uv:g} мкВ. Для выхода нажми Ctrl+C.")
    else:
        print("Получаем спектр ЭЭГ. Для выхода нажми Ctrl+C.")
    while True:
        if car is not None and not car.is_connected:
            raise RuntimeError("Потеряна связь с машинкой.")
        now = time.monotonic()
        if headband.blink:
            uv, active = headband.blink.read(now)
            value = f"{uv:.1f} мкВ" if uv is not None else "ожидаем сигнал"
            reading = (headband.blink.received_at, uv is not None, active)
        else:
            power = headband.power
            fresh = now - headband.received_at <= SIGNAL_TIMEOUT
            valid = fresh and power is not None and math.isfinite(power)
            active = valid and power >= threshold
            value = f"{power:.3e} В²" if valid else "ожидаем сигнал"
            reading = (headband.received_at, valid)
        command = f"F,{speed}" if active else "S"
        if command != last_command or now - last_send >= RESEND_SECONDS:
            await write_command(car, command)
            last_send = now
        if reading != last_logged:
            print(f"{value}  →  {command}", flush=True)
            last_logged = reading
        last_command = command
        await asyncio.sleep(0.05)


async def connect_car(name, cleanup):
    found = await BleakScanner.discover(timeout=8, return_adv=True)
    matches = [dev for dev, adv in found.values() if (adv.local_name or dev.name) == name]
    if len(matches) != 1:
        raise RuntimeError(f"Машинок с именем {name}: {len(matches)}. Проверь имя и питание.")
    car = await cleanup.enter_async_context(BleakClient(matches[0]))
    cleanup.push_async_callback(stop_car, car)
    await write_command(car, "S")
    return car


async def control_car(headband, args, cleanup):
    car = None
    if not args.observe:
        print(f"Ищем машинку {args.car}...", flush=True)
        car = await connect_car(args.car, cleanup)
        print("Машинка подключена.", flush=True)
    await drive(headband, car, args.threshold, args.speed)


def fit_threshold(trials):
    opened = np.sort(np.concatenate([pair[0] for pair in trials]))
    closed = np.sort(np.concatenate([pair[1] for pair in trials]))
    levels = np.unique(np.concatenate([opened, closed]))
    if len(levels) == 1:
        return float(levels[0])
    candidates = (levels[:-1] + levels[1:]) / 2
    # Правильные решения: стоп при открытых глазах и движение при закрытых.
    scores = (np.searchsorted(opened, candidates) / len(opened)
              + 1 - np.searchsorted(closed, candidates) / len(closed))
    best = candidates[np.isclose(scores, scores.max(), rtol=0, atol=1e-12)]
    middle = (np.median(opened) + np.median(closed)) / 2
    return float(best[np.argmin(abs(best - middle))])


def play_cue(closed):
    if sys.platform == "win32":
        import winsound
        rate = 44100
        frequency = 650 if closed else 1150
        duration = 0.60 if closed else 0.30
        t = np.arange(round(rate * duration)) / rate
        envelope = np.minimum(1, np.minimum(t, duration - t) / 0.012)
        tone = (30000 * envelope * np.sin(2 * np.pi * frequency * t)).astype("<i2")
        # Два высоких сигнала отличаются от одного долгого низкого даже по ритму.
        if not closed:
            tone = np.concatenate((tone, np.zeros(rate // 7, dtype="<i2"), tone))
        audio = io.BytesIO()
        with wave.open(audio, "wb") as wav:
            wav.setparams((1, 2, rate, 0, "NONE", ""))
            wav.writeframes(tone.tobytes())
        try:
            winsound.PlaySound(audio.getvalue(), winsound.SND_MEMORY)
        except RuntimeError:
            try:
                winsound.Beep(frequency, round(duration * 1000))
                if not closed:
                    time.sleep(0.14)
                    winsound.Beep(frequency, 300)
            except RuntimeError as error:
                raise RuntimeError("Windows не воспроизвела подсказку. Проверь устройство вывода и повтори калибровку.") from error
    else:
        print("\a", end="", flush=True)


async def cue(closed, headband, locator):
    playback = asyncio.create_task(asyncio.to_thread(play_cue, closed))
    try:
        while not playback.done():
            headband.update(locator)
            await asyncio.sleep(0.02)
    finally:
        await playback


def phase_values(packets, start):
    # Исключаем переход после звука. Учитываем все спектры из каждого вызова SDK.
    samples = [(stamp, value) for stamp, value in packets
               if start + 3 <= stamp < start + 7 and value is not None
               and math.isfinite(value) and value > 0]
    times = [start + 3, *(stamp for stamp, _ in samples), start + 7]
    if len(samples) < 3 or max(np.diff(times)) > SIGNAL_TIMEOUT:
        raise RuntimeError("В записи есть пропуски ЭЭГ. Повтори калибровку.")
    return np.array([value for _, value in samples])


async def calibrate(headband, locator, serial, progress=None, report=None):
    print("Два высоких сигнала — открой глаза. Один длинный низкий — закрой. Будет четыре повтора.", flush=True)
    trials = []
    for i in range(4):
        pair = []
        for closed in (False, True):
            label = "ЗАКРОЙ ГЛАЗА" if closed else "ОТКРОЙ ГЛАЗА"
            print(f"Повтор {i + 1}/4 — {label}", flush=True)
            if progress:
                progress(i, closed, 7)
                await asyncio.to_thread(play_cue, closed)
            else:
                await cue(closed, headband, locator)
            start = time.monotonic()
            while time.monotonic() - start < 7:
                if progress:
                    progress(i, closed, math.ceil(7 - (time.monotonic() - start)))
                else:
                    headband.update(locator)
                now = time.monotonic()
                if now - headband.received_at > SIGNAL_TIMEOUT:
                    raise RuntimeError("Поток ЭЭГ прервался. Повтори калибровку.")
                await asyncio.sleep(0.02)
            pair.append(phase_values(headband.alpha_packets, start))
        trials.append(pair)
        opened, closed = map(np.median, pair)
        print(f"Повтор {i + 1} · медиана при открытых {opened:.3e} В² ({len(pair[0])} спектров), "
              f"при закрытых {closed:.3e} В² ({len(pair[1])} спектров)", flush=True)
        if report:
            report(i + 1, opened, closed)
    print("ОТКРОЙ ГЛАЗА — измерения закончены.", flush=True)
    if progress:
        progress(4, False, 0)
        await asyncio.to_thread(play_cue, False)
    else:
        await cue(False, headband, locator)
    checks = []
    for i, (opened, closed) in enumerate(trials):
        threshold = fit_threshold(trials[:i] + trials[i + 1:])
        checks.append((np.mean(opened < threshold), np.mean(closed >= threshold)))
    stop_rate, drive_rate = np.mean(checks, axis=0)
    print(f"Проверка по отложенным повторам: стоп при открытых глазах {stop_rate:.0%}, "
          f"движение при закрытых {drive_rate:.0%}.")
    consistent = sum(np.median(closed) > np.median(opened) for opened, closed in trials)
    if min(stop_rate, drive_rate) < 0.7 or consistent < 3:
        print(f"Устойчивого порога нет. Рост альфа-мощности в {consistent} из 4 повторов.")
        return None, stop_rate, drive_rate
    threshold = fit_threshold(trials)
    print(f"Подобранный порог: {threshold:.8g} В²")
    print(f'Проверка: python neuro_car.py --observe --serial "{serial}" --threshold {threshold:.8g}')
    return threshold, stop_rate, drive_rate


async def main(args, stream=None):
    library = "CapsuleClient.dll" if sys.platform == "win32" else "libCapsuleClient.dylib"
    capsule = Capsule(str(Path(__file__).resolve().parent / "CapsuleSDK" / library))
    capsule.set_log_level(Capsule_Log_Level.Error)
    locator = DeviceLocator(capsule.get_lib())
    headband = Headband()
    locator.set_on_devices_list(headband.on_devices)
    print("Ищем нейроинтерфейс...", flush=True)
    locator.request_devices(DeviceType.Noise if args.noise else DeviceType.Band, 15)
    await wait_for(headband, locator, lambda: headband.serials is not None, 20,
                   "Нейроинтерфейс не ответил на поиск.")
    serials = headband.serials
    if args.serial:
        serials = [s for s in serials if s == args.serial]
    elif args.noise:
        serials = serials[:1]
    if not serials:
        raise RuntimeError("Нейроинтерфейс не найден. Проверь питание, Bluetooth и серийный номер.")
    if len(serials) > 1:
        raise RuntimeError("Выбери повязку через --serial. Найдены: " + ", ".join(serials))

    async with AsyncExitStack() as cleanup:
        device = Device(locator, serials[0], capsule.get_lib())
        cleanup.callback(device.release)
        device.set_on_connection_status_changed(headband.on_connection)
        device.connect(bipolarChannels=False)
        await wait_for(headband, locator, lambda: headband.connected, 40,
                       "Не удалось подключиться к нейроинтерфейсу.")
        cleanup.callback(lambda: device.disconnect() if headband.connected else None)
        print(f"Нейроинтерфейс {serials[0]} подключён.", flush=True)
        if args.blink_uv is not None or stream:
            headband.blink = BlinkSignal(device.get_eeg_sample_rate(), args.blink_uv or 40)
            device.set_on_eeg(headband.on_eeg)
            ready = lambda: len(headband.blink.samples) == headband.blink.samples.maxlen
        if args.blink_uv is None or stream:
            device.set_on_psd(headband.on_psd)
            if not stream:
                ready = lambda: headband.power is not None
        device.start()
        cleanup.callback(lambda: device.stop() if headband.connected else None)
        if stream:
            await stream(headband, locator, serials[0])
            return
        await wait_for(headband, locator, ready, 15,
                       "Повязка подключена, но за 15 секунд не прислала данные ЭЭГ.")
        print("Первое окно ЭЭГ получено." if headband.blink else "Первый спектр ЭЭГ получен.", flush=True)
        if args.calibrate:
            await calibrate(headband, locator, serials[0])
            return

        # Capsule работает в одном потоке и требует регулярного вызова update(),
        # в том числе во время поиска машинки и ожидания ответа по Bluetooth.
        controller = asyncio.create_task(control_car(headband, args, cleanup))
        try:
            while not controller.done():
                headband.update(locator)
                await asyncio.sleep(0.02)
            await controller
        finally:
            if not controller.done():
                controller.cancel()
                with suppress(asyncio.CancelledError):
                    await controller


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--car", default="neuro_car_red", help="Bluetooth-имя машинки")
    parser.add_argument("--serial", help="серийный номер повязки")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--calibrate", action="store_true", help="подобрать порог по открытым и закрытым глазам со звуковыми подсказками")
    modes.add_argument("--threshold", type=float, default=ALPHA_THRESHOLD, help="порог альфа-мощности в В²")
    modes.add_argument("--blink-uv", type=float, help="включить управление по морганию, порог размаха в мкВ")
    parser.add_argument("--speed", type=int, default=35, help="мощность моторов в процентах")
    parser.add_argument("--observe", action="store_true", help="показать команды в консоли без машинки")
    parser.add_argument("--noise", action="store_true", help="генератор Capsule для режима --observe")
    args = parser.parse_args()
    if not 1 <= args.speed <= 100:
        parser.error("--speed должен быть от 1 до 100")
    if not math.isfinite(args.threshold) or args.threshold <= 0:
        parser.error("--threshold должен быть положительным конечным числом")
    if args.blink_uv is not None and (not math.isfinite(args.blink_uv) or args.blink_uv <= 0):
        parser.error("--blink-uv должен быть положительным конечным числом")
    if args.noise and not args.observe:
        parser.error("для генератора шума укажи --observe")
    return args


if __name__ == "__main__":
    try:
        asyncio.run(main(parse_args()))
    except KeyboardInterrupt:
        print("Работа завершена.")
    except Exception as error:
        sys.exit(f"Ошибка: {error}")
