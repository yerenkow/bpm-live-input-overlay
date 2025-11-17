import pyaudio
import numpy as np
import aubio
import argparse
import threading
import json
import tkinter as tk
import time

# =========================
# Constants / Config
# =========================

BUFFER_SIZE = 256
CHANNELS = 1            # set to 2 if your input device really has stereo input
FORMAT = pyaudio.paFloat32
METHOD = "phase"        # tuned for 4/4 house/techno
SAMPLE_RATE = 44100

# Visual options
WAVE_HISTORY_BUFFERS = 360      # how many buffers to keep in rolling waveform
BEAT_PULSE_MS = 150             # label/wave pulses this long on a fresh beat (ms)
GRID_SUBDIVISIONS = 4           # number of grid lines per beat (1 = just beats, 4 = quarters)

# For frequency coloring (low/mid/high bands)
LOW_BAND_HZ = 200.0
MID_BAND_HZ = 2000.0
HIGH_BAND_HZ = 10000.0

# Global stop event
stop_event = threading.Event()


# =========================
# Device detector
# =========================

class DeviceDetector:
    def __init__(self):
        self.p = pyaudio.PyAudio()

    def list_audio_devices(self):
        info = self.p.get_host_api_info_by_index(0)
        numdevices = info.get('deviceCount')
        for i in range(numdevices):
            dev = self.p.get_device_info_by_host_api_device_index(0, i)
            if dev.get('maxInputChannels', 0) > 0:
                print(f"Input Device id {i:2d} - {dev.get('name')}")

    def __del__(self):
        self.p.terminate()


# =========================
# BeatDetector
# =========================

class BeatDetector(threading.Thread):
    def __init__(self, method, buffer_size, sample_rate, channels, format,
                 input_device_index=None):
        threading.Thread.__init__(self)
        self.p = pyaudio.PyAudio()
        self.buffer_size = buffer_size
        self.channels = channels
        self.sample_rate = sample_rate

        hop_s = buffer_size
        win_s = hop_s * 4
        self.tempo = aubio.tempo(method, win_s, hop_s, sample_rate)

        self.stream = self.p.open(
            format=format,
            channels=channels,
            rate=sample_rate,
            input=True,
            frames_per_buffer=buffer_size,
            input_device_index=input_device_index
        )

        self.running = True

        # rolling waveform buffer (mono for viz)
        history_len = buffer_size * WAVE_HISTORY_BUFFERS
        self.waveform = np.zeros(history_len, dtype=np.float32)

        # beat & tempo stuff
        self.bpm = 0.0                     # smoothed BPM we expose
        self.beat_times = []               # time.time() per beat
        self.last_beat_time = 0.0
        self.current_peak = 0.0

    def run(self):
        print("Starting to listen, press Ctrl+C to stop")
        try:
            while self.running and not stop_event.is_set():
                self.detect_beat()
        except KeyboardInterrupt:
            print("\nStopping")
        finally:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except Exception:
                pass
            self.p.terminate()

    def stop(self):
        self.running = False

    def _update_bpm_from_beats(self):
        """Recalculate BPM from recent beat timestamps with smoothing."""
        if len(self.beat_times) < 4:
            return

        intervals = [t2 - t1 for t1, t2 in zip(self.beat_times[:-1],
                                               self.beat_times[1:])]

        # Tuned for 4/4 house/techno 125–150 BPM:
        # Accept intervals ≈ 0.33–0.8 s (≈ 180–75 BPM)
        intervals = [i for i in intervals if 0.33 < i < 0.8]
        if not intervals:
            return

        median_interval = float(np.median(intervals))
        if median_interval <= 0:
            return

        raw_bpm = 60.0 / median_interval

        # EMA smoothing, quick but not locked
        alpha = 0.30  # 0.3–0.35 is a good range for responsiveness
        if self.bpm <= 0:
            self.bpm = raw_bpm
        else:
            self.bpm = (1.0 - alpha) * self.bpm + alpha * raw_bpm

    def detect_beat(self):
        data = self.stream.read(self.buffer_size, exception_on_overflow=False)
        samples = np.frombuffer(data, dtype=aubio.float_type)

        if len(samples) == 0:
            return

        # mixdown to mono if needed
        if self.channels > 1:
            frames = samples.reshape(-1, self.channels)
            mono = frames.mean(axis=1).astype(aubio.float_type)
        else:
            mono = samples

        n = len(mono)
        # rolling buffer for visualization
        self.waveform = np.roll(self.waveform, -n)
        self.waveform[-n:] = mono

        # simple peak (for possible future visuals)
        self.current_peak = float(np.max(np.abs(mono)))

        # run aubio tempo to get beat trigger
        is_beat = self.tempo(mono)
        if is_beat:
            now = time.time()
            self.last_beat_time = now
            self.beat_times.append(now)

            # keep last ~12 beats (about 3 bars at 130 BPM)
            self.beat_times = self.beat_times[-12:]

            # recompute BPM from beat timestamps
            self._update_bpm_from_beats()


# =========================
# Optional console BPM display
# =========================

class BpmDisplay:
    def __init__(self, beat_detectors):
        self.beat_detectors = beat_detectors

    def display_bpms(self):
        print("\n" * 10)
        while not stop_event.is_set():
            line = ",    ".join(
                f"{i}: {bd.bpm:.1f}" for i, bd in enumerate(self.beat_detectors)
            )
            print("\r\033[K" + line, end='', flush=True)
            time.sleep(1.0)


# =========================
# Color and drawing helpers
# =========================

def clamp01(x):
    return max(0.0, min(1.0, float(x)))


def rgb_to_hex(r, g, b):
    r = int(clamp01(r) * 255)
    g = int(clamp01(g) * 255)
    b = int(clamp01(b) * 255)
    return f"#{r:02x}{g:02x}{b:02x}"


def freq_color_for_segment(segment, sample_rate):
    """
    Compute a color based on frequency content of 'segment'.
    Low -> blue, mid -> green, high -> red.
    """
    if len(segment) < 8:
        return rgb_to_hex(0.7, 0.7, 0.7)

    seg = segment * np.hanning(len(segment))
    spec = np.fft.rfft(seg)
    mag = np.abs(spec)

    freqs = np.fft.rfftfreq(len(seg), 1.0 / sample_rate)
    if len(freqs) == 0:
        return rgb_to_hex(0.7, 0.7, 0.7)

    # band masks
    low_mask = freqs <= LOW_BAND_HZ
    mid_mask = (freqs > LOW_BAND_HZ) & (freqs <= MID_BAND_HZ)
    high_mask = (freqs > MID_BAND_HZ) & (freqs <= HIGH_BAND_HZ)

    low_energy = float(np.sum(mag[low_mask])) if np.any(low_mask) else 0.0
    mid_energy = float(np.sum(mag[mid_mask])) if np.any(mid_mask) else 0.0
    high_energy = float(np.sum(mag[high_mask])) if np.any(high_mask) else 0.0

    total = low_energy + mid_energy + high_energy
    if total <= 1e-12:
        return rgb_to_hex(0.7, 0.7, 0.7)

    low_ratio = low_energy / total
    mid_ratio = mid_energy / total
    high_ratio = high_energy / total

    # base colors: low=blue, mid=green, high=red
    r = high_ratio
    g = mid_ratio
    b = low_ratio

    return rgb_to_hex(r, g, b)


def draw_waveform_colorized(canvas, bd, width, height, bg_color):
    canvas.delete("all")

    try:
        data = bd.waveform.copy()
    except Exception:
        data = None

    if data is None or len(data) == 0:
        return

    length = len(data)
    if length <= 1:
        return

    # background
    canvas.create_rectangle(0, 0, width, height, outline=bg_color, fill=bg_color)

    # global amplitude normalization
    max_val = float(np.max(np.abs(data))) if np.max(np.abs(data)) > 0 else 1.0
    mid_y = height / 2.0

    # number of samples per visual column
    step = max(1, length // width)

    # how many samples to use per segment FFT (limited to step*2 to keep it cheap)
    fft_segment_size = min(step * 2, 512)

    for x in range(width):
        start = x * step
        end = min(start + step, length)
        if end <= start:
            continue

        segment = data[start:end]

        # amplitude -> bar height
        seg_amp = float(np.max(np.abs(segment))) if np.max(np.abs(segment)) > 0 else 0.0
        amp_norm = seg_amp / max_val
        bar_half = amp_norm * (height * 0.5 - 2.0)

        # pick subset for FFT
        if len(segment) > fft_segment_size:
            seg_fft = segment[-fft_segment_size:]
        else:
            seg_fft = segment

        bar_color = freq_color_for_segment(seg_fft, bd.sample_rate)

        y1 = mid_y - bar_half
        y2 = mid_y + bar_half
        canvas.create_line(x, y1, x, y2, fill=bar_color, width=1)

    # draw midline
    canvas.create_line(0, mid_y, width, mid_y, fill=bg_color, width=1)


def draw_beat_grid(canvas, bd, width, height, bg_color,
                   beat_color="#ffffff", grid_color="#a0a0a0"):
    """
    Draw beat markers and optional BPM-based grid.

    - Every detected beat in bd.beat_times gets a solid line (beat_color).
    - If bd.bpm > 0, we also draw subdivision grid lines (grid_color)
      based on BPM, anchored at last_beat_time.
    """
    now = time.time()
    wave_seconds = len(bd.waveform) / float(bd.sample_rate)
    if wave_seconds <= 0:
        return

    # --- 1) Draw actual detected beats (immediate feedback) ---
    for bt in getattr(bd, "beat_times", []):
        age = now - bt
        if 0.0 <= age <= wave_seconds:
            ratio = age / wave_seconds   # 0 (now) .. 1 (oldest)
            x = width - ratio * width    # 0 = left, width = now/right
            canvas.create_line(x, 0, x, height, fill=beat_color, width=2)

    # --- 2) If we don't yet have BPM, stop here ---
    bpm = bd.bpm
    anchor = bd.last_beat_time
    if bpm <= 0 or anchor == 0.0:
        return

    # --- 3) BPM-based subdivision grid (lighter lines) ---
    beat_period = 60.0 / bpm
    sub_period = beat_period / max(1, GRID_SUBDIVISIONS)

    # Walk backward from the anchor (last beat) in sub-beat steps
    t = anchor
    while t >= now - wave_seconds:
        age = now - t
        ratio = age / wave_seconds
        x = width - ratio * width

        # full beat vs subdivision
        dt_from_anchor = abs(anchor - t)
        is_main_beat = (dt_from_anchor % beat_period) < (sub_period * 0.25)

        # main beats are already drawn above; here we only draw faint grid
        w = 1
        col = grid_color

        canvas.create_line(x, 0, x, height, fill=col, width=w)
        t -= sub_period


# =========================
# Window creation
# =========================

def create_window(bd, x, y, font_size, font_color, bg_color):

    window = tk.Toplevel()
    window.overrideredirect(1)
    window.geometry(f'+{x}+{y}')
    window.attributes('-topmost', True)

    # BPM label
    label = tk.Label(
        window,
        text=f"{bd.bpm:.1f}",
        font=("Helvetica", font_size, "bold"),
        fg=font_color,
        bg=bg_color
    )
    label.pack(side="top", anchor="center")

    # Analyzer canvas
    wave_width = 260
    wave_height = int(font_size * 1.6)
    wave_canvas = tk.Canvas(
        window,
        width=wave_width,
        height=wave_height,
        bg=bg_color,
        highlightthickness=0,
        bd=0
    )
    wave_canvas.pack(side="top", fill="x", expand=False)

    base_font_color = font_color
    pulse_color = "#ffffff"  # brighten on beat

    def update():
        if stop_event.is_set():
            return

        now = time.time()
        ms_since_beat = (now - bd.last_beat_time) * 1000.0
        pulsing = 0 <= ms_since_beat <= BEAT_PULSE_MS

        # BPM label pulse
        label_color = pulse_color if pulsing else base_font_color
        label.config(text=f"{bd.bpm:.1f}", fg=label_color)

        # draw waveform + frequency coloring
        draw_waveform_colorized(wave_canvas, bd, wave_width, wave_height, bg_color)

        # overlay beat grid
        beat_col = "#ffffff"
        grid_col = "#808080"
        draw_beat_grid(
            wave_canvas,
            bd,
            wave_width,
            wave_height,
            bg_color,
            beat_color=beat_col,
            grid_color=grid_col,
        )

        window.after(40, update)  # ~25 FPS

    window.after(100, update)


# =========================
# Main
# =========================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--list-devices",
        help="List all audio input devices",
        action="store_true"
    )
    args = parser.parse_args()

    if args.list_devices:
        device_detector = DeviceDetector()
        device_detector.list_audio_devices()
        return

    # Load config file
    with open('config.json', 'r') as f:
        config = json.load(f)

    # Create BeatDetector instances
    beat_detectors = []
    for device in config['input_devices']:
        method = device.get("method", METHOD)
        bd = BeatDetector(
            method,
            BUFFER_SIZE,
            SAMPLE_RATE,
            CHANNELS,
            FORMAT,
            input_device_index=device['id']
        )
        bd.daemon = True
        bd.start()
        beat_detectors.append(bd)

    # Tkinter UI
    root = tk.Tk()
    root.withdraw()  # Hide main window

    # Create one floating window per input device
    for i, bd in enumerate(beat_detectors):
        dcfg = config['input_devices'][i]
        create_window(
            bd,
            dcfg['x'],
            dcfg['y'],
            config['font_size'],
            config['font_color'],
            config['bg_color'],
        )

    # Optional console BPM display
    # disp = BpmDisplay(beat_detectors)
    # threading.Thread(target=disp.display_bpms, daemon=True).start()

    try:
        root.mainloop()
    except KeyboardInterrupt:
        print("\nStopping")
    finally:
        stop_event.set()
        for bd in beat_detectors:
            bd.stop()
        try:
            root.destroy()
        except Exception:
            pass


if __name__ == "__main__":
    main()
