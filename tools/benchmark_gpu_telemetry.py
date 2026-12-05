"""Sample device-wide GPU counters during an execution benchmark.

The sampler runs separately from timed JAX work. AMD counters come from the
kernel's DRM sysfs interface. NVIDIA counters use ``nvidia-smi``. Readings are
device-wide, and may include display and other processes using the same GPU.
"""
from __future__ import annotations

import csv
import io
import shutil
import statistics
import subprocess
import threading
import time
from pathlib import Path


_AMD_METRICS = {
    'gpu_utilization_percent': ('gpu_busy_percent', 1),
    'memory_utilization_percent': ('mem_busy_percent', 1),
    'vram_used_bytes': ('mem_info_vram_used', 1),
    'vram_total_bytes': ('mem_info_vram_total', 1),
}
_NVIDIA_FIELDS = (
    'utilization.gpu', 'utilization.memory', 'memory.used', 'memory.total',
    'clocks.sm', 'clocks.mem', 'power.draw', 'temperature.gpu',
)
_NVIDIA_METRICS = (
    ('gpu_utilization_percent', 1), ('memory_utilization_percent', 1),
    ('vram_used_bytes', 1024 * 1024), ('vram_total_bytes', 1024 * 1024),
    ('gpu_clock_mhz', 1), ('memory_clock_mhz', 1), ('power_watts', 1),
    ('temperature_celsius', 1),
)


def _number(path, scale=1):
    """Read a single numeric sysfs value, returning None if unavailable."""
    try:
        return float(path.read_text().strip()) / scale
    except (OSError, ValueError):
        return None


def _amd_devices(sysfs_root):
    """Find AMD DRM cards in stable PCI order, excluding display connectors."""
    cards = []
    for card in Path(sysfs_root).glob('card[0-9]*'):
        if not card.name[4:].isdigit():
            continue
        device = card / 'device'
        try:
            if (device / 'vendor').read_text().strip().lower() == '0x1002':
                cards.append(device.resolve())
        except OSError:
            continue
    return sorted(cards, key=str)


def _amd_sample(device):
    """Read kernel GPU counters and optional hwmon frequencies and power."""
    result = {}
    for name, (filename, scale) in _AMD_METRICS.items():
        value = _number(device / filename, scale)
        if value is not None:
            result[name] = value
    for hwmon in (device / 'hwmon').glob('hwmon*'):
        for number in range(1, 5):
            label_path = hwmon / f'freq{number}_label'
            try:
                label = label_path.read_text().strip().lower()
            except OSError:
                continue
            label_name = {'sclk': 'gpu_clock_mhz', 'mclk': 'memory_clock_mhz'}.get(label)
            if label_name:
                value = _number(hwmon / f'freq{number}_input', 1_000_000)
                if value is not None:
                    result[label_name] = value
        value = _number(hwmon / 'power1_average', 1_000_000)
        if value is not None:
            result['power_watts'] = value
        value = _number(hwmon / 'temp1_input', 1_000)
        if value is not None:
            result['temperature_celsius'] = value
        break
    return result


def _nvidia_sample(executable, device_index):
    """Query common NVIDIA counters, retaining fields supported by the driver."""
    command = [executable, f'--id={device_index}',
               '--query-gpu=' + ','.join(_NVIDIA_FIELDS),
               '--format=csv,noheader,nounits']
    try:
        response = subprocess.run(command, check=True, capture_output=True, text=True, timeout=2)
        row = next(csv.reader(io.StringIO(response.stdout)))
    except (OSError, subprocess.SubprocessError, StopIteration, csv.Error):
        return {}
    result = {}
    for (name, scale), raw in zip(_NVIDIA_METRICS, row):
        try:
            result[name] = float(raw.strip()) * scale
        except ValueError:
            continue
    return result


def _distribution(values):
    """Summarize observed samples without treating missing readings as zero."""
    return {'min': min(values), 'mean': statistics.fmean(values), 'max': max(values),
            'sample_count': len(values)}


class GpuTelemetry:
    """Poll one GPU during a timed region using a background thread.

    ``backend`` selects ``amd``, ``nvidia`` or ``auto``. An optional PCI ID
    (for example ``0000:2d:00.0``) identifies an AMD device. ``device_index``
    selects the device in PCI order for AMD or the nvidia-smi index for NVIDIA.
    A CPU benchmark should leave the sampler disabled in its driver.
    """

    def __init__(self, device_index=0, interval_seconds=0.1, *, backend='auto',
                 pci_bus_id=None, sysfs_root='/sys/class/drm'):
        """Choose a backend and validate the sampling interval."""
        if interval_seconds <= 0:
            raise ValueError('interval_seconds must be positive')
        if device_index < 0:
            raise ValueError('device_index must be nonnegative')
        if backend not in ('auto', 'amd', 'nvidia'):
            raise ValueError('backend must be auto, amd, or nvidia')
        self.device_index = device_index
        self.interval_seconds = interval_seconds
        self.pci_bus_id = pci_bus_id
        self._stop_event = threading.Event()
        self._thread = None
        self._samples = []
        self._read_errors = 0
        self._start_time = None
        self._stop_time = None
        self._reader = None
        self.backend = None
        self.device = None
        self.reason = None

        devices = _amd_devices(sysfs_root) if backend in ('auto', 'amd') else []
        if pci_bus_id:
            devices = [path for path in devices if path.name.lower() == pci_bus_id.lower()]
        selected_index = 0 if pci_bus_id else device_index
        if devices and selected_index < len(devices):
            self.backend = 'amd_sysfs'
            self.device = str(devices[selected_index])
            self._reader = lambda: _amd_sample(devices[selected_index])
        elif backend in ('auto', 'nvidia') and (executable := shutil.which('nvidia-smi')):
            self.backend = 'nvidia_smi'
            self.device = pci_bus_id or str(device_index)
            self._reader = lambda: _nvidia_sample(executable, self.device)
        else:
            self.reason = 'No matching readable GPU telemetry device was found'

    def _sample(self):
        """Collect one sample, counting failed and empty readings separately."""
        try:
            reading = self._reader() if self._reader is not None else {}
        except (OSError, ValueError):
            reading = {}
        if reading:
            self._samples.append((time.monotonic(), reading))
        else:
            self._read_errors += 1

    def _poll(self):
        """Poll at a fixed delay without blocking application shutdown."""
        while not self._stop_event.wait(self.interval_seconds):
            self._sample()

    def start(self):
        """Start sampling and return this instance for use as a context manager."""
        if self._start_time is not None:
            raise RuntimeError('GPU telemetry instances can only be started once')
        self._start_time = time.monotonic()
        if self._reader is not None:
            self._sample()
            self._thread = threading.Thread(target=self._poll, name='gpu-telemetry', daemon=True)
            self._thread.start()
        return self

    def stop(self):
        """Stop polling and collect a final sample before returning the summary."""
        if self._start_time is None:
            raise RuntimeError('GPU telemetry has not been started')
        if self._stop_time is None:
            self._stop_event.set()
            if self._thread is not None:
                self._thread.join()
                self._sample()
            self._stop_time = time.monotonic()
        return self.summary()

    def summary(self):
        """Return metric distributions and sampling coverage for the timed region."""
        names = sorted({name for _, sample in self._samples for name in sample})
        metrics = {name: _distribution([sample[name] for _, sample in self._samples if name in sample])
                   for name in names}
        available = bool(self._samples)
        end = self._stop_time if self._stop_time is not None else time.monotonic()
        return {'available': available, 'backend': self.backend, 'device': self.device,
                'scope': 'device-wide', 'interval_seconds': self.interval_seconds,
                'elapsed_seconds': None if self._start_time is None else end - self._start_time,
                'sample_count': len(self._samples), 'read_errors': self._read_errors,
                'metrics': metrics,
                'reason': None if available else (self.reason or 'No telemetry samples were collected')}

    def __enter__(self):
        """Begin sampling when entering a timed region."""
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback):
        """Stop the sampling thread when leaving a timed region."""
        self.stop()
        return False
