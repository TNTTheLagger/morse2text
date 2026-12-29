"""Carrier detection and timing adaptation for streaming CW reception."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PEAK_SPACING_HZ = 27
CLOSE_PAIR_HZ = 63
MAX_CHANNELS = 6
# Quietest tone to decode (-80 dBFS), well above 16-bit rounding noise. All other
# levels are relative, so a low recording volume doesn't change the text.
QUIET = 1e-4


@dataclass
class LiveSettings:
    # The GUI updates this from its own thread. The decoder reads it once
    # per receiver block.
    squelch_db: float = 9.0


@dataclass
class Carrier:
    hz: float
    level: float
    noise: float
    follow_only: bool = False

    @property
    def contrast_db(self) -> float:
        """Spectral peak above the local background, not broadband SNR."""
        return 20 * np.log10(self.level / max(self.noise, 1e-8))

    def can_open(self, carriers: list[Carrier], squelch_db: float) -> bool:
        """Near a much stronger signal require a clearer peak to open a row."""
        if self.follow_only:
            return False
        nearby = 0
        for other in carriers:
            separation = abs(self.hz - other.hz)
            if separation < 80 and other.level > 4 * self.level:
                nearby += 1
                if nearby >= 2:
                    return False
                squelch_db = max(squelch_db, 13.5)
            elif separation < 220 and other.level > 2 * self.level:
                squelch_db = max(squelch_db, 11.5)
        return self.contrast_db >= squelch_db


def _measure(frames, window, hz, rate):
    kernel = window * np.exp(-2j * np.pi * hz * np.arange(len(window)) / rate)
    return np.einsum("ij,j->i", frames, kernel) * (2 / window.sum())


def _sideband(frames, window, rate, hz, neighbor):
    """Estimate leakage from a keyed neighbor using its opposite sideband.

    Amplitude modulation produces complex conjugate sidebands relative to
    the carrier phase. A nearby transmission does not share this symmetry.
    """
    center = _measure(frames, window, neighbor.hz, rate)
    opposite = _measure(frames, window, 2 * neighbor.hz - hz, rate)
    # Avoid subtracting receiver noise between marks.
    power = np.abs(center) ** 2
    return opposite.conj() * center ** 2 / (power + (0.05 * neighbor.level) ** 2)


def _split_peak(samples, rate, carrier):
    """Look for a second coherent tone hidden in the main peak or its sidebands."""
    # Measure phase over the whole observation. A short filter here preserves
    # the nearby signals that would otherwise be suppressed by the 128 ms FFT.
    step = round(rate * 0.004)
    size = 6 * round(rate * 0.002)
    frames = np.lib.stride_tricks.sliding_window_view(samples, size)[::step]
    if len(frames) < 73:
        return None
    time = np.arange(len(frames)) * step / rate
    z = _measure(frames, np.hanning(size), carrier.hz, rate)
    z *= np.exp(-2j * np.pi * carrier.hz * time)
    freq = np.fft.fftfreq(1024, step / rate)
    taper = np.ones(len(z))
    taper[:14] = np.hanning(28)[:14]
    taper[-14:] = taper[:14][::-1]

    def spectrum(values):
        return np.abs(np.fft.fft(values * taper, len(freq))) / taper.sum()

    def interpolate(values, index):
        a, b, c = values.take([index - 1, index, index + 1], mode="wrap")
        if b <= max(a, c):
            return freq[index]
        return freq[index] + 0.5 * freq[1] * (a - c) / (a - 2 * b + c)

    magnitude = spectrum(z)
    primary = np.argmax(magnitude * (np.abs(freq) < 4.5))
    if magnitude[primary] < 0.53 * carrier.level:
        return None
    offset = interpolate(magnitude, primary)
    z *= np.exp(-2j * np.pi * offset * time)
    smooth = np.convolve(z, np.hanning(73), mode="same")
    phase = smooth / np.maximum(np.abs(smooth), 1e-8)
    amplitude = (z * phase.conj()).real

    # Removing the component along the main phase cancels keying but leaves
    # two mirror images of a neighbor. Subtract an estimate of the keyed
    # waveform too, to distinguish which side actually carries the signal.
    residual = 2 * (z - amplitude * phase)
    high = max(np.quantile(amplitude, 0.84), 1e-8)
    keyed = np.clip(3 * amplitude - high, 0, high)
    side = spectrum(z - keyed * phase)
    independent = spectrum(residual)
    score = np.sqrt(side * independent)
    k = np.argmax(score * ((np.abs(freq) > 13) & (np.abs(freq) < 85)))
    if score[k] < max(score[k - 1], score[k + 1]):
        return None
    separation = interpolate(score, k)
    hz = carrier.hz + offset
    if abs(separation) >= 55 or not 150 <= hz + separation <= min(rate / 2 - 100, 3400):
        return None
    # A drifting tone spreads energy over many bins. Require a narrow,
    # asymmetric line before splitting a single station into two rows.
    rms = np.sqrt(np.mean(np.abs(residual) ** 2))
    if score[k] < 0.27 * rms:
        return None
    distinct = side[k] >= 2 * side[-k] and independent[k] > 0.37 * rms
    if distinct:
        if min(side[k], independent[k]) < 0.055 * carrier.level:
            return None
    elif (side[k] < max(0.11 * carrier.level, 1.15 * side[-k])
          or independent[k] < max(0.12 * carrier.level, 0.33 * rms)):
        return None
    level = min(2 * side[k], 1.55 * independent[k])
    return (Carrier(float(hz), carrier.level, carrier.noise),
            Carrier(float(hz + separation), float(level), carrier.noise))


def find_carriers(samples: np.ndarray, rate: int) -> list[Carrier]:
    """Search the receiver audio band independently of the model's input bins."""
    # Average power over overlapping 128 ms windows. Keying transients have
    # wide spectra, but only the carrier stays strong over the entire block.
    size = min(len(samples), round(rate * 0.128))
    frames = np.lib.stride_tricks.sliding_window_view(samples, size)[::size // 4]
    window = np.hanning(size)
    power = np.abs(np.fft.rfft(frames * window, 2 * size)) ** 2
    level = np.sqrt(np.mean(power, axis=0)) * (2 / window.sum())
    # A click surrounded by silence can stand above the median in many bins.
    # If fewer than five frames carry most of the energy, require a clearer
    # line. An isolated clean Morse mark can still pass this test.
    energy = power.sum(axis=1)
    brief = energy.sum() ** 2 < 5 * (energy @ energy)
    df = rate / (2 * size)
    hz = np.arange(len(level)) * df
    band = (hz >= 150 - df / 2) & (hz <= min(3400, rate / 2 - 100) + df / 2)
    threshold = max(QUIET, 0.04 * level[band].max(), 2 * np.median(level[band]))
    peaks = np.flatnonzero(band & (level > threshold)
                           & (level >= np.roll(level, 1)) & (level > np.roll(level, -1)))
    carriers = []
    radius = round(230 / df)
    for i in peaks[np.argsort(-level[peaks])]:
        # A local floor also works for band-limited receivers and colored noise.
        noise = np.median(level[max(1, i - radius):i + 1 + radius])
        if level[i] < (6 if brief else 2.45) * noise:
            continue
        a, b, c = level[i - 1:i + 2]
        peak = df * (i + 0.5 * (a - c) / (a - 2 * b + c))
        follow_only = False
        # A keyed tone has symmetric sidebands. Check for a matching peak
        # across a strong carrier before opening a much weaker channel.
        for other in carriers:
            separation = abs(peak - other.hz)
            if separation < PEAK_SPACING_HZ:
                break
            if separation < 45 and b < 0.27 * other.level:
                break
            crowded = separation < 38
            if crowded and b < 0.84 * other.level:
                mirror = round((2 * other.hz - peak) / df)
                if b < 1.35 * level[mirror - 1:mirror + 2].max():
                    break
            # Equally spaced stations can key in sync. Two strong peaks
            # well outside the keying bandwidth are independent even if
            # they happen to be symmetric around a third station.
            if separation < 220 and (separation < 70 or b < 0.45 * other.level):
                iq = _measure(frames, window, peak, rate)
                leakage = _sideband(frames, window, rate, peak, other)
                residual = iq - leakage
                # Even a strong peak can be a sideband of repeated fast dots.
                # Require a larger independent component for very weak peaks.
                required = 0.45 if b >= 0.7 * other.level else 0.65
                magnitude = np.linalg.norm(iq)
                if separation > 64 and b < 0.45 * other.level and np.linalg.norm(leakage) > 0.38 * magnitude:
                    # Hum can also modulate phase. A weaker mirror that
                    # tracks the main carrier's phase and keying at a fixed
                    # offset is a copy, even if AM subtraction leaves it.
                    main = _measure(frames, window, other.hz, rate)
                    correlation = np.abs(np.fft.fft(iq * main.conj(), 128)).max()
                    if correlation > 0.88 * magnitude * np.linalg.norm(main):
                        break
                if separation < 80 and b < 0.25 * other.level:
                    required = 0.8
                    # A departing signal can leave a short-lived side peak.
                    # Keep decoding its tail without opening a new row.
                    if np.linalg.norm(residual[len(residual) // 2:]) < 0.38 * magnitude:
                        follow_only = True
                if np.linalg.norm(residual) < required * magnitude:
                    break
                if separation < 45:
                    # Check phase coherence before opening a nearby row.
                    # A station already being tracked may drift through it.
                    coherent = np.abs(np.fft.fft(iq, 4 * len(iq))).max()
                    if coherent < 0.65 * b * len(iq):
                        follow_only = True
        else:
            candidate = Carrier(float(peak), float(b), float(noise), follow_only)
            if len(carriers) < MAX_CHANNELS and all(abs(peak - c.hz) > 80 for c in carriers):
                pair = _split_peak(samples, rate, candidate)
                if pair:
                    carriers.extend(pair)
                    continue
            carriers.append(candidate)
    return carriers


def _baseband(samples, hz, rate, step, window_ms, neighbor=None):
    """Measure the complex envelope every ~2 ms, removing carrier rotation."""
    size = 2 * round(rate * window_ms / 2000)
    window = np.hanning(size)
    padded = np.pad(samples, (size // 2, size // 2 - 1))
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::step]
    iq = _measure(frames, window, hz, rate)
    if neighbor is not None:
        iq -= _sideband(frames, window, rate, hz, neighbor)
    return iq * np.exp(-2j * np.pi * hz * np.arange(len(iq)) * step / rate)


def envelope(samples, hz, rate, step, window_ms, neighbor=None, coherent=False):
    z = _baseband(samples, hz, rate, step, window_ms, neighbor)
    if coherent:
        # Estimate local phase over several marks. Projecting onto this
        # direction rejects noise in the quadrature component.
        phase = np.convolve(z, np.hanning(91), mode="same")
        return (z * phase.conj()).real / np.maximum(np.abs(phase), 1e-8)
    return np.abs(z)


def pair_keying(samples, hz, other_hz, rate, step):
    """Fit the four possible on/off states of two overlapping CW signals."""
    # Mix both carriers to a common baseband. They now rotate in opposite
    # directions, so their phases distinguish them even during short marks.
    # Keep transmitter edges short enough to avoid treating the rising edge
    # of a loud dash as a separate weak dot. Include at least 1.5 cycles.
    size = 2 * round(rate * max(0.003, 0.75 / min(hz, other_hz)))
    mid = (hz + other_hz) / 2
    padded = np.pad(samples, (size // 2, size // 2 - 1))
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::step]
    time = np.arange(len(frames)) * step / rate
    iq = _measure(frames, np.hanning(size), mid, rate)
    iq *= np.exp(-2j * np.pi * mid * (time - size // 2 / rate))
    tone = np.exp(2j * np.pi * (hz - mid) * time)
    window = np.hanning(265)
    window /= window.sum()

    def smooth(x):
        return np.convolve(x, window, mode="same")

    def initial(direction):
        mean = smooth(iq * direction.conj())
        level = 1.25 * np.quantile(np.abs(mean), 0.85)
        return direction * level * mean / np.maximum(np.abs(mean), 1e-8)

    def refine(direction, estimate, residual, keyed):
        # Re-estimate phase and amplitude from the runs assigned to this
        # station. Keep the prior estimate where it has been silent.
        mean = smooth(residual * keyed * direction.conj())
        updated = (mean * direction + 0.04 * estimate) / (smooth(keyed) + 0.04)
        floor = 0.73 * np.quantile(np.abs(updated), 0.85)
        return updated * np.maximum(1, floor / np.maximum(np.abs(updated), 1e-8))

    a, b = initial(tone), initial(tone.conj())
    for iteration in range(4):
        errors = np.abs([iq, iq - a, iq - b, iq - a - b]) ** 2
        states = np.argmin([np.convolve(e, np.hanning(5), mode="same") for e in errors], axis=0)
        first, second = (states & 1) == 1, states >= 2
        if iteration < 3:
            a, b = (refine(tone, a, iq - b * second, first),
                    refine(tone.conj(), b, iq - a * first, second))
    return first, second


# Level tracker settings. Costs are in units of log likelihood.
LEVEL_DB = 1.5
FADE_COST = 1.0  # Per level step, 4 ms apart.
SWITCH_COST = 2.0  # Per key press or release.
LEVEL_SPREAD = 0.05  # Ripple within a mark, relative to its level.
SAMPLE_WEIGHT = 1.2
# Limit the penalty of one sample. Otherwise the ramp at the edge of a mark
# looks more like a very fast fade than like a key being released.
SAMPLE_LIMIT = 3.0
# Prefer the simple threshold unless tracking is clearly more regular.
TRACK_MARGIN = 0.01
# Marks this much weaker than the strongest one, as a ratio, indicate fading.
FADED = 0.7


def track_keying(amplitude, noise, low, high):
    """Decide when a fading tone is on, following its level at the same time.

    A state is on or off, combined with the current strength of the sender.
    The strength drifts gradually, during gaps too, so a mark that sinks by
    10 dB halfway through is still one mark and the noise after it is not.
    """
    y = amplitude[::2, None]
    # Every other sample is enough and halves the work.
    levels = low * 10 ** (np.arange(0, max(1, 20 * np.log10(high / low)) + LEVEL_DB, LEVEL_DB) / 20)
    # Edges and level errors scale with the tone. Receiver noise doesn't.
    variance = noise ** 2 / 2 + (LEVEL_SPREAD * levels) ** 2
    on = (y - levels) ** 2 / (2 * variance)
    off = y ** 2 / (2 * variance)
    cost = np.minimum(np.stack((off, on), axis=1) * SAMPLE_WEIGHT, SAMPLE_LIMIT)  # Time, state, level.
    # Run forward and backward together, then add both views of each moment.
    both = np.stack((cost, cost[::-1]), axis=1)
    total = np.empty_like(both)
    best = np.zeros(both.shape[1:])
    for i, now in enumerate(both):
        best = np.minimum(best, best[:, ::-1] + SWITCH_COST)
        moved = best.copy()
        np.minimum(moved[..., 1:], best[..., :-1] + FADE_COST, out=moved[..., 1:])
        np.minimum(moved[..., :-1], best[..., 1:] + FADE_COST, out=moved[..., :-1])
        best = moved + now
        best -= best.min(axis=(1, 2), keepdims=True)
        total[i] = best
    margin = (total[:, 0] + total[::-1, 1] - cost).min(axis=2)
    return np.repeat(margin[:, 1] < margin[:, 0], 2)[:len(amplitude)]


# Candidate dot lengths from 100 down to 6 WPM. A run can be a dot, dash,
# intra-character gap, character gap or word gap. Fit all five jointly to
# avoid interpreting repeated dashes as slow dots.
DOT_MS = np.geomspace(12, 200, 80)
# Some keys lengthen each mark at the expense of the adjoining gap. The
# onset-to-onset time stays nearly constant. Test the same weighting across
# a whole observation, otherwise a long dot can look like a fast dash.
KEY_WEIGHTS = np.array([0, 0.20, 0.36, 0.51, 0.67])


def dot_lengths(keyed: np.ndarray, tick_ms: float,
                wpm: float | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    return timing_fit(keyed, tick_ms, wpm)[:3]


def timing_fit(keyed, tick_ms, wpm=None):
    """Fit locally consistent Morse timing, allowing changes between runs.

    Also return how irregular the timing is per run, from 0 to about 0.2.
    """
    edges = np.flatnonzero(np.diff(keyed)) + 1
    # Ignore the two incomplete runs at the edges of the analysis window.
    lengths = np.diff(edges) * tick_ms
    valid = (lengths >= 8) & (lengths < 1500)
    marks = keyed[edges[:-1][valid]]
    centers = (edges[:-1][valid] + edges[1:][valid]) / 2
    if len(centers) < 3:
        return centers[:0], centers[:0], 0.0, 0.2

    # Raised edges shorten a measured mark and lengthen the adjacent gap.
    durations = lengths[valid] + np.where(marks, 3.0, -3.0)
    # Axes are run, key weighting, and candidate dot length.
    bias = np.where(marks, 1, -1)[:, None, None] * KEY_WEIGHTS[None, :, None]
    ratios = np.maximum(0.1, durations[:, None, None] / DOT_MS - bias)
    cost = np.minimum(np.log(ratios) ** 2,
                      np.log(ratios / 3) ** 2 + np.where(marks, 0.025, 0.048)[:, None, None])
    cost[~marks] = np.minimum(cost[~marks], np.log(ratios[~marks] / 7) ** 2 + 0.065)
    cost = np.minimum(cost, 0.20)
    fit = cost.copy()
    # A clock that would make several dashes last six dots is too fast.
    cost[marks] += 0.30 * np.clip((ratios[marks] - 4.2) / 2, 0, 1)
    if wpm and len(centers) < 19:
        # Bias the history toward the previous clock in sparse windows.
        # Leave the later runs free to establish a new speed.
        cost[(len(centers) - 1) // 2] += 0.26 * np.minimum(1, 4 * np.log(1200 / (DOT_MS * wpm)) ** 2)

    # Dynamic programming with a penalty for changing speeds. A single
    # irregular element can't force a change, but a new rhythm can.
    changes = np.zeros_like(cost, dtype=bool)
    choices = np.arange(len(KEY_WEIGHTS))
    # Short key-up times are expected under heavy weighting. Require
    # more evidence before treating one as the start of faster keying.
    switch_cost = np.where(KEY_WEIGHTS == 0, 0.13, 0.25)
    for i in range(1, len(cost)):
        previous = cost[i - 1]
        # A tempo change usually follows a letter or word space. Measure
        # that space on the previous clock so a fast dash and a slow dot
        # of equal duration need not be interpreted as the same symbol.
        best = previous.argmin(axis=1)
        if marks[i]:
            gap_units = durations[i - 1] / DOT_MS[best] + KEY_WEIGHTS
            penalty = switch_cost + 0.43 * np.exp(-gap_units / 1.3)
        else:
            penalty = 0.25 + 0.43 * np.exp(-durations[i] / 120)
        switch = (previous[choices, best] + penalty)[:, None]
        changes[i] = previous > switch
        cost[i] += np.minimum(previous, switch)
    # Prefer conventional keying unless the observed runs support a bias.
    weight = np.argmin(cost[-1].min(axis=1) + 0.085 * len(cost) * KEY_WEIGHTS ** 2)
    irregularity = (cost[-1, weight].min() + 0.2 * np.sum(~valid)) / len(valid)
    path = cost[:, weight].argmin(axis=1)
    for i in range(len(path) - 1, 0, -1):
        if not changes[i, weight, path[i]]:
            path[i - 1] = path[i]
    if np.mean(fit[np.arange(len(path)), weight, path]) > 0.09:
        # Irregular noise bursts do not establish a reliable clock.
        return centers[:0], centers[:0], 0.0, irregularity
    return centers, DOT_MS[path], float(KEY_WEIGHTS[weight]), irregularity


# Hold the start of a transmission for up to this many receiver blocks, until
# this many marks are complete.
START_BLOCKS = 3
START_MARKS = 7


class KeyingTracker:
    """Isolate one station and move its timing and pitch into the trained range."""

    def __init__(self, rate: int, pitch: int):
        self.rate = rate
        self.pitch = pitch
        self.step = max(1, round(0.002 * rate))
        self.history = np.empty(0, dtype=bool)
        self.lookahead = np.empty(0, dtype=bool)
        self.deferred = np.empty(0, dtype=bool)
        self.started = False
        self.paired = False
        self.peak = 0.0
        self.noise = 0.0
        self.wpm = None
        self.weight = 0.0
        self.phase = 0
        self.held_ticks = 0
        self.gaps = []

    def _key_state(self, samples, first, carrier, neighbors, pair_masks):
        nearest = min(neighbors, key=lambda c: abs(c.hz - carrier.hz), default=None)
        separation = abs(nearest.hz - carrier.hz) if nearest else np.inf
        if separation < CLOSE_PAIR_HZ:
            pair = carrier.hz, nearest.hz
            if pair not in pair_masks:
                # Fit both stations only once for this receiver block.
                a, b = pair_keying(samples, *pair, self.rate, self.step)
                pair_masks[pair], pair_masks[pair[::-1]] = a, b
            keyed = pair_masks[pair]
        else:
            keyed = self._threshold(samples, first, carrier, neighbors, separation)
        keyed = self._despike(keyed)[first:]
        if separation > 160:
            # The threshold copes better with clutter and speed changes, the
            # level tracker with fades. If the marks vary in strength, keep
            # whichever result reads more like Morse.
            tracked, fading = self._track(samples, first, carrier)
            if fading:
                tracked = self._despike(tracked)[first:]
                if self._irregularity(tracked) < self._irregularity(keyed) - TRACK_MARGIN:
                    keyed = tracked
        return keyed, separation < CLOSE_PAIR_HZ

    def _despike(self, keyed):
        # A short median filter removes spikes and dropouts. Keep it
        # shorter than the smallest valid dot or gap.
        radius = int(np.clip(130 / (self.wpm or 40), 2, 6))
        return np.convolve(keyed, np.ones(2 * radius + 1), mode="same") > radius

    def _irregularity(self, keyed):
        keyed = np.concatenate((self.history, self.deferred, keyed))
        return timing_fit(keyed, 1000 * self.step / self.rate, self.wpm)[3]

    def _threshold(self, samples, first, carrier, neighbors, separation):
        # Narrow the passband near a second station or in a noisy receiver.
        width_ms = max(24, min(38, 2200 / separation))
        weak = carrier.contrast_db < 18
        if weak:
            width_ms = max(width_ms, min(80, 1650 / (self.wpm or 55)))
        stronger = [c for c in neighbors if abs(c.hz - carrier.hz) < 160 and c.level > carrier.level]
        neighbor = max(stronger, key=lambda c: c.level, default=None)
        if neighbor and any(abs(2 * neighbor.hz - carrier.hz - c.hz) < PEAK_SPACING_HZ
                            for c in neighbors):
            neighbor = None  # The opposite sideband has a station of its own.
        amplitude = envelope(samples, carrier.hz, self.rate, self.step, width_ms, neighbor,
                             coherent=weak)
        # Track the typical keyed level, holding gain over pauses. A slower
        # noise estimate keeps short quiet tails from opening the gate.
        self.peak = max(0.75 * self.peak, np.quantile(amplitude[first:], 0.95))
        self.noise = max(0.9 * self.noise, carrier.noise)
        peak = max(self.peak, QUIET)
        noise = self.noise * np.sqrt(128 / width_ms)
        # Let the threshold follow fades over +/-70 ms, but limit how far
        # it may fall when only receiver noise remains.
        threshold = 0.43 * peak
        if separation > 160 and self.wpm:
            local = np.lib.stride_tricks.sliding_window_view(np.pad(amplitude, 35), 71).max(axis=-1)
            floor = max(0.15 * peak, 3.2 * noise)
            # Keep full squelch in the lookahead until we have confirmed
            # that the sender is still present in the following block.
            end = first + (len(amplitude) - first) // 2
            threshold = np.full_like(amplitude, threshold)
            threshold[:end] = np.minimum(threshold[:end], np.maximum(floor, 0.51 * local[:end]))
        keyed = amplitude >= np.maximum(1.8 * noise, threshold)
        if separation > 160 and self.wpm and carrier.contrast_db > 12:
            self._recover_fades(samples, first, carrier, amplitude, keyed)
        return keyed

    def _track(self, samples, first, carrier):
        # Keep this filter short. If it could grow with the speed estimate, a
        # bridged gap would slow the estimate and so bridge more gaps.
        width_ms = float(np.clip(480 / (self.wpm or 24), 18, 26))
        amplitude = np.abs(_baseband(samples, carrier.hz, self.rate, self.step, width_ms))
        noise = self.noise * np.sqrt(128 / width_ms)
        low = max(2.2 * noise, 0.03 * self.peak, 0.07 * QUIET)
        keyed = track_keying(amplitude, noise, low, max(1.3 * self.peak, 1.2 * low))
        edges = np.flatnonzero(np.diff(np.r_[False, keyed, False])).reshape(-1, 2)
        # Marks cut off by the ends of the window can look weak.
        strengths = [amplitude[a:b].max() for a, b in edges if a > 0 and b < len(keyed)]
        return keyed, len(strengths) > 1 and min(strengths) < FADED * max(strengths)

    def _recover_fades(self, samples, first, carrier, amplitude, keyed):
        """Recover weak runs that stay in phase with an isolated station."""
        dot_ms = 1200 / self.wpm
        width = np.clip(dot_ms, 20, 100)
        z = _baseband(samples, carrier.hz, self.rate, self.step, width)
        # Refine the FFT peak within one bin to avoid phase rotation across
        # the block. Skip this pass if the phase is unstable between marks.
        freq = np.fft.fftfreq(2048, self.step / self.rate)
        offset = freq[np.argmax(np.abs(np.fft.fft(z, len(freq))) * (np.abs(freq) < 4))]
        z *= np.exp(-2j * np.pi * offset * np.arange(len(z)) * self.step / self.rate)
        projected = (z * np.exp(-1j * np.angle(z.sum()))).real
        if projected @ projected < 0.8 * np.vdot(z, z).real:
            return

        dot_ticks = dot_ms * self.rate / (1000 * self.step)
        radius = round(np.clip(0.8 * dot_ticks, 4, 50))
        local = np.lib.stride_tricks.sliding_window_view(
            np.pad(projected, radius), 2 * radius + 1
        ).max(axis=-1)
        # A low threshold estimates edges. The center must clear a higher
        # threshold. Never let a slow filter bridge newly arrived fast dots.
        high = max(0.092 * self.peak, 3.1 * self.noise * np.sqrt(128 / width))
        weak = projected > np.maximum(0.56 * high, 0.51 * local)
        edges = np.flatnonzero(np.diff(np.r_[False, weak, False]))
        for start, end in edges.reshape(-1, 2):
            if start >= (len(keyed) + first) // 2:
                break
            if end - start < 0.35 * dot_ticks or projected[start:end].max() < high:
                continue
            if amplitude[start:end].max() < 0.7 * self.peak:
                keyed[start:end] = True

    def _reject_continuous_tone(self, shape, size):
        # A dash at 6 WPM lasts 600 ms. Hold an unfinished mark only if it
        # fills the entire lookahead, then release it or suppress a steady tone.
        limit = round(0.7 * self.rate / self.step)
        if self.held_ticks:
            leading = np.logical_and.accumulate(shape).sum()
            if self.held_ticks + leading <= limit:
                shape = np.pad(shape, (self.held_ticks, 0), constant_values=True)
                size += self.held_ticks
                self.held_ticks = 0
            else:
                shape[:leading] = False
                self.held_ticks = limit + 1 if leading >= size else 0
        if shape[size - 1:].all():
            self.held_ticks = np.logical_and.accumulate(shape[:size][::-1]).sum()
            size -= self.held_ticks
            shape[size:] = False
        return shape, size

    def _normalize_runs(self, keyed, centers, dots, offset, steps):
        """Correct key weighting and learn letter spacing independently of speed."""
        edges = np.flatnonzero(np.diff(keyed)) + 1
        gaps = []
        for start, end in zip(edges[:-1], edges[1:]):
            if end <= offset:
                continue
            left, right = np.interp([start, end], centers, dots)
            if max(left, right) > 1.2 * min(left, right):
                continue  # The clock changed across this run.
            units = (end - start) * 1000 * self.step / self.rate / ((left + right) / 2)
            mark = keyed[start]
            start -= offset
            end -= offset
            if not mark and 2 < units < 20:
                gaps.append((start, end, units))
            if not self.weight or start >= len(steps) or not 0.28 <= units <= (4.2 if mark else 3.7):
                continue
            # Move biased marks and gaps toward conventional Morse timing.
            # Leave unusually long spacing for the word decision below.
            corrected = units - self.weight if mark else units + self.weight
            target = 1 if corrected < (2 if mark else 1.7) else 3
            # The training tones have a 5 ms ramp (0.1 dot at 24 WPM).
            corrected = 0.25 * corrected + 0.75 * target + (-0.1 if mark else 0.1)
            steps[max(0, start):end] *= np.clip(corrected / units, 0.38, 3.4)

        # A long letter space for one operator can be a short word space
        # for another. Use the lookahead, storing each complete gap once.
        recent = self.gaps + [r for a, _, r in gaps if a >= 0]
        self.gaps = (self.gaps + [r for a, _, r in gaps if 0 <= a < len(steps)])[-11:]
        if not recent:
            return
        limit = np.sqrt(3 * 7) - self.weight
        # Estimate letter spacing from the shorter cluster. Including the
        # word gaps can pull the median up, especially in repeated calls.
        shortest = min(recent)
        letters = [r for r in recent if r < min(6.5, 1.4 * shortest)]
        if 3.9 < shortest < 5.4 or (3.3 < shortest < 5.4 and max(recent) > 8.5):
            limit = np.clip(1.5 * np.median(letters), limit, 6.7)
        elif len(letters) >= 3 and shortest < 3:
            limit = np.clip(1.45 * np.median(letters), 3.8, limit)
        for start, end, units in gaps:
            if 3.7 < units < 6.75:
                steps[max(0, start):end] *= (3 if units < limit else 7) / units

    def process(self, samples: np.ndarray, start: int, count: int, carrier: Carrier,
                neighbors: list[Carrier], detected: bool, pair_masks: dict) -> np.ndarray:
        """Return just the middle block. Adjacent audio supplies filter and timing context."""
        size = count // self.step
        if detected:
            shape, paired = self._key_state(samples, start // self.step, carrier, neighbors, pair_masks)
            if self.paired and not paired:
                # The departing neighbor may still overlap the start of this
                # block. Keep the estimate made while both tones were known.
                shape[:size] = self.lookahead
            self.paired = paired
        else:
            # Use the last estimate of the tail, made while the carrier was
            # still detectable. This avoids keying on a neighbor during gaps.
            shape = np.pad(self.lookahead, (0, size))
            self.paired = False
        self.lookahead = shape[size:].copy()
        shape, size = self._reject_continuous_tone(shape, size)
        if size == 0:
            return np.empty(0, dtype=np.float32)
        waited = len(self.deferred) // (count // self.step)
        if len(self.deferred):
            size += len(self.deferred)
            shape = np.concatenate((self.deferred, shape))
            self.deferred = np.empty(0, dtype=bool)
        keyed = np.concatenate((self.history, shape))
        tick_ms = 1000 * self.step / self.rate
        centers, dots, weight = dot_lengths(keyed, tick_ms, self.wpm)
        if not self.started and detected and shape[size + 6:].any():
            # The first few marks fit several speeds, and a wrong one garbles
            # the first letters. While the sender continues, wait for enough
            # marks to choose, including both dots and dashes.
            edges = np.flatnonzero(np.diff(keyed)) + 1
            marks = np.diff(edges)[keyed[edges[:-1]]] * tick_ms
            if (waited < START_BLOCKS and len(marks) < START_MARKS) or (
                    waited < 1 and len(marks) and marks.max() < 1.65 * marks.min()):
                self.deferred = shape[:size].copy()
                if len(dots):
                    # Fade recovery needs a rough speed in the meantime.
                    self.wpm = float(1200 / np.median(dots))
                return np.empty(0, dtype=np.float32)
        self.started = self.started or len(dots) > 0
        offset = len(self.history)
        self.history = keyed[:offset + size][-3 * (count // self.step):].copy()

        # Map local timing toward 24 WPM before the model's 64 ms FFT so a
        # 15 ms dot and the gap beside it remain distinguishable.
        if len(dots):
            speeds = np.interp(offset + np.arange(size), centers, 1200 / dots)
            self.wpm = float(np.median(speeds))
            self.weight = weight
        else:
            # Few complete runs in the first window usually mean slow keying.
            speeds = np.full(size, self.wpm or 14)
            if self.wpm and self.weight >= 0.32:
                centers, dots = np.array([offset]), np.array([1200 / self.wpm])
        steps = self.step * np.clip(speeds / 24, 0.375, 4)
        if len(dots):
            self._normalize_runs(keyed, centers, dots, offset, steps)
        times = np.r_[0, np.cumsum(steps)]
        t = np.arange(round(times[-1]))
        # Re-key a continuous tone in the middle of the trained pitch range.
        # The model still sees the entire spectrogram, including sidebands.
        baseband = np.interp(t, times, shape[:size + 1])
        tone = baseband * np.cos(2 * np.pi * self.pitch * (t + self.phase) / self.rate)
        self.phase = (self.phase + len(t)) % self.rate
        return (tone * 0.55).astype(np.float32)
