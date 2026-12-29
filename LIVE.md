# Live Morse reception

Run these commands from the project directory with NumPy and PyTorch installed.
The GUI needs Tk and either `parec` or `arecord` on Linux. Both live modes use
the bundled `morse_128x16V2.pt` checkpoint unless you pass `--checkpoint`.

## Listen to the default audio input

```sh
python train_morse.py --live
```

Press **Start** to listen. Each station gets its own row showing audio pitch,
estimated words per minute (WPM), signal level above the local spectral noise
floor, and decoded text. A dash in the WPM column means the decoder is still
estimating the timing. A row turns gray after about three seconds of inactivity.
**Clear** clears the display while reception continues. **Stop** finishes
pending characters.

The **Squelch** slider sets the minimum contrast to open a row. Start at the
default 9 dB. If weak or intermittent tones produce garbled text, raise it
toward 20 dB. Lower it if wanted stations disappear or lose their first
characters. This number measures a narrow peak against nearby frequencies.
It differs from the broadband signal-to-noise ratio used in synthetic tests.

## Replay a receiver recording

```sh
python train_morse.py --decode-wav recording.wav --multichannel --squelch-db 20 --device cpu
```

Replay uses the same streaming decoder and prints the median pitch, speed and
contrast for each transcript. WAV input is mixed to mono and resampled as
needed. Here `--multichannel` refers to Morse signals at different pitches in
the audio. Omit it for the original single-transcript WAV decoder.

## How it works

The receiver searches 150–3400 Hz and tracks up to six signals. Each has
independent timing, gain, model memory and text decoding state. A rolling
analysis measures marks and gaps at roughly 2 ms intervals. It fits dot
lengths locally and re-keys the isolated signal near 24 WPM in the model's
pitch range. This preserves short marks that would otherwise blur together in
the model's 64 ms spectrogram window.

The bundled model uses 384 ms blocks. The receiver looks ahead one block
to estimate timing, so the first analysis needs about 0.77 seconds of audio.
Text latency also depends on character length and model buffering.

Separation is most reliable for signals at least 50–70 Hz apart. Some
closer pairs work, especially at moderate speeds. Tones less than 27 Hz
apart share a detection region. Deep fades, very unequal levels, overlapping
keying and irregular letter or word spaces can still cause errors.

## Check the decoder

```sh
python -m unittest -v test_live
python benchmark_live.py
```

The tests cover simultaneous stations, speed changes, pitch drift, fading,
squelch, long tones, silence and stream boundaries. The benchmark reports
mean character error rate for three fixed messages per condition at 20–70 WPM.
It includes timing jitter, white noise and a combined stress test. A second
sweep uses four messages and 15 sequences of word speeds from 8 to 80 WPM.
These controlled measurements help compare changes to the decoder.
Accuracy on a receiver recording requires a reference transcript.
