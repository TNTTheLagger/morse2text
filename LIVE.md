# Live Morse reception

Run these commands from the project directory with NumPy and PyTorch installed.
The GUI needs Tk and either `parec` or `arecord` on Linux. Both live modes use
the bundled `morse_128x16V2.pt` checkpoint unless you pass `--checkpoint`.

## Listen to the default audio input

```sh
python train_morse.py --live
```

The window opens immediately and shows each loading step while the decoder starts
in the background, usually in about two seconds. You can press **Listen** before
it finishes; reception then starts as soon as the decoder is ready.

Choose where the sound comes from in the list beside **Listen**. To decode a web
receiver playing in your browser, pick the **Computer audio** entry for your
speakers. The list needs `pactl` and `parec`; without them the default input is
used.

The waterfall shows the last six seconds, with pitch on the vertical axis. Dots
and dashes appear as short and long bars. Each signal is scaled to its own recent
peak, so weak and strong senders are both readable. A line
joins each active signal to its row, which shows audio pitch, estimated words
per minute (WPM), signal level above the local spectral noise floor, and decoded
text. "Timing…" means the decoder is still estimating the speed. After about
three seconds of silence the full text moves to **Finished transmissions**,
which you can select, save or clear while reception continues.

**Open recording…** plays a WAV file through the same decoder as fast as the
computer allows. Times in the list then count from the start of the file.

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

Static and key clicks can look like single dots and dashes. A new row therefore
stays without text until it contains a letter other than E, I or T. The held
letters then appear with it.

The bundled model uses 384 ms blocks. The receiver looks ahead one block
to estimate timing, so the first analysis needs about 0.77 seconds of audio.
Text latency also depends on character length and model buffering.

Separation is most reliable for signals at least 50–70 Hz apart. Some
closer pairs work, especially at moderate speeds. Tones less than 27 Hz
apart share a detection region. Deep fades, very unequal levels, overlapping
keying and irregular letter or word spaces can still cause errors.

Volume and pitch don't affect the text: each station is converted to a clean tone
at a fixed level and pitch before the model hears it. Tones down to about
-80 dBFS are decoded. Clipping and lost audio can still cause errors.

The first letters wait up to about one extra second, until there are enough marks
to estimate the speed. When a signal fades, the receiver also follows its level
and on/off state together, so a dash that sinks partway through stays one dash.
It keeps that result only if the timing reads more like Morse than the simple
threshold does.

Many operators pause as long inside words as between them. The live window and
`--multichannel` therefore adjust spaces afterwards, using common abbreviations,
callsign patterns and signal reports (`cw_text.py`). For example, `D M3 SWD`
becomes `DM3SWD` and `CQDE` becomes `CQ DE`. This never changes a decoded
character. Spacing in the last few words of a live row can shift as more text
arrives. The benchmark measures the decoder without this step.

## Check the decoder

```sh
python -m unittest -v test_live test_gui test_text
python benchmark_live.py
```

The tests cover simultaneous stations, speed changes, pitch drift, fading,
squelch, long tones, silence and stream boundaries. The benchmark reports
mean character error rate for three fixed messages per condition at 20–70 WPM.
It includes timing jitter, white noise and a combined stress test. A second
sweep uses four messages and 15 sequences of word speeds from 8 to 80 WPM.
These controlled measurements help compare changes to the decoder.
Accuracy on a receiver recording requires a reference transcript.
