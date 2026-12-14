# Speech-to-Text for Linux (Whisper, ReazonSpeech, Kotoba, Qwen ASR, and Gemini)

A system-wide speech-to-text tool for Linux. It records from a configurable microphone, transcribes the audio, copies the result to the clipboard, and pastes it into the active application.

Providers can be selected separately for each language. The suggested setup is Whisper for German and ReazonSpeech NeMo for Japanese.

## Features

- **Local-first transcription** with Whisper, Qwen3-ASR, ReazonSpeech NeMo, or Kotoba Whisper
- **Optional Gemini Transcribe provider** with configurable fallback providers
- **Per-language provider selection**, including Japanese-only ReazonSpeech and Kotoba models
- **Push-to-talk**, RMS-VAD, or CPU-only neural VAD with automatic stop on silence
- GPU-accelerated local transcription with Whisper, Qwen, ReazonSpeech, or Kotoba (tested with AMD ROCm)
- Language selection: automatic detection, English, German, and Japanese
- Clipboard workflow with automatic paste
- Wayland and X11 support
- Configurable audio device, mouse button, model, and VAD thresholds
- Provider, audio-duration, and latency logging through the systemd journal

## Input modes

### Push-to-talk

Hold the configured button, speak, then release it to start transcription.

### RMS-VAD mode

Press the button once and speak. Recording stops automatically after the configured silence duration. Pressing the button a second time stops and transcribes immediately.

### Neural-VAD mode

`neural_vad` uses FireRedVAD's streaming model on the CPU. The microphone is still recorded at the native rate; a separate copy is resampled to 16 kHz, converted from normalized float audio to 16-bit PCM, and evaluated with overlapping 25-ms windows at 10-ms steps. FireRedVAD confirms both speech start and speech end, so background loudness is less likely to keep a recording open than with RMS-VAD. The CPU placement leaves the GPU available for Qwen or Whisper.

```ini
[Input]
mode = neural_vad
vad_silence_duration = 1.5
vad_initial_silence_duration = 5.0
max_recording_duration = 60.0

[NeuralVAD]
model_path = ~/ai/models/fireredvad/Stream-VAD
input_sample_rate = 16000
speech_threshold = 0.5
smooth_window_size = 5
min_speech_frames = 8
# Defaults to vad_silence_duration * 100 (100 FireRed frames per second)
min_silence_frames = 150
max_speech_frames = 12000
```

Add `vad_silence_duration_ja = 3.0` under `[Input]` to allow a three-second pause in Japanese. This setting applies in both automatic-stop modes and takes precedence over `[NeuralVAD] min_silence_frames` for that language. Add `speech_threshold_ja` under `[NeuralVAD]` to adjust the detector's sensitivity independently. Both settings follow `[Model] language` and also accept the suffixes `_de`, `_en`, and `_auto`. Languages without overrides use the shared settings above.

## Display-server support

- Wayland: `wl-copy` and `dotool`
- X11: `xclip` and `xdotool`
- Selected automatically using `XDG_SESSION_TYPE`

## Requirements

- Linux with Python 3.11+
- An input device readable through `evdev`
- PipeWire, PulseAudio, or another backend supported by `sounddevice`
- PyTorch suitable for the available hardware
- Optional: Waybar and rofi
- Qwen ASR: the `qwen-asr` package and a compatible PyTorch installation
- ReazonSpeech NeMo: a compatible NeMo ASR installation; the model is about 2.48 GB
- Kotoba Whisper: `transformers`; the model is downloaded on first use
- Optional for Gemini: a Gemini API key and the `google-genai` package

The current setup is tested on Arch Linux, Wayland/niri, Python 3.14, an AMD Radeon RX 7900 XTX, and PyTorch 2.15.0 with ROCm 10.0.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/killertofu86/whisper-stt.git
cd whisper-stt
```

### 2. Create a virtual environment

```bash
python3.14 -m venv ~/.local/share/venvs/whisper-stt
source ~/.local/share/venvs/whisper-stt/bin/activate
```

### 3. Install Python dependencies

The tested Linux x86-64 / Python 3.14 / AMD ROCm 10 environment is recorded in `requirements-rocm-py314.txt`. It includes OpenAI Whisper, Qwen ASR, NeMo/ReazonSpeech, Kotoba's Transformers dependencies, FireRedVAD and the Gemini SDK. Install it using PyPI and the official PyTorch ROCm index:

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/rocm10.0 \
  -r requirements-rocm-py314.txt
python -m pip check
```

This snapshot pins versions but does not include hashes. It is specific to this platform and ROCm build; CPU, CUDA, other architectures or Python versions need an appropriate PyTorch build and a separately resolved dependency set. ROCm wheels install the matching ROCm SDK packages. Confirm that the host GPU and driver support the selected build.

The tested set uses NeMo 2.6.1 and `lightning==2.4.0`. Newer Lightning caused a NeMo import error in this configuration. Do not replace the separate NeMo dependencies with `nemo-toolkit[asr]==2.6.1` in this set: that extra requires a Transformers version incompatible with Qwen ASR. `pip check` alone does not test optional imports or model inference.

For CPU-only neural VAD, download its model separately:

```bash
huggingface-cli download FireRedTeam/FireRedVAD --local-dir ~/ai/models/fireredvad
```

### 4. Install system dependencies

On Arch Linux:

```bash
# Wayland
sudo pacman -S wl-clipboard rofi dotool

# X11 alternatives
sudo pacman -S xclip xdotool
```

Enable the dotool daemon when using Wayland:

```bash
systemctl --user enable --now dotool
```

If the package does not provide a user unit, create `~/.config/systemd/user/dotool.service`:

```ini
[Unit]
Description=Dotool daemon for input simulation

[Service]
ExecStart=/usr/bin/dotoold
Restart=on-failure

[Install]
WantedBy=default.target
```

### 5. Create the configuration

Create `~/.config/whisper-stt/config.ini` and adapt the device paths and thresholds:

```ini
[Model]
size = large-v3-turbo
language = auto
provider = whisper
model_path = /home/YOUR_USER/.cache/whisper

[LanguageProviders]
de = whisper
en = whisper
ja = reazon_nemo

[Whisper]
input_sample_rate = 16000

[Qwen]
model = Qwen/Qwen3-ASR-1.7B
input_sample_rate = 16000
fallback_provider = whisper

[ReazonNemo]
model = reazon-research/reazonspeech-nemo-v2
input_sample_rate = 16000
fallback_provider = whisper

[Kotoba]
model = kotoba-tech/kotoba-whisper-v2.1
input_sample_rate = 16000
fallback_provider = whisper

[Gemini]
model = gemini-3.5-transcribe
transcription_mode = verbatim
input_sample_rate = 16000
fallback_provider = whisper

[Audio]
sample_rate = 48000
channels = 1
audio_device = default
beep_sound = /usr/share/sounds/freedesktop/stereo/complete.oga
min_duration = 0.3
min_amplitude = 0.005

[Input]
mouse_device = /dev/input/by-id/YOUR_MOUSE-event-mouse
button_code = 275
grab_device = true
mode = neural_vad
vad_silence_duration = 1.5
vad_initial_silence_duration = 5.0
max_recording_duration = 60.0

[NeuralVAD]
model_path = ~/ai/models/fireredvad/Stream-VAD
input_sample_rate = 16000
speech_threshold = 0.5
smooth_window_size = 5
min_speech_frames = 8
min_silence_frames = 150
max_speech_frames = 12000

[System]
rocm_experimental = false
status_file = /tmp/whisper-recording
```

`language` accepts `auto`, `en`, `de`, or `ja`. `provider` is the legacy fallback when no `[LanguageProviders]` entry exists. Per-language values accept `whisper`, `qwen`, `reazon_nemo`, `kotoba`, or `gemini`. ReazonSpeech NeMo and Kotoba support Japanese only.

For example, use ReazonSpeech for Japanese and Whisper for German:

```ini
[Model]
language = ja

[LanguageProviders]
de = whisper
ja = reazon_nemo
```

Each provider receives the original recording. Its `input_sample_rate` setting controls provider-specific resampling. `fallback_provider` is configured independently in each provider section; leave it empty to disable fallback. Selecting a language or provider restarts the service and loads only the provider currently selected for that language.

The included `whisper-model-selector.sh` Waybar/rofi helper updates the entry
for the current language. With `language = ja`, it offers ReazonSpeech and
Kotoba in addition to Whisper, Qwen, and Gemini.

### 6. Optional Gemini credentials

Store the key outside the repository and restrict its permissions:

```bash
mkdir -p ~/.config/whisper-stt
printf 'GEMINI_API_KEY=%s\n' 'YOUR_API_KEY' > ~/.config/whisper-stt/environment
chmod 600 ~/.config/whisper-stt/environment
```

Do not commit this file.

### 7. Install the systemd user service

Copy the included service and edit `ExecStart` and `WorkingDirectory` to match your clone and virtual-environment locations:

```bash
mkdir -p ~/.config/systemd/user
cp systemd/whisper-stt.service ~/.config/systemd/user/
mkdir -p ~/scripts/whisper
cp scripts/whisper-model-*.sh ~/scripts/whisper/
chmod +x ~/scripts/whisper/whisper-model-*.sh
```

When using Gemini, add this line to the service's `[Service]` section:

```ini
EnvironmentFile=%h/.config/whisper-stt/environment
```

For example, the tested installation uses `~/coding/python/venv/whisper-stt-py314/bin/python` and `~/coding/git/whisper-stt` as its working directory. Keep an existing environment until the new one is verified. If migration fails, restore the previous `ExecStart`, run `systemctl --user daemon-reload`, and restart the service.

Then enable the service:

```bash
systemctl --user daemon-reload
systemctl --user enable --now whisper-stt
```

## Usage

### Push-to-talk

1. Focus a text field.
2. Hold the configured mouse button.
3. Speak.
4. Release the button; the transcript is copied and pasted.

### RMS-VAD and neural-VAD modes

1. Focus a text field.
2. Press the configured button once.
3. Speak.
4. Pause until the configured silence timeout, or press the button again to stop immediately.
5. The transcript is copied and pasted.

For `neural_vad`, the journal also records FireRedVAD speech-start and speech-end events plus the stop reason.

Configuration changes are read at service startup, so restart after changing language, provider, model, or input mode:

```bash
systemctl --user restart whisper-stt
```

## Logging and troubleshooting

The service sends Python output and errors to the systemd journal. Follow it live with:

```bash
journalctl --user -u whisper-stt -f
```

Successful transcriptions include the selected provider, language, audio duration, and latency:

```text
Transcription complete: provider=whisper, language=de, audio=4.71s, latency=0.36s
Transcription complete: provider=reazon_nemo, language=ja, audio=4.50s, latency=0.98s
```

Gemini currently also logs temporary timing details for WAV creation, upload, API processing, and asynchronous remote-file cleanup. Cloud latency depends on network and API response times.

If a provider fails and its `fallback_provider` is configured, the error is logged and the same recording is passed to that provider. For example, `fallback_provider = whisper` uses local Whisper as the fallback for Qwen or Gemini.

## Performance

Example local latency on an AMD Radeon 7900 XTX with ROCm:

- Qwen3-ASR-1.7B: approximately 0.25 seconds after warm-up for a short clip
- Whisper large-v3-turbo: approximately 0.95 seconds in the previous setup

These are environment-specific measurements. Gemini is a cloud provider and generally has higher latency due to upload and remote processing. Model loading happens once when the selected provider starts.

## Known issues

- Some mouse buttons trigger browser navigation; browser configuration or an extension may be needed.
- Some applications may lose focus during recording and require refocusing before paste.
- Input-device paths under `/dev/input/by-id/` vary by system.
- The included systemd service contains example paths that must be adapted to the local installation.

## License and usage

This code is provided as-is for anyone to use, fork, or modify. Issues and pull requests are welcome, but this remains a personal project rather than a supported product.

## Development

This project was developed using [SolveIt](https://github.com/openai/whisper)

## Credits

Built with:

- [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)
- [ReazonSpeech](https://github.com/reazon-research/ReazonSpeech)
- [Kotoba Whisper](https://github.com/kotoba-tech/kotoba-whisper)
- [OpenAI Whisper](https://github.com/openai/whisper)
- [Google Gen AI SDK](https://github.com/googleapis/python-genai)
- AMD ROCm
- `sounddevice`, SciPy, evdev, wl-clipboard, dotool, xclip, and xdotool
