# Speech-to-Text for Linux (Whisper + optional Gemini)

A system-wide speech-to-text tool for Linux. It records from a configurable microphone, transcribes the audio, copies the result to the clipboard, and pastes it into the active application.

Local OpenAI Whisper remains the default provider. Google Gemini Transcribe can optionally be selected globally or only for specific languages.

## Features

- **Local-first transcription** with OpenAI Whisper
- **Optional Gemini Transcribe provider** with automatic Whisper fallback
- **Per-language provider selection**, for example Whisper for German and Gemini for Japanese
- **Push-to-talk** or **VAD mode** (voice activity detection with automatic stop on silence)
- GPU-accelerated Whisper transcription (tested with AMD ROCm)
- Language selection: automatic detection, English, German, and Japanese
- Clipboard workflow with automatic paste
- Wayland and X11 support
- Configurable audio device, mouse button, model, and VAD thresholds
- Provider, audio-duration, and latency logging through the systemd journal

## Input modes

### Push-to-talk

Hold the configured button, speak, then release it to start transcription.

### VAD mode

Press the button once and speak. Recording stops automatically after the configured silence duration. Pressing the button a second time stops and transcribes immediately.

```ini
[Input]
mode = vad
vad_silence_duration = 1.5
vad_initial_silence_duration = 5.0
```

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
- Optional for Gemini: a Gemini API key and the `google-genai` package

The current setup is tested on Arch Linux, Wayland/niri, an AMD Radeon 7900 XTX, and ROCm.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/killertofu86/whisper-stt.git
cd whisper-stt
```

### 2. Create a virtual environment

```bash
python3.11 -m venv ~/.local/share/venvs/whisper-stt
source ~/.local/share/venvs/whisper-stt/bin/activate
```

### 3. Install Python dependencies

Install a PyTorch build appropriate for your CPU, CUDA, or ROCm environment first. Then install the base dependencies:

```bash
pip install openai-whisper sounddevice scipy evdev
```

For the optional Gemini provider:

```bash
pip install google-genai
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
model_path = /home/YOUR_USER/.cache/whisper

[Providers]
default = whisper
# Optional language-specific overrides:
# ja = gemini

[Gemini]
model = gemini-3.5-transcribe
transcription_mode = verbatim
fallback_to_whisper = true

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
mode = vad
vad_silence_duration = 1.5
vad_initial_silence_duration = 5.0

[System]
rocm_experimental = false
status_file = /tmp/whisper-recording
```

`language` accepts `auto`, `en`, `de`, or `ja`. Provider entries use the same names. Any language without an explicit override inherits `default`.

For example, this keeps Whisper as the global default and uses Gemini only for Japanese:

```ini
[Providers]
default = whisper
ja = gemini
```

Whisper is still loaded when Gemini is active because it is used as the configured fallback.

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
```

When using Gemini, add this line to the service's `[Service]` section:

```ini
EnvironmentFile=%h/.config/whisper-stt/environment
```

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

### VAD mode

1. Focus a text field.
2. Press the configured button once.
3. Speak.
4. Pause until the silence timeout, or press the button again to stop immediately.
5. The transcript is copied and pasted.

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
Transcription complete: provider=whisper, language=de, audio=4.71s, latency=0.73s
Transcription complete: provider=gemini, language=ja, audio=4.50s, latency=5.98s
```

Gemini currently also logs temporary timing details for WAV creation, upload, API processing, and asynchronous remote-file cleanup. Cloud latency depends on network and API response times.

If Gemini fails and `fallback_to_whisper = true`, the error is logged and the same recording is transcribed locally with Whisper.

## Performance

Example local Whisper latency on an AMD Radeon 7900 XTX with ROCm:

- Small: approximately 0.48 seconds
- Medium: approximately 0.77 seconds
- Large: approximately 0.95 seconds

These are environment-specific measurements. Gemini is a cloud provider and generally has higher latency due to upload and remote processing.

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

- [OpenAI Whisper](https://github.com/openai/whisper)
- [Google Gen AI SDK](https://github.com/googleapis/python-genai)
- AMD ROCm
- `sounddevice`, SciPy, evdev, wl-clipboard, dotool, xclip, and xdotool
