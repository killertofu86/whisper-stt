import configparser
import os
import subprocess
import tempfile
import threading
import time

import numpy as np
import sounddevice as sd
import whisper
from evdev import InputDevice, ecodes, UInput
from scipy import signal
from scipy.io import wavfile

# Read configuration
config = configparser.ConfigParser()
config_path = os.path.expanduser('~/.config/whisper-stt/config.ini')
config.read(config_path)

MODEL_SIZE = config.get('Model', 'size', fallback='large')
LANGUAGE = config.get('Model', 'language', fallback='auto'); LANGUAGE = None if LANGUAGE == 'auto' else LANGUAGE
MODEL_PATH = config.get('Model', 'model_path', fallback=os.path.expanduser('~/ai/models/whisper'))
SAMPLE_RATE = config.getint('Audio', 'sample_rate', fallback=16000)
CHANNELS = config.getint('Audio', 'channels', fallback=1)
AUDIO_DEVICE = config.get('Audio', 'audio_device', fallback='default')
BEEP_SOUND = config.get('Audio', 'beep_sound', fallback='/usr/share/sounds/freedesktop/stereo/complete.oga')
MOUSE_DEVICE = config.get('Input', 'mouse_device', fallback='/dev/input/event2')
BUTTON_CODE = config.getint('Input', 'button_code', fallback=275)
ROCM_EXPERIMENTAL = config.getboolean('System', 'rocm_experimental', fallback=True)
STATUS_FILE = config.get('System', 'status_file', fallback='/tmp/whisper-recording')
MIN_DURATION = config.getfloat('Audio', 'min_duration', fallback=0.3)
MIN_AMPLITUDE = config.getfloat('Audio', 'min_amplitude', fallback=0.01)
GRAB_DEVICE = config.getboolean('Input', 'grab_device', fallback=True)
MODE = config.get('Input', 'mode', fallback='push_to_talk')
VAD_SILENCE_DURATION = config.getfloat('Input', 'vad_silence_duration', fallback=1.5)
VAD_INITIAL_SILENCE_DURATION = config.getfloat('Input', 'vad_initial_silence_duration', fallback=5.0)
DEFAULT_PROVIDER = config.get('Providers', 'default', fallback='whisper').lower()
GEMINI_MODEL = config.get('Gemini', 'model', fallback='gemini-3.5-transcribe')
GEMINI_MODE = config.get('Gemini', 'transcription_mode', fallback='verbatim').lower()
FALLBACK_TO_WHISPER = config.getboolean('Gemini', 'fallback_to_whisper', fallback=True)

VAD_MODE = (MODE == 'vad')
SESSION_TYPE = os.environ.get('XDG_SESSION_TYPE', 'wayland')
GEMINI_LANGUAGE_CODES = {'de': 'de-DE', 'en': 'en-US', 'ja': 'ja-JP'}

if ROCM_EXPERIMENTAL:
    os.environ['TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL'] = '1'

configured_language = LANGUAGE or 'auto'
configured_provider = config.get('Providers', configured_language, fallback=DEFAULT_PROVIDER).lower()

gemini_client = None
if configured_provider == 'gemini':
    print('Initializing Gemini client...')
    gemini_started = time.monotonic()
    from google import genai
    gemini_client = genai.Client()
    print(f'Gemini client ready: {time.monotonic() - gemini_started:.2f}s')

print('Loading Whisper model...')
model = whisper.load_model(MODEL_SIZE, download_root=MODEL_PATH)
print(f'Ready! Model: {MODEL_SIZE}, Language: {LANGUAGE}, Provider: {configured_provider}, Mode: {MODE}')

device = InputDevice(MOUSE_DEVICE)
if GRAB_DEVICE:
    ui = UInput.from_device(device)
    device.grab()

recording = False
audio_data = []
last_audio_time = 0.0
speech_detected = False
stream = None

def audio_callback(indata, frames, time_info, status):
    global last_audio_time, speech_detected
    if status:
        print(status)
    audio_data.append(indata.copy())
    if VAD_MODE:
        rms = np.sqrt(np.mean(indata**2))
        if rms > MIN_AMPLITUDE:
            last_audio_time = time.time()
            speech_detected = True

def find_audio_device(name_pattern):
    devices = sd.query_devices()
    for i, dev in enumerate(devices):
        if name_pattern.lower() in dev['name'].lower() and dev['max_input_channels'] > 0:
            return i
    return None

def stop_and_transcribe():
    global recording, stream
    stream.stop()
    stream.close()
    if os.path.exists(STATUS_FILE):
        os.remove(STATUS_FILE)
    recording = False
    audio_array = np.concatenate(audio_data, axis=0).flatten()
    threading.Thread(target=transcribe, args=(audio_array, LANGUAGE)).start()

def vad_monitor():
    global speech_detected
    start = time.time()
    while recording:
        time.sleep(0.1)
        since_last = time.time() - last_audio_time
        since_start = time.time() - start
        timeout = VAD_SILENCE_DURATION if speech_detected else VAD_INITIAL_SILENCE_DURATION
        if since_start > timeout and since_last >= timeout:
            stop_and_transcribe()
            return

def provider_for(language_param):
    language_key = language_param or 'auto'
    provider = config.get('Providers', language_key, fallback=DEFAULT_PROVIDER).lower()
    if provider not in {'whisper', 'gemini'}:
        raise ValueError(f'Unsupported transcription provider: {provider}')
    return provider

def transcribe_whisper(audio_array, language_param):
    result = model.transcribe(audio_array, language=language_param, fp16=False)
    return result['text'].strip()

def get_gemini_client():
    global gemini_client
    if gemini_client is None:
        from google import genai
        gemini_client = genai.Client()
    return gemini_client

def delete_gemini_upload(client, file_name):
    started = time.monotonic()
    try:
        client.files.delete(name=file_name)
        print(f'Gemini cleanup complete: {time.monotonic() - started:.2f}s')
    except Exception as error:
        print(f'Warning: could not delete Gemini upload: {error}')

def transcribe_gemini(audio_array, language_param):
    client = get_gemini_client()
    total_started = time.monotonic()
    temp_path = None
    uploaded_file = None
    wav_elapsed = 0.0
    upload_elapsed = 0.0
    api_elapsed = 0.0
    try:
        wav_started = time.monotonic()
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
            temp_path = temp_file.name
        wavfile.write(temp_path, 16000, np.asarray(audio_array, dtype=np.float32))
        wav_elapsed = time.monotonic() - wav_started

        upload_started = time.monotonic()
        uploaded_file = client.files.upload(file=temp_path)
        upload_elapsed = time.monotonic() - upload_started

        transcription_config = {'language_codes': []}
        language_code = GEMINI_LANGUAGE_CODES.get(language_param)
        if language_code:
            transcription_config['language_codes'] = [language_code]
        if GEMINI_MODE == 'smart':
            transcription_config['mode'] = 'smart'
        elif GEMINI_MODE == 'verbatim':
            transcription_config['mode'] = {'type': 'verbatim'}
        else:
            raise ValueError(f'Unsupported Gemini transcription mode: {GEMINI_MODE}')

        api_started = time.monotonic()
        interaction = client.interactions.create(
            model=GEMINI_MODEL,
            input=[{
                'type': 'audio',
                'uri': uploaded_file.uri,
                'mime_type': uploaded_file.mime_type,
            }],
            generation_config={'transcription_config': transcription_config},
        )
        api_elapsed = time.monotonic() - api_started
        return interaction.output_text.strip()
    finally:
        total_elapsed = time.monotonic() - total_started
        print(
            f'Gemini timing: wav={wav_elapsed:.2f}s, upload={upload_elapsed:.2f}s, '
            f'api={api_elapsed:.2f}s, ready={total_elapsed:.2f}s'
        )
        if uploaded_file is not None:
            threading.Thread(
                target=delete_gemini_upload,
                args=(client, uploaded_file.name),
                daemon=True,
            ).start()
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

def transcribe_audio(audio_array, language_param):
    provider = provider_for(language_param)
    started = time.monotonic()
    try:
        if provider == 'gemini':
            text = transcribe_gemini(audio_array, language_param)
        else:
            text = transcribe_whisper(audio_array, language_param)
    except Exception as error:
        if provider != 'gemini' or not FALLBACK_TO_WHISPER:
            raise
        print(f'Gemini transcription failed, falling back to Whisper: {error}')
        provider = 'whisper-fallback'
        text = transcribe_whisper(audio_array, language_param)
    elapsed = time.monotonic() - started
    duration = len(audio_array) / 16000
    print(f'Transcription complete: provider={provider}, language={language_param or "auto"}, audio={duration:.2f}s, latency={elapsed:.2f}s')
    return text

def paste_text(text):
    if SESSION_TYPE == 'x11':
        subprocess.run(['xclip', '-selection', 'clipboard'], input=text, text=True)
        subprocess.run(['xdotool', 'key', 'ctrl+v'])
    else:
        subprocess.run(['wl-copy'], input=text, text=True)
        subprocess.run(['sh', '-c', 'echo "key ctrl+v" | dotool'])

def transcribe(audio_array, language_param):
    try:
        audio_array = signal.resample(audio_array, int(len(audio_array) * 16000 / SAMPLE_RATE))
        text = transcribe_audio(audio_array, language_param)
        subprocess.run(['paplay', '--volume=32768', BEEP_SOUND])
        paste_text(text)
    except Exception as error:
        print(f'Transcription failed: {error}')
        subprocess.run(['notify-send', 'Speech to Text', f'Transcription failed: {error}'])

subprocess.run(['paplay', '--volume=32768', BEEP_SOUND])

stream = None
for event in device.read_loop():
    if event.type == ecodes.EV_KEY and event.code == BUTTON_CODE:
        if event.value == 1:
            if recording:
                stop_and_transcribe()
            else:
                audio_data = []
                last_audio_time = time.time()
                speech_detected = False
                stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, callback=audio_callback, device=find_audio_device(AUDIO_DEVICE))
                stream.start()
                open(STATUS_FILE, 'w').close()
                recording = True
                if VAD_MODE:
                    threading.Thread(target=vad_monitor, daemon=True).start()
        elif event.value == 0 and recording:
            if not VAD_MODE:
                stop_and_transcribe()
    else:
        ui.write_event(event)
        ui.syn()
