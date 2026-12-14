import configparser
import math
import queue
import os
import signal
import subprocess
import tempfile
import threading
import time

import numpy as np
import sounddevice as sd
import whisper
from evdev import InputDevice, ecodes, UInput
from scipy import signal as scipy_signal
from scipy.io import wavfile

# Read configuration
config = configparser.ConfigParser()
config_path = os.path.expanduser('~/.config/whisper-stt/config.ini')
config.read(config_path)

MODEL_SIZE = config.get('Model', 'size', fallback='large')
LANGUAGE = config.get('Model', 'language', fallback='auto'); LANGUAGE = None if LANGUAGE == 'auto' else LANGUAGE
CONFIGURED_PROVIDER = config.get('Model', 'provider', fallback='qwen').strip().lower()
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
LANGUAGE_VAD_SILENCE_DURATION = config.getfloat(
    'Input',
    f'vad_silence_duration_{LANGUAGE or "auto"}',
    fallback=None,
)
VAD_SILENCE_DURATION = (
    LANGUAGE_VAD_SILENCE_DURATION
    if LANGUAGE_VAD_SILENCE_DURATION is not None
    else config.getfloat('Input', 'vad_silence_duration', fallback=1.5)
)
VAD_INITIAL_SILENCE_DURATION = config.getfloat('Input', 'vad_initial_silence_duration', fallback=5.0)
MAX_RECORDING_DURATION = config.getfloat('Input', 'max_recording_duration', fallback=60.0)
NEURAL_VAD_MODEL_PATH = os.path.expanduser(config.get('NeuralVAD', 'model_path', fallback='~/ai/models/fireredvad/Stream-VAD'))
NEURAL_VAD_SAMPLE_RATE = config.getint('NeuralVAD', 'input_sample_rate', fallback=16000)
NEURAL_VAD_THRESHOLD = config.getfloat(
    'NeuralVAD',
    f'speech_threshold_{LANGUAGE or "auto"}',
    fallback=config.getfloat('NeuralVAD', 'speech_threshold', fallback=0.5),
)
NEURAL_VAD_SMOOTH_WINDOW_SIZE = config.getint('NeuralVAD', 'smooth_window_size', fallback=5)
NEURAL_VAD_MIN_SPEECH_FRAMES = config.getint('NeuralVAD', 'min_speech_frames', fallback=8)
NEURAL_VAD_MIN_SILENCE_FRAMES = math.ceil(VAD_SILENCE_DURATION * 100)
if LANGUAGE_VAD_SILENCE_DURATION is None:
    NEURAL_VAD_MIN_SILENCE_FRAMES = config.getint(
        'NeuralVAD',
        'min_silence_frames',
        fallback=NEURAL_VAD_MIN_SILENCE_FRAMES,
    )
NEURAL_VAD_MAX_SPEECH_FRAMES = config.getint(
    'NeuralVAD',
    'max_speech_frames',
    fallback=12000,
)
GEMINI_MODEL = config.get('Gemini', 'model', fallback='gemini-3.5-transcribe')
GEMINI_MODE = config.get('Gemini', 'transcription_mode', fallback='verbatim').lower()
QWEN_MODEL = config.get('Qwen', 'model', fallback='Qwen/Qwen3-ASR-1.7B')
REAZON_NEMO_MODEL = config.get(
    'ReazonNemo',
    'model',
    fallback='reazon-research/reazonspeech-nemo-v2',
)
KOTOBA_MODEL = config.get(
    'Kotoba',
    'model',
    fallback='kotoba-tech/kotoba-whisper-v2.1',
)

VAD_MODE = (MODE == 'vad')
NEURAL_VAD_MODE = (MODE == 'neural_vad')
AUTO_STOP_MODE = VAD_MODE or NEURAL_VAD_MODE
if MODE not in ('push_to_talk', 'vad', 'neural_vad'):
    raise ValueError(f'Unsupported input mode: {MODE}')
SESSION_TYPE = os.environ.get('XDG_SESSION_TYPE', 'wayland')
GEMINI_LANGUAGE_CODES = {'de': 'de-DE', 'en': 'en-US', 'ja': 'ja-JP'}
QWEN_LANGUAGE_NAMES = {'de': 'German', 'en': 'English', 'ja': 'Japanese'}

if ROCM_EXPERIMENTAL:
    os.environ['TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL'] = '1'


class TranscriptionProvider:
    fallback_provider = None
    config_section = None

    def prepare(self):
        pass

    def prepare_audio(self, audio_array):
        target_rate = config.getint(
            self.config_section,
            'input_sample_rate',
            fallback=SAMPLE_RATE,
        )
        audio_array = np.asarray(audio_array, dtype=np.float32)
        if target_rate != SAMPLE_RATE:
            audio_array = scipy_signal.resample(
                audio_array,
                int(len(audio_array) * target_rate / SAMPLE_RATE),
            ).astype(np.float32)
        return audio_array, target_rate


class LocalModelProvider(TranscriptionProvider):
    model = None
    model_name = ''

    def get_model(self):
        if self.model is None:
            print(f'Loading {self.model_name} model...')
            started = time.monotonic()
            self.model = self.load_model()
            print(f'{self.model_name} model ready: {time.monotonic() - started:.2f}s')
        return self.model

    def prepare(self):
        self.get_model()


class WhisperProvider(LocalModelProvider):
    model_name = 'Whisper'
    config_section = 'Whisper'

    def load_model(self):
        return whisper.load_model(MODEL_SIZE, download_root=MODEL_PATH)

    def transcribe(self, audio_array, language_param):
        audio_array, _ = self.prepare_audio(audio_array)
        result = self.get_model().transcribe(
            audio_array,
            language=language_param,
            fp16=False,
        )
        return result['text'].strip()


class QwenProvider(LocalModelProvider):
    model_name = 'Qwen ASR'
    config_section = 'Qwen'

    def load_model(self):
        import torch
        from qwen_asr import Qwen3ASRModel

        return Qwen3ASRModel.from_pretrained(
            QWEN_MODEL,
            dtype=torch.bfloat16,
            device_map='cuda:0',
        )

    def transcribe(self, audio_array, language_param):
        audio_array, sample_rate = self.prepare_audio(audio_array)
        language = QWEN_LANGUAGE_NAMES.get(language_param)
        result = self.get_model().transcribe(
            audio=(audio_array, sample_rate),
            language=language,
        )[0]
        return result.text.strip()


class ReazonNemoProvider(LocalModelProvider):
    """Japanese FastConformer-RNNT model released by ReazonSpeech."""

    model_name = 'ReazonSpeech NeMo'
    config_section = 'ReazonNemo'

    def load_model(self):
        import torch
        from nemo.collections.asr.models import EncDecRNNTBPEModel

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if os.path.isfile(REAZON_NEMO_MODEL):
            return EncDecRNNTBPEModel.restore_from(
                REAZON_NEMO_MODEL,
                map_location=device,
            ).eval()
        return EncDecRNNTBPEModel.from_pretrained(
            REAZON_NEMO_MODEL,
            map_location=device,
        ).eval()

    def transcribe(self, audio_array, language_param):
        if language_param not in (None, 'ja'):
            raise ValueError('ReazonSpeech NeMo supports Japanese only')
        audio_array, _ = self.prepare_audio(audio_array)
        import torch

        waveform = torch.from_numpy(audio_array)
        result = self.get_model().transcribe(
            [waveform],
            batch_size=1,
            return_hypotheses=True,
            verbose=False,
        )[0]
        return result.text.strip()


class KotobaProvider(LocalModelProvider):
    """Japanese-distilled Whisper model from Kotoba Technologies."""

    model_name = 'Kotoba Whisper'
    config_section = 'Kotoba'

    def load_model(self):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.processor = AutoProcessor.from_pretrained(KOTOBA_MODEL)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            KOTOBA_MODEL,
            torch_dtype=dtype,
        ).to(device)
        return model.eval()

    def transcribe(self, audio_array, language_param):
        if language_param not in (None, 'ja'):
            raise ValueError('Kotoba Whisper supports Japanese only')
        audio_array, sample_rate = self.prepare_audio(audio_array)
        import torch

        model = self.get_model()
        device = next(model.parameters()).device
        inputs = self.processor(
            audio_array,
            sampling_rate=sample_rate,
            return_tensors='pt',
        )
        features = inputs.input_features.to(device=device, dtype=model.dtype)
        with torch.inference_mode():
            tokens = model.generate(features, language='japanese', task='transcribe')
        return self.processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()


class GeminiProvider(TranscriptionProvider):
    config_section = 'Gemini'

    def __init__(self):
        self.client = None

    def get_client(self):
        if self.client is None:
            print('Initializing Gemini client...')
            started = time.monotonic()
            from google import genai

            self.client = genai.Client()
            print(f'Gemini client ready: {time.monotonic() - started:.2f}s')
        return self.client

    def prepare(self):
        self.get_client()

    def delete_upload(self, file_name):
        started = time.monotonic()
        try:
            self.get_client().files.delete(name=file_name)
            print(f'Gemini cleanup complete: {time.monotonic() - started:.2f}s')
        except Exception as error:
            print(f'Warning: could not delete Gemini upload: {error}')

    def transcribe(self, audio_array, language_param):
        audio_array, sample_rate = self.prepare_audio(audio_array)
        client = self.get_client()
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
            wavfile.write(temp_path, sample_rate, audio_array)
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
                    target=self.delete_upload,
                    args=(uploaded_file.name,),
                    daemon=True,
                ).start()
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)


class NeuralVAD:
    """CPU-only FireRed streaming VAD for a separately configured input mode."""

    frame_samples = 400  # FireRedVAD: 25 ms window at 16 kHz
    frame_shift_samples = 160  # FireRedVAD: 10 ms frame shift

    def __init__(self):
        if NEURAL_VAD_SAMPLE_RATE != 16000:
            raise ValueError('FireRedVAD requires NeuralVAD.input_sample_rate = 16000')
        from fireredvad import FireRedStreamVad, FireRedStreamVadConfig

        config = FireRedStreamVadConfig(
            use_gpu=False,
            smooth_window_size=NEURAL_VAD_SMOOTH_WINDOW_SIZE,
            speech_threshold=NEURAL_VAD_THRESHOLD,
            min_speech_frame=NEURAL_VAD_MIN_SPEECH_FRAMES,
            max_speech_frame=NEURAL_VAD_MAX_SPEECH_FRAMES,
            min_silence_frame=NEURAL_VAD_MIN_SILENCE_FRAMES,
        )
        print(f'Loading FireRedVAD on CPU from {NEURAL_VAD_MODEL_PATH}...')
        started = time.monotonic()
        self.model = FireRedStreamVad.from_pretrained(NEURAL_VAD_MODEL_PATH, config)
        self.pending = np.empty(0, dtype=np.int16)
        print(
            f'FireRedVAD ready: {time.monotonic() - started:.2f}s '
            f'(silence timeout={config.min_silence_frame / 100:g}s, '
            f'speech threshold={config.speech_threshold:g})'
        )

    def reset(self):
        self.model.reset()
        self.pending = np.empty(0, dtype=np.int16)

    def process(self, audio_chunk):
        audio_chunk = np.asarray(audio_chunk, dtype=np.float32).reshape(-1)
        if SAMPLE_RATE != NEURAL_VAD_SAMPLE_RATE:
            divisor = math.gcd(SAMPLE_RATE, NEURAL_VAD_SAMPLE_RATE)
            audio_chunk = scipy_signal.resample_poly(
                audio_chunk,
                NEURAL_VAD_SAMPLE_RATE // divisor,
                SAMPLE_RATE // divisor,
            ).astype(np.float32)
        audio_chunk = np.clip(audio_chunk, -1.0, 1.0)
        audio_chunk = (audio_chunk * 32767.0).astype(np.int16)
        self.pending = np.concatenate((self.pending, audio_chunk))
        results = []
        while len(self.pending) >= self.frame_samples:
            frame = self.pending[:self.frame_samples]
            results.append(self.model.detect_frame(frame))
            self.pending = self.pending[self.frame_shift_samples:]
        return results


PROVIDERS = {
    'whisper': WhisperProvider(),
    'qwen': QwenProvider(),
    'reazon_nemo': ReazonNemoProvider(),
    'kotoba': KotobaProvider(),
    'gemini': GeminiProvider(),
}
for provider_name, provider in PROVIDERS.items():
    fallback_name = config.get(
        provider.config_section,
        'fallback_provider',
        fallback='',
    ).strip().lower() or None
    if fallback_name == provider_name:
        raise ValueError(f'{provider_name} cannot fall back to itself')
    if fallback_name is not None and fallback_name not in PROVIDERS:
        raise ValueError(f'Unknown fallback provider: {fallback_name}')
    provider.fallback_provider = fallback_name


def provider_for_language(language_param):
    """Return the configured provider for a language, with a legacy default."""
    language_key = language_param or 'auto'
    provider_name = config.get(
        'LanguageProviders',
        language_key,
        fallback=CONFIGURED_PROVIDER,
    ).strip().lower()
    if provider_name not in PROVIDERS:
        raise ValueError(
            f'Unsupported transcription provider for {language_key}: {provider_name}'
        )
    return provider_name


SELECTED_PROVIDER = provider_for_language(LANGUAGE)
PROVIDERS[SELECTED_PROVIDER].prepare()

if NEURAL_VAD_MODE:
    neural_vad = NeuralVAD()
print(f'Ready! Language: {LANGUAGE}, Provider: {SELECTED_PROVIDER}, Mode: {MODE}')

device = None
ui = None
if MOUSE_DEVICE and os.path.exists(MOUSE_DEVICE):
    try:
        device = InputDevice(MOUSE_DEVICE)
        if GRAB_DEVICE:
            ui = UInput.from_device(device)
            device.grab()
    except OSError as error:
        print(f'Mouse input unavailable ({MOUSE_DEVICE}): {error}')
else:
    print(f'Mouse input unavailable ({MOUSE_DEVICE}); waiting for signal trigger')

recording = False
audio_data = []
last_audio_time = 0.0
speech_detected = False
stream = None
neural_vad_queue = None
neural_vad_stop_event = None
recording_lock = threading.Lock()


def audio_callback(indata, frames, time_info, status):
    global last_audio_time, speech_detected
    if status:
        print(status)
    if not recording:
        return
    audio_data.append(indata.copy())
    if VAD_MODE:
        rms = np.sqrt(np.mean(indata**2))
        if rms > MIN_AMPLITUDE:
            last_audio_time = time.monotonic()
            speech_detected = True
    elif NEURAL_VAD_MODE:
        neural_vad_queue.put(indata[:, 0].copy())


def neural_vad_worker(vad, audio_queue, stop_event):
    global last_audio_time, speech_detected
    while recording:
        try:
            audio_chunk = audio_queue.get(timeout=0.1)
        except queue.Empty:
            continue
        for result in vad.process(audio_chunk):
            if result.is_speech_start:
                speech_detected = True
                last_audio_time = time.monotonic()
                print(
                    f'Neural VAD: speech start '
                    f'(probability={result.smoothed_prob:.2f})'
                )
            if result.is_speech_end:
                print(
                    f'Neural VAD: speech end '
                    f'(probability={result.smoothed_prob:.2f})'
                )
                stop_event.set()
                return

def find_audio_device(name_pattern):
    devices = sd.query_devices()
    for i, dev in enumerate(devices):
        if name_pattern.lower() in dev['name'].lower() and dev['max_input_channels'] > 0:
            return i
    return None

def stop_and_transcribe(reason='manual'):
    global recording, stream
    with recording_lock:
        if not recording:
            return
        recording = False
        current_stream, stream = stream, None
    if current_stream is not None:
        current_stream.stop()
        current_stream.close()
    if os.path.exists(STATUS_FILE):
        os.remove(STATUS_FILE)
    audio_array = np.concatenate(audio_data, axis=0).flatten()
    print(f'Recording stopped: reason={reason}, audio={len(audio_array) / SAMPLE_RATE:.2f}s')
    threading.Thread(target=transcribe, args=(audio_array, LANGUAGE), daemon=True).start()


def vad_monitor():
    start = time.monotonic()
    while recording:
        time.sleep(0.1)
        since_start = time.monotonic() - start
        if MAX_RECORDING_DURATION > 0 and since_start >= MAX_RECORDING_DURATION:
            stop_and_transcribe('maximum-duration')
            return
        if NEURAL_VAD_MODE:
            if neural_vad_stop_event.is_set():
                stop_and_transcribe('neural-vad-silence')
                return
            if not speech_detected and since_start >= VAD_INITIAL_SILENCE_DURATION:
                stop_and_transcribe('neural-vad-initial-timeout')
                return
        else:
            since_last = time.monotonic() - last_audio_time
            timeout = VAD_SILENCE_DURATION if speech_detected else VAD_INITIAL_SILENCE_DURATION
            if since_start > timeout and since_last >= timeout:
                stop_and_transcribe('rms-vad-timeout')
                return

def start_recording():
    global audio_data, last_audio_time, speech_detected, stream, recording
    global neural_vad_queue, neural_vad_stop_event
    with recording_lock:
        if recording:
            return
        audio_data = []
        last_audio_time = time.monotonic()
        speech_detected = False
        if NEURAL_VAD_MODE:
            neural_vad.reset()
            neural_vad_queue = queue.Queue()
            neural_vad_stop_event = threading.Event()
        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            callback=audio_callback,
            device=find_audio_device(AUDIO_DEVICE),
        )
        recording = True
        stream.start()
        open(STATUS_FILE, 'w').close()
    print('Recording started')
    if NEURAL_VAD_MODE:
        threading.Thread(
            target=neural_vad_worker,
            args=(neural_vad, neural_vad_queue, neural_vad_stop_event),
            daemon=True,
        ).start()
    if AUTO_STOP_MODE:
        threading.Thread(target=vad_monitor, daemon=True).start()


def toggle_recording(reason='manual'):
    if recording:
        stop_and_transcribe(reason)
    else:
        start_recording()


def handle_recording_signal(signum, frame):
    print('Recording toggle requested by SIGUSR1')
    toggle_recording('manual-signal')


def transcribe_audio(audio_array, language_param):
    provider_name = provider_for_language(language_param)
    provider = PROVIDERS[provider_name]
    started = time.monotonic()
    try:
        text = provider.transcribe(audio_array, language_param)
    except Exception as error:
        fallback_name = provider.fallback_provider
        if fallback_name is None:
            raise
        print(f'{provider_name.capitalize()} transcription failed, falling back to {fallback_name.capitalize()}: {error}')
        provider_name = f'{fallback_name}-fallback'
        text = PROVIDERS[fallback_name].transcribe(audio_array, language_param)
    elapsed = time.monotonic() - started
    duration = len(audio_array) / SAMPLE_RATE
    print(f'Transcription complete: provider={provider_name}, language={language_param or "auto"}, audio={duration:.2f}s, latency={elapsed:.2f}s')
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
        text = transcribe_audio(audio_array, language_param)
        subprocess.run(['paplay', '--volume=32768', BEEP_SOUND])
        paste_text(text)
    except Exception as error:
        print(f'Transcription failed: {error}')
        subprocess.run(['notify-send', 'Speech to Text', f'Transcription failed: {error}'])

subprocess.run(['paplay', '--volume=32768', BEEP_SOUND])

signal.signal(signal.SIGUSR1, handle_recording_signal)


def handle_mouse_event(event):
    if event.type == ecodes.EV_KEY and event.code == BUTTON_CODE:
        if event.value == 1:
            toggle_recording('manual-button')
        elif event.value == 0 and recording:
            if not AUTO_STOP_MODE:
                stop_and_transcribe('push-to-talk-release')
    elif ui is not None:
        ui.write_event(event)
        ui.syn()


if device is None:
    while True:
        signal.pause()
else:
    for event in device.read_loop():
        handle_mouse_event(event)
