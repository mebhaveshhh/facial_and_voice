import pyaudio
import wave
import librosa
import numpy as np
import os
import pickle

# --- Constants ---
DATA_DIR = 'data'
VOICES_DIR = os.path.join(DATA_DIR, 'voices')
VOICE_MODELS_FILE = os.path.join(DATA_DIR, 'voice_models.pkl')

# Audio recording parameters
FORMAT = pyaudio.paInt16
CHANNELS = 1
SAMPLING_RATE = 22050 # Sample rate for Librosa
CHUNK = 1024
RECORD_SECONDS = 5
VOICE_THRESHOLD = 15 # Euclidean distance threshold. Needs tuning!

def setup_directories():
    """Creates necessary directories if they don't exist."""
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(VOICES_DIR, exist_ok=True)

def record_audio(duration=RECORD_SECONDS, rate=SAMPLING_RATE):
    """Records audio from the microphone."""
    try:
        p = pyaudio.PyAudio()
        stream = p.open(format=FORMAT,
                        channels=CHANNELS,
                        rate=rate,
                        input=True,
                        frames_per_buffer=CHUNK)
        
        print(f"* Recording voice for {duration} seconds...")
        frames = []
        for _ in range(0, int(rate / CHUNK * duration)):
            data = stream.read(CHUNK)
            frames.append(data)
            
        print("* Finished recording.")
        
        # Stop and close the stream
        stream.stop_stream()
        stream.close()
        p.terminate()
        
        return b''.join(frames)
        
    except Exception as e:
        print(f"Error during audio recording: {e}")
        print("Please ensure you have a microphone connected and PyAudio is installed correctly.")
        return None

def save_wav(name, audio_data):
    """Saves raw audio data as a WAV file."""
    person_dir = os.path.join(VOICES_DIR, name)
    os.makedirs(person_dir, exist_ok=True)
    
    # Find the next available file number
    count = 1
    while os.path.exists(os.path.join(person_dir, f'voice{count}.wav')):
        count += 1
        
    filepath = os.path.join(person_dir, f'voice{count}.wav')
    
    try:
        wf = wave.open(filepath, 'wb')
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(pyaudio.PyAudio().get_sample_size(FORMAT))
        wf.setframerate(SAMPLING_RATE)
        wf.writeframes(audio_data)
        wf.close()
        print(f"Saved new voice sample to {filepath}")
        return filepath
    except Exception as e:
        print(f"Error saving WAV file: {e}")
        return None

def extract_mfcc(audio_file_path):
    """Extracts Mean MFCCs from an audio file."""
    try:
        y, sr = librosa.load(audio_file_path, sr=SAMPLING_RATE)
        # Use more MFCCs for better distinction
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mfccs_mean = np.mean(mfccs.T, axis=0)
        return mfccs_mean
    except Exception as e:
        print(f"Error extracting MFCC from {audio_file_path}: {e}")
        return None

def load_known_voices(force_rescan=False):
    """
    Loads known voice models (mean MFCCs) from the pickle file.
    If the file doesn't exist or rescan is forced, it scans the VOICES_DIR.
    """
    if not os.path.exists(VOICE_MODELS_FILE) or force_rescan:
        print("No voice models file found or rescan forced. Scanning voice directories...")
        known_models = {}

        for name in os.listdir(VOICES_DIR):
            person_dir = os.path.join(VOICES_DIR, name)
            if not os.path.isdir(person_dir):
                continue
                
            mfccs_list = []
            for a_file in os.listdir(person_dir):
                if a_file.lower().endswith('.wav'):
                    filepath = os.path.join(person_dir, a_file)
                    mfcc = extract_mfcc(filepath)
                    if mfcc is not None:
                        mfccs_list.append(mfcc)
            
            if mfccs_list:
                # Average all MFCCs for this person to create a single "model"
                known_models[name] = np.mean(mfccs_list, axis=0)
                print(f"  > Created voice model for {name}")

        # Save the new models to the pickle file
        with open(VOICE_MODELS_FILE, 'wb') as f:
            pickle.dump(known_models, f)
        print(f"Saved new voice models to {VOICE_MODELS_FILE}")
        
    else:
        # Load existing models
        print(f"Loading known voice models from {VOICE_MODELS_FILE}...")
        with open(VOICE_MODELS_FILE, 'rb') as f:
            known_models = pickle.load(f)
        print(f"Loaded {len(known_models)} known voice models.")

    return known_models

def update_known_models(name, voice_path):
    """
    Forces a rescan and reload of voice models.
    This is simpler than trying to update the average MFCC incrementally.
    """
    print("Voice data added. Forcing a rescan of all voice models.")
    # By removing the file, the next call to load_known_voices will rescan all dirs
    if os.path.exists(VOICE_MODELS_FILE):
        os.remove(VOICE_MODELS_FILE)
    
    return load_known_voices(force_rescan=True)

def recognize_voice(audio_data, known_models):
    """
    Recognizes a person from a raw audio data snippet.
    Returns the name of the recognized person or None.
    """
    if not known_models:
        return None # No models to compare against

    try:
        # Convert raw bytes to numpy array
        audio_np = np.frombuffer(audio_data, dtype=np.int16)
        # Normalize to float for librosa
        audio_np = audio_np.astype(np.float32) / 32768.0
        
        # Extract MFCCs from the new audio
        mfccs = librosa.feature.mfcc(y=audio_np, sr=SAMPLING_RATE, n_mfcc=40)
        current_mfcc_mean = np.mean(mfccs.T, axis=0)
        
        min_dist = np.inf
        recognized_name = None
        
        # Compare against all known models
        for name, model_mfcc in known_models.items():
            # Calculate Euclidean distance
            dist = np.linalg.norm(current_mfcc_mean - model_mfcc)
            
            if dist < min_dist:
                min_dist = dist
                recognized_name = name
                
        # Check against the threshold
        if recognized_name and min_dist < VOICE_THRESHOLD:
            print(f"Voice match: {recognized_name} (Distance: {min_dist:.2f})")
            return recognized_name
        else:
            if recognized_name:
                print(f"Voice closest to {recognized_name}, but distance ({min_dist:.2f}) exceeds threshold ({VOICE_THRESHOLD}).")
            else:
                print("No voice match found.")
            return None

    except Exception as e:
        print(f"Error during voice recognition: {e}")
        return None


def transcribe_audio_bytes(audio_data, sample_rate=SAMPLING_RATE, sample_width=2):
    """Attempt to transcribe raw audio bytes to text using SpeechRecognition.

    Prefers pocketsphinx (offline) if installed. Returns the transcribed
    text or None on failure.
    """
    try:
        import speech_recognition as sr
    except Exception:
        print("SpeechRecognition library not available. Cannot transcribe audio.")
        return None

    try:
        recognizer = sr.Recognizer()
        audio = sr.AudioData(audio_data, sample_rate, sample_width)

        # Try offline pocketsphinx first (if installed)
        try:
            text = recognizer.recognize_sphinx(audio)
            print(f"[STT] pocketsphinx transcription: {text}")
            return text
        except Exception:
            # Fallback to Google's API if pocketsphinx not available and online is acceptable
            try:
                text = recognizer.recognize_google(audio)
                print(f"[STT] google transcription: {text}")
                return text
            except Exception as e:
                print(f"STT failed: {e}")
                return None

    except Exception as e:
        print(f"Error during transcription: {e}")
        return None


def prompt_for_name_via_voice(duration=3):
    """Record a short audio clip and attempt to transcribe it as a name.

    Returns a cleaned name string or None.
    """
    print(f"Please say your name now (recording {duration} seconds)...")
    audio_data = record_audio(duration=duration)
    if not audio_data:
        print("Could not record audio for name capture.")
        return None

    text = transcribe_audio_bytes(audio_data)
    if not text:
        return None

    # Basic cleaning: take first chunk before punctuation
    name = text.strip()
    # Some STT returns multiple words; take reasonable chunk
    # Remove common filler
    name = name.replace('my name is', '').replace("i'm", '').strip()
    # Capitalize words
    name = ' '.join(w.capitalize() for w in name.split())
    return name
