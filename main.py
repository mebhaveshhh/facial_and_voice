import cv2
import pyttsx3
import os
import time
import face_module
import voice_module

# --- Global State ---
known_faces = {"names": [], "encodings": []}
known_voices = {}
recently_greeted = {}
GREETING_COOLDOWN = 60
# Keep last recognition to stabilize overlays (name/box) across intermittent detections
last_recognition = {"name": None, "box": None, "time": 0.0}

# --- Helper Functions ---

def setup():
    """Initial setup to create directories and load models."""
    global known_faces, known_voices
    print("=" * 50)
    print("FACIAL AND VOICE RECOGNITION SYSTEM")
    print("=" * 50)
    
    print("\n[1/3] Initializing directories...")
    face_module.setup_directories()
    voice_module.setup_directories()
    
    print("\n[2/3] Loading face recognition models...")
    known_faces = face_module.load_known_faces()
    
    print("\n[3/3] Loading voice recognition models...")
    known_voices = voice_module.load_known_voices()
    
    print("\n" + "=" * 50)
    print("SYSTEM READY")
    print("=" * 50)
    unique_faces = list(set(known_faces.get('names', [])))
    print(f"Known Faces ({len(unique_faces)}): {unique_faces}")
    print(f"Known Voices ({len(known_voices)}): {list(known_voices.keys())}")
    print("=" * 50 + "\n")

def initialize_tts():
    """Initializes the Text-to-Speech engine."""
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 150)
        return engine
    except Exception as e:
        print(f"Error initializing TTS engine: {e}. Speaking will be disabled.")
        return None

tts_engine = initialize_tts()

def speak(text):
    """Speaks the given text if the TTS engine is available."""
    if tts_engine:
        try:
            print(f"🔊 [SPEAKING]: {text}")
            tts_engine.say(text)
            tts_engine.runAndWait()
        except Exception as e:
            print(f"Error during speech: {e}")
    else:
        print(f"🔇 [TTS DISABLED]: {text}")

def register_new_person(frame):
    """Guides the user through registering a new face and voice."""
    global known_faces, known_voices
    
    print("\n" + "=" * 50)
    print("NEW PERSON REGISTRATION")
    print("=" * 50)
    
    speak("I don't recognize you. Please say your name after the beep. If you prefer, press Enter to type it instead.")

    # Try voice capture first, fall back to typed input
    name = None
    try:
        name = voice_module.prompt_for_name_via_voice(duration=4)
    except Exception as e:
        print(f"Voice name capture failed: {e}")
        name = None

    if not name:
        # Fallback to typed input
        name = input("\nCould not capture name by voice. Type name (or press Enter to skip): ").strip()
    
    if not name:
        print("Registration cancelled.")
        return

    # Validate name
    if not name or not name.replace(" ", "").isalnum():
        print("Invalid or empty name. Registration cancelled.")
        speak("Invalid name. Registration cancelled.")
        return

    # 1. Capture Face
    print(f"\n[STEP 1/2] Registering face for: {name}")
    speak(f"Thank you, {name}. Please look directly at the camera.")
    print("Position your face clearly in the frame...")
    time.sleep(2)
    
    # Verify face is visible before saving
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
    test_locations = face_module.face_recognition.face_locations(rgb_small)
    
    if not test_locations:
        print("❌ No face detected in frame! Please try again.")
        speak("I cannot see your face clearly. Please try again.")
        return
    
    print(f"✓ Face detected! Saving...")
    face_path = face_module.capture_new_face(name, frame)
    
    # Update the face encodings
    if face_module.update_known_faces(name, face_path):
        print(f"✓ Face for {name} registered successfully.")
        speak("Face registered.")
        known_faces = face_module.load_known_faces()
    else:
        print("❌ Could not register face.")
        speak("I had a problem registering your face.")
        return

    # 2. Capture Voice
    print(f"\n[STEP 2/2] Registering voice for: {name}")
    print(f"You will record for {voice_module.RECORD_SECONDS} seconds.")
    print("Speak clearly and naturally. Say something like:")
    print('  "Hello, my name is [name], and I am registering my voice."')
    
    speak(f"Now, I will record your voice for {voice_module.RECORD_SECONDS} seconds.")
    time.sleep(1)
    # Brief pause and automatic recording (no terminal input required)
    speak("Start speaking now.")
    time.sleep(0.5)
    audio_data = voice_module.record_audio()
    
    if audio_data:
        voice_path = voice_module.save_wav(name, audio_data)
        if voice_path:
            print("✓ Voice sample saved. Processing...")
            known_voices = voice_module.update_known_models(name, voice_path)
            print(f"✓ Voice for {name} registered successfully.")
            speak("Voice registered.")
        else:
            print("❌ Failed to save voice sample.")
            speak("I had a problem saving your voice.")
    else:
        print("❌ Failed to record audio.")
        speak("I had a problem recording your audio.")

    print("\n" + "=" * 50)
    print(f"✓ Registration complete for {name}!")
    print("=" * 50)
    speak(f"Welcome, {name}! I will remember you now.")
    recently_greeted[name] = time.time()

def process_frame(frame):
    """Main processing logic for each video frame."""
    
    # Resize frame for faster processing
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
    
    # --- Face Recognition ---
    face_name, face_box = face_module.recognize_face(rgb_small_frame, known_faces)

    # is_unknown depends on whether we got a name
    is_unknown = not bool(face_name)

    # Return the raw frame and recognition results; drawing/stabilization is handled in main_loop
    return frame, is_unknown, (face_box is not None), face_name, face_box

def main_loop():
    """Starts the main video loop for recognition."""
    global known_faces, known_voices
    
    video_capture = cv2.VideoCapture(0)
    if not video_capture.isOpened():
        print("❌ Error: Cannot open webcam.")
        speak("Error. Cannot open webcam.")
        return

    # Set camera resolution for better quality
    video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\n" + "=" * 50)
    print("VIDEO STREAM STARTED")
    print("=" * 50)
    print("Controls:")
    print("  [Q] - Quit")
    print("  [N] - Register new person (when Unknown face detected)")
    print("  [V] - Voice recognition test")
    print("  [R] - Rescan all faces and voices")
    print("=" * 50 + "\n")

    frame_count = 0
    process_every_n_frames = 2  # Process every Nth frame for performance

    while True:
        ret, frame = video_capture.read()
        if not ret:
            print("❌ Error: Failed to capture frame.")
            break
        
        frame_count += 1
        
        # Process frame for face recognition
        if frame_count % process_every_n_frames == 0:
            processed_frame, is_unknown, face_detected, face_name, face_box = process_frame(frame)
        else:
            processed_frame = frame
            is_unknown = False
            face_detected = False
            face_name = None
            face_box = None
        
        # Display instructions
        cv2.putText(processed_frame, "Q:Quit | N:Register | V:Voice | R:Rescan", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Stabilize recognition overlay: if we detected a face this frame, update last_recognition
        current_time = time.time()
        if face_name and face_box:
            last_recognition['name'] = face_name
            last_recognition['box'] = face_box
            last_recognition['time'] = current_time
            # Greeting handled here to ensure it happens once per detection (respecting cooldown)
            last_greeted = recently_greeted.get(face_name, 0)
            if (current_time - last_greeted) > GREETING_COOLDOWN:
                recently_greeted[face_name] = current_time
                speak(f"Hello, {face_name}!")

        # If no face detected this frame, but we have a recent recognition, keep showing it briefly
        show_name = None
        show_box = None
        if last_recognition['name'] and (current_time - last_recognition['time'] <= 2.0):
            show_name = last_recognition['name']
            show_box = last_recognition['box']

        # Draw stabilized overlay if available
        if show_box:
            top, right, bottom, left = [v * 4 for v in show_box]
            color = (0, 255, 0)
            cv2.rectangle(processed_frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(processed_frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(processed_frame, show_name, (left + 6, bottom - 6), font, 0.8, (255, 255, 255), 1)

        # Display system status
        status_text = f"Faces: {len(set(known_faces.get('names', [])))} | Voices: {len(known_voices)}"
        cv2.putText(processed_frame, status_text,
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # Display the resulting image
        cv2.imshow('Facial and Voice Recognition System', processed_frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        # --- Key Handlers ---
        
        if key == ord('q'):
            print("\n👋 Shutting down...")
            speak("Goodbye.")
            break
            
        elif key == ord('n'):
            # Show a still frame briefly, then attempt registration.
            # The registration function performs its own face-check, so
            # call it unconditionally to avoid missing the window when
            # frames are skipped for performance.
            cv2.imshow('Facial and Voice Recognition System', frame)
            cv2.waitKey(100)
            register_new_person(frame)
                
        elif key == ord('v'):
            print("\n" + "=" * 50)
            print("VOICE RECOGNITION TEST")
            print("=" * 50)
            speak("Please speak now.")
            audio_data = voice_module.record_audio()
            
            if audio_data:
                voice_name = voice_module.recognize_voice(audio_data, known_voices)
                if voice_name:
                    print(f"✓ Voice recognized as: {voice_name}")
                    speak(f"I recognize your voice as {voice_name}.")
                else:
                    print("❌ Voice not recognized.")
                    speak("I do not recognize that voice.")
            else:
                print("❌ Could not record audio.")
                speak("Sorry, I could not record any audio.")
            print("=" * 50 + "\n")
            
        elif key == ord('r'):
            print("\n🔄 Rescanning all models...")
            speak("Rescanning all data.")
            known_faces = face_module.load_known_faces(force_rescan=True)
            known_voices = voice_module.load_known_voices(force_rescan=True)
            print("✓ Rescan complete!")
            speak("Rescan complete.")

    # Release resources
    video_capture.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    try:
        setup()
        main_loop()
    except KeyboardInterrupt:
        print("\n\n👋 Interrupted by user. Shutting down...")
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()