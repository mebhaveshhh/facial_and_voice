import face_recognition
import cv2
import os
import pickle
import numpy as np

# --- Constants ---
DATA_DIR = 'data'
FACES_DIR = os.path.join(DATA_DIR, 'faces')
ENCODINGS_FILE = os.path.join(DATA_DIR, 'face_encodings.pkl')
FACE_TOLERANCE = 0.6  # Lower is stricter. 0.6 is a typical good default.

def setup_directories():
    """Creates necessary directories if they don't exist."""
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(FACES_DIR, exist_ok=True)

def load_known_faces(force_rescan=False):
    """
    Loads known face encodings from the ENCODINGS_FILE.
    If the file doesn't exist or force_rescan is True,
    it scans the FACES_DIR and creates the file.
    """
    # If there's no encodings file or rescan is requested, (re)scan the faces directory
    if not os.path.exists(ENCODINGS_FILE) or force_rescan:
        print("No encoding file found or rescan forced. Scanning face directories...")
        known_faces = {"names": [], "encodings": []}

        for name in os.listdir(FACES_DIR):
            person_dir = os.path.join(FACES_DIR, name)
            if not os.path.isdir(person_dir):
                continue

            for a_file in os.listdir(person_dir):
                if a_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    filepath = os.path.join(person_dir, a_file)
                    try:
                        image = face_recognition.load_image_file(filepath)
                        # Use only the first face found in the image
                        encodings = face_recognition.face_encodings(image)
                        
                        if encodings:
                            encoding = encodings[0]
                            known_faces["names"].append(name)
                            known_faces["encodings"].append(encoding)
                            print(f"  > Added encoding for {name} from {a_file}")
                        else:
                            print(f"  > No faces found in {filepath}")

                    except Exception as e:
                        print(f"Error processing {filepath}: {e}")

        # Save the new encodings to the pickle file
        with open(ENCODINGS_FILE, 'wb') as f:
            pickle.dump(known_faces, f)
        print(f"Saved new encodings to {ENCODINGS_FILE}")
    
    else:
        # Load existing encodings
        print(f"Loading known faces from {ENCODINGS_FILE}...")
        with open(ENCODINGS_FILE, 'rb') as f:
            known_faces = pickle.load(f)
        # Basic integrity checks and helpful messages
        num_names = len(known_faces.get('names', []))
        num_encs = len(known_faces.get('encodings', []))
        print(f"Loaded {num_names} known faces (encodings: {num_encs}).")

        # If there are no face images on disk and nothing loaded, warn the user
        try:
            has_face_files = any(
                fname.lower().endswith(('.jpg', '.jpeg', '.png'))
                for root, _, files in os.walk(FACES_DIR)
                for fname in files
            )
        except Exception:
            has_face_files = False

        if num_names == 0 and not has_face_files:
            print("WARNING: No face images found in the faces directory and no known encodings loaded.")
            print(f"Please add images under {FACES_DIR}/<person_name>/ or register with the 'n' key in the running app.")

        if num_names != num_encs:
            print("WARNING: mismatch between number of names and encodings in the encodings file. This may cause recognition failures.")

    return known_faces

def capture_new_face(name, frame):
    """
    Saves a frame as a new face image for the given name.
    Returns the path to the saved file.
    """
    person_dir = os.path.join(FACES_DIR, name)
    os.makedirs(person_dir, exist_ok=True)
    
    # Find the next available file number
    count = 1
    while os.path.exists(os.path.join(person_dir, f'face{count}.jpg')):
        count += 1
        
    filepath = os.path.join(person_dir, f'face{count}.jpg')
    
    # Save the full-resolution frame
    cv2.imwrite(filepath, frame)
    print(f"Saved new face to {filepath}")
    return filepath

def update_known_faces(name, image_path):
    """
    Adds a new face encoding from an image file to the pickle file.
    """
    try:
        print(f"Updating known faces with new image: {image_path}")
        # Load existing encodings
        if os.path.exists(ENCODINGS_FILE):
            with open(ENCODINGS_FILE, 'rb') as f:
                known_faces = pickle.load(f)
        else:
            known_faces = {"names": [], "encodings": []}
        
        # Load the new image and get its encoding
        image = face_recognition.load_image_file(image_path)
        encodings = face_recognition.face_encodings(image)
        
        if encodings:
            encoding = encodings[0]
            # Add the new encoding
            known_faces["names"].append(name)
            known_faces["encodings"].append(encoding)
            
            # Save back to the pickle file
            with open(ENCODINGS_FILE, 'wb') as f:
                pickle.dump(known_faces, f)
            print(f"Successfully added {name}'s new encoding.")
            return True
        else:
            print("No face found in the new image, not updating.")
            return False
            
    except Exception as e:
        print(f"Error updating known faces: {e}")
        return False

def recognize_face(rgb_frame, known_faces):
    """
    Recognizes a face in a single frame.
    Returns the name of the recognized person or None.
    """
    if not known_faces["names"]:
        return None, None # No known faces to compare against

    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    recognized_name = None
    face_box = None

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        # Compare the new face to known faces
        matches = face_recognition.compare_faces(
            known_faces["encodings"], 
            face_encoding, 
            tolerance=FACE_TOLERANCE
        )
        
        # Use face_distance to find the best match
        face_distances = face_recognition.face_distance(
            known_faces["encodings"], 
            face_encoding
        )
        
        if face_distances.size > 0:
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                recognized_name = known_faces["names"][best_match_index]
                face_box = (top, right, bottom, left)
                break # Stop after finding one match
        
    return recognized_name, face_box
