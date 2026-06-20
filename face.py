import cv2
import numpy as np
import pandas as pd
import os
import time
import sqlite3
from datetime import datetime, timedelta

# Hand gesture registration uses OpenCV skin segmentation and contour analysis.
# This avoids dependency on unavailable MediaPipe task model assets.
# Use OpenCV Haar cascade for face detection (robust and no extra dependencies)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# --- Database & Log Configurations ---
DB_FILE = "student_database.db"
LOG_FILE = "attendance_log.csv"

# Directory to store registered face images
STUDENTS_DIR = "students"
os.makedirs(STUDENTS_DIR, exist_ok=True)

# ORB descriptor for lightweight recognition
orb = cv2.ORB_create(1000)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

def init_db():
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS students (
            RollNo TEXT PRIMARY KEY,
            Name TEXT NOT NULL,
            ImagePath TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()

init_db()

def load_students_from_db():
    global df_students, known_image_paths, known_roll_nos, known_names
    conn = sqlite3.connect(DB_FILE)
    df_students = pd.read_sql_query("SELECT RollNo, Name, ImagePath FROM students", conn)
    conn.close()
    if not df_students.empty:
        known_image_paths = df_students['ImagePath'].tolist()
        known_roll_nos = df_students['RollNo'].tolist()
        known_names = df_students['Name'].tolist()
    else:
        known_image_paths, known_roll_nos, known_names = [], [], []

load_students_from_db()

if not os.path.exists(LOG_FILE):
    df_logs = pd.DataFrame(columns=['Date', 'RollNo', 'Name', 'InTime', 'OutTime'])
    df_logs.to_csv(LOG_FILE, index=False)

# Variables for Performance & UI
last_action_time = 0
cooldown_seconds = 4  
status_msg = "System Active & Smooth"
msg_color = (0, 255, 0)

# Performance Tuning Variables
frame_count = 0
process_this_frame = True  
face_locations = []
face_encodings = []
face_names = []
face_rolls = []

def is_registered(roll_no, name):
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT RollNo, Name FROM students WHERE RollNo = ? OR Name = ?",
        (roll_no, name)
    )
    row = cursor.fetchone()
    conn.close()
    return row is not None


def list_registered_students():
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql_query("SELECT RollNo, Name FROM students ORDER BY RollNo", conn)
    conn.close()
    if df.empty:
        print("[INFO] No registered students found.")
        show_popup_message("No Registered Students", "Database is empty.")
        return "No registered students."

    print("[INFO] Registered Students:")
    print(df.to_string(index=False))
    
    # Display popup with student list
    show_student_list_popup(df)
    return f"Registered: {len(df)} students"


def show_popup_message(title, message):
    """Display a simple message popup."""
    popup_bg = np.zeros((200, 600, 3), dtype=np.uint8)
    cv2.putText(popup_bg, title, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(popup_bg, message, (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(popup_bg, "Press any key to close", (20, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
    cv2.imshow("Message", popup_bg)
    cv2.waitKey(0)
    cv2.destroyWindow("Message")


def show_student_list_popup(df):
    """Display registered students in a popup window."""
    popup_height = 100 + (len(df) * 30)
    popup_bg = np.zeros((popup_height, 700, 3), dtype=np.uint8)
    
    y_offset = 30
    cv2.putText(popup_bg, "Registered Students", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    y_offset += 40
    cv2.putText(popup_bg, f"Total: {len(df)} students", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    y_offset += 30
    
    for idx, row in df.iterrows():
        text = f"{row['RollNo']} - {row['Name']}"
        cv2.putText(popup_bg, text, (30, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 100), 1, cv2.LINE_AA)
        y_offset += 25
    
    y_offset += 10
    cv2.putText(popup_bg, "Press any key to close", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
    cv2.imshow("Registered Students List", popup_bg)
    cv2.waitKey(0)
    cv2.destroyWindow("Registered Students List")


def save_new_student(roll_no, name, face_image):
    global df_students, known_image_paths, known_roll_nos, known_names
    # Save face image to disk
    img_path = os.path.join(STUDENTS_DIR, f"{roll_no}.jpg")
    cv2.imwrite(img_path, face_image)
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT OR REPLACE INTO students (RollNo, Name, ImagePath) VALUES (?, ?, ?)",
        (roll_no, name, img_path)
    )
    conn.commit()
    conn.close()
    load_students_from_db()

def compute_orb_descriptor(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    kps, des = orb.detectAndCompute(gray, None)
    return des

def load_known_descriptors():
    descriptors = []
    for p in known_image_paths:
        if os.path.exists(p):
            img = cv2.imread(p)
            des = compute_orb_descriptor(img)
            descriptors.append(des)
        else:
            descriptors.append(None)
    return descriptors

# Preload descriptors for known students
known_descriptors = load_known_descriptors()

# Gesture detection removed (keyboard-driven controls used instead)

def get_opencv_input(prompt_text):
    """
    Safely captures keystrokes inside the OpenCV window loop.
    Bypasses the buggy macOS Tkinter UI engine completely.
    """
    user_input = ""
    while True:
        # Create an input window frame background
        input_bg = np.zeros((200, 600, 3), dtype=np.uint8)
        cv2.putText(input_bg, prompt_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(input_bg, user_input + "_", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(input_bg, "Press ENTER to confirm | ESC to cancel", (20, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
        
        cv2.imshow("Registration Entry", input_bg)
        key = cv2.waitKey(0)
        
        if key == 13: # Enter Key
            break
        elif key == 27: # Escape Key
            return None
        elif key == 127 or key == 8: # Backspace configurations
            user_input = user_input[:-1]
        elif 32 <= key <= 126: # Character keystroke limits
            user_input += chr(key)
            
    cv2.destroyWindow("Registration Entry")
    return user_input.strip()

def detect_thumbs_up(frame):
    """
    Detect a hand registration gesture using OpenCV skin segmentation.
    Returns True when a tall hand contour with a single raised finger is detected.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_skin = np.array([0, 30, 60], dtype=np.uint8)
    upper_skin = np.array([20, 150, 255], dtype=np.uint8)
    skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    skin_mask = cv2.GaussianBlur(skin_mask, (7, 7), 0)

    contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False

    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    if area < 2500:
        return False

    x, y, w, h = cv2.boundingRect(contour)
    if h < w * 1.2:
        return False

    hull = cv2.convexHull(contour, returnPoints=False)
    if hull is None or len(hull) < 3:
        return False

    defects = cv2.convexityDefects(contour, hull)
    defect_count = 0
    if defects is not None:
        for i in range(defects.shape[0]):
            s, e, f, d = defects[i, 0]
            start = tuple(contour[s][0])
            end = tuple(contour[e][0])
            far = tuple(contour[f][0])
            a = np.linalg.norm(np.array(start) - np.array(end))
            b = np.linalg.norm(np.array(start) - np.array(far))
            c = np.linalg.norm(np.array(end) - np.array(far))
            if a > 0 and b > 0 and c > 0:
                angle = np.degrees(np.arccos(max(-1.0, min(1.0, (b * b + c * c - a * a) / (2 * b * c)))))
                if angle < 90 and d > 10000:
                    defect_count += 1

    topmost = tuple(contour[contour[:, :, 1].argmin()][0])
    if defect_count <= 1 and topmost[1] < y + h * 0.35:
        return True

    return False


def show_hand_status(frame, gesture_detected):
    """Display hand gesture status on frame."""
    if gesture_detected:
        cv2.putText(frame, "THUMBS UP DETECTED!", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 3)
    return frame


def process_attendance(roll_no, name):
    df_logs = pd.read_csv(LOG_FILE)
    today = datetime.now().strftime("%Y-%m-%d")
    now_time = datetime.now()
    now_str = now_time.strftime("%H:%M:%S")
    
    student_today = df_logs[(df_logs['Date'] == today) & (df_logs['RollNo'] == roll_no)]
    
    if student_today.empty:
        new_log = pd.DataFrame([{'Date': today, 'RollNo': roll_no, 'Name': name, 'InTime': now_str, 'OutTime': 'Pending'}])
        df_logs = pd.concat([df_logs, new_log], ignore_index=True)
        df_logs.to_csv(LOG_FILE, index=False)
        return f"In Logged: Welcome {name}!", (0, 255, 0)
    else:
        idx = student_today.index[0]
        in_time_str = student_today.loc[idx, 'InTime']
        out_time_str = student_today.loc[idx, 'OutTime']
        
        if out_time_str != 'Pending':
            return f"{name} already processed today.", (0, 165, 255)
            
        in_time_dt = datetime.strptime(f"{today} {in_time_str}", "%Y-%m-%d %H:%M:%S")
        time_difference = now_time - in_time_dt
        
        if time_difference >= timedelta(hours=4):
            df_logs.loc[idx, 'OutTime'] = now_str
            df_logs.to_csv(LOG_FILE, index=False)
            return f"Out Logged: Goodbye {name}!", (255, 255, 0)
        else:
            remaining = timedelta(hours=4) - time_difference
            mins_left = int(remaining.total_seconds() / 60)
            return f"Class Active. Locked for {mins_left}m", (0, 0, 255)

# --- Camera Stream Execution Loop ---

def try_open_video_capture(device_index, backend, width, height):
    cap = cv2.VideoCapture(device_index, backend)
    if not cap.isOpened():
        cap.release()
        return None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def open_video_capture(width=640, height=480):
    backends = [
        (cv2.CAP_DSHOW, "CAP_DSHOW"),
        (cv2.CAP_MSMF, "CAP_MSMF"),
        (cv2.CAP_ANY, "CAP_ANY"),
    ]

    for device_index in range(3):
        for backend, backend_name in backends:
            cap = try_open_video_capture(device_index, backend, width, height)
            if cap is not None:
                print(f"[INFO] Opened camera {device_index} using backend {backend_name}.")
                return cap

    return None


video_capture = open_video_capture(640, 480)
if video_capture is None:
    print("[ERROR] Unable to open a camera using OpenCV.")
    print("Please verify the camera device, permissions, and that no other application is using it.")
    print("If you have multiple cameras, try changing the device index in the source code.")
    raise SystemExit(1)

print("[INFO] High Performance Engine Started. Press 'q' to exit.")

while True:
    ret, frame = video_capture.read()
    if not ret:
        print("[ERROR] Failed to read from the camera stream.")
        break

    frame = cv2.flip(frame, 1)
    current_time = time.time()
    frame_count += 1

    if frame_count % 4 == 0:
        process_this_frame = True
    else:
        process_this_frame = False

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # --- Hand Detection ---
    thumbs_up_detected = detect_thumbs_up(frame)

    if process_this_frame:
        # Use OpenCV Haar cascade to detect faces (grayscale)
        gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
        rects = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        face_locations = []
        face_names = []
        face_rolls = []

        for (x, y, w, h) in rects:
            x1, y1 = x, y
            x2, y2 = x + w, y + h
            face_locations.append((y1, x2, y2, x1))

            crop = rgb_frame[y1:y2, x1:x2]
            name = "Unknown"
            roll_no = None

            if known_descriptors:
                des = compute_orb_descriptor(crop)
                best_score = 0
                best_idx = None
                for idx, kdes in enumerate(known_descriptors):
                    if des is None or kdes is None:
                        continue
                    matches = bf.knnMatch(des, kdes, k=2)
                    good = 0
                    for m_n in matches:
                        if len(m_n) < 2:
                            continue
                        m, n = m_n
                        if m.distance < 0.75 * n.distance:
                            good += 1
                    if good > best_score:
                        best_score = good
                        best_idx = idx
                if best_score >= 15 and best_idx is not None:
                    name = known_names[best_idx]
                    roll_no = known_roll_nos[best_idx]

            face_names.append(name)
            face_rolls.append(roll_no)

    for (top, right, bottom, left), name, roll_no in zip(face_locations, face_names, face_rolls):

        box_color = (0, 0, 255) if name == "Unknown" else (0, 255, 0)
        cv2.rectangle(frame, (left, top), (right, bottom), box_color, 2)
        
        if name == "Unknown":
            cv2.putText(frame, "Unregistered Profile", (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        else:
            cv2.putText(frame, f"{name} [{roll_no}]", (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (20, 20, 20), -1)
    cv2.putText(frame, f"SYSTEM STATUS: {status_msg}", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, msg_color, 2)
    cv2.putText(frame, "Controls: thumbs-up=register | a=attendance | l=list | q=quit", (15, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1)
    
    # Show hand gesture status
    frame = show_hand_status(frame, thumbs_up_detected)

    cv2.imshow('Biometric Attendance Core', frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif thumbs_up_detected and (current_time - last_action_time > cooldown_seconds):
        # register first unknown face when thumbs up is detected
        for (top, right, bottom, left), name, roll_no in zip(face_locations, face_names, face_rolls):
            if name == "Unknown":
                high_res_crop = rgb_frame[top:bottom, left:right]
                if high_res_crop.size != 0:
                    new_name = get_opencv_input("Enter Student's Full Name:")
                    if new_name:
                        new_roll = get_opencv_input(f"Enter Roll Number for {new_name}:")
                    else:
                        new_roll = None

                    if new_name and new_roll:
                        if is_registered(new_roll, new_name):
                            status_msg = f"Already registered: {new_name}"
                            msg_color = (0, 165, 255)
                        else:
                            save_new_student(new_roll, new_name, cv2.cvtColor(high_res_crop, cv2.COLOR_RGB2BGR))
                            status_msg = f"Saved: Welcome {new_name}!"
                            msg_color = (0, 255, 0)
                        break
                    else:
                        status_msg = "Registration Cancelled."
                        msg_color = (0, 0, 255)
                last_action_time = time.time()
                break
    elif key == ord('l'):
        status_msg = list_registered_students()
        msg_color = (255, 255, 255)
        last_action_time = time.time()
    elif key == ord('a') and (current_time - last_action_time > cooldown_seconds):
        # mark attendance for first recognized face
        for (top, right, bottom, left), name, roll_no in zip(face_locations, face_names, face_rolls):
            if name != "Unknown" and roll_no is not None:
                status_msg, msg_color = process_attendance(roll_no, name)
                last_action_time = time.time()
                break

video_capture.release()
cv2.destroyAllWindows()