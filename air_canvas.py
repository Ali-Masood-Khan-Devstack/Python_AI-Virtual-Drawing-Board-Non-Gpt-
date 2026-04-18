import cv2
import numpy as np
import mediapipe as mp
import os
import urllib.request
from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class AirCanvas:
    """
    Virtual Air Canvas application using MediaPipe Tasks API (Python 3.13 compatible).
    """
    def __init__(self):
        # Model configuration
        self.model_path = 'hand_landmarker.task'
        self.model_url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        self.ensure_model_exists()

        # Initialize MediaPipe HandLandmarker
        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=0.8,
            min_tracking_confidence=0.8
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

        # Colors and UI Constants (BGR format - Modern Palette)
        self.colors = [
            (255, 144, 30),   # Azure Blue
            (100, 215, 90),   # Emerald Green
            (70, 70, 240),    # Ruby Red
            (80, 220, 255)    # Gold Yellow
        ]
        self.color_names = ["BLUE", "GREEN", "RED", "YELLOW", "ERASER", "CLEAR"]
        self.current_color_idx = 0
        self.brush_thickness = 8
        self.eraser_thickness = 60

        # Smoothing & State
        self.history_len = 5
        self.smooth_x = deque(maxlen=self.history_len)
        self.smooth_y = deque(maxlen=self.history_len)
        
        # UI Layout
        self.header_height = 80
        self.button_width = 110
        self.button_gap = 15
        self.ui_buttons = [] # Stores (x1, y1, x2, y2, tool_name, color)
        self.active_tool = "BLUE"

        # Canvas and Undo state
        self.canvas = None
        self.prev_pos = None
        self.undo_stack = deque(maxlen=40) # Increased undo steps for HD
        
        # State tracking
        self.is_drawing_active = False
        self.curr_mode = "SELECTION"

    def ensure_model_exists(self):
        """Download the hand landmarker model if not present."""
        if not os.path.exists(self.model_path):
            print(f"Downloading MediaPipe model to {self.model_path}...")
            urllib.request.urlretrieve(self.model_url, self.model_path)
            print("Download complete.")

    def draw_rounded_rect(self, img, pt1, pt2, color, thickness, r):
        """Helper to draw a rounded rectangle."""
        x1, y1 = pt1
        x2, y2 = pt2
        # Draw the main bodies
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, thickness)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, thickness)
        # Draw the rounded corners
        cv2.circle(img, (x1 + r, y1 + r), r, color, thickness)
        cv2.circle(img, (x2 - r, y1 + r), r, color, thickness)
        cv2.circle(img, (x1 + r, y2 - r), r, color, thickness)
        cv2.circle(img, (x2 - r, y2 - r), r, color, thickness)

    def setup_ui(self, frame_width):
        """Define the bounding boxes for the top navigation bar."""
        self.ui_buttons = []
        total_buttons = len(self.colors) + 2
        content_width = (total_buttons * self.button_width) + ((total_buttons - 1) * self.button_gap)
        start_x = (frame_width - content_width) // 2
        
        # Color Buttons
        for i, color in enumerate(self.colors):
            x1 = start_x + i * (self.button_width + self.button_gap)
            self.ui_buttons.append((x1, 15, x1 + self.button_width, 65, self.color_names[i], color))
        
        # Eraser Button
        x_eraser = start_x + len(self.colors) * (self.button_width + self.button_gap)
        self.ui_buttons.append((x_eraser, 15, x_eraser + self.button_width, 65, "ERASER", (40, 40, 40)))
        
        # Clear Button
        x_clear = start_x + (len(self.colors) + 1) * (self.button_width + self.button_gap)
        self.ui_buttons.append((x_clear, 15, x_clear + self.button_width, 65, "CLEAR", (60, 60, 200)))

    def draw_ui(self, frame):
        """Draw a glassmorphic UI toolbar."""
        h, w, _ = frame.shape
        # Semi-transparent background for header
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, self.header_height), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        for x1, y1, x2, y2, name, color in self.ui_buttons:
            is_active = (name == self.active_tool or (name == "ERASER" and self.active_tool == "ERASER"))
            
            # Button Background
            bg_color = color
            if name == "CLEAR": bg_color = (80, 80, 220)
            
            thickness = -1 # Filled
            self.draw_rounded_rect(frame, (x1, y1), (x2, y2), bg_color, thickness, 10)
            
            # Highlight for active tool
            if is_active:
                self.draw_rounded_rect(frame, (x1-2, y1-2), (x2+2, y2+2), (255, 255, 255), 2, 12)
            
            # Text shadows for legibility
            cv2.putText(frame, name, (x1 + 12, y2 - 18), cv2.FONT_HERSHEY_DUPLEX, 0.5, (0, 0, 0), 2)
            cv2.putText(frame, name, (x1 + 10, y2 - 20), cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1)

        # HUD Status
        status_text = f"MODE: {self.curr_mode} | TOOL: {self.active_tool}"
        cv2.putText(frame, status_text, (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    def get_finger_status(self, hand_landmarks):
        """
        Determine if Index and Middle fingers are up.
        Returns (index_up, middle_up, index_coords, middle_coords)
        """
        # landmark 8 is index tip, 6 is index PIP, 12 is middle tip, 10 is middle PIP
        # Note: Tasks API landmarks are accessed via list
        idx_tip = hand_landmarks[8]
        idx_pip = hand_landmarks[6]
        mid_tip = hand_landmarks[12]
        mid_pip = hand_landmarks[10]

        # In MediaPipe, Y decreases as you go up
        index_up = idx_tip.y < idx_pip.y
        middle_up = mid_tip.y < mid_pip.y

        return index_up, middle_up, (idx_tip.x, idx_tip.y), (mid_tip.x, mid_tip.y)

    def run(self):
        cap = cv2.VideoCapture(0)
        # Attempt to set resolution with all GUI options visible
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 60)
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            # 1. Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            h, w, c = frame.shape

            # Initialize canvas and UI on first frame
            if self.canvas is None:
                self.canvas = np.zeros((h, w, 3), dtype=np.uint8)
                self.setup_ui(w)
                self.undo_stack.append(self.canvas.copy())
                
                # Create fullscreen window
                cv2.namedWindow("Virtual Air Canvas", cv2.WINDOW_NORMAL)
                cv2.setWindowProperty("Virtual Air Canvas", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

            # 2. Process frame for hand landmarks using Tasks API
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            results = self.detector.detect(mp_image)

            index_up = False
            middle_up = False
            curr_pos = None

            if results.hand_landmarks:
                for hand_landmarks in results.hand_landmarks:
                    index_up, middle_up, idx_coords, mid_coords = self.get_finger_status(hand_landmarks)
                    
                    # Convert normalized to pixel
                    raw_x, raw_y = int(idx_coords[0] * w), int(idx_coords[1] * h)
                    
                    # Smooth coordinates
                    self.smooth_x.append(raw_x)
                    self.smooth_y.append(raw_y)
                    curr_pos = (int(sum(self.smooth_x) / len(self.smooth_x)), 
                                int(sum(self.smooth_y) / len(self.smooth_y)))

                    # Velocity / Jump check: If raw pos is too far from smoothed pos, reset smoothing
                    dist = np.sqrt((raw_x - curr_pos[0])**2 + (raw_y - curr_pos[1])**2)
                    if dist > 150: # Likely a tracking jump
                        self.smooth_x.clear()
                        self.smooth_y.clear()
                        self.prev_pos = None
                        continue

                    # Interaction Logic
                    if index_up and middle_up:
                        self.curr_mode = "SELECTION"
                        cv2.circle(frame, curr_pos, 15, (255, 255, 255), 2)
                        
                        if self.is_drawing_active:
                            self.undo_stack.append(self.canvas.copy())
                            self.is_drawing_active = False
                        self.prev_pos = None

                        if curr_pos[1] < self.header_height:
                            for x1, y1, x2, y2, name, color in self.ui_buttons:
                                if x1 < curr_pos[0] < x2 and y1 < curr_pos[1] < y2:
                                    self.active_tool = name
                                    if name == "CLEAR":
                                        self.canvas = np.zeros((h, w, 3), dtype=np.uint8)
                                        self.undo_stack.append(self.canvas.copy())
                                    elif name == "ERASER":
                                        self.current_color_idx = -1
                                    else:
                                        self.current_color_idx = self.color_names.index(name)
                        
                    elif index_up:
                        self.curr_mode = "DRAWING"
                        if curr_pos[1] > self.header_height:
                            self.is_drawing_active = True
                            draw_color = (0, 0, 0) if self.current_color_idx == -1 else self.colors[self.current_color_idx]
                            thickness = self.eraser_thickness if self.current_color_idx == -1 else self.brush_thickness
                            
                            if self.prev_pos is None:
                                self.prev_pos = curr_pos
                            
                            # Draw smooth line
                            cv2.line(self.canvas, self.prev_pos, curr_pos, draw_color, thickness)
                            self.prev_pos = curr_pos
                            
                            # Brush indicator on frame
                            cv2.circle(frame, curr_pos, thickness // 2, draw_color, -1)
                            cv2.circle(frame, curr_pos, (thickness // 2) + 2, (255, 255, 255), 1)
                        else:
                            self.prev_pos = None
                    else:
                        self.curr_mode = "HOVER"
                        if self.is_drawing_active:
                            self.undo_stack.append(self.canvas.copy())
                            self.is_drawing_active = False
                        self.prev_pos = None

            # 3. Blend Canvas with Frame
            canvas_gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
            _, mask_inv = cv2.threshold(canvas_gray, 1, 255, cv2.THRESH_BINARY_INV)
            frame_bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
            frame = cv2.add(frame_bg, self.canvas)

            # 4. Draw UI on top
            self.draw_ui(frame)
            
            # 5. Handle Keyboard Input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('z'):
                if len(self.undo_stack) > 1:
                    self.undo_stack.pop()
                    self.canvas = self.undo_stack[-1].copy()
                elif len(self.undo_stack) == 1:
                    self.canvas = np.zeros((h, w, 3), dtype=np.uint8)

            cv2.imshow("Virtual Air Canvas", frame)

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = AirCanvas()
    app.run()
