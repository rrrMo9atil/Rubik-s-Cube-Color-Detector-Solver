import numpy as np
import cv2
import json
import os
from collections import deque, Counter
W,H = 640,640
i =1
grid_start_x = W//4
grid_end_x = W*3//4
grid_start_y = H//4 -100
grid_end_y = H*3//4 -100
grid_W = grid_end_x - grid_start_x
grid_H = grid_end_y - grid_start_y 

line_color = (0,255,0)
line_thickness = 2

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
scan = True
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# Define color ranges in HSV
red_lower = np.array([0, 50, 50])
red_upper = np.array([5, 255, 255])
red_lower2 = np.array([170, 50, 50])
red_upper2 = np.array([179, 255, 255])

green_lower = np.array([40, 50, 50])
green_upper = np.array([80, 255, 255])

blue_lower = np.array([100, 50, 50])
blue_upper = np.array([130, 255, 255])

yellow_lower = np.array([20, 50, 50])
yellow_upper = np.array([40, 255, 255])

orange_lower = np.array([0, 88, 146])
orange_upper = np.array([95, 255, 255])

white_lower = np.array([0, 0, 150])
white_upper = np.array([179, 50, 255])

detected_colors = []

color_ranges = {
    # Each value is a list of (lower, upper) pairs to support multiple ranges (e.g. red wrap-around)
    'R': [(red_lower, red_upper), (red_lower2, red_upper2)],
    'G': [(green_lower, green_upper)],
    'B': [(blue_lower, blue_upper)],
    'Y': [(yellow_lower, yellow_upper)],
    'O': [(orange_lower, orange_upper)],
    'W': [(white_lower, white_upper)]
}

# Mapping from notation to full color name for display
name_map = {
    'R': 'Red',
    'G': 'Green',
    'B': 'Blue',
    'Y': 'Yellow',
    'O': 'Orange',
    'W': 'White',
    'U': 'Unknown'
}

# Smoothing configuration
history_len = 5
sample_radius = 8  # samples a (2*radius+1)^2 region around each center

# initialize per-cell history buffers
detected_history = [[deque(maxlen=history_len) for _ in range(3)] for _ in range(3)]

# Capture sequencing
capture_order = ['U', 'R', 'F', 'D', 'L', 'B']
face_index = 0
captured_faces = {}
output_filename = 'cube_capture.txt'
calib_file = 'hsv_calib.json'
tuning = False
calib_window_created = False
face_full = {'U':'Up', 'R':'Right', 'F':'Front', 'D':'Down', 'L':'Left', 'B':'Back'}

def classify_color(h, s, v):
    hsv_value = np.array([h, s, v])
    for notation, ranges in color_ranges.items():
        for lower, upper in ranges:
            if np.all(hsv_value >= lower) and np.all(hsv_value <= upper):
                return notation
    return None


def save_calibration(path):
    data = {
        'orange_lower': orange_lower.tolist(),
        'orange_upper': orange_upper.tolist()
    }
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(data, fh, indent=2)


def load_calibration(path):
    global orange_lower, orange_upper
    if not os.path.exists(path):
        return False
    with open(path, 'r', encoding='utf-8') as fh:
        data = json.load(fh)
    orange_lower = np.array(data.get('orange_lower', orange_lower))
    orange_upper = np.array(data.get('orange_upper', orange_upper))
    return True


def create_orange_trackbar_window():
    global calib_window_created
    cv2.namedWindow('Calibration', cv2.WINDOW_NORMAL)
    cv2.createTrackbar('O_H_low', 'Calibration', int(orange_lower[0]), 179, lambda x: None)
    cv2.createTrackbar('O_S_low', 'Calibration', int(orange_lower[1]), 255, lambda x: None)
    cv2.createTrackbar('O_V_low', 'Calibration', int(orange_lower[2]), 255, lambda x: None)
    cv2.createTrackbar('O_H_high', 'Calibration', int(orange_upper[0]), 179, lambda x: None)
    cv2.createTrackbar('O_S_high', 'Calibration', int(orange_upper[1]), 255, lambda x: None)
    cv2.createTrackbar('O_V_high', 'Calibration', int(orange_upper[2]), 255, lambda x: None)
    calib_window_created = True


def read_orange_trackbar():
    h1 = cv2.getTrackbarPos('O_H_low', 'Calibration')
    s1 = cv2.getTrackbarPos('O_S_low', 'Calibration')
    v1 = cv2.getTrackbarPos('O_V_low', 'Calibration')
    h2 = cv2.getTrackbarPos('O_H_high', 'Calibration')
    s2 = cv2.getTrackbarPos('O_S_high', 'Calibration')
    v2 = cv2.getTrackbarPos('O_V_high', 'Calibration')
    return np.array([h1, s1, v1]), np.array([h2, s2, v2])

def grid():
    cv2.rectangle(frame,(grid_start_x,grid_start_y),(grid_end_x,grid_end_y),line_color,line_thickness)
    for i in range(1,3):
        cv2.line(frame,(grid_start_x + i*grid_W//3,grid_start_y),(grid_start_x + i*grid_W//3,grid_end_y),line_color,line_thickness)
        cv2.line(frame,(grid_start_x,grid_start_y + i*grid_H//3),(grid_end_x,grid_start_y + i*grid_H//3),line_color,line_thickness)

def get_cell_color():
    # Read the 3x3 grid centers and classify each cell; return a 3x3 list
    detected = []
    for row in range(3):
        row_colors = []
        for col in range(3):
            center_x = grid_start_x + (col * grid_W // 3) + grid_W // 6
            center_y = grid_start_y + (row * grid_H // 3) + grid_H // 6
            # guard against out-of-bounds indexing
            cy = int(max(0, min(center_y, hsv_frame.shape[0]-1)))
            cx = int(max(0, min(center_x, hsv_frame.shape[1]-1)))
            # sample a small region around the center and take the mean HSV to reduce noise
            r = sample_radius
            y1 = max(0, cy - r)
            y2 = min(hsv_frame.shape[0], cy + r + 1)
            x1 = max(0, cx - r)
            x2 = min(hsv_frame.shape[1], cx + r + 1)
            region = hsv_frame[y1:y2, x1:x2]
            if region.size == 0:
                h, s, v = hsv_frame[cy, cx]
            else:
                mean_hsv = region.reshape(-1, 3).mean(axis=0)
                h, s, v = int(mean_hsv[0]), int(mean_hsv[1]), int(mean_hsv[2])

            cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)
            color = classify_color(int(h), int(s), int(v))
            if color is None:
                color = 'U'
            row_colors.append(color)
        detected.append(row_colors)
    return detected
            


while scan:
    ret, frame = cap.read()
    grid()
    if not ret or frame is None:
        print("Warning: failed to read frame from camera")
        break

    # apply a small blur to reduce high-frequency noise before converting to HSV
    blurred = cv2.GaussianBlur(frame, (5, 5), 0)
    hsv_frame = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    # Read the detected colors for each grid cell (noisy/current)
    detected_grid = get_cell_color()

    # update history buffers and compute stabilized grid via mode over history
    stabilized_grid = [[None for _ in range(3)] for _ in range(3)]
    for r in range(3):
        for c in range(3):
            detected_history[r][c].append(detected_grid[r][c])
            # compute mode
            counts = Counter(detected_history[r][c])
            if counts:
                stabilized_grid[r][c] = counts.most_common(1)[0][0]
            else:
                stabilized_grid[r][c] = detected_grid[r][c]

    # draw stabilized full names on the frame for each cell
    for row in range(3):
        for col in range(3):
            center_x = grid_start_x + (col * grid_W // 3) + grid_W // 6
            center_y = grid_start_y + (row * grid_H // 3) + grid_H // 6
            name = name_map.get(stabilized_grid[row][col], 'Unknown')
            # draw a filled rectangle behind text for readability
            (tw, th), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            rect_tl = (center_x - 22, center_y + 8)
            rect_br = (center_x - 22 + tw + 8, center_y + 8 + th + 4)
            cv2.rectangle(frame, rect_tl, rect_br, (0, 0, 0), -1)
            cv2.putText(frame, name, (center_x - 18, center_y + 12 + th//2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Draw capture instructions at top
    if face_index < len(capture_order):
        current_face = capture_order[face_index]
        instr = f"Capture: {face_full[current_face]} ({current_face})  [{face_index+1}/6] - press 'c' to capture"
    else:
        instr = "All faces captured. Press 's' to exit."
    cv2.putText(frame, instr, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    # Calibration / tuning handling
    if tuning:
        if not calib_window_created:
            create_orange_trackbar_window()
        o_low, o_high = read_orange_trackbar()
        orange_lower = o_low
        orange_upper = o_high
        color_ranges['O'] = [(orange_lower, orange_upper)]
        kernel = np.ones((3,3), np.uint8)
        orange_mask = cv2.inRange(hsv_frame, orange_lower, orange_upper)
        orange_disp = cv2.morphologyEx(orange_mask, cv2.MORPH_OPEN, kernel)
        orange_disp = cv2.morphologyEx(orange_disp, cv2.MORPH_CLOSE, kernel)
        cv2.imshow('Calibration', orange_disp)
        cv2.putText(frame, "TUNING ORANGE - press 'k' to save, 't' to exit tuning", (10, H-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

    cv2.imshow('Cube Capture', frame)
 

    # Single waitKey call to capture keys reliably
    key = cv2.waitKey(1) & 0xFF
    # toggle tuning mode
    if key == ord('t'):
        tuning = not tuning
        if not tuning and calib_window_created:
            cv2.destroyWindow('Calibration')
            calib_window_created = False
    # save calibration while tuning
    if tuning and key == ord('k'):
        save_calibration(calib_file)
        print(f"Saved calibration to {calib_file}")
    if key == ord('c'):
        # Capture the stabilized grid for the current face in sequence
        if face_index < len(capture_order):
            face = capture_order[face_index]
            captured_faces[face] = [row.copy() for row in stabilized_grid]
            # Append this face's 9 colors to the output file (space-separated)
            with open(output_filename, 'a', encoding='utf-8') as f:
                # write the 9 colors from the 3x3 grid, flattened row-by-row, space-separated
                flat_colors = [color for row in stabilized_grid for color in row]
                colors = ' '.join(flat_colors)
                f.write(colors + ' ')
            print(f"Captured {face_full[face]} -> saved to {output_filename}")
            face_index += 1
            if face_index >= len(capture_order):
                print("All 6 faces captured.")
                # Add final newline when all faces are done
                with open(output_filename, 'a', encoding='utf-8') as f:
                    f.write('\n')
        else:
            print("All faces already captured.")
        
    if key == ord('s') or key == ord('q'):
        scan = False

# Cleanup
cap.release()
cv2.destroyAllWindows()




