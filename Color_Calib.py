import cv2
import numpy as np

# --- 1. SETUP FUNCTIONS ---
def nothing(x):
    """A required empty function for createTrackbar."""
    pass

def create_trackbars():
    """Sets up the interactive window with 6 sliders for tuning HSV."""
    cv2.namedWindow("Color Tuning", cv2.WINDOW_AUTOSIZE)
    
    # Initialize all trackbars to a standard starting point
    cv2.createTrackbar("H_MIN", "Color Tuning", 0, 179, nothing)
    cv2.createTrackbar("H_MAX", "Color Tuning", 179, 179, nothing)
    cv2.createTrackbar("S_MIN", "Color Tuning", 0, 255, nothing)
    cv2.createTrackbar("S_MAX", "Color Tuning", 255, 255, nothing)
    cv2.createTrackbar("V_MIN", "Color Tuning", 0, 255, nothing)
    cv2.createTrackbar("V_MAX", "Color Tuning", 255, 255, nothing)

# --- 2. MAIN EXECUTION ---
def calibrate_cube_colors():
    # 2.1. Initialize Video Capture
    # Try different camera IDs (0, 1, 2, etc.) if your main camera doesn't work.
    # On Windows, try cv2.CAP_DSHOW for better performance.
    cap = cv2.VideoCapture(0) 
    
    # Optional: Try to reduce buffer size to reduce lag
    # This may not work on all cameras but is worth trying.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # 2.2. Create the calibration trackbars
    create_trackbars()

    print("--- CALIBRATION INSTRUCTIONS ---")
    print("1. Adjust the H_MIN/H_MAX, S_MIN/S_MAX, V_MIN/V_MAX sliders.")
    print("2. Hold one face of the cube (e.g., GREEN) in front of the camera.")
    print("3. Tune the sliders until the 'Final Mask' window shows ONLY the green facelets (all white).")
    print("4. Record the 6 values (H_MIN, H_MAX, S_MIN, etc.) for that color.")
    print("5. Repeat for the other 5 colors (Red, Blue, Yellow, Orange, White).")
    print("6. Press 'q' to exit.")


    while True:
        # 3.1. Read Frame and Check for success
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame from camera.")
            break
        
        # Optional: Resize the frame to reduce processing load
        frame = cv2.resize(frame, (640, 480))

        # 3.2. Get Current Trackbar Positions
        h_min = cv2.getTrackbarPos("H_MIN", "Color Tuning")
        h_max = cv2.getTrackbarPos("H_MAX", "Color Tuning")
        s_min = cv2.getTrackbarPos("S_MIN", "Color Tuning")
        s_max = cv2.getTrackbarPos("S_MAX", "Color Tuning")
        v_min = cv2.getTrackbarPos("V_MIN", "Color Tuning")
        v_max = cv2.getTrackbarPos("V_MAX", "Color Tuning")
        
        # Define the lower and upper bounds using NumPy arrays
        lower_bound = np.array([h_min, s_min, v_min])
        upper_bound = np.array([h_max, s_max, v_max])

        # 3.3. BGR to HSV Conversion
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 3.4. Create the Binary Mask (Filtering)
        # This is the core operation: keeps pixels within the defined HSV range.
        final_mask = cv2.inRange(hsv_frame, lower_bound, upper_bound)

        # 3.5. Apply the Mask to the original frame for visual feedback
        # This shows the actual color on the parts that passed the filter.
        filtered_result = cv2.bitwise_and(frame, frame, mask=final_mask)

        # 3.6. Display the frames
        cv2.imshow("Original Frame", frame)
        cv2.imshow("Final Mask (Look for all white squares!)", final_mask)
        cv2.imshow("Filtered Result", filtered_result)

        # 3.7. Exit Loop
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 4. Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Calibration finished. Remember to save your 6 sets of HSV values!")


if __name__ == "__main__":
    calibrate_cube_colors()