from flask import Flask, render_template, Response, request
import cv2
import numpy as np
import os

app = Flask(__name__)

# ==========================
# Lane detection helper
# ==========================
def detect_lanes(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    height, width = frame.shape[:2]
    mask = np.zeros_like(edges)
    polygon = np.array([[
        (0, height),
        (width, height),
        (int(width * 0.55), int(height * 0.6)),
        (int(width * 0.45), int(height * 0.6))
    ]], np.int32)
    cv2.fillPoly(mask, polygon, 255)
    cropped = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(
        cropped, 2, np.pi/180, 50, np.array([]), minLineLength=40, maxLineGap=100
    )

    line_image = np.zeros_like(frame)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 5)

    return cv2.addWeighted(frame, 0.8, line_image, 1, 1)

# ==========================
# Web Routes
# ==========================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_video():
    file = request.files['video']
    path = os.path.join('static', file.filename)
    file.save(path)
    return f"Video uploaded successfully! File saved as: {path}"

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000)
