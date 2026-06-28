# CodeAlpha Task 4 — Object Detection and Tracking

Real-time object detection and tracking using **YOLOv8n** and **ByteTrack**, built with Python and OpenCV.

---

## Demo

```
Person #1   95%   ──► tracked across frames
Person #2   88%
Laptop  #3  92%
Phone   #4  79%

FPS: 28.4
Persons: 2
Laptops: 1
Phones:  1
```

---

## Features

| Feature | Details |
|---|---|
| **Real-time detection** | YOLOv8n on CPU, ~25-30 FPS |
| **Unique tracking IDs** | ByteTrack — IDs persist as objects move |
| **Object counter** | Per-class live counter (top-left overlay) |
| **Motion trails** | Colour-coded path drawn behind each object |
| **Video saving** | Annotated output saved to `outputs/output.mp4` |
| **Webcam or file** | Switchable via `--source` argument |

---

## Project Structure

```
CodeAlpha_ObjectDetection/
├── app.py              ← Main application
├── requirements.txt    ← Python dependencies
├── README.md           ← This file
├── videos/             ← Place test videos here
├── outputs/            ← output.mp4 saved here automatically
└── screenshots/        ← Add screenshots here
```

---

## Installation

### 1. Clone / download the project

```bash
git clone https://github.com/your-username/CodeAlpha_ObjectDetection.git
cd CodeAlpha_ObjectDetection
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> YOLOv8n weights (`yolov8n.pt`) are downloaded **automatically** on first run.

---

## Usage

### Webcam (default)

```bash
python app.py
```

### Video file

```bash
python app.py --source videos/test.mp4
```

### Specific webcam index

```bash
python app.py --source 1
```

Press **Q** to quit at any time.

---

## Technologies Used

| Library | Version | Role |
|---|---|---|
| `ultralytics` | ≥ 8.0 | YOLOv8 model + ByteTrack |
| `opencv-python` | ≥ 4.8 | Video capture, drawing, display |
| `numpy` | ≥ 1.24 | Array operations |

---

## How It Works

### Step 1 — Detection
Each frame is passed to `model.track()` which runs YOLOv8n inference and returns bounding boxes, class names, and confidence scores.

### Step 2 — Tracking
`persist=True` tells the tracker to carry state between frames. ByteTrack assigns a **unique integer ID** to each detected object and keeps that ID stable across frames.

### Step 3 — Drawing
For every detection:
- A **coloured bounding box** is drawn (colour is per class).
- A **label pill** shows `ClassName #ID  confidence%`.
- A **motion trail** (last 30 centre-points) is painted behind the object.

### Step 4 — Counters
A `defaultdict` accumulates how many instances of each class exist in the current frame, then `draw_counters()` renders a semi-transparent overlay in the top-left corner.

### Step 5 — Saving
Every annotated frame is written to `outputs/output.mp4` via `cv2.VideoWriter`.

---

## Configuration (top of `app.py`)

| Variable | Default | Description |
|---|---|---|
| `MODEL_NAME` | `yolov8n.pt` | Swap to `yolov8s.pt` etc. for higher accuracy |
| `CONF_THRESH` | `0.40` | Minimum detection confidence |
| `IOU_THRESH` | `0.45` | NMS IoU threshold |
| `DISPLAY_W/H` | `1280 × 720` | Window display size |

---

## Results

- Detects **80 COCO classes** (people, vehicles, animals, electronics …)
- Runs at **25–30 FPS** on a modern CPU with YOLOv8n
- IDs remain **stable** across frames even under partial occlusion (ByteTrack)

---

## Author

**Your Name**  
CodeAlpha Internship — Task 4  
[LinkedIn](https://linkedin.com) | [GitHub](https://github.com)
