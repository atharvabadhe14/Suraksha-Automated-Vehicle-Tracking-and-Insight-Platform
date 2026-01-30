# Getting Started - Visual Guide

## 📦 What You Have

```
✅ best.pt              - Your NEW custom license plate detector
✅ yolov8n.pt           - Vehicle detector (car, bike, bus, truck)
✅ main.py              - Updated main application
✅ requirements.txt     - All dependencies listed
✅ run.bat              - One-click launcher (Windows)
```

## 🚀 3 Steps to Run

### Step 1️⃣: Install Dependencies

Open PowerShell/Terminal in this folder and run:

```bash
pip install -r requirements.txt
```

**⏱️ This may take 5-10 minutes**

### Step 2️⃣: Test Your Camera

```bash
python test_cameras.py
```

**Expected Output**:
```
============================================================
Camera Connection Tester
============================================================

Scanning for available cameras (IDs 0-4)...

Testing Camera 0... ✓ WORKING
  └─ Resolution: 1920x1080
  └─ FPS: 30.0
Testing Camera 1... ✗ NOT AVAILABLE
...

Recommended camera ID: 0
```

### Step 3️⃣: Run the System

**Option A: Use Batch File (Easy)**
```bash
run.bat
```

**Option B: Command Line (Flexible)**
```bash
python main.py --plate-model best.pt --vehicle-model yolov8n.pt
```

## 🎮 What You'll See

```
┌─────────────────────────────────────────────────────────────┐
│ Vehicle Recognition System - Best Frame Selection          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  📊 Tracked: 2 | Detected: 5         FPS: 12.4 🚀         │
│                                                             │
│         🚗 ─┐                                              │
│             │ ID:1 | car | F:45 | MH 12 AB 1234           │
│             └─●                                             │
│                  ┌────────────┐                            │
│                  │ MH12AB1234 │ ← Green box (live OCR)     │
│                  └────────────┘   87%                      │
│                                                             │
│              🏍️─┐                                          │
│                 │ ID:2 | motorbike | F:23                  │
│                 └─●                                         │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**Legend**:
- 🟢 Green boxes = Live plate detections with OCR text
- 🔵 Blue dots (●) = Tracked vehicle centroids
- White labels = Vehicle ID, type, frames tracked, plate number
- Top-left = Stats (tracked vehicles, total detections)
- Top-right = Real-time FPS

## 🎯 What Happens

1. **Vehicle appears** → System detects and assigns ID
2. **Plate detected** → OCR reads text, validates format
3. **Multiple frames** → System collects quality scores
4. **Vehicle leaves** → Best frame selected automatically
5. **Logged to CSV** → Plate number saved with timestamp

## 📁 Where to Find Results

After running:

### CSV Log
```
📄 detected_plates.csv
```
Open in Excel/Notepad to see all detections:
```
Timestamp           | Plate Number  | Vehicle Type | Confidence | Quality
2026-01-30 23:00:15 | MH 12 AB 1234 | car         | 0.87       | 0.82
2026-01-30 23:00:42 | DL 01 CD 5678 | motorbike   | 0.91       | 0.85
```

### Video Output
```
📹 output_webcam_20260130_230015.mp4
```
Saved video with all annotations (green boxes, blue dots, labels)

## ⚡ Performance Tips

### Too Slow? (Low FPS)

**Quick Fix**:
```bash
python main.py --plate-model best.pt --vehicle-model yolov8n.pt --cpu --ocr-interval 10
```

**What This Does**:
- `--cpu` = Forces CPU mode (more stable)
- `--ocr-interval 10` = Runs OCR every 10 frames instead of every 5

**Expected FPS**: 8-15 FPS (vs 2-4 default)

### Maximum Speed (No OCR)

```bash
python main.py --plate-model best.pt --vehicle-model yolov8n.pt --no-ocr --imgsz 256
```

**Expected FPS**: 15-30 FPS
**Note**: Only shows detection boxes, no text reading

## 🎛️ Common Commands

### Process a Video File
```bash
python main.py --plate-model best.pt --vehicle-model yolov8n.pt --video "path/to/video.mp4"
```

### Use Different Camera
```bash
python main.py --plate-model best.pt --vehicle-model yolov8n.pt --camera 0
```

### Don't Save Output Video
```bash
python main.py --plate-model best.pt --vehicle-model yolov8n.pt --no-save
```

### Use Tesseract OCR Instead
```bash
python main.py --plate-model best.pt --vehicle-model yolov8n.pt --ocr tesseract
```

## ⌨️ Keyboard Controls

While the system is running:

| Key | Action |
|-----|--------|
| **Q** | Quit and save |
| **Ctrl+C** | Emergency stop |

## 🐛 Troubleshooting

### "Camera cannot be opened"
→ Run `python test_cameras.py` to find working camera ID
→ Then use `--camera <working_id>`

### "Module not found"
→ Run `pip install -r requirements.txt` again

### Very low FPS (< 2)
→ Add `--cpu --ocr-interval 15 --imgsz 256`

### OCR reads wrong text
→ Ensure good lighting
→ Try `--ocr tesseract` instead of easyocr

### No plates detected
→ Check if `best.pt` is in the same folder
→ Ensure camera has clear view of plates

## 📚 More Help

- **Quick Commands**: See `QUICK_START.md`
- **Full Documentation**: See `README.md`
- **Technical Details**: See `PROJECT_SUMMARY.md`

## ✅ Success Checklist

- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] Camera tested (`python test_cameras.py`)
- [ ] Files present (`best.pt`, `yolov8n.pt`, `main.py`)
- [ ] System runs without errors
- [ ] Green boxes appear on plates
- [ ] `detected_plates.csv` is created
- [ ] Output video is saved

## 🎉 You're Ready!

```bash
# Run this now:
python main.py --plate-model best.pt --vehicle-model yolov8n.pt
```

**Press 'Q' to quit when done!**

---

Need help? Check the other documentation files or review past conversation history.
