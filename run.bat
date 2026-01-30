@echo off
echo ============================================
echo  Real-Time Vehicle Recognition System
echo ============================================
echo.
echo Starting system with:
echo - Plate Model: best.pt
echo - Vehicle Model: yolov8n.pt
echo - Camera: 1
echo - OCR: EasyOCR
echo.
echo Press Ctrl+C to stop or close this window
echo ============================================
echo.

python main.py --plate-model best.pt --vehicle-model yolov8n.pt --camera 1

echo.
echo ============================================
echo System stopped.
echo ============================================
pause
