@echo off
echo ============================================================
echo  Real-Time Vehicle Recognition - HIGH PERFORMANCE MODE
echo ============================================================
echo.
echo Starting system with OPTIMIZED settings for better FPS:
echo - Plate Model: best.pt
echo - Vehicle Model: yolov8n.pt  
echo - Camera: External Camera (ID: 1)
echo - Mode: CPU-optimized
echo - OCR Interval: 10 frames (faster processing)
echo - Inference Size: 320 (balanced speed/accuracy)
echo.
echo Expected Performance: 8-15 FPS
echo.
echo Controls:
echo   Press 'Q' to stop and save
echo.
echo ============================================================
echo.

python main.py --plate-model best.pt --vehicle-model yolov8n.pt --camera 1 --cpu --ocr-interval 10 --imgsz 320

echo.
echo ============================================================
echo System stopped. Check detected_plates.csv for results!
echo ============================================================
pause
