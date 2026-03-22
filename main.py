import uvicorn
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import json
import time
from datetime import datetime

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/analyze")
async def analyze_road(file: UploadFile = File(...)):
    time.sleep(1.5) # Scanning simulation
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 70, 255, cv2.THRESH_BINARY_INV)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    damage_detected = any(cv2.contourArea(c) > 3000 for c in contours)

    if damage_detected:
        return {"status": "damage", "type": "Pothole", "severity": "High"}
    return {"status": "safe"}

@app.post("/submit_report")
async def submit_report(data: dict):
    print(f"\n🚀 [AUTO-REGISTERED]: {data}")
    with open("reports_log.txt", "a") as f:
        f.write(f"{datetime.now()}: {json.dumps(data)}\n")
    return {"status": "success", "message": "Report Automatically Registered"}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)