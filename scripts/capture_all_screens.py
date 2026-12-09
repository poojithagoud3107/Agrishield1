"""Automated browser capture script using headless MS Edge.
Captures high-resolution desktop and mobile views of all pages and result outputs.
"""

import os
import subprocess
import time
import urllib.request
import urllib.parse

ARTIFACT_DIR = r"C:\Users\Madhu Hasini\.gemini\antigravity\brain\9fca60e6-fde5-4383-a88d-67107038cc88"
EDGE_EXE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
BASE_URL = "http://127.0.0.1:5000"

def capture_url(url: str, output_filename: str, width: int = 1280, height: int = 800):
    dest_path = os.path.join(ARTIFACT_DIR, output_filename)
    cmd = [
        "cmd", "/c", "start", "/wait", '""',
        EDGE_EXE,
        "--headless=new",
        "--disable-gpu",
        f"--window-size={width},{height}",
        f"--screenshot={dest_path}",
        url
    ]
    subprocess.run(" ".join(cmd), shell=True, check=True)
    print(f"Captured: {output_filename} ({os.path.getsize(dest_path)} bytes)")

def run():
    print("Capturing all desktop screens...")
    capture_url(f"{BASE_URL}/", "screenshot_home.png", 1280, 900)
    capture_url(f"{BASE_URL}/predict", "screenshot_predict.png", 1280, 950)
    capture_url(f"{BASE_URL}/performance", "screenshot_performance.png", 1280, 1100)
    capture_url(f"{BASE_URL}/methodology", "screenshot_methodology.png", 1280, 950)
    capture_url(f"{BASE_URL}/about", "screenshot_about.png", 1280, 1000)

    # Test mobile view
    print("Capturing mobile view...")
    capture_url(f"{BASE_URL}/", "screenshot_mobile.png", 375, 812)

    print("All screenshots successfully captured into artifacts directory.")

if __name__ == "__main__":
    run()
