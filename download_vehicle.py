import requests

url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt"
filename = "yolov8n.pt"

print("⬇ Downloading YOLOv8n vehicle model...")
r = requests.get(url, stream=True)

with open(filename, "wb") as f:
    for chunk in r.iter_content(chunk_size=1024):
        if chunk:
            f.write(chunk)

print("✅ Download complete! Saved as", filename)