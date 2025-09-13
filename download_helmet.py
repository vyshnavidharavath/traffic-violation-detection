import requests

# Direct link to helmet.pt from GitHub repo
url = "https://github.com/Vansh2693/Helmet_Detection_OpenCV/raw/main/helmet.pt"

# Save location
filename = "helmet.pt"

print("Downloading helmet.pt ...")
r = requests.get(url, stream=True)

with open(filename, "wb") as f:
    for chunk in r.iter_content(chunk_size=1024):
        if chunk:
            f.write(chunk)

print("✅ Download complete! Saved as", filename)