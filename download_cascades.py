import os
import urllib.request

# Folder to save cascade files
folder = "haar cascade files"
os.makedirs(folder, exist_ok=True)

# URLs of Haar cascades
files = {
    "haarcascade_frontalface_alt.xml": "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_alt.xml",
    "haarcascade_lefteye_2splits.xml": "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_lefteye_2splits.xml",
    "haarcascade_righteye_2splits.xml": "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_righteye_2splits.xml",
}

for filename, url in files.items():
    filepath = os.path.join(folder, filename)
    print(f"Downloading {filename}...")
    urllib.request.urlretrieve(url, filepath)
    print(f"Saved to {filepath}")

print("All cascade files downloaded successfully.")
