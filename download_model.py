import urllib.request, sys
url = "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"
print("Downloading emotion-ferplus-8.onnx ...")
urllib.request.urlretrieve(url, "emotion-ferplus-8.onnx")
print("Done.")
