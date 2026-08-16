import cv2, numpy as np
net = cv2.dnn.readNetFromONNX("emotion-ferplus-8.onnx")
# Dummy forward pass: FER+ expects 1x1x64x64 float32
blob = np.zeros((1, 1, 64, 64), dtype=np.float32)
net.setInput(blob)
out = net.forward()
print("output shape:", out.shape)   # should be (1, 8)
print("layer names:", net.getLayerNames()[:5])
