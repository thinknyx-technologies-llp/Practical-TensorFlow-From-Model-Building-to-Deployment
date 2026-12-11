from PIL import Image
import numpy as np
import json

image_path = "/home/ubuntu/no3.png"

# Same preprocessing as your Colab code
image = Image.open(image_path).convert("L").resize((28, 28))
image_array = np.array(image)

if image_array.mean() > 127:
    image_array = 255 - image_array

image_array = image_array.astype("float32") / 255.0
image_input = np.expand_dims(image_array, axis=(0, -1))

# Save in TensorFlow Serving REST API format
with open("/home/ubuntu/mnist_request.json", "w") as f:
    json.dump({"instances": image_input.tolist()}, f)

print("Preprocessing complete!")
print("Input shape:", image_input.shape)