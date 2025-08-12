import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("draw_model.h5")
class_names = ['apple', 'bear','bee','book','cactus', 'cake', 'cat', 'crown', 'envelope','eye', 'fish', 'flower', 'sun']

# drawing canvas
canvas = np.zeros((540, 540), dtype=np.uint8)
drawing = False

# Mouse drawing callback
def draw(event, x, y, flags, param):
    global drawing
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        cv2.circle(canvas, (x, y), 8, 255, -1)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False

cv2.namedWindow("Draw and Predict")
cv2.setMouseCallback("Draw and Predict", draw)

print("\n[INFO] Press:")
print("  'p' to Predict")
print("  'c' to Clear canvas")
print("  'q' to Quit\n")

while True:
    cv2.imshow("Draw and Predict", canvas)
    key = cv2.waitKey(1)

    if key == ord('q'):
        break
    elif key == ord('c'):
        canvas[:] = 0  # clear canvas
    elif key == ord('p'):
        # Preprocess image for prediction
        img = cv2.resize(canvas, (28, 28)).astype('float32') / 255.0
        img = img.reshape(1, 28, 28, 1)
        prediction = model.predict(img)
        class_id = np.argmax(prediction)
        confidence = np.max(prediction) * 100

        print(f"Prediction: {class_names[class_id]} ({confidence:.2f}%)")

cv2.destroyAllWindows()
