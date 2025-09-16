import cv2
import numpy as np
from keras.models import load_model
from keras.preprocessing.image import img_to_array

# Load pre-trained emotion detection model
classifier = load_model('model.h5')
print("✅ Loaded model with expected input shape:", classifier.input_shape)

# Load Haar cascade for face detection
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Emotion labels (must match model training order)
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Start video capture
cap = cv2.VideoCapture(0)

# Create and place window
cv2.namedWindow("Emotion Recognition", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Emotion Recognition", 640, 480)
cv2.moveWindow("Emotion Recognition", 100, 100)

while True:
    ret, frame = cap.read()
    if not ret:
        print("🔴 Failed to capture frame")
        break

    # Convert to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        roi_color = frame[y:y + h, x:x + w]
        roi_color = cv2.resize(roi_color, (64, 64), interpolation=cv2.INTER_AREA)

        if np.sum([roi_color]) != 0:
            roi_color = roi_color.astype("float") / 255.0
            roi_color = img_to_array(roi_color)
            roi_color = np.expand_dims(roi_color, axis=0)
        

            # Predict emotion
            preds = classifier.predict(roi_color, verbose=0)[0]
            print("Prediction scores:", preds)

            label = emotion_labels[preds.argmax()]
            label_position = (x, y - 10)

            # Draw rectangle and label
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(frame, label, label_position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Show frame
    cv2.imshow("Emotion Recognition", frame)

    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release camera and destroy windows
cap.release()
cv2.destroyAllWindows()
