from opencv import cv2
import numpy as np
from sklearn import svm
from matplotlib import pyplot as plt

class GestureRecognition:
    def __init__(self):
        self.model = svm.SVC(kernel='linear')

    def extract_features(self, image):
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        # Canny edge detection
        edges = cv2.Canny(blurred, 50, 150)
        # Flatten the edge image to create a feature vector
        features = edges.flatten()
        return features

    def train(self, images, labels):
        feature_vectors = [self.extract_features(img) for img in images]
        self.model.fit(feature_vectors, labels)

    def predict(self, image):
        features = self.extract_features(image)
        return self.model.predict([features])
# Example usage
if __name__ == "__main__":
    # Load training images and labels
    images = [cv2.imread(f'gesture_{i}.jpg') for i in range(1, 6)]
    labels = ['fist', 'open', 'peace', 'thumbs_up', 'thumbs_down']

    # Create gesture recognition model and train it
    gesture_recognition = GestureRecognition()
    gesture_recognition.train(images, labels)

    # Test the model with a new image
    test_image = cv2.imread('test_gesture.jpg')
    prediction = gesture_recognition.predict(test_image)
    print(f'Predicted gesture: {prediction[0]}')
    
    