import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

IMG_WIDTH = 48
IMG_HEIGHT = 48
COLOR_MODE = "grayscale"
MODEL_PATH = fr"C:\Users\Anurag Lawaniya\Desktop\updating projects\emotion\emotion_detection_model.keras"
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']


print(f"Loading the entire model from: {MODEL_PATH}")
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error: Could not load the model from {MODEL_PATH}.")
    print(f"Please ensure the file exists and is a valid Keras model file (.keras extension).")
    print(f"Details: {e}")
    exit()

model.summary()

def prepare_image_for_prediction(image_path, img_width, img_height, color_mode):

    if not os.path.exists(image_path):
        print(f"Error: Image file not found at {image_path}")
        return None

    if color_mode == "grayscale":
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    else: 
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if img is None:
        print(f"Error: Could not load image from {image_path}. Check file format/corruption.")
        return None

    img = cv2.resize(img, (img_width, img_height))

    img = img.astype('float32') / 255.0

    if color_mode == "grayscale":
        img = np.expand_dims(img, axis=-1)

    img = np.expand_dims(img, axis=0)

    return img

sample_image_path = fr"E:\phone data\phone data\Amer fort\Instagram\IMG_16687726318597744.jpg" 

print(f"\nPreparing image for prediction: {sample_image_path}")
processed_image = prepare_image_for_prediction(sample_image_path, IMG_WIDTH, IMG_HEIGHT, COLOR_MODE)

if processed_image is not None:
    print("Making prediction...")
    predictions = model.predict(processed_image)

    predicted_class_index = np.argmax(predictions[0])
    predicted_emotion = emotion_labels[predicted_class_index]
    confidence = predictions[0][predicted_class_index] * 100

    print(f"\nPrediction Results for '{os.path.basename(sample_image_path)}':")
    print(f"Predicted Emotion: {predicted_emotion} (Confidence: {confidence:.2f}%)")

    print("\nProbabilities for all emotions:")
    for i, prob in enumerate(predictions[0]):
        print(f"  {emotion_labels[i]}: {prob*100:.2f}%")

    plt.figure(figsize=(6, 6))
    display_img = processed_image[0]
    if COLOR_MODE == "grayscale":
        display_img = display_img.squeeze() 
        plt.imshow(display_img, cmap='gray')
    else:
        plt.imshow(display_img) 

    plt.title(f"Predicted: {predicted_emotion} ({confidence:.2f}%)")
    plt.axis('off')
    plt.show()
else:
    print("Image preparation failed. Cannot proceed with prediction.")

