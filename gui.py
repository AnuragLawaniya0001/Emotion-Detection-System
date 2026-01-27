import tkinter as tk
from tkinter import filedialog, Label, Button, messagebox 
import tensorflow as tf 
from PIL import Image, ImageTk
import numpy as np
import cv2
import os 


IMG_WIDTH = 48
IMG_HEIGHT = 48
COLOR_MODE = "grayscale" 
MODEL_PATH = fr"C:\Users\Anurag Lawaniya\Desktop\updating projects\emotion\emotion_detection_model.keras" 

EMOTIONS_LIST = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]


try:
    facec = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
    if facec.empty():
        raise IOError("Could not load Haar cascade. Check file path.")
except IOError as e:
    messagebox.showerror("Error", f"Failed to load face cascade: {e}\nPlease ensure 'haarcascade_frontalface_default.xml' is in the correct directory.")
    facec = None

model = None 
print(f"Loading the entire model from: {MODEL_PATH}")
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully.")
    model.summary()
except Exception as e:
    messagebox.showerror("Model Load Error", f"Could not load the model from {MODEL_PATH}.\n"
                                          f"Please ensure the file exists and is a valid Keras model file (.keras extension).\n"
                                          f"Details: {e}")
    print(f"Error loading model: {e}")
   

top = tk.Tk()
top.geometry('800x600')
top.title('Emotion Detector')
top.configure(background='#CDCDCD')

label1 = Label(top, background='#CDCDCD', font=('arial', 15, 'bold'))
sign_image = Label(top)

def Detect(file_path):
    if model is None:
        messagebox.showwarning("Model Not Loaded", "The emotion detection model could not be loaded. Please check the console for errors.")
        label1.configure(foreground="#011638", text="Model not loaded")
        return
    if facec is None:
        messagebox.showwarning("Face Detector Not Loaded", "The face detection cascade could not be loaded.")
        label1.configure(foreground="#011638", text="Face detector not loaded")
        return

    image = cv2.imread(file_path)
    if image is None:
        messagebox.showerror("Image Error", "Could not read image file. Please check the file format and path.")
        label1.configure(foreground="#011638", text="Could not read image")
        return

    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = facec.detectMultiScale(gray_image, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    print(f"Detected faces: {faces}")

    try:
        
        x, y, w, h = faces[0]
        fc = gray_image[y:y+h, x:x+w]
        roi = cv2.resize(fc, (IMG_WIDTH, IMG_HEIGHT))
        roi = roi.astype('float32') / 255.0
        roi = np.expand_dims(roi, axis=0)
        
        if COLOR_MODE == "grayscale":
            roi = np.expand_dims(roi, axis=-1)
        elif COLOR_MODE == "rgb":
            roi = cv2.cvtColor(roi, cv2.COLOR_GRAY2RGB) 
            roi = np.expand_dims(roi, axis=0) 

        
        preds = model.predict(roi)
        
        pred_class = EMOTIONS_LIST[np.argmax(preds[0])]
        confidence = np.max(preds[0]) * 100

        label1.configure(foreground="#011638", text=f"Predicted Emotion: {pred_class} ")
        print(f"Predicted Emotion is {pred_class} with confidence {confidence:.2f}%")

        display_image = cv2.imread(file_path)
        if display_image is not None:
            cv2.rectangle(display_image, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(display_image, pred_class, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
            
            display_image = cv2.cvtColor(display_image, cv2.COLOR_BGR2RGB)
            display_image = Image.fromarray(display_image)
            display_image.thumbnail(((top.winfo_width() / 2.25), (top.winfo_height() / 2.25)))
            im = ImageTk.PhotoImage(display_image)

            sign_image.configure(image=im)
            sign_image.image = im 

    except Exception as e:
        messagebox.showerror("Prediction Error", f"An error occurred during prediction: {e}")
        print(f"Error during prediction: {e}")
        label1.configure(foreground="#011638", text="Unable to detect emotion")


def show_Detect_button(file_path):
    detect_b = Button(top, text="Detect Emotion", command=lambda: Detect(file_path), padx=10, pady=5)
    detect_b.configure(background="#364156", foreground='white', font=('arial', 10, 'bold'))
    detect_b.place(relx=0.79, rely=0.46)

def upload_image():
    try:
        file_path = filedialog.askopenfilename()
        if not file_path:
            return
        
        uploaded = Image.open(file_path)
        uploaded.thumbnail(((top.winfo_width() / 2.25), (top.winfo_height() / 2.25)))
        im = ImageTk.PhotoImage(uploaded)

        sign_image.configure(image=im)
        sign_image.image = im  
        label1.configure(text='') 
        show_Detect_button(file_path)
    except Exception as e:
        messagebox.showerror("Upload Error", f"Error uploading image: {e}")
        print(f"Error uploading image: {e}")

upload = Button(top, text="Upload Image", command=upload_image, padx=10, pady=5)
upload.configure(background="#364156", foreground='white', font=('arial', 20, 'bold'))
upload.pack(side='bottom', pady=50)
sign_image.pack(side='bottom', expand=True)
label1.pack(side='bottom', expand=True)
heading = Label(top, text='Emotion Detector', pady=20, font=('arial', 25, 'bold'))
heading.configure(background='#CDCDCD', foreground="#364156")
heading.pack()

top.mainloop()
