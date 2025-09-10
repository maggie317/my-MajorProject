from tkinter import *
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import pickle
import pandas as pd
import matplotlib.pyplot as plt
from keras.models import model_from_json

# Global variables
image_classifier = None
voice_classifier = None
selected_image_path = None
selected_voice_path = None

# Create main window
main = Tk()
main.title("Deep CNN for Parkinson's Disease Prediction")
main.state('zoomed')  # Maximizing the window

main.config(bg='light gray')

# Title Label
font = ('times', 15, 'bold')
title = Label(main, text="Deep CNN for Parkinson's Disease Prediction")
title.config(bg='powder blue', fg='olive drab', font=font, height=2, width=120)
title.place(x=0, y=5)

# Load ML Models
def loadMLModels():
    global image_classifier, voice_classifier
    with open('model/images_model.json', "r") as json_file:
        image_classifier = model_from_json(json_file.read())
    image_classifier.load_weights("model/images_model_weights.h5")
    
    with open('model/voice_model.json', "r") as json_file:
        voice_classifier = model_from_json(json_file.read())
    voice_classifier.load_weights("model/voice_model_weights.h5")

# Function to select and display image
def selectImage():
    global selected_image_path
    selected_image_path = filedialog.askopenfilename(initialdir="testImages")
    if selected_image_path:
        displayImage(selected_image_path)

# Function to display image with correct size
def displayImage(img_path):
    pil_img = Image.open(img_path)
    pil_img = pil_img.resize((250, 250), Image.Resampling.LANCZOS)
    img_tk = ImageTk.PhotoImage(pil_img)
    image_label.config(image=img_tk, relief="solid", borderwidth=2)
    image_label.image = img_tk
    image_result_label.config(text="Image detected as: ")

# Function to detect image using model
def detectImage():
    if not selected_image_path:
        messagebox.showerror("Error", "Please select an image first.")
        return
    labels = ['Healthy', 'Parkinson']
    img = cv2.resize(cv2.imread(selected_image_path), (64, 64))
    img = np.array(img).reshape(1, 64, 64, 3).astype('float32') / 255.0
    predict = np.argmax(image_classifier.predict(img))
    
    displayImage(selected_image_path)
    image_result_label.config(text=f"Image detected as: {labels[predict]}")

# Function to select voice file
def selectVoice():
    global selected_voice_path
    selected_voice_path = filedialog.askopenfilename(initialdir="testVoice")
    if selected_voice_path:
        voice_file_label.config(text=f"Selected Voice File: {selected_voice_path}")
        voice_result_label.config(text="Voice detected as: ")

# Function to detect voice using model
def detectVoice():
    if not selected_voice_path:
        messagebox.showerror("Error", "Please select a voice file first.")
        return
    labels = ['Healthy', 'Parkinson']
    dataset = pd.read_csv(selected_voice_path).fillna(0)
    X = dataset.values[:, 3:].reshape(dataset.shape[0], dataset.shape[1] - 3, 1, 1)
    predict = np.argmax(voice_classifier.predict(X))
    voice_result_label.config(text=f"Voice detected as: {labels[predict]}")

# Show Training Graph
def graph():
        f = open('model/images_history.pckl', 'rb')
        image = pickle.load(f)
        f.close()

        f = open('model/voice_history.pckl', 'rb')
        voice = pickle.load(f)
        f.close()

        img_accuracy = image['accuracy']
        img_loss = image['loss']

        voice_accuracy = voice['accuracy']
        voice_loss = voice['loss']
        voice_accuracy = voice_accuracy[150:200]
        voice_loss = voice_loss[150:200]

        plt.figure(figsize=(10, 6))
        plt.grid(True)
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy/Loss')
        plt.plot(img_accuracy, 'ro-', color='red')
        plt.plot(img_loss, 'ro-', color='green')
        plt.plot(voice_accuracy, 'ro-', color='blue')
        plt.plot(voice_loss, 'ro-', color='orange')
        plt.legend(['Image DL Training Accuracy', 'Image DL Training Loss', 'Voice DL Training Accuracy', 'Voice DL Training Loss'], loc='upper left')
        plt.title('Image & Voice DL Training Accuracy & Loss Graph')
        plt.show()

# Exit function
def close():
    main.destroy()

# Layout Configuration
button_frame = Frame(main, bg='light gray')
button_frame.place(x=50, y=150)

# Image Display Frame (Fixed Size)
image_frame = Frame(main, bg='light gray', width= 500, height=300, relief="solid", borderwidth=2)
image_frame.place(x=700, y=150)

# Label to show uploaded image (Starts with a Placeholder)
image_label = Label(image_frame, bg='white', width=500, height=300)  
image_label.pack()

# Set a Placeholder Image Before Selection
def setPlaceholderImage():
    placeholder = Image.new("RGB", (250, 250), (255, 255, 255))  # White background
    img_tk = ImageTk.PhotoImage(placeholder)
    image_label.config(image=img_tk)
    image_label.image = img_tk  # Keep reference

setPlaceholderImage()  # Call this at the beginning

# Results Panel (Below Image) - Sky Blue Background
result_frame = Frame(main, bg='sky blue', padx=10, pady=10)  # Set background to sky blue
result_frame.place(x=700, y=460)

image_result_label = Label(result_frame, text="Image detected as: ", font=('times', 12, 'bold'), bg='sky blue', fg='black')
image_result_label.pack(anchor="w", pady=5)
voice_file_label = Label(result_frame, text="Selected Voice File: ", font=('times', 12, 'bold'), bg='sky blue', fg='black')
voice_file_label.pack(anchor="w", pady=5)
voice_result_label = Label(result_frame, text="Voice detected as: ", font=('times', 12, 'bold'), bg='sky blue', fg='black')
voice_result_label.pack(anchor="w", pady=5)


# Buttons
button_font = ('times', 12, 'bold')

Button(button_frame, text="Select Image", command=selectImage, font=button_font, width=50).pack(pady=5)
Button(button_frame, text="Detect Image", command=detectImage, font=button_font, width=50).pack(pady=5)
Button(button_frame, text="Select Voice", command=selectVoice, font=button_font, width=50).pack(pady=5)
Button(button_frame, text="Detect Voice", command=detectVoice, font=button_font, width=50).pack(pady=5)
Button(button_frame, text="Show Training Graph", command=graph, font=button_font, width=50).pack(pady=5)
Button(button_frame, text="Exit", command=close, font=button_font, width=50).pack(pady=5)

# Load models initially
loadMLModels()

# Run GUI loop
main.mainloop()
