import os
from tkinter import messagebox, filedialog
from tkinter import *
import tkinter as tk
from PIL import Image, ImageTk
import cv2
import numpy as np
from keras.models import model_from_json
import pickle
import pandas as pd
import matplotlib.pyplot as plt

print("Current Working Directory:", os.getcwd())

os.chdir(os.path.dirname(os.path.abspath(__file__)))
print("Updated Working Directory:", os.getcwd())

# Initialize the main window
main = tk.Tk()
main.title("Deep CNN for Parkinson's Disease Prediction through Image and Speech Data Analysis")
main.geometry("1300x1100")
main.configure(bg='#f0f0f0')

# Create a Canvas for scrolling
canvas = Canvas(main, bg='#f0f0f0')
canvas.pack(side=LEFT, fill=BOTH, expand=True)

# Add a Scrollbar to the Canvas
scrollbar = Scrollbar(main, orient = VERTICAL, command = canvas.yview)
scrollbar.pack(side = RIGHT, fill = Y)

# Configure the Canvas to work with the Scrollbar
canvas.configure(yscrollcommand=scrollbar.set)
canvas.bind(
    "<Configure>",
    lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
)

# Create a Frame inside the Canvas to hold all widgets
main_frame = Frame(canvas, bg='#f0f0f0')
canvas.create_window((0, 0), window=main_frame, anchor="nw")

# Function to update the scroll region when the frame size changes
def on_frame_configure(event):
    canvas.configure(scrollregion=canvas.bbox("all"))

main_frame.bind("<Configure>", on_frame_configure)

# Global variables
global filename, voice_filename
global voice_classifier, image_classifier
global img_label, voice_label, image_result_label, voice_result_label

# Load ML models
def loadMLModels():
    global voice_classifier, image_classifier
    try:
        # Load image model
        with open('model/images_model.json', "r") as json_file:
            loaded_model_json = json_file.read()
            image_classifier = model_from_json(loaded_model_json)
        json_file.close()    
        image_classifier.load_weights("model/images_model_weights.h5")
        image_classifier._make_predict_function()

        # Load voice model
        with open('model/voice_model.json', "r") as json_file:
            loaded_model_json = json_file.read()
            voice_classifier = model_from_json(loaded_model_json)
        json_file.close()    
        voice_classifier.load_weights("model/voice_model_weights.h5")
        voice_classifier._make_predict_function()       
    except Exception as e:
        messagebox.showerror("Error", f"Failed to load models. Error: {str(e)}")

# Function to select an image
def selectImage():
    global filename, img_label, voice_label, voice_result_label
    filename = filedialog.askopenfilename(initialdir="./testImages", title="Select an Image", filetypes=(("Image files", "*.jpg *.jpeg *.png"), ("All files", "*.*")))
    if filename:
        print("Selected Image Path:", filename)  # Debug message
        # Clear voice results
        voice_label.config(text="Voice Data Samples will appear here")
        voice_result_label.config(text="Voice Prediction Result will appear here")

        # Display the selected image
        image = cv2.imread(filename)
        if image is None:
            messagebox.showerror("Error", "Unable to load the selected image. Please check the file path.")
            return
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img = cv2.resize(image, (500, 400))
        img = Image.fromarray(img)
        img = ImageTk.PhotoImage(img)
        img_label.config(image=img)
        img_label.image = img
        img_label.pack()

# Function to predict the selected image
def predictImage():
    global filename, image_classifier, image_result_label
    if not filename:
        messagebox.showerror("Error", "Please select an image first!")
        return

    labels = ['Healthy', 'Parkinson']
    try:
        image = cv2.imread(filename)
        if image is None:
            messagebox.showerror("Error", "Unable to load the selected image. Please check the file path.")
            return
        img = cv2.resize(image, (64, 64))
        im2arr = np.array(img)
        im2arr = im2arr.reshape(1, 64, 64, 3)
        img = np.asarray(im2arr)
        img = img.astype('float32')
        img = img / 255
        preds = image_classifier.predict(img)
        predict = np.argmax(preds)

        # Display the prediction result
        image_result_label.config(text=f"Image Prediction Result: {labels[predict]}", fg="green")
        image_result_label.pack()
    except Exception as e:
        messagebox.showerror("Error", f"Failed to predict image. Error: {str(e)}")

# Function to select a voice data file
def selectVoice():
    global voice_filename, voice_label, img_label, image_result_label
    
    # Open file dialog to select a voice data file
    voice_filename = filedialog.askopenfilename(
        initialdir="./testVoice", 
        title="Select a Voice Data File", 
        filetypes=(("Text files", "*.txt"), ("CSV files", "*.csv"), ("All files", "*.*"))
    )
    
    if voice_filename:
        print("Selected Voice Data Path:", voice_filename)  # Debug message
        
        # Clear image results
        img_label.config(image=None)
        image_result_label.config(text="Image Prediction Result will appear here")

        # Display the selected voice data samples
        try:
            # Load the CSV file (even if it has a .txt extension)
            dataset = pd.read_csv(voice_filename, delimiter=',')
            dataset.fillna(0, inplace=True)  # Fill missing values with 0
            
            # Display the first few rows of the dataset
            voice_label.config(text="Voice Data Samples:\n\n" + str(dataset.head()))
            voice_label.pack()
        except Exception as e:
            messagebox.showerror("Error", f"Unable to load the selected voice data file. Error: {str(e)}")
    else:
        print("No file selected.")  # Debug message

# Function to predict the selected voice data
def predictVoice():
    global voice_filename, voice_classifier, voice_result_label
    if not voice_filename:
        messagebox.showerror("Error", "Please select a voice data file first!")
        return

    labels = ['Healthy', 'Parkinson']
    try:
        # Load the CSV file (even if it has a .txt extension)
        dataset = pd.read_csv(voice_filename, delimiter=',')
        dataset.fillna(0, inplace=True)  # Fill missing values with 0
        dataset = dataset.values  # Convert to NumPy array
        
        # Extract features (skip the first 3 columns: ID, Recording, Gender)
        X = dataset[:, 3:dataset.shape[1]]
        print("Shape of X before reshaping:", X.shape)  # Debugging

        # Reshape data based on model input requirements
        X = X.reshape(X.shape[0], X.shape[1], 1, 1)  # Adjust reshaping as needed
        print("Shape of X after reshaping:", X.shape)  # Debugging

        X = X.astype('float32')  # Ensure data type is float32
        X = X / np.max(X)  # Normalize data (if required)

        # Predict
        predict = voice_classifier.predict(X)
        predict = np.argmax(predict, axis=1)  # Get the predicted class
        voice_result_label.config(text=f"Voice Prediction Result: {labels[predict[0]]}", fg="green")
        voice_result_label.pack()
    except Exception as e:
        messagebox.showerror("Error", f"Unable to process the selected voice data file. Error: {str(e)}")

# Function to display the performance graph
def graph():
    try:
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
    except Exception as e:
        messagebox.showerror("Error", f"Unable to load the performance graph data. Error: {str(e)}")

# Function to close the application
def close():
    main.destroy()

# Title label
font = ('Helvetica', 20, 'bold')
title = Label(main_frame, text="Deep CNN for Parkinson's Disease Prediction through Image and Speech Data Analysis")
title.config(bg='#4CAF50', fg='white')  
title.config(font=font)           
title.config(height=3, width=120)       
title.pack()

# Frame for image processing
image_frame = Frame(main_frame, bg='#f0f0f0')
image_frame.pack(pady=10, fill=X)

selectImageButton = Button(image_frame, text="Select Image", command=selectImage, bg='#2196F3', fg='white', font=('Helvetica', 12, 'bold'))
selectImageButton.pack(side=LEFT, padx=10)

predictImageButton = Button(image_frame, text="Predict Image", command=predictImage, bg='#2196F3', fg='white', font=('Helvetica', 12, 'bold'))
predictImageButton.pack(side=LEFT, padx=10)

# Frame for voice processing
voice_frame = Frame(main_frame, bg='#f0f0f0')
voice_frame.pack(pady=10, fill=X)

selectVoiceButton = Button(voice_frame, text="Select Voice Data", command=selectVoice, bg='#2196F3', fg='white', font=('Helvetica', 12, 'bold'))
selectVoiceButton.pack(side=LEFT, padx=10)

predictVoiceButton = Button(voice_frame, text="Predict Voice Data", command=predictVoice, bg='#2196F3', fg='white', font=('Helvetica', 12, 'bold'))
predictVoiceButton.pack(side=LEFT, padx=10)

# Label to display the selected image
img_label = Label(main_frame, bg='#f0f0f0')
img_label.pack(pady=10)

# Label to display image prediction result
image_result_label = Label(main_frame, text="Image Prediction Result will appear here", bg='#f0f0f0', font=('Helvetica', 12))
image_result_label.pack(pady=10)

# Label to display voice data samples
voice_label = Label(main_frame, text="Voice Data Samples will appear here", bg='#f0f0f0', font=('Helvetica', 12))
voice_label.pack(pady=10)

# Label to display voice prediction result
voice_result_label = Label(main_frame, text="Voice Prediction Result will appear here", bg='#f0f0f0', font=('Helvetica', 12))
voice_result_label.pack(pady=10)

# Buttons for graph and exit
button_frame = Frame(main_frame, bg='#f0f0f0')
button_frame.pack(pady=10, fill=X)

graphButton = Button(button_frame, text="Deep Learning Performance Graph", command=graph, bg='#2196F3', fg='white', font=('Helvetica', 12, 'bold'))
graphButton.pack(side=LEFT, padx=10)

exitButton = Button(button_frame, text="Exit", command=close, bg='#f44336', fg='white', font=('Helvetica', 12, 'bold'))
exitButton.pack(side=LEFT, padx=10)

# Load ML models
loadMLModels()

# Start the main loop
main.mainloop()