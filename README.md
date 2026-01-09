# Face Mask Detection System

This project detects whether a person is wearing a face mask or not using CNN and OpenCV.

## Technologies Used
- Python
- TensorFlow / Keras
- OpenCV
- CNN

## Features
- Real-time face mask detection using webcam
- Face mask detection on images
- Bounding boxes with labels

## How to Run

1. Install dependencies:
   pip install tensorflow opencv-python numpy

2. Train the model:
   python train_model.py

3. Run webcam detection:
   python detect_mask.py

4. Run image detection:
   python detect_mask_image.py

---

## Dataset
The dataset contains two categories:
- **with_mask** – images of people wearing masks
- **without_mask** – images of people not wearing masks

The model learns the difference between these two classes.

---

## How the System Works

1. **Data Loading** – Images are loaded and resized.
2. **Model Training** – CNN is trained to classify Mask / No Mask.
3. **Face Detection** – OpenCV Haar Cascade detects faces.
4. **Prediction** – Each face is passed to the CNN model.
5. **Output** – Bounding box and label are shown on the face.

---

## Features
- Real-time face mask detection using webcam  
- Face mask detection on images  
- Bounding boxes with labels  
- Simple and easy to use  

---

## Accuracy Improvement Techniques
- Image normalization  
- Dropout layer to avoid overfitting  
- Multiple training epochs  
- Proper dataset labeling  


