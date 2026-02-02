# Candy Object Detection with YOLOv11s

This project demonstrates **end-to-end object detection** using YOLOv11s to detect various types of candy.  
It includes model training, evaluation, and deployment via a **Gradio web interface**.

---

## Project Overview

- **Model:** YOLOv11s (Ultralytics)  
- **Goal:** Detect candy types in images, visualize predictions, and deploy on a web interface.  
- **Classes / Labels:**  
  - `MMs_peanut`  
  - `MMs_regular`  
  - `Milky_Way`  
  - `Nerds`  
  - `Airheads`  
  - `Gummy_Worms`  
  - `Skittles`  
  - `Snickers`  
  - `Starburst`  
  - `Three_Musketeers`  
  - `Twizzlers`  

The full **step-by-step workflow**, including dataset preparation, training, and inference, can be found in the [project notebook](https://colab.research.google.com/drive/1HeoFg7-C82Obsjnhg8L_fc2nnM-3Lvmg?usp=sharing).

---



## Deployment

The model is deployed using **Gradio** for web accessibility:

- `app.py` script:
  - Loads `best.pt`  
  - Defines a `detect_objects` function  
  - Builds a Gradio interface for uploading images and displaying predictions  
- You can deploy the project on **Hugging Face Spaces** or any cloud platform that supports Python and Gradio.  

---

## Why `best.pt`?

- Contains the **best-performing weights** from training  
- Ready for **inference and deployment**  
- Ensures **reproducibility** and portfolio-ready results  

---

## Results

- **Overall Metrics:**
  - Precision: 0.927  
  - Recall: 0.925  
  - mAP@0.5: 0.932  
  - mAP@0.5:0.95: 0.858  

- Most candy classes achieved **near-perfect detection**, with minor drops for classes with fewer examples.

---

## Notes

- JSON outputs with **bounding box coordinates, class labels, and confidence scores** can be generated for integration with other applications or frontend frameworks.  
- The notebook contains **full documentation, visualizations, and explanations** for all training and prediction steps.  

---

## Credits

- **Edje Electronics** – Original YOLO tutorial  

