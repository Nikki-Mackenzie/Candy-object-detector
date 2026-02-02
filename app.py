import gradio as gr
import cv2
import numpy as np
from ultralytics import YOLO

# Load model (make sure best.pt is in the same directory)
model = YOLO("best.pt")


def detect_objects(image):
    """
    image: numpy array from Gradio
    returns: annotated image, JSON detections
    """
    results = model(image)

    annotated_image = results[0].plot()

    detections = []

    for box in results[0].boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        detections.append({
            "class_id": class_id,
            "class_name": model.names[class_id],
            "confidence": round(confidence, 4),
            "bbox": {
                "x_min": int(x1),
                "y_min": int(y1),
                "x_max": int(x2),
                "y_max": int(y2)
            }
        })

    return annotated_image, detections


demo = gr.Interface(
    fn=detect_objects,
    inputs=gr.Image(type="numpy", label="Upload Image"),
    outputs=[
        gr.Image(label="Detections"),
        gr.JSON(label="Prediction Data")
    ],
    title="Candy Object Detection",
    description="YOLO-based candy detector returning bounding boxes, classes, and confidence scores.",
    allow_flagging="never"
)

# IMPORTANT: no share=True on HF Spaces
demo.launch()
