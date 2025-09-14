import gradio as gr
from PIL import Image
import numpy as np
import tempfile
from contour_table_detector import ContourTableDetector  
from preprocess import preprocess_image  

def process_image(uploaded_image: Image.Image):

    preprocessed_img = preprocess_image(uploaded_image)


    import cv2
    gray = cv2.cvtColor(preprocessed_img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)


    detector = ContourTableDetector(thresh, preprocessed_img)
    detector.crop_each_bounding_box_and_ocr()

    display_img = Image.fromarray(preprocessed_img[:, :, ::-1])

    tmp_csv = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    detector.generate_csv_file(tmp_csv.name)

    return display_img, tmp_csv.name


iface = gr.Interface(
    fn=process_image,
    inputs=gr.Image(type="pil"),
    outputs=[gr.Image(type="pil"), gr.File(file_types=[".csv"])],
    title="Scan2Sheet OCR",
    description="Upload an image of a table. The app extracts text and outputs a CSV."
)

if __name__ == "__main__":
    iface.launch()
