import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image

# Load model
model = tf.keras.models.load_model("model/tourism_classifier.h5")

# Must match training order
class_names = ['animal', 'food', 'nature', 'sports and activites']

def preprocess_image(image):
    image = image.resize((224, 224))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

def predict(image):
    image = preprocess_image(image)
    preds = model.predict(image)[0]
    return {class_names[i]: float(preds[i]) for i in range(len(class_names))}

iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload an image"),
    outputs=gr.Label(num_top_classes=4),
    title="Touristic Image Classifier",
    description="Classifies images into Animal, Food, Nature, or Sports & Activities."
)

iface.launch()
