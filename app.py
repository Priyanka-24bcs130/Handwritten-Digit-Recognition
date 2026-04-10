import gradio as gr
import tensorflow as tf
import numpy as np

print("Loading trained model...")
try:
    model = tf.keras.models.load_model('mnist_cnn.keras')
except Exception as e:
    print(f"Error loading model: {e}")
    print("Please run `python train_model.py` first to generate the model.")
    exit(1)

def predict_digit(image):
    if image is None:
        return "Please draw a digit."
        
    if isinstance(image, dict):
        image = image.get('composite', image.get('image', image))
    
    if image is None or not hasattr(image, 'shape'):
        return "Please draw a digit."

    
    if len(image.shape) == 3 and image.shape[2] >= 3:
        if image.shape[2] == 4 and np.mean(image[:, :, 3]) < 128 and np.max(image[:, :, 3]) > 0:
            img = image[:, :, 3]
        else:
            img = np.dot(image[...,:3], [0.2989, 0.5870, 0.1140])
                img = 255.0 - img
    elif len(image.shape) == 3 and image.shape[2] == 1:
        img = np.squeeze(image, axis=-1)
        if np.mean(img) > 128: 
            img = 255.0 - img
    else:
        img = image
        if np.mean(img) > 128: 
            img = 255.0 - img
    if np.max(img) == 0:
        return "Please draw a digit."
        
    img = np.where(img > 20, 255.0, 0.0)
    non_empty_columns = np.where(img.max(axis=0) > 0)[0]
    non_empty_rows = np.where(img.max(axis=1) > 0)[0]
    
    if len(non_empty_columns) == 0 or len(non_empty_rows) == 0:
        return "Please draw a digit."
        
    left, right = non_empty_columns[0], non_empty_columns[-1]
    top, bottom = non_empty_rows[0], non_empty_rows[-1]

    cropped = img[top:bottom+1, left:right+1]
    height, width = cropped.shape
    if height > width:
        new_height = 20
        new_width = int((width / height) * 20)
    else:
        new_width = 20
        new_height = int((height / width) * 20)
    new_width = max(1, new_width)
    new_height = max(1, new_height)
    
    cropped = tf.expand_dims(cropped, axis=-1)
    resized = tf.image.resize(cropped, [new_height, new_width]).numpy()[:, :, 0]
    
   
    final_img = np.zeros((28, 28))
    pad_y = (28 - new_height) // 2
    pad_x = (28 - new_width) // 2
    
    final_img[pad_y:pad_y + new_height, pad_x:pad_x + new_width] = resized
    
    
    final_img = final_img / 255.0

    
   
    img = img / 255.0
    
    
    prediction = model.predict(np.expand_dims(final_img, axis=(0, -1)))[0]
    
    
    confidences = {str(i): float(prediction[i]) for i in range(10)}
    return confidences


demo = gr.Interface(
    fn=predict_digit,
    inputs=gr.Sketchpad(type="numpy"),
    outputs=gr.Label(num_top_classes=3),
    title="Handwritten Digit Recognition",
    description="Draw a digit (0-9) on the canvas below and the Convolutional Neural Network will predict what it is.",
    theme="default"
)

if __name__ == "__main__":
    demo.launch()
