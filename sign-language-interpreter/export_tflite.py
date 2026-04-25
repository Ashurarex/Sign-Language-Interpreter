import joblib
import numpy as np
import os
import json

try:
    import tensorflow as tf
except ImportError:
    print("TensorFlow is not installed. Please install it using: pip install tensorflow")
    exit(1)

def export_model():
    model_path = 'letter_model_bimanual.pkl'
    
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found. Please run letter_interpreter.py first to generate the model.")
        return

    print("1. Loading Scikit-Learn model...")
    sklearn_model = joblib.load(model_path)
    
    # Scikit-learn Logistic Regression weights are (n_classes, n_features)
    # Keras expects (n_features, n_classes)
    weights = sklearn_model.coef_.T
    biases = sklearn_model.intercept_
    classes = sklearn_model.classes_.tolist()
    
    n_features = weights.shape[0]
    n_classes = weights.shape[1]
    
    print(f"   Detected {n_features} features (84 for bimanual) and {n_classes} classes.")
    
    print("2. Creating equivalent TensorFlow/Keras model...")
    # Logistic Regression is mathematically equivalent to a single Dense layer with Softmax activation
    keras_model = tf.keras.Sequential([
        tf.keras.layers.InputLayer(input_shape=(n_features,)),
        tf.keras.layers.Dense(n_classes, activation='softmax')
    ])
    
    # Transfer the learned weights over to the neural network
    keras_model.set_weights([weights, biases])
    
    print("3. Converting to TensorFlow Lite format...")
    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    
    # Optimize for mobile (quantization can be added here later if needed)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    
    # Save the model
    tflite_filename = "signify_bimanual.tflite"
    with open(tflite_filename, "wb") as f:
        f.write(tflite_model)
    print(f"   Success! Saved TFLite model to {tflite_filename}")
    
    # Save the label mapping so the Android app knows which index = which letter
    labels_filename = "signify_labels.txt"
    with open(labels_filename, "w") as f:
        for c in classes:
            f.write(f"{c}\n")
    print(f"   Success! Saved class labels to {labels_filename}")
    print("\nYou are now ready for Android integration!")

if __name__ == "__main__":
    export_model()
