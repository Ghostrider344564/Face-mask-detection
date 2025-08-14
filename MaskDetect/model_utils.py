import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
import numpy as np
import cv2
from PIL import Image

def create_face_mask_model():
    """
    Create a face mask detection model based on MobileNetV2
    """
    # Load pre-trained MobileNetV2 model
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )
    
    # Freeze the base model initially
    base_model.trainable = False
    
    # Add custom classification head
    inputs = keras.Input(shape=(224, 224, 3))
    x = base_model(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.2)(x)
    
    # Binary classification: mask vs no mask
    outputs = Dense(1, activation='sigmoid', name='predictions')(x)
    
    model = Model(inputs, outputs)
    
    # Compile the model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def preprocess_image(image):
    """
    Preprocess image for model prediction
    
    Args:
        image: numpy array or PIL image
        
    Returns:
        preprocessed image ready for model input
    """
    # Convert to PIL Image if numpy array
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    
    # Resize to model input size
    image = image.resize((224, 224))
    
    # Convert to numpy array
    img_array = np.array(image)
    
    # Ensure 3 channels (RGB)
    if len(img_array.shape) == 2:  # Grayscale
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    elif img_array.shape[2] == 4:  # RGBA
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
    
    # Normalize pixel values to [0, 1]
    img_array = img_array.astype(np.float32) / 255.0
    
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array

def fine_tune_model(model, unfreeze_layers=100):
    """
    Fine-tune the model by unfreezing some layers
    
    Args:
        model: compiled model
        unfreeze_layers: number of top layers to unfreeze
    """
    # Unfreeze the top layers of the base model
    model.layers[1].trainable = True
    
    # Fine-tune from this layer onwards
    fine_tune_at = len(model.layers[1].layers) - unfreeze_layers
    
    # Freeze all the layers before the `fine_tune_at` layer
    for layer in model.layers[1].layers[:fine_tune_at]:
        layer.trainable = False
    
    # Use a lower learning rate for fine-tuning
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001/10),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def evaluate_model_performance(model, test_data, test_labels):
    """
    Evaluate model performance and return metrics
    
    Args:
        model: trained model
        test_data: test images
        test_labels: test labels
        
    Returns:
        dictionary with performance metrics
    """
    # Make predictions
    predictions = model.predict(test_data)
    predicted_classes = (predictions > 0.5).astype(int)
    
    # Calculate metrics
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
    
    accuracy = accuracy_score(test_labels, predicted_classes)
    precision = precision_score(test_labels, predicted_classes)
    recall = recall_score(test_labels, predicted_classes)
    f1 = f1_score(test_labels, predicted_classes)
    cm = confusion_matrix(test_labels, predicted_classes)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm
    }

def save_model(model, filepath):
    """
    Save the trained model
    
    Args:
        model: trained model
        filepath: path to save the model
    """
    model.save_weights(filepath)
    print(f"Model saved to {filepath}")

def load_model_weights(model, filepath):
    """
    Load model weights
    
    Args:
        model: model architecture
        filepath: path to model weights
        
    Returns:
        model with loaded weights
    """
    try:
        model.load_weights(filepath)
        print(f"Model weights loaded from {filepath}")
        return model
    except Exception as e:
        print(f"Error loading model weights: {str(e)}")
        return model
