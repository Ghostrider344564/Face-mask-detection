"""
Training script for face mask detection model

This script demonstrates how to train a face mask detection model.
In a real-world scenario, you would need a dataset of images with faces
labeled as "with mask" and "without mask".

For demonstration purposes, this script shows the training pipeline
but uses synthetic data. In production, you would replace this with
real face mask datasets.
"""

import tensorflow as tf
from tensorflow import keras
import numpy as np
import os
import cv2
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from model_utils import create_face_mask_model, preprocess_image, fine_tune_model, save_model
import argparse

# Set random seeds for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

def create_synthetic_dataset(num_samples=1000):
    """
    Create a synthetic dataset for demonstration purposes.
    In a real scenario, you would load actual face mask images.
    
    Args:
        num_samples: number of samples to generate
        
    Returns:
        X: images array
        y: labels array (0: no mask, 1: mask)
    """
    print("⚠️  Creating synthetic dataset for demonstration.")
    print("   In production, replace this with real face mask data.")
    
    X = []
    y = []
    
    # Generate synthetic data
    for i in range(num_samples):
        # Create random image (224, 224, 3)
        img = np.random.rand(224, 224, 3) * 255
        img = img.astype(np.uint8)
        
        # Random label (0 or 1)
        label = np.random.randint(0, 2)
        
        # Simple pattern to differentiate classes
        if label == 1:  # With mask
            # Add a simple rectangular pattern to simulate mask
            img[150:200, 50:174, :] = [200, 200, 200]  # Light gray rectangle
        
        X.append(img)
        y.append(label)
    
    return np.array(X), np.array(y)

def load_real_dataset(data_dir):
    """
    Load a real dataset from directory structure:
    data_dir/
    ├── with_mask/
    │   ├── image1.jpg
    │   ├── image2.jpg
    │   └── ...
    └── without_mask/
    │   ├── image1.jpg
    │   ├── image2.jpg
    │   └── ...
    
    Args:
        data_dir: path to dataset directory
        
    Returns:
        X: images array
        y: labels array
    """
    X = []
    y = []
    
    # Load images with masks (label = 1)
    mask_dir = os.path.join(data_dir, 'with_mask')
    if os.path.exists(mask_dir):
        for filename in os.listdir(mask_dir):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(mask_dir, filename)
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, (224, 224))
                    X.append(img)
                    y.append(1)
    
    # Load images without masks (label = 0)
    no_mask_dir = os.path.join(data_dir, 'without_mask')
    if os.path.exists(no_mask_dir):
        for filename in os.listdir(no_mask_dir):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(no_mask_dir, filename)
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, (224, 224))
                    X.append(img)
                    y.append(0)
    
    if not X:
        print(f"No images found in {data_dir}. Using synthetic data instead.")
        return create_synthetic_dataset()
    
    return np.array(X), np.array(y)

def prepare_data(X, y, test_size=0.2, validation_size=0.1):
    """
    Prepare training, validation, and test sets
    
    Args:
        X: images array
        y: labels array
        test_size: proportion of test set
        validation_size: proportion of validation set
        
    Returns:
        train, validation, and test sets
    """
    # Normalize images to [0, 1]
    X = X.astype(np.float32) / 255.0
    
    # Split into train and test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    # Split train into train and validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=validation_size/(1-test_size), 
        random_state=42, stratify=y_train_val
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def create_data_augmentation():
    """
    Create data augmentation pipeline
    """
    return tf.keras.Sequential([
        keras.layers.RandomFlip('horizontal'),
        keras.layers.RandomRotation(0.1),
        keras.layers.RandomZoom(0.1),
        keras.layers.RandomBrightness(0.1),
        keras.layers.RandomContrast(0.1),
    ])

def plot_training_history(history):
    """
    Plot training history
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot accuracy
    axes[0].plot(history.history['accuracy'], label='Training Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot loss
    axes[1].plot(history.history['loss'], label='Training Loss')
    axes[1].plot(history.history['val_loss'], label='Validation Loss')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()

def evaluate_model(model, X_test, y_test):
    """
    Evaluate model performance
    """
    # Make predictions
    y_pred_prob = model.predict(X_test)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    # Print classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Mask', 'Mask']))
    
    # Print confusion matrix
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    # Calculate and print accuracy
    accuracy = np.mean(y_pred == y_test)
    print(f"\nTest Accuracy: {accuracy:.4f}")
    
    return accuracy, y_pred_prob, y_pred

def main():
    parser = argparse.ArgumentParser(description='Train face mask detection model')
    parser.add_argument('--data_dir', type=str, help='Path to dataset directory')
    parser.add_argument('--epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='Learning rate')
    parser.add_argument('--fine_tune', action='store_true', help='Enable fine-tuning')
    
    args = parser.parse_args()
    
    print("🚀 Starting face mask detection model training...")
    
    # Load or create dataset
    if args.data_dir and os.path.exists(args.data_dir):
        print(f"Loading dataset from {args.data_dir}...")
        X, y = load_real_dataset(args.data_dir)
    else:
        print("Creating synthetic dataset for demonstration...")
        X, y = create_synthetic_dataset(2000)
    
    print(f"Dataset size: {len(X)} images")
    print(f"Classes distribution: {np.bincount(y)}")
    
    # Prepare data
    X_train, X_val, X_test, y_train, y_val, y_test = prepare_data(X, y)
    
    print(f"Training set: {len(X_train)} images")
    print(f"Validation set: {len(X_val)} images")
    print(f"Test set: {len(X_test)} images")
    
    # Create model
    print("\n🏗️  Creating model...")
    model = create_face_mask_model()
    model.summary()
    
    # Create data augmentation
    data_augmentation = create_data_augmentation()
    
    # Add data augmentation to model
    model_with_aug = tf.keras.Sequential([
        data_augmentation,
        model
    ])
    
    # Compile model
    model_with_aug.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    # Define callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7
        ),
        keras.callbacks.ModelCheckpoint(
            'best_model.h5',
            monitor='val_accuracy',
            save_best_only=True,
            save_weights_only=True
        )
    ]
    
    # Train model
    print("\n🎯 Training model...")
    history = model_with_aug.fit(
        X_train, y_train,
        batch_size=args.batch_size,
        epochs=args.epochs,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )
    
    # Fine-tune if requested
    if args.fine_tune:
        print("\n🔧 Fine-tuning model...")
        model_fine_tuned = fine_tune_model(model_with_aug)
        
        # Train for a few more epochs with lower learning rate
        history_fine = model_fine_tuned.fit(
            X_train, y_train,
            batch_size=args.batch_size,
            epochs=10,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
    
    # Evaluate model
    print("\n📊 Evaluating model...")
    accuracy, y_pred_prob, y_pred = evaluate_model(model, X_test, y_test)
    
    # Save model
    print("\n💾 Saving model...")
    save_model(model, 'face_mask_model.h5')
    
    # Plot training history
    plot_training_history(history)
    
    print("✅ Training completed successfully!")
    print(f"Final test accuracy: {accuracy:.4f}")
    print("Model saved as 'face_mask_model.h5'")
    
    return model, history, accuracy

if __name__ == "__main__":
    main()
