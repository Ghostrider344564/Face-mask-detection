# Face Mask Detection System

## Overview

This is a computer vision application built with Streamlit that detects whether people in images are wearing face masks. The system uses a deep learning model based on MobileNetV2 for classification and OpenCV's Haar cascades for face detection. The application provides a user-friendly web interface for uploading images and viewing real-time mask detection results with bounding boxes and confidence scores.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Streamlit Web Interface**: Single-page application with file upload capability and real-time image processing display
- **Session State Management**: Maintains model loading state and cached objects across user interactions
- **Interactive Visualization**: Real-time display of detection results with bounding boxes and confidence labels

### Backend Architecture
- **Model Architecture**: Transfer learning approach using pre-trained MobileNetV2 as feature extractor with custom classification head
- **Face Detection Pipeline**: Two-stage process combining Haar cascade face detection with deep learning mask classification
- **Image Processing**: OpenCV and PIL-based preprocessing pipeline for face extraction and model input preparation

### Machine Learning Components
- **Base Model**: MobileNetV2 pre-trained on ImageNet for efficient feature extraction
- **Transfer Learning**: Frozen base model with custom binary classification head (mask/no mask)
- **Training Pipeline**: Synthetic data generation capability with real dataset integration support
- **Model Persistence**: HDF5 format for saving and loading trained model weights

### Data Processing Pipeline
- **Face Detection**: Haar cascade classifiers for robust face localization across different scales
- **Image Preprocessing**: Standardized 224x224 input format with normalization for model compatibility
- **Visualization**: PIL-based drawing utilities for rendering detection results with bounding boxes

## External Dependencies

### Machine Learning Frameworks
- **TensorFlow/Keras**: Deep learning model creation, training, and inference
- **OpenCV**: Computer vision operations including face detection and image processing
- **scikit-learn**: Model evaluation metrics and data splitting utilities

### Web Framework
- **Streamlit**: Web application framework for interactive machine learning demos

### Image Processing
- **PIL (Pillow)**: Image manipulation and drawing operations
- **NumPy**: Numerical operations and array processing
- **Matplotlib**: Plotting and visualization capabilities

### Pre-trained Models
- **MobileNetV2**: ImageNet pre-trained weights for transfer learning
- **Haar Cascades**: OpenCV's pre-trained face detection classifiers