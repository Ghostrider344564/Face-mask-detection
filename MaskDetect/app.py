import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt
import os
from model_utils import create_face_mask_model, preprocess_image
from detection_utils import detect_faces, draw_predictions

# Configure page
st.set_page_config(
    page_title="Face Mask Detection System",
    page_icon="😷",
    layout="wide"
)

# Initialize session state
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
if 'model' not in st.session_state:
    st.session_state.model = None
if 'face_cascade' not in st.session_state:
    st.session_state.face_cascade = None

def load_model():
    """Load the face mask detection model and face cascade"""
    try:
        # Create and compile the model
        model = create_face_mask_model()
        
        # Try to load pre-trained weights if available
        if os.path.exists('face_mask_model.h5'):
            model.load_weights('face_mask_model.h5')
            st.success("Pre-trained model loaded successfully!")
        else:
            st.warning("Pre-trained model not found. Using base MobileNetV2 model. For better accuracy, please train the model first.")
        
        # Load face cascade for face detection
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        st.session_state.model = model
        st.session_state.face_cascade = face_cascade
        st.session_state.model_loaded = True
        
        return True
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return False

def predict_mask(image, model, face_cascade):
    """Predict face mask on detected faces"""
    # Convert PIL image to OpenCV format
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Convert RGB to BGR for OpenCV
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    # Detect faces
    faces = detect_faces(image_bgr, face_cascade)
    
    predictions = []
    
    for (x, y, w, h) in faces:
        # Extract face region
        face_region = image[y:y+h, x:x+w]
        
        # Preprocess face for model prediction
        processed_face = preprocess_image(face_region)
        
        # Make prediction
        prediction = model.predict(processed_face, verbose=0)
        confidence = float(np.max(prediction))
        
        # Determine class (assuming binary classification: 0=no mask, 1=mask)
        has_mask = prediction[0][0] > 0.5
        label = "Mask" if has_mask else "No Mask"
        
        predictions.append({
            'bbox': (x, y, w, h),
            'label': label,
            'confidence': confidence,
            'has_mask': has_mask
        })
    
    return predictions

def display_results(image, predictions):
    """Display image with detection results"""
    # Create a copy of the image for drawing
    result_image = np.array(image).copy()
    
    # Draw predictions on image
    result_image = draw_predictions(result_image, predictions)
    
    return result_image

def main():
    st.title("😷 Face Mask Detection System")
    st.markdown("---")
    
    # Sidebar for model information
    with st.sidebar:
        st.header("Model Information")
        
        if not st.session_state.model_loaded:
            if st.button("Load Model", type="primary"):
                with st.spinner("Loading model..."):
                    load_model()
        else:
            st.success("✅ Model loaded successfully")
            
            # Model metrics section
            st.subheader("Model Details")
            st.write("- **Architecture**: MobileNetV2")
            st.write("- **Input Size**: 224x224x3")
            st.write("- **Classes**: Mask, No Mask")
            st.write("- **Framework**: TensorFlow/Keras")
            
            # Training section
            st.subheader("Model Training")
            if st.button("Train New Model"):
                st.info("Training functionality available in train_model.py")
                st.code("python train_model.py", language="bash")
    
    if not st.session_state.model_loaded:
        st.warning("Please load the model first using the sidebar.")
        st.info("The system uses a MobileNetV2-based model for face mask detection combined with OpenCV for face detection.")
        return
    
    # Main interface tabs
    tab1, tab2 = st.tabs(["📷 Image Upload", "🎥 Webcam Detection"])
    
    with tab1:
        st.header("Upload Image for Face Mask Detection")
        
        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=['jpg', 'jpeg', 'png', 'bmp'],
            help="Upload an image containing faces to detect mask usage"
        )
        
        if uploaded_file is not None:
            try:
                # Load and display original image
                image = Image.open(uploaded_file)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Original Image")
                    st.image(image, use_column_width=True)
                
                # Process image
                with st.spinner("Detecting faces and masks..."):
                    predictions = predict_mask(image, st.session_state.model, st.session_state.face_cascade)
                
                with col2:
                    st.subheader("Detection Results")
                    if predictions:
                        result_image = display_results(image, predictions)
                        st.image(result_image, use_column_width=True)
                        
                        # Display detection summary
                        st.subheader("Detection Summary")
                        total_faces = len(predictions)
                        mask_count = sum(1 for p in predictions if p['has_mask'])
                        no_mask_count = total_faces - mask_count
                        
                        col_a, col_b, col_c = st.columns(3)
                        with col_a:
                            st.metric("Total Faces", total_faces)
                        with col_b:
                            st.metric("With Mask", mask_count)
                        with col_c:
                            st.metric("Without Mask", no_mask_count)
                        
                        # Detailed results
                        st.subheader("Detailed Results")
                        for i, pred in enumerate(predictions):
                            with st.expander(f"Face {i+1}: {pred['label']}"):
                                st.write(f"**Confidence**: {pred['confidence']:.2%}")
                                st.write(f"**Bounding Box**: {pred['bbox']}")
                                if not pred['has_mask']:
                                    st.warning("⚠️ Face mask not detected!")
                                else:
                                    st.success("✅ Face mask detected!")
                    else:
                        st.warning("No faces detected in the image.")
                        st.image(image, use_column_width=True)
                        
            except Exception as e:
                st.error(f"Error processing image: {str(e)}")
    
    with tab2:
        st.header("Real-time Webcam Detection")
        st.info("📹 Real-time webcam detection requires camera access.")
        
        # Webcam controls
        col1, col2 = st.columns(2)
        
        with col1:
            start_webcam = st.button("Start Webcam Detection", type="primary")
        
        with col2:
            stop_webcam = st.button("Stop Detection")
        
        # Webcam detection placeholder
        webcam_placeholder = st.empty()
        
        if start_webcam:
            try:
                # Initialize webcam
                cap = cv2.VideoCapture(0)
                
                if not cap.isOpened():
                    st.error("Could not access webcam. Please ensure camera permissions are granted.")
                else:
                    st.success("Webcam initialized successfully!")
                    
                    # Create containers for real-time stats
                    stats_container = st.container()
                    
                    frame_count = 0
                    detection_stats = {"mask": 0, "no_mask": 0, "total_frames": 0}
                    
                    # Note: In a real Streamlit deployment, you'd need to implement
                    # proper webcam streaming, which requires additional setup
                    st.info("Webcam detection is conceptually ready. In a production environment, you would need to implement proper video streaming with st_webrtc or similar components.")
                    
                    # For demonstration, show what the interface would look like
                    with stats_container:
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Frames Processed", detection_stats["total_frames"])
                        with col2:
                            st.metric("Masks Detected", detection_stats["mask"])
                        with col3:
                            st.metric("No Mask Detected", detection_stats["no_mask"])
                    
                    cap.release()
                    
            except Exception as e:
                st.error(f"Webcam error: {str(e)}")
    
    # Footer with additional information
    st.markdown("---")
    st.markdown("""
    ### About This System
    
    This Face Mask Detection System uses:
    - **Computer Vision**: OpenCV for face detection using Haar cascades
    - **Deep Learning**: TensorFlow/Keras with MobileNetV2 architecture
    - **Real-time Processing**: Optimized for fast inference
    
    **Use Cases**:
    - Public safety monitoring
    - Compliance checking in mask-required areas
    - Educational demonstrations of computer vision
    
    **Limitations**:
    - Performance may vary with lighting conditions
    - Accuracy depends on face angle and image quality
    - Model requires training data for optimal performance
    """)

if __name__ == "__main__":
    main()
