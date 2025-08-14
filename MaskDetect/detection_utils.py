import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def detect_faces(image, face_cascade, scale_factor=1.1, min_neighbors=5, min_size=(30, 30)):
    """
    Detect faces in an image using Haar cascades
    
    Args:
        image: input image (BGR format)
        face_cascade: loaded haar cascade classifier
        scale_factor: parameter specifying how much the image size is reduced at each scale
        min_neighbors: parameter specifying how many neighbors each candidate rectangle should have
        min_size: minimum possible face size
        
    Returns:
        list of face bounding boxes (x, y, width, height)
    """
    # Convert to grayscale for face detection
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size,
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    
    return faces

def draw_predictions(image, predictions):
    """
    Draw bounding boxes and labels on image
    
    Args:
        image: input image (RGB format)
        predictions: list of prediction dictionaries
        
    Returns:
        image with drawn predictions
    """
    # Convert to PIL Image for better text rendering
    pil_image = Image.fromarray(image.astype(np.uint8))
    draw = ImageDraw.Draw(pil_image)
    
    # Try to load a font, fallback to default if not available
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()
    
    for pred in predictions:
        x, y, w, h = pred['bbox']
        label = pred['label']
        confidence = pred['confidence']
        has_mask = pred['has_mask']
        
        # Choose color based on prediction
        if has_mask:
            box_color = (0, 255, 0)  # Green for mask
            text_color = (0, 255, 0)
        else:
            box_color = (255, 0, 0)  # Red for no mask
            text_color = (255, 0, 0)
        
        # Draw bounding box
        draw.rectangle([x, y, x + w, y + h], outline=box_color, width=3)
        
        # Prepare label text
        label_text = f"{label} ({confidence:.1%})"
        
        # Get text size for background rectangle
        bbox = draw.textbbox((0, 0), label_text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        # Draw background rectangle for text
        draw.rectangle(
            [x, y - text_height - 10, x + text_width + 10, y],
            fill=box_color
        )
        
        # Draw text
        draw.text((x + 5, y - text_height - 5), label_text, fill=(255, 255, 255), font=font)
    
    # Convert back to numpy array
    result_image = np.array(pil_image)
    
    return result_image

def apply_image_enhancements(image):
    """
    Apply image enhancements to improve detection accuracy
    
    Args:
        image: input image
        
    Returns:
        enhanced image
    """
    # Convert to OpenCV format if needed
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Apply histogram equalization for better contrast
    if len(image.shape) == 3:
        # Convert to YUV color space
        yuv = cv2.cvtColor(image, cv2.COLOR_RGB2YUV)
        # Apply histogram equalization to Y channel
        yuv[:,:,0] = cv2.equalizeHist(yuv[:,:,0])
        # Convert back to RGB
        enhanced = cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)
    else:
        # Grayscale image
        enhanced = cv2.equalizeHist(image)
    
    return enhanced

def resize_image_for_detection(image, max_width=800, max_height=600):
    """
    Resize image while maintaining aspect ratio for better detection performance
    
    Args:
        image: input image
        max_width: maximum width
        max_height: maximum height
        
    Returns:
        resized image and scale factor
    """
    if isinstance(image, Image.Image):
        original_width, original_height = image.size
        image_array = np.array(image)
    else:
        original_height, original_width = image.shape[:2]
        image_array = image
    
    # Calculate scale factor
    width_scale = max_width / original_width
    height_scale = max_height / original_height
    scale_factor = min(width_scale, height_scale, 1.0)  # Don't upscale
    
    if scale_factor < 1.0:
        new_width = int(original_width * scale_factor)
        new_height = int(original_height * scale_factor)
        
        # Resize image
        resized = cv2.resize(image_array, (new_width, new_height), interpolation=cv2.INTER_AREA)
        
        return resized, scale_factor
    else:
        return image_array, 1.0

def post_process_detections(detections, confidence_threshold=0.5, nms_threshold=0.4):
    """
    Post-process detections with confidence filtering and non-maximum suppression
    
    Args:
        detections: list of detection dictionaries
        confidence_threshold: minimum confidence threshold
        nms_threshold: NMS threshold for overlapping detections
        
    Returns:
        filtered detections
    """
    if not detections:
        return detections
    
    # Filter by confidence
    high_conf_detections = [d for d in detections if d['confidence'] >= confidence_threshold]
    
    if len(high_conf_detections) <= 1:
        return high_conf_detections
    
    # Apply Non-Maximum Suppression
    boxes = []
    confidences = []
    
    for detection in high_conf_detections:
        x, y, w, h = detection['bbox']
        boxes.append([x, y, w, h])
        confidences.append(detection['confidence'])
    
    # Convert to numpy arrays
    boxes = np.array(boxes)
    confidences = np.array(confidences)
    
    # Apply NMS
    indices = cv2.dnn.NMSBoxes(boxes.tolist(), confidences.tolist(), confidence_threshold, nms_threshold)
    
    # Filter detections based on NMS results
    if len(indices) > 0:
        indices = indices.flatten()
        filtered_detections = [high_conf_detections[i] for i in indices]
        return filtered_detections
    else:
        return []

def create_detection_report(predictions):
    """
    Create a detailed detection report
    
    Args:
        predictions: list of prediction dictionaries
        
    Returns:
        detection report dictionary
    """
    total_faces = len(predictions)
    mask_count = sum(1 for p in predictions if p['has_mask'])
    no_mask_count = total_faces - mask_count
    
    # Calculate average confidence
    if predictions:
        avg_confidence = sum(p['confidence'] for p in predictions) / len(predictions)
        max_confidence = max(p['confidence'] for p in predictions)
        min_confidence = min(p['confidence'] for p in predictions)
    else:
        avg_confidence = max_confidence = min_confidence = 0.0
    
    # Risk assessment
    if total_faces == 0:
        risk_level = "Unknown"
        risk_message = "No faces detected"
    elif no_mask_count == 0:
        risk_level = "Low"
        risk_message = "All detected faces are wearing masks"
    elif no_mask_count / total_faces <= 0.3:
        risk_level = "Medium"
        risk_message = f"{no_mask_count}/{total_faces} faces without masks"
    else:
        risk_level = "High"
        risk_message = f"{no_mask_count}/{total_faces} faces without masks"
    
    report = {
        'total_faces': total_faces,
        'faces_with_mask': mask_count,
        'faces_without_mask': no_mask_count,
        'mask_compliance_rate': (mask_count / total_faces * 100) if total_faces > 0 else 0,
        'average_confidence': avg_confidence,
        'max_confidence': max_confidence,
        'min_confidence': min_confidence,
        'risk_level': risk_level,
        'risk_message': risk_message
    }
    
    return report
