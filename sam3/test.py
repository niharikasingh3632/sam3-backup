import os
import torch
import numpy as np
import cv2
from transformers import Sam3VideoModel, Sam3VideoProcessor
from accelerate import Accelerator
from pathlib import Path
from PIL import Image

# --- Configuration ---
LOCAL_VIDEO_PATH = "/mnt/nvme1/niharika/Test/sam3/castle3.mp4" 
TEXT_PROMPT = "forest and grass and trees and land"
MAX_FRAMES_TO_TRACK = 350
FRAME_RATE = 25
OUTPUT_DIR = "output_sam3_video"
OUTPUT_VIDEO_PATH = Path(OUTPUT_DIR) / "castle_un6.mp4"

# --- Utility Functions ---

def load_local_video(path: str) -> list[np.ndarray]:
    """Loads a local video file into a list of RGB NumPy arrays."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Error: Could not open video file at {path}")
    
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames

def get_mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Calculates the bounding box (x_min, y_min, x_max, y_max) from a binary mask."""
    # Find the indices of the mask pixels
    y_indices, x_indices = np.where(mask)
    if not y_indices.size or not x_indices.size:
        return 0, 0, 0, 0
    
    x_min, x_max = np.min(x_indices), np.max(x_indices)
    y_min, y_max = np.min(y_indices), np.max(y_indices)
    return x_min, y_min, x_max, y_max

# The updated function is below. I've adjusted font_scale to 0.5 and the padding.

def overlay_masks(frame: np.ndarray, masks: torch.Tensor, ids: torch.Tensor) -> np.ndarray:
    """Overlays segmented masks AND object IDs onto a single video frame (YELLOW masks)."""

    if masks.ndim == 4:
        masks = masks.squeeze(0)

    frame_overlay = frame.copy()

    YELLOW_RGB = np.array([255, 255, 0], dtype=np.uint8)   # 🟡 YELLOW
    YELLOW_BGR = YELLOW_RGB[::-1]

    for i in range(masks.shape[0]):
        mask = masks[i].cpu().numpy()
        obj_id = ids[i].item()

        # --- 1. Mask Overlay (YELLOW) ---
        colored_mask = np.zeros_like(frame_overlay, dtype=np.uint8)
        colored_mask[mask] = YELLOW_RGB

        frame_overlay = cv2.addWeighted(frame_overlay, 1.0, colored_mask, 0.4, 0)

        # --- 2. ID Label ---
        x_min, y_min, _, _ = get_mask_bbox(mask)
        text_x = x_min
        text_y = y_min - 5 if y_min > 15 else y_min + 20

        text = f"ID: {obj_id}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1

        frame_bgr = cv2.cvtColor(frame_overlay, cv2.COLOR_RGB2BGR)

        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

        # Background box
        cv2.rectangle(
            frame_bgr,
            (text_x - 2, text_y - text_h - 2),
            (text_x + text_w + 2, text_y + baseline + 2),
            (50, 50, 50),
            -1
        )

        # Text (YELLOW)
        cv2.putText(
            frame_bgr,
            text,
            (text_x, text_y),
            font,
            font_scale,
            YELLOW_BGR.tolist(),
            thickness,
            cv2.LINE_AA
        )

        frame_overlay = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    return frame_overlay




def create_video_writer(output_path, width, height, fps):
    """Initializes and returns a cv2.VideoWriter object."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise IOError(f"Error opening video writer for {output_path}")
    return writer

# --- Main Execution ---

def run_sam3_video_segmentation_and_save():
    if not Path(LOCAL_VIDEO_PATH).exists():
        print(f"ERROR: Video file not found at '{LOCAL_VIDEO_PATH}'")
        return

    print(f"--- 1. Setting up Model and Accelerator ---")
    accelerator = Accelerator()
    device = accelerator.device
    
    model = Sam3VideoModel.from_pretrained("facebook/sam3").to(device, dtype=torch.bfloat16)
    processor = Sam3VideoProcessor.from_pretrained("facebook/sam3")

    print(f"--- 2. Loading video frames from local path: {LOCAL_VIDEO_PATH} ---")
    video_frames_rgb = load_local_video(LOCAL_VIDEO_PATH)
    
    if not video_frames_rgb:
        print("Error: Loaded video has zero frames.")
        return

    H, W, _ = video_frames_rgb[0].shape
    
    print(f"--- 3. Initializing video session (Frame size: {W}x{H}) ---")
    video_frames_to_process = video_frames_rgb[:MAX_FRAMES_TO_TRACK]

    inference_session = processor.init_video_session(
        video=video_frames_to_process,
        inference_device=device,
        processing_device="cpu",
        video_storage_device="cpu",
        dtype=torch.bfloat16,
    )

    print(f"--- 4. Adding text prompt: '{TEXT_PROMPT}' ---")
    inference_session = processor.add_text_prompt(
        inference_session=inference_session,
        text=TEXT_PROMPT,
    )

    print(f"--- 5. Processing and collecting outputs for {len(video_frames_to_process)} frames ---")
    outputs_per_frame = {}
    
    for model_outputs in model.propagate_in_video_iterator(
        inference_session=inference_session, max_frame_num_to_track=len(video_frames_to_process)
    ):
        processed_outputs = processor.postprocess_outputs(inference_session, model_outputs)
        outputs_per_frame[model_outputs.frame_idx] = processed_outputs
        
        if (model_outputs.frame_idx + 1) % 10 == 0:
            print(f"    - Processed frame {model_outputs.frame_idx + 1}...")

    total_frames_processed = len(outputs_per_frame)
    print(f"✓ Inference complete! Processed {total_frames_processed} frames.")
    
    # --- 6. Save Annotated Video (Updated to pass IDs) ---
    print(f"--- 6. Saving annotated video to: {OUTPUT_VIDEO_PATH} ---")
    video_writer = create_video_writer(OUTPUT_VIDEO_PATH, W, H, FRAME_RATE)
    
    for frame_idx in range(total_frames_processed):
        original_frame_rgb = video_frames_to_process[frame_idx]
        
        frame_outputs = outputs_per_frame[frame_idx]
        masks = frame_outputs['masks']
        ids = frame_outputs['object_ids'] # Retrieve the object IDs
        
        # Call the updated overlay function
        annotated_frame_rgb = overlay_masks(original_frame_rgb, masks, ids)
        
        # Convert RGB to BGR for cv2.VideoWriter
        annotated_frame_bgr = cv2.cvtColor(annotated_frame_rgb, cv2.COLOR_RGB2BGR)

        video_writer.write(annotated_frame_bgr)

    video_writer.release()
    print(f"✓ Video successfully saved to {OUTPUT_VIDEO_PATH.resolve()}")
    print("--- Process Complete ---")

if __name__ == "__main__":
    run_sam3_video_segmentation_and_save()