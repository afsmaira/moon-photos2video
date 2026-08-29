import cv2
import numpy as np
import glob
import os
import ffmpeg

import shutil
import argparse

def process_and_crop_moon(input_dir: str, output_dir: str, debug_mode: bool = False) -> None:
    """
    Aligns lunar eclipse photos using Convex Hull + Least Squares Circle Fit.
    Performs a pre-scan to find the brightest image in the sequence and 
    normalizes all other images to match its brightness.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    image_paths = sorted(
        glob.glob(os.path.join(input_dir, "*.jpg")) +
        glob.glob(os.path.join(input_dir, "*.jpeg")) +
        glob.glob(os.path.join(input_dir, "*.png"))
    )
    
    if not image_paths:
        print(f"[ERROR] No images found in '{input_dir}'.")
        return

    # ---------------------------------------------------------
    # PRE-SCAN: Find the globally brightest moon in the dataset
    # ---------------------------------------------------------
    print("[INFO] Pre-scanning dataset to find the brightest reference...")
    global_target_peak = 0.0
    
    for file_path in image_paths:
        gray = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
        if gray is None: 
            continue
            
        bg = np.median(gray)
        clean = np.clip(gray.astype(np.float32) - bg, 0, 255)
        mask = clean > 15
        
        if np.sum(mask) > 100:
            peak = np.percentile(clean[mask], 95)
            if peak > global_target_peak:
                global_target_peak = peak
                
    # If even the brightest photo is a bit dim, we gently boost the target to at least 200
    global_target_peak = max(global_target_peak, 200.0)
    print(f"[INFO] Global Target Brightness locked at: {global_target_peak:.1f}")

    # ---------------------------------------------------------
    # MAIN PROCESSING LOOP
    # ---------------------------------------------------------
    last_multiplier = 1.0

    for idx, file_path in enumerate(image_paths):
        filename = os.path.basename(file_path)
        img = cv2.imread(file_path)
        
        if img is None:
            continue
            
        current_h, current_w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 0. BACKGROUND SUBTRACTION & DYNAMIC NORMALIZATION
        bg_level = np.median(gray)
        
        img_float = img.astype(np.float32)
        gray_float = gray.astype(np.float32)
        
        img_float -= bg_level
        gray_float -= bg_level
        
        img_float = np.clip(img_float, 0, 255)
        gray_float = np.clip(gray_float, 0, 255)
        
        moon_mask = gray_float > 15
        
        if np.sum(moon_mask) > 100:
            current_peak = np.percentile(gray_float[moon_mask], 95)
            
            if current_peak > 5:
                # Normalize against the brightest photo found in the pre-scan
                multiplier = global_target_peak / current_peak
                
                # Cap the multiplier (max 5.0x) to avoid exploding noise during the blood moon
                multiplier = np.clip(multiplier, 0.5, 5.0)
                last_multiplier = multiplier
            else:
                multiplier = last_multiplier
        else:
            multiplier = last_multiplier
            
        # Apply Normalization
        img_float *= multiplier
        gray_float *= multiplier
        
        img_float = np.clip(img_float, 0, 255)
        gray_float = np.clip(gray_float, 0, 255)
            
        img = img_float.astype(np.uint8)
        gray = gray_float.astype(np.uint8)
        
        if debug_mode:
            debug_color = img.copy()
        
        # 1. ISOLATE BRIGHT REGION
        blurred = cv2.GaussianBlur(gray, (9, 9), 0)
        max_val = np.max(blurred)
        
        thresh_val = max(20, max_val * 0.4) 
        _, thresh = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        canvas_preview = np.zeros((400, 400, 3), dtype=np.uint8)
        
        if contours:
            valid_contours = [c for c in contours if cv2.contourArea(c) > 20]
            if valid_contours:
                largest_contour = max(valid_contours, key=cv2.contourArea)
                
                # 2. CONVEX HULL + LEAST SQUARES CIRCLE FIT
                hull = cv2.convexHull(largest_contour)
                
                if debug_mode:
                    cv2.drawContours(debug_color, [hull], -1, (0, 255, 0), 2)
                
                if len(hull) >= 3:
                    pts = hull.reshape(-1, 2)
                    x = pts[:, 0]
                    y = pts[:, 1]
                    
                    A = np.c_[x, y, np.ones(len(x))]
                    b = x**2 + y**2
                    
                    C, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
                    
                    final_cx = C[0] / 2.0
                    final_cy = C[1] / 2.0
                    true_radius = np.sqrt(C[2] + final_cx**2 + final_cy**2)
                    
                    if debug_mode:
                        cv2.circle(debug_color, (int(final_cx), int(final_cy)), int(true_radius), (0, 0, 255), 2)
                        cv2.circle(debug_color, (int(final_cx), int(final_cy)), 3, (255, 0, 0), -1)
                else:
                    (final_cx, final_cy), true_radius = cv2.minEnclosingCircle(hull)
                    if debug_mode:
                        cv2.circle(debug_color, (int(final_cx), int(final_cy)), int(true_radius), (0, 0, 255), 2)

                # 3. INDEPENDENT CROP
                if true_radius >= 5:
                    crop_radius = int(true_radius * 10.0) 
                    out_size = crop_radius * 2
                    
                    canvas = np.zeros((out_size, out_size, 3), dtype=np.uint8)
                    
                    c_x, c_y = int(round(final_cx)), int(round(final_cy))
                    x1, y1 = c_x - crop_radius, c_y - crop_radius
                    x2, y2 = c_x + crop_radius, c_y + crop_radius
                    cx1, cy1, cx2, cy2 = 0, 0, out_size, out_size
                    
                    if x1 < 0: cx1 += abs(x1); x1 = 0
                    if y1 < 0: cy1 += abs(y1); y1 = 0
                    if x2 > current_w: cx2 -= (x2 - current_w); x2 = current_w
                    if y2 > current_h: cy2 -= (y2 - current_h); y2 = current_h
                        
                    if x1 < x2 and y1 < y2:
                        canvas[cy1:cy2, cx1:cx2] = img[y1:y2, x1:x2]
                        
                        output_path = os.path.join(output_dir, f"aligned_{idx:04d}.png")
                        cv2.imwrite(output_path, canvas)
                        print(f"[OK] {filename} -> Gain: {multiplier:.2f}x | Radius: {true_radius:.1f}px")
                        
                        if debug_mode:
                            canvas_preview = cv2.resize(canvas, (400, 400))

        # 4. VISUAL DEBUG
        if debug_mode:
            def resize_to_400(img_to_resize):
                return cv2.resize(img_to_resize, (400, 400))

            blur_bgr = cv2.cvtColor(resize_to_400(blurred), cv2.COLOR_GRAY2BGR)
            thresh_bgr = cv2.cvtColor(resize_to_400(thresh), cv2.COLOR_GRAY2BGR)
            orig_bgr = resize_to_400(debug_color)
            
            cv2.putText(orig_bgr, "1. Fit (Green=Hull, Red=Circle)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(blur_bgr, "2. Blur", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(thresh_bgr, "3. Threshold Mask", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(canvas_preview, "4. Final Crop (Normalized)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            top_row = np.hstack((orig_bgr, blur_bgr))
            bottom_row = np.hstack((thresh_bgr, canvas_preview))
            debug_grid = np.vstack((top_row, bottom_row))

            cv2.imshow("Debug Pipeline - Press ANY KEY to continue", debug_grid)
            cv2.waitKey(0) 

    if debug_mode:
        cv2.destroyAllWindows()
    print("Processing complete.")


def create_video_from_frames(input_dir: str, output_path: str, fps: float = 10.0, whatsapp_mode: bool = False) -> None:
    """
    Compiles a sequence of aligned images into an MP4 video.
    Optionally converts the output to a WhatsApp-compatible format using ffmpeg-python.
    """
    image_paths = sorted(
        glob.glob(os.path.join(input_dir, "*.png")) +
        glob.glob(os.path.join(input_dir, "*.jpg"))
    )
    
    if not image_paths:
        print(f"[ERROR] No frames found in '{input_dir}' to create the video.")
        return

    first_frame = cv2.imread(image_paths[0])
    if first_frame is None:
        print("[ERROR] Failed to read the first frame.")
        return
        
    height, width = first_frame.shape[:2]
    
    cv2_output_path = f"temp_{output_path}" if whatsapp_mode else output_path

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video = cv2.VideoWriter(cv2_output_path, fourcc, fps, (width, height))
    
    print(f"\nCreating video at {fps} FPS...")
    
    for file_path in image_paths:
        img = cv2.imread(file_path)
        if img is None:
            continue
            
        if img.shape[:2] != (height, width):
            img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
            
        video.write(img)
        
    video.release()
    
    if whatsapp_mode:
        print("\n[INFO] Converting to WhatsApp-compatible format (H.264, yuv420p) via ffmpeg-python...")
        try:
            (
                ffmpeg
                .input(cv2_output_path)
                .output(output_path, vcodec='libx264', pix_fmt='yuv420p')
                .overwrite_output()
                .run(quiet=True)
            )
            
            os.remove(cv2_output_path)
            print(f"[SUCCESS] WhatsApp-ready video saved to: {output_path}")
            
        except ffmpeg.Error as e:
            print("[ERROR] FFmpeg conversion failed. Is the FFmpeg binary installed on your system?")
            if e.stderr:
                print(e.stderr.decode('utf-8'))
            
            os.rename(cv2_output_path, output_path)
            print(f"[INFO] Standard video saved to: {output_path}")
    else:
        print(f"\n[SUCCESS] Video saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lunar Eclipse Photo Aligner")
    parser.add_argument("-i", "--input", type=str, default="input", help="Directory containing raw photos (default: input)")
    parser.add_argument("-t", "--temp", type=str, default="tmp", help="Directory to save aligned frames (default: tmp)")
    parser.add_argument("-o", "--output", type=str, default="video.mp4", help="Filename for video (default: video.mp4)")
    parser.add_argument("-f", "--fps", type=float, default=10.0, help="Frames per second (default: 10.0)")
    parser.add_argument("--debug", action="store_true", help="Enable visual debug mode to inspect threshold and fitting")
    parser.add_argument("--whatsapp", action="store_true", help="Generate a WhatsApp-compatible video (requires FFmpeg)")
    
    args = parser.parse_args()
    
    process_and_crop_moon(args.input, args.temp, debug_mode=args.debug)
    create_video_from_frames(args.temp, args.output, fps=args.fps, whatsapp_mode=args.whatsapp)
    
    if not args.debug:
        shutil.rmtree(args.temp, ignore_errors=True)