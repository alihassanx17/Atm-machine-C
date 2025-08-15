import os
import cv2
import csv
import math
import time
import torch
import whisper
import argparse
import subprocess
import numpy as np
from tqdm import tqdm
from typing import List, Dict, Tuple, Optional
from collections import defaultdict

from deepface import DeepFace
from ultralytics import YOLO


# ================= Configuration (defaults; can be overridden via CLI) =================
DEFAULT_CONFIG = {
    "dataset_path": "/workspace/data/actors",  # override via --dataset-path
    "video_path": "/workspace/data/video.mp4",  # override via --video-path
    "output_video": "/workspace/output/output.mp4",  # override via --output-video
    "output_csv": "/workspace/output/metrics.csv",  # override via --output-csv

    # Model configurations
    "yolo_model": "yolov8n-face.pt",  # if missing/unavailable, falls back to RetinaFace
    "recognition_model": "Facenet512",

    # If not set via CLI, we auto-pick based on device (CPU -> small, GPU -> medium)
    "whisper_model": None,

    # Detection parameters (tuned for normalized L2 distances in [0, 2])
    # 0.9 ~ permissive; decrease to 0.7 for stricter matches
    "threshold": 0.9,
    "frame_skip": 1,
    "min_confidence": 0.3,
    "lip_movement_threshold": 3.0,
    "min_face_size": 40,
    "enhance_faces": True,
}


# ================= Utilities =================

def ensure_dirs(paths: List[str]) -> None:
    for path in paths:
        parent = os.path.dirname(path)
        if parent and not os.path.exists(parent):
            os.makedirs(parent, exist_ok=True)


def _ensure_ffmpeg_via_imageio() -> bool:
    """Try to provision an ffmpeg binary via imageio-ffmpeg and expose it on PATH.
    Returns True if ffmpeg is available after this call."""
    try:
        import imageio_ffmpeg
        ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
        # Place a lightweight symlink into a path directory
        local_bin = os.path.expanduser("~/.local/bin")
        os.makedirs(local_bin, exist_ok=True)
        link_path = os.path.join(local_bin, "ffmpeg")
        if not os.path.exists(link_path):
            try:
                # Remove stale symlink if any
                if os.path.islink(link_path) or os.path.exists(link_path):
                    os.remove(link_path)
                os.symlink(ffmpeg_path, link_path)
            except Exception:
                # Fallback: copy if symlink not permitted
                import shutil
                try:
                    shutil.copy2(ffmpeg_path, link_path)
                    os.chmod(link_path, 0o755)
                except Exception:
                    pass
        # Ensure PATH contains local_bin
        path = os.environ.get("PATH", "")
        if local_bin not in path.split(os.pathsep):
            os.environ["PATH"] = f"{local_bin}{os.pathsep}{path}"

        # Validate
        try:
            subprocess.run(["ffmpeg", "-version"], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            return True
        except Exception:
            return False
    except Exception:
        return False


def verify_paths(dataset_path: str, video_path: str) -> None:
    print("\n🔍 Verifying paths and dependencies...")

    # Check required files
    required = [dataset_path, video_path]
    for p in required:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing file/directory: {p}")

    # Check FFmpeg
    ffmpeg_ok = False
    try:
        subprocess.run(["ffmpeg", "-version"], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        ffmpeg_ok = True
    except Exception:
        # Try to provision via imageio-ffmpeg
        ffmpeg_ok = _ensure_ffmpeg_via_imageio()

    if not ffmpeg_ok:
        raise RuntimeError("FFmpeg not found and could not be provisioned. Install ffmpeg or add it to PATH.")

    print("✅ All paths and dependencies verified")


def auto_pick_whisper_model(user_choice: Optional[str]) -> str:
    if user_choice:
        return user_choice
    has_gpu = torch.cuda.is_available()
    # Choose a reasonable default; 'medium' is heavy on CPU
    return "medium" if has_gpu else "small"


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm


# ================= 1. Face Database =================

def load_known_faces(dataset_path: str, recognition_model: str) -> List[Dict[str, np.ndarray]]:
    known_faces: List[Dict[str, np.ndarray]] = []

    # Infer character folders from dataset_path
    if not os.path.isdir(dataset_path):
        raise ValueError(f"Dataset path is not a directory: {dataset_path}")

    character_dirs = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]
    if not character_dirs:
        raise ValueError(f"No subfolders found in dataset_path: {dataset_path}")

    print("\n🔍 Building face database...")
    for actor in sorted(character_dirs):
        actor_dir = os.path.join(dataset_path, actor)
        image_files = [f for f in os.listdir(actor_dir) if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
        if not image_files:
            print(f"⚠ No images in folder: {actor_dir}")
            continue

        for img_file in tqdm(image_files, desc=f"Encoding {actor}"):
            img_path = os.path.join(actor_dir, img_file)
            try:
                rep = DeepFace.represent(
                    img_path=img_path,
                    model_name=recognition_model,
                    enforce_detection=True,
                    detector_backend="retinaface",
                    align=True,
                    normalization="base",
                )
                if not rep:
                    continue
                embedding = np.array(rep[0]["embedding"], dtype=np.float32)
                embedding = l2_normalize(embedding)
                known_faces.append({
                    "name": actor,
                    "embedding": embedding,
                })
            except Exception as e:
                print(f"⚠ {actor}/{img_file}: {str(e)}")

    if not known_faces:
        raise ValueError("No valid face encodings created!")

    print(f"\n✅ Database created with {len(known_faces)} embeddings")
    return known_faces


# ================= 2. Lip Movement Detection =================

def detect_lip_movement(prev_frame: np.ndarray, current_frame: np.ndarray, mouth_roi: Tuple[int, int, int, int], threshold: float) -> Tuple[Optional[bool], Optional[float]]:
    try:
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)

        x1, y1, x2, y2 = mouth_roi
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = max(x1 + 1, x2), max(y1 + 1, y2)

        prev_mouth = prev_gray[y1:y2, x1:x2]
        curr_mouth = curr_gray[y1:y2, x1:x2]
        if prev_mouth.size == 0 or curr_mouth.size == 0:
            return None, None

        flow = cv2.calcOpticalFlowFarneback(
            prev_mouth, curr_mouth, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        magnitude = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2).mean()
        return magnitude > threshold, float(magnitude)
    except Exception:
        return None, None


# ================= 3. Face Enhancement =================

def enhance_face(image: np.ndarray) -> np.ndarray:
    try:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        enhanced = cv2.filter2D(enhanced, -1, kernel)
        return enhanced
    except Exception:
        return image


# ================= 4. Face Detection Backends =================

def build_yolo_model(yolo_model_path: str) -> Optional[YOLO]:
    try:
        # If yolo_model_path exists locally, use it; else try letting Ultralytics resolve it
        model = YOLO(yolo_model_path)
        return model
    except Exception as e:
        print(f"⚠ Could not load YOLO model '{yolo_model_path}': {e}\n   Falling back to RetinaFace (DeepFace detector).")
        return None


def detect_faces_with_yolo(yolo_model: YOLO, frame: np.ndarray, min_confidence: float, min_face_size: int) -> List[Tuple[int, int, int, int, float]]:
    """Returns a list of (x1, y1, x2, y2, confidence)"""
    dets: List[Tuple[int, int, int, int, float]] = []
    try:
        results = yolo_model(frame, verbose=False)
        for result in results:
            if not hasattr(result, "boxes") or result.boxes is None:
                continue
            for box in result.boxes:
                conf = float(box.conf.item()) if hasattr(box, "conf") else 0.0
                if conf < min_confidence:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                if (x2 - x1) < min_face_size or (y2 - y1) < min_face_size:
                    continue
                dets.append((x1, y1, x2, y2, conf))
    except Exception as e:
        print(f"⚠ YOLO inference error: {e}")
    return dets


def detect_faces_with_retinaface(frame: np.ndarray, min_face_size: int) -> List[Tuple[int, int, int, int, float]]:
    """Returns a list of (x1, y1, x2, y2, confidence) using DeepFace.extract_faces (RetinaFace)."""
    dets: List[Tuple[int, int, int, int, float]] = []
    try:
        faces = DeepFace.extract_faces(
            img_path=frame,
            detector_backend="retinaface",
            enforce_detection=False,
            align=False,
        )
        for f in faces:
            area = f.get("facial_area") or {}
            x, y = int(area.get("x", 0)), int(area.get("y", 0))
            w, h = int(area.get("w", 0)), int(area.get("h", 0))
            x1, y1, x2, y2 = x, y, x + w, y + h
            if w >= min_face_size and h >= min_face_size:
                dets.append((x1, y1, x2, y2, 1.0))
    except Exception as e:
        print(f"⚠ RetinaFace detection error: {e}")
    return dets


# ================= 5. Video Processing =================

def compute_best_match(embedding: np.ndarray, known_faces: List[Dict[str, np.ndarray]]) -> Tuple[str, float]:
    best_name = "Unknown"
    min_dist = float("inf")
    for person in known_faces:
        dist = float(np.linalg.norm(embedding - person["embedding"]))
        if dist < min_dist:
            min_dist = dist
            best_name = person["name"]
    return best_name, min_dist


def distance_to_confidence(distance: float, threshold: float) -> float:
    # Map distance -> [0,1] where 1.0 is confident (distance == 0)
    # linear clip against threshold for a simple heuristic
    if math.isinf(distance):
        return 0.0
    conf = 1.0 - (distance / max(threshold, 1e-6))
    return float(np.clip(conf, 0.0, 1.0))


def find_active_transcript(segments: List[dict], timestamp: float) -> str:
    # Return text for the segment active at the current timestamp, else last-seen segment
    if not segments:
        return ""
    # Binary search could be used; linear is fine per-frame if segments are small
    for seg in segments:
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))
        if start <= timestamp <= end:
            return seg.get("text", "").strip()
    # If no active segment, return empty
    return ""


def process_video(config: dict, known_faces: List[Dict[str, np.ndarray]]) -> None:
    print("\n🎤 Starting audio transcription...")
    whisper_model_name = auto_pick_whisper_model(config.get("whisper_model"))
    model = whisper.load_model(whisper_model_name)
    result = model.transcribe(config["video_path"], language="en")
    transcript_segments = result.get("segments", [])

    # Build face detector (YOLO -> RetinaFace fallback)
    yolo_model = build_yolo_model(config["yolo_model"]) if config.get("yolo_model") else None

    cap = cv2.VideoCapture(config["video_path"])
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {config['video_path']}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    ensure_dirs([config["output_video"], config["output_csv"]])
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(config["output_video"], fourcc, fps, (width, height))

    with open(config["output_csv"], "w", newline="", encoding="utf-8") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "Timestamp (s)",
            "People in Frame",
            "Recognized Faces",
            "Speaker",
            "Speech Text",
            "Best Confidence",
            "Lip Movement",
        ])

        frame_count = 0
        prev_frame: Optional[np.ndarray] = None
        speaker_history: Dict[str, int] = defaultdict(int)

        with tqdm(total=total_frames if total_frames > 0 else None, desc="Processing Video") as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1
                timestamp = frame_count / fps

                if frame_count % max(1, int(config["frame_skip"])) != 0:
                    out.write(frame)
                    pbar.update(1)
                    continue

                # Detect faces
                detections: List[Tuple[int, int, int, int, float]]
                if yolo_model is not None:
                    detections = detect_faces_with_yolo(yolo_model, frame, config["min_confidence"], config["min_face_size"])
                else:
                    detections = detect_faces_with_retinaface(frame, config["min_face_size"])

                people_in_frame = len(detections)

                recognized_faces: List[str] = []
                recognized_details: List[Tuple[str, float, Tuple[int, int, int, int]]] = []  # (name, dist, bbox)

                current_speaker: Optional[str] = None
                best_movement = 0.0
                movement_score = 0.0
                best_confidence_overall = 0.0

                for (x1, y1, x2, y2, conf) in detections:
                    face_img = frame[y1:y2, x1:x2]
                    if face_img.size == 0:
                        continue

                    if config["enhance_faces"]:
                        face_img = enhance_face(face_img)

                    try:
                        rep = DeepFace.represent(
                            img_path=face_img,
                            model_name=config["recognition_model"],
                            enforce_detection=False,
                            detector_backend="skip",
                            align=False,
                            normalization="base",
                        )
                        if not rep:
                            continue
                        embedding = l2_normalize(np.array(rep[0]["embedding"], dtype=np.float32))

                        name, dist = compute_best_match(embedding, known_faces)
                        if dist < config["threshold"]:
                            recognized_faces.append(name)
                            recognized_details.append((name, dist, (x1, y1, x2, y2)))

                            # Lip region (heuristic)
                            mouth_x1 = x1 + int((x2 - x1) * 0.25)
                            mouth_y1 = y1 + int((y2 - y1) * 0.6)
                            mouth_x2 = x1 + int((x2 - x1) * 0.75)
                            mouth_y2 = y1 + int((y2 - y1) * 0.9)
                            mouth_roi = (mouth_x1, mouth_y1, mouth_x2, mouth_y2)

                            if prev_frame is not None:
                                movement, magnitude = detect_lip_movement(prev_frame, frame, mouth_roi, config["lip_movement_threshold"])
                                if movement is not None:
                                    movement_score = max(movement_score, magnitude or 0.0)
                                    if (magnitude or 0.0) > best_movement:
                                        best_movement = magnitude or 0.0
                                        current_speaker = name

                            conf_pct = distance_to_confidence(dist, config["threshold"]) * 100.0
                            best_confidence_overall = max(best_confidence_overall, conf_pct)

                        # Draw bounding box and label (green if recognized, red otherwise)
                        is_recognized = dist < config["threshold"]
                        label_name = name if is_recognized else "Unknown"
                        color = (0, 255, 0) if (current_speaker == name and is_recognized) else ((0, 200, 0) if is_recognized else (0, 0, 255))
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, f"{label_name} ({dist:.2f})", (x1, max(15, y1 - 10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
                    except Exception as e:
                        print(f"Recognition error: {str(e)}")

                # Update speaker history
                if current_speaker:
                    speaker_history[current_speaker] += 1

                # Collect current speech (active segment)
                current_speech = find_active_transcript(transcript_segments, timestamp)

                # Write to CSV
                csv_writer.writerow([
                    f"{timestamp:.2f}",
                    people_in_frame,
                    ", ".join(recognized_faces) if recognized_faces else "None",
                    current_speaker if current_speaker else "None",
                    current_speech,
                    f"{best_confidence_overall:.1f}%" if best_confidence_overall > 0 else "N/A",
                    f"{movement_score:.1f}" if movement_score > 0 else "N/A",
                ])

                # Overlay info on video
                info_text = f"People: {people_in_frame} | Speaker: {current_speaker or 'None'}"
                cv2.putText(frame, info_text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                if current_speech:
                    y_offset = 40
                    # simple line-wrapping for display
                    wrap = 60
                    for i in range(0, len(current_speech), wrap):
                        line = current_speech[i:i + wrap]
                        cv2.putText(frame, line, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        y_offset += 25

                out.write(frame)
                prev_frame = frame.copy()
                pbar.update(1)

    cap.release()
    out.release()

    print("\nSpeaker Summary:")
    # Note: speaker_history is only in local scope if needed externally; we could return it if required.
    # For now, just inform user that metrics are in CSV.
    print("- Detailed per-frame metrics written to CSV output.")


# ================= Main =================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Speaker Recognition + Transcription Pipeline")
    parser.add_argument("--dataset-path", type=str, default=DEFAULT_CONFIG["dataset_path"], help="Path to the actors dataset root")
    parser.add_argument("--video-path", type=str, default=DEFAULT_CONFIG["video_path"], help="Path to the input video file")
    parser.add_argument("--output-video", type=str, default=DEFAULT_CONFIG["output_video"], help="Path for annotated output video")
    parser.add_argument("--output-csv", type=str, default=DEFAULT_CONFIG["output_csv"], help="Path for CSV metrics output")
    parser.add_argument("--yolo-model", type=str, default=DEFAULT_CONFIG["yolo_model"], help="YOLO face model path/name (if missing, uses RetinaFace)")
    parser.add_argument("--recognition-model", type=str, default=DEFAULT_CONFIG["recognition_model"], help="DeepFace recognition model name")
    parser.add_argument("--whisper-model", type=str, default=DEFAULT_CONFIG["whisper_model"], help="Whisper model size/name (auto-chosen if omitted)")

    parser.add_argument("--threshold", type=float, default=DEFAULT_CONFIG["threshold"], help="L2 distance threshold for recognition")
    parser.add_argument("--frame-skip", type=int, default=DEFAULT_CONFIG["frame_skip"], help="Process every Nth frame")
    parser.add_argument("--min-confidence", type=float, default=DEFAULT_CONFIG["min_confidence"], help="Min detector confidence (YOLO)")
    parser.add_argument("--lip-movement-threshold", type=float, default=DEFAULT_CONFIG["lip_movement_threshold"], help="Optical flow magnitude threshold")
    parser.add_argument("--min-face-size", type=int, default=DEFAULT_CONFIG["min_face_size"], help="Min face size in pixels")
    parser.add_argument("--no-enhance-faces", action="store_true", help="Disable face enhancement")

    return parser.parse_args()


def main() -> None:
    print("\n🚀 Starting Speaker Recognition and Transcription Pipeline")
    args = parse_args()

    config = DEFAULT_CONFIG.copy()
    config.update({
        "dataset_path": args.dataset_path,
        "video_path": args.video_path,
        "output_video": args.output_video,
        "output_csv": args.output_csv,
        "yolo_model": args.yolo_model,
        "recognition_model": args.recognition_model,
        "whisper_model": args.whisper_model,
        "threshold": float(args.threshold),
        "frame_skip": int(args.frame_skip),
        "min_confidence": float(args.min_confidence),
        "lip_movement_threshold": float(args.lip_movement_threshold),
        "min_face_size": int(args.min_face_size),
        "enhance_faces": not args.no_enhance_faces,
    })

    try:
        verify_paths(config["dataset_path"], config["video_path"])
        known_faces = load_known_faces(config["dataset_path"], config["recognition_model"])
        process_video(config, known_faces)

        print(f"\n✅ Pipeline completed successfully!")
        print(f" - Output video: {config['output_video']}")
        print(f" - Transcript CSV: {config['output_csv']}")
    except Exception as e:
        print(f"\n❌ Pipeline failed: {str(e)}")


if __name__ == "__main__":
    main()