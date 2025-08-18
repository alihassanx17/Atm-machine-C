from __future__ import annotations
import argparse
import csv
import os
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Tuple


# ------------------------------
# Utilities
# ------------------------------

def safe_mkdir(path: str) -> None:
	directory = os.path.dirname(path)
	if directory and not os.path.exists(directory):
		os.makedirs(directory, exist_ok=True)


def list_image_files(root_dir: str) -> List[str]:
	valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
	image_paths: List[str] = []
	for dirpath, _, filenames in os.walk(root_dir):
		for fname in filenames:
			ext = os.path.splitext(fname)[1].lower()
			if ext in valid_exts:
				image_paths.append(os.path.join(dirpath, fname))
	return image_paths


def clamp_box(x: int, y: int, w: int, h: int, width: int, height: int) -> Tuple[int, int, int, int]:
	x = max(0, x)
	y = max(0, y)
	w = max(0, min(w, width - x))
	h = max(0, min(h, height - y))
	return x, y, w, h


def compute_mean_abs_diff(prev_roi: "np.ndarray", curr_roi: "np.ndarray") -> float:
	import cv2
	import numpy as np
	if prev_roi is None or curr_roi is None:
		return 0.0
	if prev_roi.shape != curr_roi.shape:
		return 0.0
	diff = cv2.absdiff(prev_roi, curr_roi)
	return float(np.mean(diff))


def draw_label(img: "np.ndarray", text: str, x: int, y: int, color: Tuple[int, int, int]) -> None:
	import cv2
	cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, lineType=cv2.LINE_AA)


# ------------------------------
# Face database
# ------------------------------

def load_known_faces(dataset_path: str, models: List[str], detector_backend: str) -> Dict[str, List[Dict[str, "np.ndarray"]]]:
	from deepface import DeepFace
	import numpy as np
	print("[INFO] Loading known faces...")
	if not os.path.isdir(dataset_path):
		raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")

	known_faces: Dict[str, List[Dict[str, "np.ndarray"]]] = defaultdict(list)

	# Each immediate subdirectory of dataset_path is a class/person
	for person_name in sorted(os.listdir(dataset_path)):
		person_folder = os.path.join(dataset_path, person_name)
		if not os.path.isdir(person_folder):
			continue
		image_files = list_image_files(person_folder)
		if not image_files:
			continue

		for img_path in image_files:
			for model_name in models:
				try:
					rep = DeepFace.represent(
						img_path=img_path,
						model_name=model_name,
						detector_backend=detector_backend,
						enforce_detection=False,
					)
					if not rep:
						continue
					embedding = np.asarray(rep[0]["embedding"], dtype=np.float32)
					known_faces[person_name].append({
						"model": model_name,
						"embedding": embedding,
					})
				except Exception as exc:  # noqa: BLE001
					print(f"[WARN] Skipped {img_path} with {model_name}: {exc}")

	total = sum(len(v) for v in known_faces.values())
	print(f"[INFO] Loaded embeddings: {total} across {len(known_faces)} identities")
	return known_faces


def l2_distance(vec_a: "np.ndarray", vec_b: "np.ndarray") -> float:
	import numpy as np
	return float(np.linalg.norm(vec_a - vec_b))


# ------------------------------
# CSV helpers
# ------------------------------

def initialize_csv(csv_path: str) -> None:
	safe_mkdir(csv_path)
	with open(csv_path, mode="w", newline="") as file:
		writer = csv.writer(file)
		writer.writerow([
			"Timestamp",
			"Frame Number",
			"Video Time (s)",
			"Person ID",
			"Name",
			"Detection Confidence",
			"Distance Score",
			"Is Speaking",
			"Lip Movement Score",
			"Bounding Box (x,y,w,h)",
		])


def write_to_csv(csv_path: str, frame_rows: List[List[object]]) -> None:
	with open(csv_path, mode="a", newline="") as file:
		writer = csv.writer(file)
		writer.writerows(frame_rows)


# ------------------------------
# Video processing
# ------------------------------

def process_video(
	video_path: str,
	output_path: str,
	csv_output_path: str,
	known_faces: Dict[str, List[Dict[str, "np.ndarray"]]],
	models: List[str],
	detector_backend: str,
	min_confidence: float,
	lip_movement_threshold: float,
	frame_skip: int,
) -> None:
	from deepface import DeepFace
	import cv2
	import numpy as np
	initialize_csv(csv_output_path)

	cap = cv2.VideoCapture(video_path)
	if not cap.isOpened():
		raise IOError(f"Could not open video file {video_path}")

	fps = cap.get(cv2.CAP_PROP_FPS)
	if fps <= 0:
		fps = 25.0
	width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
	height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

	fourcc = cv2.VideoWriter_fourcc(*"mp4v")
	safe_mkdir(output_path)
	out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

	print("[INFO] Processing video...")
	frame_index = -1

	# Per-face temporal state
	prev_mouth_rois: Dict[str, "np.ndarray"] = {}
	person_counter = 1
	person_ids: Dict[str, int] = {}

	try:
		while True:
			ret, frame = cap.read()
			if not ret:
				break

			frame_index += 1
			if frame_skip > 1 and (frame_index % frame_skip != 0):
				out.write(frame)
				continue

			frame_rows: List[List[object]] = []
			current_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
			video_time_s = frame_index / fps if fps > 0 else 0.0

			try:
				detections = DeepFace.extract_faces(
					img_path=frame,
					detector_backend=detector_backend,
					enforce_detection=False,
					align=True,
				)
			except Exception as exc:  # noqa: BLE001
				print(f"[ERROR] Detection failed on frame {frame_index}: {exc}")
				out.write(frame)
				continue

			for face in detections:
				# Confidence handling may vary by backend
				conf = float(face.get("confidence", 1.0) or 1.0)
				if conf < min_confidence:
					continue

				facial_area = face.get("facial_area", {})
				x, y, w, h = (
					int(facial_area.get("x", 0)),
					int(facial_area.get("y", 0)),
					int(facial_area.get("w", 0)),
					int(facial_area.get("h", 0)),
				)
				x, y, w, h = clamp_box(x, y, w, h, width, height)
				if w == 0 or h == 0:
					continue

				face_key = f"{x},{y},{w},{h}"
				face_crop = frame[y : y + h, x : x + w]
				if face_crop.size == 0:
					continue

				# Lip/mouth movement: use bottom-half mean abs diff in grayscale
				mouth_roi = face_crop[h // 2 : h, 0:w]
				mouth_gray = cv2.cvtColor(mouth_roi, cv2.COLOR_BGR2GRAY)
				mouth_gray = cv2.resize(mouth_gray, (64, 32))
				prev_mouth = prev_mouth_rois.get(face_key)
				lip_score = compute_mean_abs_diff(prev_mouth, mouth_gray)
				is_speaking = lip_score > lip_movement_threshold

				# Multi-model recognition
				best_match = "Unknown"
				min_distance = float("inf")
				person_id = -1

				for model_name in models:
					try:
						rep = DeepFace.represent(
							img_path=face_crop,
							model_name=model_name,
							detector_backend="skip",
							enforce_detection=False,
						)
						if not rep:
							continue
						embedding = np.asarray(rep[0]["embedding"], dtype=np.float32)

						for name, records in known_faces.items():
							for record in records:
								if record["model"] != model_name:
									continue
								dist = l2_distance(embedding, record["embedding"])
								if dist < min_distance:
									min_distance = dist
									best_match = name
					except Exception as exc:  # noqa: BLE001
						print(f"[WARN] Recognition failed on frame {frame_index} with {model_name}: {exc}")

				if best_match != "Unknown":
					if best_match not in person_ids:
						person_ids[best_match] = person_counter
						person_counter += 1
					person_id = person_ids[best_match]

				# Log row
				frame_rows.append([
					current_timestamp,
					frame_index,
					round(video_time_s, 3),
					person_id,
					best_match,
					round(conf, 3),
					round(min_distance if np.isfinite(min_distance) else -1.0, 4),
					bool(is_speaking),
					round(lip_score, 3),
					f"{x},{y},{w},{h}",
				])

				# Draw visuals
				color = (0, 255, 0) if best_match != "Unknown" else (0, 0, 255)
				cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
				label = f"ID:{person_id if person_id >= 0 else '?'} {best_match} ({min_distance:.2f})"
				draw_label(frame, label, x, max(0, y - 8), color)
				if is_speaking:
					draw_label(frame, "SPEAKING", x, y + h + 20, (0, 0, 255))
					draw_label(frame, f"Lip: {lip_score:.1f}", x, y + h + 40, (0, 255, 255))

				# Update temporal state
				prev_mouth_rois[face_key] = mouth_gray

			if frame_rows:
				write_to_csv(csv_output_path, frame_rows)

			out.write(frame)

	finally:
		cap.release()
		out.release()
		import cv2 as _cv2
		_cv2.destroyAllWindows()

	print(f"[SUCCESS] Video saved to {output_path}")
	print(f"[SUCCESS] Recognition log saved to {csv_output_path}")


# ------------------------------
# CLI
# ------------------------------

def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Video face recognition with lip movement detection")
	parser.add_argument("--dataset-path", type=str, required=True, help="Path to dataset with subfolders per identity")
	parser.add_argument("--video-path", type=str, required=True, help="Input video path")
	parser.add_argument("--output-path", type=str, default="/workspace/output/enhanced_output.mp4", help="Output video path")
	parser.add_argument("--csv-output-path", type=str, default="/workspace/output/face_recognition_log.csv", help="CSV log output path")
	parser.add_argument("--models", type=str, default="ArcFace,Facenet", help="Comma-separated DeepFace models to use")
	parser.add_argument("--detector-backend", type=str, default="retinaface", help="Face detector backend (e.g., retinaface, opencv, mtcnn)")
	parser.add_argument("--min-confidence", type=float, default=0.7, help="Minimum detector confidence to accept a face")
	parser.add_argument("--lip-threshold", type=float, default=5.0, help="Threshold on mean abs diff of mouth ROI to flag speaking")
	parser.add_argument("--frame-skip", type=int, default=2, help="Process every Nth frame")
	return parser.parse_args()


def main() -> None:
	args = parse_args()

	models = [m.strip() for m in args.models.split(",") if m.strip()]
	if not models:
		raise ValueError("At least one model must be provided")

	known_faces = load_known_faces(
		dataset_path=args.dataset_path,
		models=models,
		detector_backend=args.detector_backend,
	)

	process_video(
		video_path=args.video_path,
		output_path=args.output_path,
		csv_output_path=args.csv_output_path,
		known_faces=known_faces,
		models=models,
		detector_backend=args.detector_backend,
		min_confidence=args.min_confidence,
		lip_movement_threshold=args.lip_threshold,
		frame_skip=args.frame_skip,
	)


if __name__ == "__main__":
	main()