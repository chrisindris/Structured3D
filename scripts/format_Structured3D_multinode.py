#!/usr/bin/env python3

"""Formatter for accumulating Structured3D text and scene assets into HDF5.

This script processes the extracted Structured3D native directories (e.g., 2D_rendering)
and packs the images and camera data into HDF5 files using a format compatible with SPAR-7M-RGBD.

Corrupt / unreadable source files (e.g. residual CRC/header/data errors from archive
extraction) are skipped and never written into the output HDF5 or JSON index files.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
from PIL import Image, UnidentifiedImageError

try:
	from tqdm import tqdm
except ImportError:
	def tqdm(iterable, *args, **kwargs):
		return iterable

IMAGE_PACKING = {
	"image_color": {"h5_name": "image_color.h5", "index_name": "image_color.json", "index_field": "order"},
	"image_depth": {"h5_name": "image_depth.h5", "index_name": "image_depth.json", "index_field": "order"},
}

MATRIX_PACKING = {
	"camera_pose": {
		"h5_name": "camera_pose.h5",
		"index_name": "camera_pose.json",
		"index_field": "index",
		"expected_shape": (12,),
	},
	"camera_xyz": {
		"h5_name": "camera_xyz.h5",
		"index_name": "camera_xyz.json",
		"index_field": "index",
		"expected_shape": (3,),
	},
}

# Count of source files excluded due to corruption / unreadable content.
_SKIPPED_CORRUPT = 0


def _note_skipped(source_path: Path, reason: str) -> None:
	"""Track skipped corrupt files without spamming the job log."""
	global _SKIPPED_CORRUPT
	_SKIPPED_CORRUPT += 1
	# Keep quiet per user request; only print occasionally for progress visibility.
	if _SKIPPED_CORRUPT <= 5 or _SKIPPED_CORRUPT % 100 == 0:
		print(f"Skipping unreadable file ({reason}): {source_path}")


def write_json(destination_path: Path, data: dict) -> None:
	destination_path.parent.mkdir(parents=True, exist_ok=True)
	with destination_path.open("w", encoding="utf-8") as json_file:
		json.dump(data, json_file, indent=2, sort_keys=True)
		json_file.write("\n")

def read_json(source_path: Path) -> dict[str, dict[str, object]]:
	if not source_path.exists():
		return {}
	with source_path.open("r", encoding="utf-8") as json_file:
		data = json.load(json_file)
	if isinstance(data, dict):
		return data
	return {}

class IndexCache:
	def __init__(self) -> None:
		self._cache: dict[Path, dict[str, dict[str, object]]] = {}

	def get(self, index_path: Path) -> dict[str, dict[str, object]]:
		if index_path not in self._cache:
			self._cache[index_path] = read_json(index_path)
		return self._cache[index_path]

	def has(self, index_path: Path, key: str) -> bool:
		return key in self.get(index_path)

	def next_position(self, index_path: Path, position_field: str) -> int:
		max_position = -1
		for entry in self.get(index_path).values():
			position = entry.get(position_field)
			if isinstance(position, int):
				max_position = max(max_position, position)
		return max_position + 1

	def upsert(self, index_path: Path, key: str, entry: dict[str, object]) -> None:
		index_data = self.get(index_path)
		index_data[key] = entry
		write_json(index_path, index_data)


def _load_image_array(source_path: Path) -> np.ndarray | None:
	"""Fully decode an image; return None if empty/corrupt/unreadable."""
	try:
		if not source_path.is_file() or source_path.stat().st_size == 0:
			_note_skipped(source_path, "empty or missing")
			return None
		with Image.open(source_path) as image_file:
			# Force full decode so truncated/CRC-corrupt files fail here, not later.
			image_file.load()
			payload = np.array(image_file)
		if payload.size == 0:
			_note_skipped(source_path, "empty image array")
			return None
		return payload
	except (OSError, UnidentifiedImageError, ValueError, SyntaxError) as exc:
		_note_skipped(source_path, type(exc).__name__)
		return None


def pack_encoded_file(source_path: Path, scene_root: Path, destination_folder: Path, packing_config: dict[str, str], index_cache: IndexCache) -> bool:
	# Use relative path to avoid overwriting files with the same name across rooms/perspectives
	file_name = str(source_path.relative_to(scene_root)).replace("/", "_")
	index_path = destination_folder / packing_config["index_name"]
	if index_cache.has(index_path, file_name):
		return False

	payload = _load_image_array(source_path)
	if payload is None:
		# Corrupt/unreadable: do not create h5 dataset or json index entry.
		return False

	destination_folder.mkdir(parents=True, exist_ok=True)
	h5_path = destination_folder / packing_config["h5_name"]

	with h5py.File(h5_path, "a") as h5_file:
		if file_name in h5_file:
			stored = h5_file[file_name]
			index_cache.upsert(
				index_path,
				file_name,
				{
					"dataset": file_name,
					"dtype": str(stored.dtype),
					packing_config["index_field"]: index_cache.next_position(index_path, packing_config["index_field"]),
					"shape": list(stored.shape),
				},
			)
			return False
		h5_file.create_dataset(file_name, data=payload, compression="gzip", compression_opts=9)

	index_cache.upsert(
		index_path,
		file_name,
		{
			"dataset": file_name,
			"dtype": str(payload.dtype),
			packing_config["index_field"]: index_cache.next_position(index_path, packing_config["index_field"]),
			"shape": list(payload.shape),
		},
	)
	return True

def pack_matrix_file(source_path: Path, scene_root: Path, destination_folder: Path, packing_config: dict[str, object], index_cache: IndexCache) -> bool:
	file_name = str(source_path.relative_to(scene_root)).replace("/", "_")
	index_path = destination_folder / str(packing_config["index_name"])
	if index_cache.has(index_path, file_name):
		return False

	try:
		if not source_path.is_file() or source_path.stat().st_size == 0:
			_note_skipped(source_path, "empty or missing")
			return False
		matrix = np.loadtxt(source_path, dtype=np.float32)
	except (OSError, ValueError, UnicodeDecodeError) as exc:
		_note_skipped(source_path, type(exc).__name__)
		return False

	expected_shape = tuple(packing_config["expected_shape"])
	matrix = np.asarray(matrix, dtype=np.float32).ravel()
	if matrix.shape != expected_shape:
		_note_skipped(source_path, f"shape {matrix.shape} != expected {expected_shape}")
		return False

	destination_folder.mkdir(parents=True, exist_ok=True)
	h5_path = destination_folder / str(packing_config["h5_name"])
	with h5py.File(h5_path, "a") as h5_file:
		if file_name in h5_file:
			stored = h5_file[file_name]
			index_cache.upsert(
				index_path,
				file_name,
				{
					"dataset": file_name,
					"dtype": str(stored.dtype),
					str(packing_config["index_field"]): index_cache.next_position(index_path, str(packing_config["index_field"])),
					"shape": list(stored.shape),
				},
			)
			return False
		h5_file.create_dataset(file_name, data=matrix, compression="gzip", compression_opts=9)

	index_cache.upsert(
		index_path,
		file_name,
		{
			"dataset": file_name,
			"dtype": str(matrix.dtype),
			str(packing_config["index_field"]): index_cache.next_position(index_path, str(packing_config["index_field"])),
			"shape": list(matrix.shape),
		},
	)
	return True


def copy_file(source_path: Path, scene_root: Path, destination_folder: Path) -> bool:
	"""Copy a non-packed asset. Returns False if the source is skipped as corrupt."""
	suffix = source_path.suffix.lower()
	try:
		if not source_path.is_file() or source_path.stat().st_size == 0:
			_note_skipped(source_path, "empty or missing")
			return False
		# Validate image/json content before copying so corrupt files never land in the dataset.
		if suffix in (".png", ".jpg", ".jpeg"):
			if _load_image_array(source_path) is None:
				return False
		elif suffix == ".json":
			with source_path.open("r", encoding="utf-8") as json_file:
				json.load(json_file)
		elif suffix == ".txt":
			# Ensure text is decodable; content may still be unused by packers.
			source_path.read_text(encoding="utf-8", errors="strict")
	except (OSError, UnidentifiedImageError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
		_note_skipped(source_path, type(exc).__name__)
		return False

	file_name = str(source_path.relative_to(scene_root)).replace("/", "_")
	destination_path = destination_folder / file_name
	destination_path.parent.mkdir(parents=True, exist_ok=True)
	try:
		shutil.copy2(source_path, destination_path)
	except OSError as exc:
		_note_skipped(source_path, type(exc).__name__)
		return False
	return True


def classify_and_process(source_path: Path, scene_root: Path, combined_dataset: Path, index_cache: IndexCache) -> None:
	suffix = source_path.suffix.lower()
	name = source_path.name
	destination_folder = combined_dataset / scene_root.name

	if suffix in (".png", ".jpg", ".jpeg"):
		if name.startswith("rgb_"):
			pack_encoded_file(source_path, scene_root, destination_folder, IMAGE_PACKING["image_color"], index_cache)
		elif name == "depth.png":
			pack_encoded_file(source_path, scene_root, destination_folder, IMAGE_PACKING["image_depth"], index_cache)
		else:
			# Just copy other images (semantic, instance, normal, albedo) without packing
			copy_file(source_path, scene_root, destination_folder)
	elif suffix == ".txt":
		if name == "camera_pose.txt":
			pack_matrix_file(source_path, scene_root, destination_folder, MATRIX_PACKING["camera_pose"], index_cache)
		elif name == "camera_xyz.txt":
			pack_matrix_file(source_path, scene_root, destination_folder, MATRIX_PACKING["camera_xyz"], index_cache)
		else:
			copy_file(source_path, scene_root, destination_folder)
	elif suffix == ".json":
		copy_file(source_path, scene_root, destination_folder)


def pack_scene(scene_path: Path, combined_dataset: Path, index_cache: IndexCache) -> None:
	for source_path in sorted(path for path in scene_path.rglob("*") if path.is_file()):
		classify_and_process(source_path, scene_path, combined_dataset, index_cache)


def iter_scene_dirs(root: Path) -> Iterable[Path]:
	for scene_path in root.rglob("scene_*"):
		if scene_path.is_dir():
			yield scene_path

def pack_scenes(extract_root: Path, combined_dataset: Path) -> None:
	global _SKIPPED_CORRUPT
	_SKIPPED_CORRUPT = 0
	scene_paths = list(iter_scene_dirs(extract_root))
	index_cache = IndexCache()
	for scene_path in tqdm(scene_paths, desc="Packing scenes", unit="scene"):
		pack_scene(scene_path, combined_dataset, index_cache)
	if _SKIPPED_CORRUPT:
		print(f"Excluded {_SKIPPED_CORRUPT} unreadable/corrupt source file(s) from the packed dataset.")

def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("--combined-dataset", type=Path, required=True)
	parser.add_argument("--extract-root", type=Path, required=True)
	args = parser.parse_args()

	pack_scenes(args.extract_root, args.combined_dataset)

if __name__ == "__main__":
	main()
