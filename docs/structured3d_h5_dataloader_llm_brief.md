# LLM Brief: Implement a PyTorch DataLoader for Structured3D (H5/JSON)

**Audience:** an LLM coding agent  
**Deliverable:** working Python package that loads the converted Structured3D dataset and (optionally) exports LLaMA-Factory–compatible multimodal JSON  
**Do not invent on-disk paths or modalities.** This brief is normative for the **current** packed dataset.

---

## 1. Objective

Implement a robust **PyTorch `Dataset` + `DataLoader`** for the HDF5/JSON version of Structured3D currently located at:

```text
/scratch/indrisch/Structured3D_data_combined_h5_multinode
```

Then implement a **LLaMA-Factory export path** that materializes RGB (and optional depth) images as PNG files and emits ShareGPT-style multimodal JSON that stock LLaMA-Factory can register via `dataset_info.json`.

### Done means

1. `Structured3DH5Dataset` indexes samples from `image_color.json`, joins depth/camera/layout when present, and returns tensors + metadata.
2. Multi-worker `DataLoader` works (h5py-safe).
3. Train/val/test splits match the official Structured3D ranges; full-scene errata IDs are excluded by default.
4. An export script writes PNGs + ShareGPT JSON + a `dataset_info.json` fragment for LLaMA-Factory.
5. Acceptance tests in §12 pass.

### Non-goals

- Re-downloading or re-converting the native zip/7z Structured3D release.
- Changing `scripts/format_Structured3D_multinode*.{sh,py}`.
- Assuming loose `semantic.png` / `instance.png` / `albedo.png` / `normal.png` / `layout.txt` exist (they do **not** in the current final tree).
- Full model training configs beyond dataset registration.

---

## 2. Source of truth (read these)

| Resource | Why |
|----------|-----|
| **This brief** | On-disk H5/JSON contract as packed today |
| `data_organization.md` | Meaning of annotations, units, camera conventions |
| `scripts/format_Structured3D_multinode.py` | Exact packing rules (what goes into which H5/JSON) |
| `scripts/format_Structured3D_multinode.sh` | Final path + `--strip-loose-files` behavior |
| `README.md` | Official train/val/test scene ID ranges |
| `metadata/errata.txt` | Invalid scenes / rooms to skip |
| `metadata/room_types.txt` | Room type strings in `annotation_3d.json` |

Default dataset root (configurable):

```text
/scratch/indrisch/Structured3D_data_combined_h5_multinode
```

~3500 scene directories: `scene_00000` … `scene_03499`.

---

## 3. How this dataset was produced (context)

Pipeline:

1. Extract native Structured3D archives.
2. `format_Structured3D_multinode.py` packs each scene:
   - `rgb_*.png` → `image_color.h5` + `image_color.json`
   - `depth.png` → `image_depth.h5` + `image_depth.json`
   - `camera_pose.txt` → `camera_pose.h5` + `camera_pose.json`
   - `camera_xyz.txt` → `camera_xyz.h5` + `camera_xyz.json`
   - JSON sidecars (`layout.json`, `annotation_3d.json`, `bbox_3d.json`) copied with flattened names
   - Other images (`semantic`, `instance`, `albedo`, `normal`) were **copied as loose files**
3. `--strip-loose-files` deleted remaining `*.png` / `*.jpg` / `*.txt` after packing.

**Consequence:** only modalities that live in H5 or retained JSON remain. Semantic/instance/albedo/normal/panorama `layout.txt` are **gone** from the final root.

Keys inside H5/JSON are the original path relative to the scene directory with `/` replaced by `_`:

```python
key = str(source_path.relative_to(scene_root)).replace("/", "_")
```

---

## 4. On-disk contract (normative)

### 4.1 Per-scene layout

Every scene is a **flat** directory:

```text
/scratch/indrisch/Structured3D_data_combined_h5_multinode/
  scene_XXXXX/
    image_color.h5
    image_color.json
    image_depth.h5
    image_depth.json
    camera_pose.h5
    camera_pose.json
    camera_xyz.h5
    camera_xyz.json
    annotation_3d.json
    bbox_3d.json
    2D_rendering_<roomID>_perspective_<empty|full>_<posID>_layout.json
    ...
```

There are **no nested** `2D_rendering/` folders and **no** loose RGB/depth PNGs in the final tree.

### 4.2 What is present vs absent

| Modality | Present? | Storage |
|----------|----------|---------|
| RGB (empty/simple/full, cold/raw/warm) | Yes (subset per scene) | `image_color.h5` |
| Depth | Yes when packed | `image_depth.h5` |
| Perspective camera pose | Yes when packed | `camera_pose.h5` |
| Panorama camera xyz | Yes when packed | `camera_xyz.h5` |
| Perspective layout | Yes (JSON sidecars) | `*_layout.json` files |
| Scene structure | Yes | `annotation_3d.json` |
| Oriented bboxes | Yes | `bbox_3d.json` |
| Semantic / instance / albedo / normal | **No** | stripped |
| Panorama `layout.txt` | **No** | stripped |

Scenes are **heterogeneous**. Examples observed on disk:

- `scene_00000`: perspective **empty** RGB only (`720×1280×4`), with matching depth + pose; layout JSONs for empty **and** full may exist, but only empty RGB is in H5.
- `scene_00560`: perspective **full** RGB only.
- `scene_03499`: **panorama** empty/simple/full × cold/raw/warm (`512×1024×4`); no perspective RGB in that scene’s color index.

**Rule:** build the sample list from `image_color.json` keys. Never invent samples from layout-only files.

### 4.3 Index JSON schema

**Images** (`image_color.json`, `image_depth.json`):

```json
{
  "2D_rendering_485142_perspective_empty_0_rgb_rawlight.png": {
    "dataset": "2D_rendering_485142_perspective_empty_0_rgb_rawlight.png",
    "dtype": "uint8",
    "order": 0,
    "shape": [720, 1280, 4]
  }
}
```

**Cameras** (`camera_pose.json`, `camera_xyz.json`) — field name is **`index`**, not `order`:

```json
{
  "2D_rendering_485142_perspective_empty_0_camera_pose.txt": {
    "dataset": "2D_rendering_485142_perspective_empty_0_camera_pose.txt",
    "dtype": "float32",
    "index": 0,
    "shape": [12]
  }
}
```

H5 dataset name == JSON key == `entry["dataset"]`. Arrays are gzip-compressed (`compression="gzip"`, opts `9` at write time).

### 4.4 Real key examples (copy these patterns)

**Perspective RGB / depth / pose / layout** (`scene_00000`):

```text
color:  2D_rendering_485142_perspective_empty_0_rgb_rawlight.png
depth:  2D_rendering_485142_perspective_empty_0_depth.png
pose:   2D_rendering_485142_perspective_empty_0_camera_pose.txt
layout: 2D_rendering_485142_perspective_empty_0_layout.json   # sidecar file on disk
```

**Perspective full** (`scene_00560`):

```text
2D_rendering_143_perspective_full_0_rgb_rawlight.png
```

**Panorama RGB / depth / xyz** (`scene_03499`):

```text
color: 2D_rendering_142531_panorama_empty_rgb_coldlight.png
       2D_rendering_142531_panorama_empty_rgb_rawlight.png
       2D_rendering_142531_panorama_empty_rgb_warmlight.png
       2D_rendering_142531_panorama_simple_rgb_rawlight.png
       2D_rendering_142531_panorama_full_rgb_rawlight.png
depth: 2D_rendering_142531_panorama_empty_depth.png
xyz:   2D_rendering_142531_panorama_camera_xyz.txt
```

Note: panorama `camera_xyz` is **per room**, shared across empty/simple/full and lighting. There is **no** position ID in panorama RGB keys.

### 4.5 Array dtypes, shapes, units

| Data | dtype | typical shape | units / notes |
|------|-------|---------------|---------------|
| RGB(A) | `uint8` | `[H,W,3]` or **`[H,W,4]`** | Often **RGBA**. Perspective often `720×1280×4`; panorama often `512×1024×4`. |
| Depth | `uint16` | `[H,W]` | **Millimeters**. `0` = no reading. Convert to meters with `/ 1000.0`. |
| Camera pose | `float32` | `[12]` | See §4.6 |
| Camera xyz | `float32` | `[3]` | Millimeters, global coords |

### 4.6 Camera conventions (from `data_organization.md`)

**Perspective `camera_pose` (12 floats):**

```text
vx vy vz  tx ty tz  ux uy uz  xfov yfov  1
```

- `(vx,vy,vz)`: eye position (mm, global)
- `(tx,ty,tz)`: view direction
- `(ux,uy,uz)`: up direction
- `xfov`, `yfov`: half-angles of horizontal/vertical FOV in **radians**
- final `1`: constant (Matterport-style)

**Panorama `camera_xyz` (3 floats):** camera position in mm, global. Direction is always along the **negative y-axis**; **z is up**.

### 4.7 Annotation schemas (sidecars)

**`annotation_3d.json`** (scene-level): keys include  
`junctions`, `lines`, `planes`, `semantics`, `planeLineMatrix`, `lineJunctionMatrix`, `cuboids`, `manhattan`.  
Semantics `type` includes room types plus `door` / `window` / `outwall`, etc.

**`bbox_3d.json`**: list of `{ID, basis, coeffs, centroid}` oriented boxes (world coords).

**Perspective `*_layout.json`**:

```json
{
  "junctions": [
    {"ID": null, "coordinate": [1063.91, 0.0], "isvisible": true}
  ],
  "planes": [
    {
      "ID": 34,
      "visible_mask": [[...junction ids...]],
      "amodal_mask": [[...]],
      "normal": [nx, ny, nz],
      "offset": 1380.43,
      "type": "wall"
    }
  ]
}
```

`ID` on a junction may be `null` for fake junctions.

---

## 5. Sample identity and key parsing

### 5.1 Canonical sample id

```text
{scene_id}/{color_key_without_trailing_image_suffix}
```

Example:

```text
scene_00000/2D_rendering_485142_perspective_empty_0_rgb_rawlight
```

Stable, unique, filesystem-safe if you replace `/` with `__` when writing export filenames.

### 5.2 Parse `color_key` into metadata

Implement a parser (regex recommended) that extracts:

| Field | Values |
|-------|--------|
| `room_id` | string digits |
| `view_type` | `perspective` \| `panorama` |
| `config` | `empty` \| `simple` \| `full` |
| `position_id` | int or `None` (perspective only) |
| `lighting` | `rawlight` \| `coldlight` \| `warmlight` |

**Perspective pattern:**

```text
2D_rendering_{room}_perspective_{config}_{pos}_rgb_{lighting}.png
```

**Panorama pattern:**

```text
2D_rendering_{room}_panorama_{config}_rgb_{lighting}.png
```

Reject keys that do not match if filters are applied; still be defensive against unexpected names (skip with a counter).

### 5.3 Join algorithm (must implement exactly)

Given `scene_dir` and `color_key`:

```text
LIGHTING_SUFFIXES = [
  "_rgb_rawlight.png",
  "_rgb_coldlight.png",
  "_rgb_warmlight.png",
]

def strip_rgb_suffix(color_key) -> stem:
    for s in LIGHTING_SUFFIXES:
        if color_key.endswith(s):
            return color_key[: -len(s)]
    raise ValueError(color_key)

stem = strip_rgb_suffix(color_key)
# stem examples:
#   2D_rendering_485142_perspective_empty_0
#   2D_rendering_142531_panorama_empty

depth_key  = stem + "_depth.png"
layout_name = stem + "_layout.json"          # file under scene_dir
pose_key   = stem + "_camera_pose.txt"       # perspective only; may be absent
# panorama xyz is per-room, not per-config:
# from room_id in key:
xyz_key    = f"2D_rendering_{room_id}_panorama_camera_xyz.txt"
```

**Presence checks:**

- Depth: `depth_key in image_depth.json` (and dataset exists in H5).
- Pose: only for `view_type == "perspective"`; `pose_key in camera_pose.json`.
- XYZ: only for `view_type == "panorama"`; `xyz_key in camera_xyz.json`.
- Layout: `(scene_dir / layout_name).is_file()` — perspective only in practice.

If `require_depth` / `require_pose` / `require_layout` is set and the modality is missing, **skip** the sample at index-build time (do not raise later in `__getitem__` for optional filters).

---

## 6. Official splits and errata

### 6.1 Splits (`README.md`)

| `split` | Inclusive scene range |
|---------|------------------------|
| `train` | `scene_00000` … `scene_02999` |
| `val`   | `scene_03000` … `scene_03249` |
| `test`  | `scene_03250` … `scene_03499` |
| `all`   | all available `scene_*` dirs |

Parse scene id as the integer after `scene_`.

### 6.2 Errata

From `metadata/errata.txt`, **full invalid scenes** (exclude entirely by default):

```text
scene_01155
scene_01714
scene_01816
scene_03398
scene_01192
scene_01852
```

Also parse room-level errata lines of the form `scene_XXXXX_room_YYYY` and, when filtering is enabled, drop samples whose `room_id` matches for that scene. If parsing is ambiguous, at minimum exclude the six full scenes above.

Default constructor path for errata: repo-relative `metadata/errata.txt` if the package lives in this repo; allow override.

---

## 7. Code to implement

### 7.1 Suggested package layout

Create:

```text
src/structured3d_h5/
  __init__.py
  dataset.py              # Structured3DH5Dataset
  index.py                # split enum, errata, master index build/cache
  keys.py                 # parse + join helpers
  collate.py              # collate_fn
  io_h5.py                # lazy per-worker H5 handles
  tasks.py                # text target builders for export
  export_llamafactory.py  # CLI export
  README.md               # short human usage
tests/
  test_structured3d_h5_smoke.py
```

Dependencies: `torch`, `h5py`, `numpy`, `Pillow` (export). Stdlib: `json`, `pathlib`, `re`, `dataclasses`.

### 7.2 Index record

Store **lightweight** records only (no pixels):

```python
@dataclass(frozen=True)
class SampleRecord:
    scene_id: str
    color_key: str
    depth_key: str | None
    pose_key: str | None
    xyz_key: str | None
    layout_name: str | None   # basename under scene_dir
    meta: dict                # parsed fields + flags
```

### 7.3 Index build algorithm

```text
function build_index(root, split, filters...):
  records = []
  for scene_dir in sorted(root.glob("scene_*")):
    if scene_id not in split_range: continue
    if scene_id in invalid_scenes: continue
    color_index = load_json(scene_dir / "image_color.json")  # {} if missing
    depth_index = load_json(scene_dir / "image_depth.json")
    pose_index  = load_json(scene_dir / "camera_pose.json")
    xyz_index   = load_json(scene_dir / "camera_xyz.json")
    for color_key in sorted(color_index.keys()):  # deterministic
      meta = parse_color_key(color_key)
      if meta is None: continue
      if meta.view_type not in view_types: continue
      if meta.config not in configs: continue
      if meta.lighting not in lightings: continue
      if room-level errata hit: continue
      depth_key, pose_key, xyz_key, layout_name = join(...)
      if require_depth and depth_key not in depth_index: continue
      if require_pose and meta.view_type == "perspective" and pose_key not in pose_index: continue
      if require_layout and not (scene_dir / layout_name).is_file(): continue
      # for panorama, require_pose is ignored; optionally require_xyz
      records.append(SampleRecord(...))
  return records
```

**Determinism:** sort scene dirs and color keys. Do **not** rely on JSON `order` for iteration order of the Dataset (still store `order` in meta if useful).

**Optional cache:** if `cache_index=True` and `index_cache_path` is set, write/read a JSON list of records to avoid re-scanning thousands of scene JSON files every job start. Invalidate when root mtime or filter fingerprint changes (store fingerprint in cache header).

### 7.4 `Structured3DH5Dataset` API

```python
class Structured3DH5Dataset(torch.utils.data.Dataset):
    def __init__(
        self,
        root: str | Path = "/scratch/indrisch/Structured3D_data_combined_h5_multinode",
        split: Literal["train", "val", "test", "all"] = "train",
        *,
        view_types: Sequence[str] = ("perspective",),
        configs: Sequence[str] = ("empty", "full"),
        lightings: Sequence[str] = ("rawlight",),
        require_depth: bool = True,
        require_pose: bool = True,       # perspective only
        require_xyz: bool = False,       # panorama only
        require_layout: bool = False,
        load_annotation_3d: bool = False,
        load_bbox_3d: bool = False,
        drop_alpha: bool = True,         # RGBA -> RGB
        depth_in_meters: bool = False,   # if True, also provide float meters
        transform=None,
        errata_path: Path | None = None,
        apply_errata: bool = True,
        index_cache_path: Path | None = None,
        cache_index: bool = False,
    ): ...
```

**Defaults rationale (do not change unless documented):**

- Perspective-first: layout JSON + 12-D pose available; easier for VLM export.
- `empty` + `full` when present.
- `rawlight` only by default (other lightings exist especially on panoramas).
- Depth required; pose required for perspective; layout optional (cheap to enable).

### 7.5 `__getitem__` return contract

Return a `dict` with **exactly** these keys:

| Key | Type | Required |
|-----|------|----------|
| `scene_id` | `str` | yes |
| `sample_id` | `str` | yes |
| `image` | `torch.Tensor` | yes — `uint8` HxWxC (C=3 if `drop_alpha`) **or** float after `transform` |
| `depth` | `torch.Tensor` or `None` | uint16 HxW, or float meters if only meters kept — prefer **both**: `depth` raw + `depth_m` optional |
| `depth_m` | `torch.Tensor` or `None` | float32 meters; invalid zeros stay 0 |
| `camera_pose` | `torch.Tensor` shape `(12,)` or `None` | float32 |
| `camera_xyz` | `torch.Tensor` shape `(3,)` or `None` | float32 |
| `layout` | `dict` or `None` | parsed JSON |
| `annotation_3d` | `dict` or `None` | only if flag |
| `bbox_3d` | `list` or `None` | only if flag |
| `meta` | `dict` | parsed key fields + modality flags + shapes/dtypes from indexes |

**Loading steps:**

1. Resolve `scene_dir = root / scene_id`.
2. Read color array: `np.asarray(h5["image_color.h5"][color_key])` via handle helper.
3. If `drop_alpha` and shape[-1]==4, use `...[..., :3].copy()`.
4. Load depth/pose/xyz similarly when keys non-None.
5. Load layout JSON from disk when requested/available.
6. Optionally load scene-level JSON with a **small LRU cache** keyed by `scene_id` (annotations are shared across all views).
7. Apply `transform` to image (and depth if transform supports it) last.
8. Convert numpy → `torch.from_numpy` (ensure writable contiguous arrays if needed).

### 7.6 H5 + DataLoader workers (mandatory)

**Problem:** `h5py.File` handles are not reliably fork-safe / shareable across workers.

**Required strategy:**

- Do **not** open all H5 files in the parent process and share them.
- Keep a process-local dict: `(scene_id, h5_basename) -> h5py.File`.
- Open lazily on first access inside the worker.
- Implement `__getstate__` that drops open handles before pickling the dataset for workers (re-open after fork).
- Prefer `swmr=False` read-only `"r"`.

Recommended DataLoader defaults for docs/README:

```python
DataLoader(
    ds,
    batch_size=4,
    shuffle=True,
    num_workers=4,
    collate_fn=structured3d_collate,
    pin_memory=True,
    persistent_workers=True,  # if num_workers > 0
)
```

### 7.7 `collate_fn`

Images/depth may differ in H×W if the user mixes panorama and perspective or unusual resolutions.

**Behavior:**

- If all images in the batch share the same shape, stack to `B,H,W,C` (or `B,C,H,W` if you standardize channel-first — **pick one, document it; default keep HWC uint8** for export simplicity, channel-first only inside transforms).
- Otherwise return `list[Tensor]` for image/depth.
- Stack `camera_pose` / `camera_xyz` when all non-None and same shape; else lists.
- `layout` / annotations always lists.
- Always list-collate `scene_id`, `sample_id`, `meta`.

---

## 8. Task builders (`tasks.py`) for supervised VLM text

Export is useless without grounded targets. Implement at least these builders. Each takes the sample dict and returns `(user_text, assistant_text)` **without** the `<image>` token (export adds it).

### 8.1 `task_layout_summary`

- Requires `layout` when available; else fall back to coarse `annotation_3d` room list for the scene.
- User: ask to describe visible room structure (walls/floor/ceiling), approximate layout.
- Assistant: deterministic summary, e.g. counts of plane types, number of junctions, room types from scene semantics (do not claim pixel-accurate furniture if config is `empty`).

### 8.2 `task_depth_qa`

- Requires `depth` / `depth_m`.
- Sample a small set of valid pixels (depth > 0), report depth in meters with 2–3 decimal places.
- Optional: median depth of center crop; min/max valid depth.
- User asks metric questions (“How far is the surface at the image center?”).
- Assistant answers using **computed** values only.

### 8.3 `task_camera_pose_qa`

- Perspective: interpret pose (camera position in meters = xyz_mm/1000, FOV in degrees = `2*xfov*180/pi`, etc.).
- Panorama: position from `camera_xyz`; state fixed orientation convention.
- Assistant must use the numeric pose, not invent coordinates.

### 8.4 Optional `task_empty_vs_full`

Only when both configs exist for same room/position (perspective) or same room (panorama). Not required for MVP.

**Hard rule:** never mention semantic class maps, instance IDs from `instance.png`, or surface normals — those modalities are not in this release.

---

## 9. LLaMA-Factory integration

Stock LLaMA-Factory multimodal fine-tuning expects **image file paths** in JSON, not H5 tensors. Implement **export**, not a custom in-core LLaMA-Factory plugin (plugin notes optional).

### 9.1 Export CLI

`python -m structured3d_h5.export_llamafactory` (or `src/structured3d_h5/export_llamafactory.py`) with args:

- `--root`
- `--split train|val|test`
- `--out-dir` (e.g. `exports/structured3d`)
- `--max-samples` (0 = all)
- `--task` (`layout_summary` | `depth_qa` | `camera_pose_qa` | `mix`)
- same filters as Dataset
- `--image-format png`
- `--write-depth` optional 16-bit PNG beside RGB

**Outputs:**

```text
{out_dir}/
  images/{split}/{sample_id_flat}.png
  structured3d_{split}_{task}.json
  dataset_info_fragment.json
```

### 9.2 ShareGPT multimodal sample format

Each exported element:

```json
{
  "messages": [
    {
      "role": "user",
      "content": "<image>How far is the surface at the center of this image in meters?"
    },
    {
      "role": "assistant",
      "content": "The valid depth at the image center is 2.35 m."
    }
  ],
  "images": [
    "images/train/scene_00000__2D_rendering_485142_perspective_empty_0_rgb_rawlight.png"
  ]
}
```

Rules:

- Number of `<image>` tokens **equals** `len(images)`.
- Prefer paths **relative to the JSON file** or absolute paths; document which you chose (relative preferred).

### 9.3 `dataset_info.json` fragment

Emit something LLaMA-Factory can merge into `data/dataset_info.json`:

```json
{
  "structured3d_train_depth_qa": {
    "file_name": "structured3d_train_depth_qa.json",
    "formatting": "sharegpt",
    "columns": {
      "messages": "messages",
      "images": "images"
    },
    "tags": {
      "role_tag": "role",
      "content_tag": "content",
      "user_tag": "user",
      "assistant_tag": "assistant"
    }
  }
}
```

Document that the user must copy JSON + images into the LLaMA-Factory `data/` tree (or point `file_name` at an absolute path if their LLaMA-Factory version allows it).

### 9.4 Advanced alternative (document only)

A custom streaming Dataset inside a LLaMA-Factory fork is possible but fragile. Prefer export for reproducibility and debugging.

---

## 10. Edge cases (must handle)

1. **RGBA:** default drop alpha; keep flag.
2. **Missing modalities:** skip at index time when required; else `None`.
3. **Depth zeros:** treat as invalid for QA sampling; never divide without mask.
4. **Variable resolution:** collate must not always `torch.stack`.
5. **Heterogeneous scenes:** empty-only vs full-only vs panorama-only is normal.
6. **Layout without RGB:** ignore; primary index is color.
7. **Corrupt keys skipped at pack time:** if H5 read fails, raise a clear error with scene_id/key (indexes should only list good data; still guard).
8. **Scene-level JSON size:** cache; do not re-parse 100× per scene without cache when `load_annotation_3d=True`.
9. **Errata + splits:** val/test still apply errata.
10. **Windows paths:** not required; target Linux cluster.

---

## 11. Pseudocode for `__getitem__`

```text
function __getitem__(i):
  rec = records[i]
  scene_dir = root / rec.scene_id
  color = read_h5(scene_dir / "image_color.h5", rec.color_key)
  if drop_alpha and color.ndim == 3 and color.shape[2] == 4:
    color = color[:, :, :3]
  depth = read_h5(...) if rec.depth_key else None
  pose  = read_h5(...) if rec.pose_key else None
  xyz   = read_h5(...) if rec.xyz_key else None
  layout = read_json(scene_dir / rec.layout_name) if rec.layout_name and file exists else None
  ann = cached_json(scene_dir / "annotation_3d.json") if load_annotation_3d else None
  bbox = cached_json(scene_dir / "bbox_3d.json") if load_bbox_3d else None
  depth_m = depth.astype(f32) / 1000 if depth is not None and depth_in_meters else None
  image = torch.from_numpy(color)
  if transform: image = transform(image)
  return { ... contract ... }
```

---

## 12. Acceptance tests

Implement `tests/test_structured3d_h5_smoke.py` (skip with clear message if dataset root missing).

1. `len(Dataset(split="train")) > 0`, same for `val` and `test`.
2. Train scene ids ⊆ [0, 2999]; val ⊆ [3000, 3249]; test ⊆ [3250, 3499].
3. With `apply_errata=True`, no record has `scene_id` in the six invalid scenes.
4. Load one perspective sample (e.g. filter `scene_00000` if you add `scene_ids=` filter, or search meta):  
   - `image` HWC, C in {3,4} before drop / C==3 after drop  
   - `depth` HW matches image H,W  
   - `camera_pose.numel() == 12`
5. If any panorama exists under default or `view_types=("panorama",)`: `camera_xyz.numel()==3`, no crash when pose is None.
6. `require_layout=True` yields samples with `layout` containing `junctions` and `planes`.
7. `DataLoader(..., num_workers=2, batch_size=2, collate_fn=...)` iterates 3 batches without error.
8. Export `--max-samples 8` produces 8 PNGs openable by PIL and a JSON list length 8 with matching `<image>` counts.
9. Key join unit tests with the real example strings from §4.4 (no filesystem needed).

---

## 13. Implementation order for the coding LLM

1. `keys.py` — parse + join + unit tests on string examples.
2. `index.py` — split ranges, errata, build_index.
3. `io_h5.py` — lazy handles + pickle-safe dataset state.
4. `dataset.py` — Dataset + `__getitem__`.
5. `collate.py`.
6. `tasks.py`.
7. `export_llamafactory.py`.
8. Smoke tests against the real root path.
9. `src/structured3d_h5/README.md` with minimal copy-paste usage.

---

## 14. Minimal usage sketch (for package README)

```python
from torch.utils.data import DataLoader
from structured3d_h5 import Structured3DH5Dataset, structured3d_collate

ds = Structured3DH5Dataset(
    root="/scratch/indrisch/Structured3D_data_combined_h5_multinode",
    split="train",
    view_types=("perspective",),
    require_depth=True,
    require_pose=True,
    require_layout=True,
    drop_alpha=True,
)
loader = DataLoader(ds, batch_size=4, num_workers=4, collate_fn=structured3d_collate)
batch = next(iter(loader))
```

Export:

```bash
python -m structured3d_h5.export_llamafactory \
  --root /scratch/indrisch/Structured3D_data_combined_h5_multinode \
  --split train \
  --task depth_qa \
  --out-dir exports/structured3d \
  --max-samples 1000
```

---

## 15. Appendix A — native path → packed key

Native (under `scene_XXXXX/`):

```text
2D_rendering/485142/perspective/empty/0/rgb_rawlight.png
```

Packed key / H5 dataset name:

```text
2D_rendering_485142_perspective_empty_0_rgb_rawlight.png
```

Native:

```text
2D_rendering/142531/panorama/empty/rgb_rawlight.png
```

Packed:

```text
2D_rendering_142531_panorama_empty_rgb_rawlight.png
```

## 16. Appendix B — packing reference (`format_Structured3D_multinode.py`)

```python
IMAGE_PACKING = {
  "image_color": {"h5_name": "image_color.h5", "index_name": "image_color.json", "index_field": "order"},
  "image_depth": {"h5_name": "image_depth.h5", "index_name": "image_depth.json", "index_field": "order"},
}
MATRIX_PACKING = {
  "camera_pose": {"h5_name": "camera_pose.h5", "index_name": "camera_pose.json", "index_field": "index", "expected_shape": (12,)},
  "camera_xyz":  {"h5_name": "camera_xyz.h5",  "index_name": "camera_xyz.json",  "index_field": "index", "expected_shape": (3,)},
}
```

Classification:

- `name.startswith("rgb_")` → color H5  
- `name == "depth.png"` → depth H5  
- `name == "camera_pose.txt"` → pose H5  
- `name == "camera_xyz.txt"` → xyz H5  
- other images → were loose copies (now stripped)  
- `.json` → flattened copy (retained)

## 17. Appendix C — future modalities

If the conversion is re-run **without** `--strip-loose-files`, loose `semantic.png` / `normal.png` / etc. may reappear as flattened files. Extend join logic then; **do not** assume they exist for this brief’s acceptance tests.

---

**End of brief.** Implement exactly against this contract. When unsure about semantics (not paths), prefer `data_organization.md`. When unsure about packing, prefer `scripts/format_Structured3D_multinode.py` and the real files under the default root.
