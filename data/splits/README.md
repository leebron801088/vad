# ShanghaiTech split manifest format

This project reads ShanghaiTech train/test splits from JSON manifest files.

Each manifest file must be a JSON list. Each item describes one video:

```json
[
  {
    "video_id": "Train001",
    "subset": "train",
    "input_type": "frames",
    "frame_dir": "/abs/path/to/Train001",
    "num_frames": 240,
    "is_normal": true
  },
  {
    "video_id": "Test001",
    "subset": "test",
    "input_type": "features",
    "feature_path": "/abs/path/to/Test001.npy",
    "label_path": "/abs/path/to/Test001_labels.npy",
    "num_frames": 420,
    "is_normal": false
  }
]
```

Rules:

- Training manifests must contain only normal videos when used for training.
- Test manifests can contain both normal and abnormal videos.
- Use `frame_dir` for raw frame folders and `feature_path` for pre-extracted features.
- `label_path` is optional for train manifests and required for frame-level AUC evaluation on test data.
- `num_frames` must describe the full video length before clip slicing.
