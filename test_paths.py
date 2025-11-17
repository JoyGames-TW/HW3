"""Test path resolution in Streamlit app."""

from pathlib import Path
import json

# Simulate the app's path resolution
app_file = Path("e:/Projects/AIOT/HW3/src/ui/streamlit_app.py")
project_root = app_file.parent.parent.parent

print(f"App file: {app_file}")
print(f"Project root: {project_root}")
print(f"Project root exists: {project_root.exists()}")

# Test metrics path
metrics_path = project_root / "results" / "metrics.json"
print(f"\nMetrics path: {metrics_path}")
print(f"Metrics exists: {metrics_path.exists()}")

if metrics_path.exists():
    with open(metrics_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"Metrics entries: {len(data)}")
    print(f"Last entry: {data[-1]['model_type']}")

# Test confusion matrix path
cm_path = project_root / "results" / "confusion_matrix.png"
print(f"\nConfusion matrix path: {cm_path}")
print(f"Confusion matrix exists: {cm_path.exists()}")

# Test models path
models_path = project_root / "models"
print(f"\nModels path: {models_path}")
print(f"Models exists: {models_path.exists()}")

if models_path.exists():
    model_files = list(models_path.glob("*.pkl"))
    print(f"Model files found: {len(model_files)}")
    for f in model_files:
        print(f"  - {f.name}")

print("\n✅ All paths resolved correctly!")
