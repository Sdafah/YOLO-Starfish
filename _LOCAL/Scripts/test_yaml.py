from ultralytics import RTDETR, YOLO

from ultralytics.utils import ASSETS, ROOT, WEIGHTS_DIR, checks, is_dir_writeable

MODEL = WEIGHTS_DIR / "path with spaces" / "yolov8n.pt"  # test spaces in path
CFG = r"D:\Projects\PostgraduateProject\智慧鱼道\算法\CHESHUO\YOLOv8_CHESHUO_IA-YOLO\yolov8.yaml"
SOURCE = ASSETS / "bus.jpg"
TMP = (ROOT / "../tests/tmp").resolve()  # temp directory for test files
IS_TMP_WRITEABLE = is_dir_writeable(TMP)
CUDA_IS_AVAILABLE = checks.cuda_is_available()
CUDA_DEVICE_COUNT = checks.cuda_device_count()

def test_model_forward():
    """Test the forward pass of the YOLO model."""
    model = YOLO(CFG)
    model(source=r"D:\Projects\PostgraduateProject\智慧鱼道\算法\CHESHUO\YOLOv8_CHESHUO_IA-YOLO\ultralytics\assets", imgsz=32, augment=True)  # also test no source and augment