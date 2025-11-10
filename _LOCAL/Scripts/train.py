# 训练
from ultralytics import YOLO

model = YOLO("D:\Projects\PostgraduateProject\智慧鱼道\算法\CHESHUO\YOLOv8_CHESHUO_IA-YOLO\yolov8.yaml")

results = model.train(
    project='FOURCARPS_1w6',
    data=r'D:\Projects\PostgraduateProject\智慧鱼道\算法\CHESHUO\YOLOv8_CHESHUO_IA-YOLO\_LOCAL\Cfgs\Datasets\FOURCARPS_1w6.yaml',

    epochs=500,
    imgsz=640,
    resume=True,
    batch=16,
    device=0,
)
