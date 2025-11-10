# 训练
from ultralytics import YOLO

model = YOLO("yolov8n.yaml")

results = model.train(
    project='DeepFish',
    data='/home/csust/XJH157/Projects/Smart_Fish_Path/Algorithm/YOLOv8_MeImprove1_C2fStar/_REMOTE/Cfgs/Datasets/DeepFish.yaml',

    epochs=500,
    imgsz=640,
    resume=True,
    batch=32,
    device=[0, 1],
)
