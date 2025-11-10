# 训练
from ultralytics import YOLO

# model = YOLO("/data/XJH157/Projects/Smart_Fish_Path/Algorithm/YOLOv8_zyd1_mix/yolov8.yaml").load("/data/XJH157/Projects/Smart_Fish_Path/Algorithm/YOLOv8_zyd1_mix/COCO/train4/weights/last.pt")
# model = YOLO("/data/XJH157/Projects/Smart_Fish_Path/Algorithm/YOLOv8_zyd1_mix/COCO/train4/weights/last.pt")
model = YOLO("/data/XJH157/Projects/Smart_Fish_Path/Algorithm/YOLOv8_zyd1_mix/yolov8.yaml")

results = model.train(
    project='COCO',
    data='/data/XJH157/Projects/Smart_Fish_Path/Algorithm/YOLOv8_zyd1_mix/_REMOTE/Cfgs/Datasets/COCO.yaml',

    epochs=3500,
    patience=200,
    imgsz=640,
    resume=True,
    batch=64,
    device=[0, 1, 2, 3],
    # cache=True,
    #
    # pretrained=False,

    optimizer="SGD",
    lr0=0.015,
    lrf=0.01,
)
