# 训练
from ultralytics import YOLO

# model
model = YOLO("yolov8.yaml")

results = model.train(
    project='FOURCARPS_1w6',

    # this is FFUD dataset path, you can found the source in our paper.
    data='/data/XJH157/Projects/Smart_Fish_Path/Algorithm/YOLOv8_zyd1_mix/_REMOTE/Cfgs/Datasets/FOURCARPS_1w6.yaml',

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
