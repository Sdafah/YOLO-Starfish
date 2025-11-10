# Build a new model from YAML and start training from scratch
yolo detect train project=CARPS_EarlyStage data=/home/csust/XJH157/Projects/Smart_Fish_Path/Algorithm/YOLOv8_MeImprove1/_REMOTE/Cfgs/Datasets/CARPS_EarlyStage.yaml model=yolov8n.yaml epochs=500 imgsz=640 batch=32 device=0,1
yolo detect train project=FOURCARPS_1w6 data=/home/csust/XJH157/Projects/Smart_Fish_Path/Algorithm/YOLOv8_MeImprove1/_REMOTE/Cfgs/Datasets/FOURCARPS_1w6.yaml model=yolov8n.yaml epochs=500 imgsz=640 batch=32 device=0,1
yolo detect train project=DeepFish data=/home/csust/XJH157/Projects/Smart_Fish_Path/Algorithm/YOLOv8_MeImprove1/_REMOTE/Cfgs/Datasets/DeepFish.yaml model=yolov8n.yaml epochs=500 imgsz=640 batch=32 device=0,1
yolo detect train project=DUO data=/home/csust/XJH157/Projects/Smart_Fish_Path/Algorithm/YOLOv8_MeImprove1/_REMOTE/Cfgs/Datasets/DUO.yaml model=yolov8n.yaml epochs=500 imgsz=640 batch=32 device=0,1
yolo detect train project=RUDO data=/home/csust/XJH157/Projects/Smart_Fish_Path/Algorithm/YOLOv8_MeImprove1/_REMOTE/Cfgs/Datasets/RUDO.yaml model=yolov8n.yaml epochs=500 imgsz=640 batch=32 device=0,1

# Start training from a pretrained *.pt model
yolo detect train data=coco8.yaml model=yolov8n.pt epochs=100 imgsz=640

# Build a new model from YAML, transfer pretrained weights to it and start training
yolo detect train data=coco8.yaml model=yolov8n.yaml pretrained=yolov8n.pt epochs=100 imgsz=640