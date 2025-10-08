from ultralytics import YOLO
YOLO('runs/detect/train9/weights/best.pt').export(format='onnx', imgsz=640,
                       opset=11, simplify=True, dynamic=False)