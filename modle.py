from ultralytics import YOLO

def main():
    model = YOLO("./yolov8n.pt")      # 或 yolov8n.pt
    model.train(
        data="./data.yaml",
        epochs=100,
        batch=4,
        imgsz=640, #越大越慢
        device=0,      # GPU
        workers=2,
        lr0=0.003,  # 小步伐 fine-tune
        #patience=20 # validation 20 epoch 無提升即停止。
    )

if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()  # Windows 打包時也會用到；平常加上無害
    main()