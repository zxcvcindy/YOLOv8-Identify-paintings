import onnxruntime
import numpy as np

try:
    # 載入 ONNX 模型，請確保檔案名稱正確
    session = onnxruntime.InferenceSession("best.onnx")
    
    # 獲取模型輸入和輸出節點的名稱
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    
    # 創建一個模擬的輸入圖像數據，格式為 [1, 3, 640, 640]
    input_shape = (1, 3, 640, 640)
    dummy_input = np.random.randn(*input_shape).astype(np.float32)
    
    print(f"Loading model: best.onnx")
    print(f"Input Name: {input_name}")
    print(f"Output Name: {output_name}")
    print(f"Input Shape: {input_shape}")
    
    # 運行推論
    outputs = session.run([output_name], {input_name: dummy_input})
    output_tensor = outputs[0]
    
    print("--- Model Output Analysis ---")
    print(f"Output Shape: {output_tensor.shape}")
    
    # 檢查 YOLOv8 的輸出格式：[1, N, 84] 或 [1, 84, N]
    # 這裡的程式碼假設格式為 [1, N, 84]，這在 YOLOv8 中最為常見
    num_boxes = output_tensor.shape[1]
    num_attrs = output_tensor.shape[2]
    num_classes = num_attrs - 4 # 總屬性數減去 x, y, w, h
    
    print(f"Detected {num_boxes} potential boxes.")
    
    # 檢查前10個預測框的數據
    print("--- Sample Box Data (First 10) ---")
    for i in range(min(10, num_boxes)):
        box_data = output_tensor[0, i, :]
        x, y, w, h = box_data[0:4]
        # 尋找類別分數中最大的一個
        max_score = np.max(box_data[4:])
        class_id = np.argmax(box_data[4:])
        
        print(f"Box {i}: x={x:.2f}, y={y:.2f}, w={w:.2f}, h={h:.2f}, max_score={max_score:.4f}, class_id={class_id}")
    
    # 檢查是否有任何非零的信心度分數
    # 我們檢查所有預測框中，所有類別分數的最大值
    all_scores = output_tensor[0, :, 4:]
    max_score_overall = np.max(all_scores)
    
    print("\n--- Conclusion ---")
    if max_score_overall > 0.0:
        print(f"結論：模型輸出有非零的信心度分數 ({max_score_overall:.4f})。")
        print("這表示 ONNX 檔案是正常的，問題可能在 Unity 匯入或後處理上。")
    else:
        print("結論：模型輸出所有信心度分數皆為零。")
        print("這表示 ONNX 檔案本身有問題，請重新匯出模型。")
        
except Exception as e:
    print(f"An error occurred: {e}")