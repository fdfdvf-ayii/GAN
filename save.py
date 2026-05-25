import os
import scipy.io as sio
import numpy as np
import cv2

i = 96
input_dir = './data_output/validation/'
save_dir = './data_output/result_96/'
os.makedirs(save_dir, exist_ok=True)

# Python 是左闭右开区间且从 0 开始索引
for j in range(40):          # 对应 MATLAB 的 0:39
    for y_patch in range(3): # 对应 MATLAB 的 0:2
        for x_patch in range(5): # 对应 MATLAB 的 0:4
            
            print(f"{j},{y_patch},{x_patch}")
            
            # 构建文件名
            file_name = f"epoch_{i}_{j}_{y_patch}_{x_patch}.mat"
            #file_name1 = f"epoch_{1}_{j}_{y_patch}_{x_patch}.mat"
            # --- 修改部分：将 input_dir 与文件名拼接 ---
            full_file_path = os.path.join(input_dir, file_name)
            #full_file_path1 = os.path.join(input_dir, file_name1)
            # 检查文件是否存在以防报错
            if not os.path.exists(full_file_path):
                print(f"找不到文件跳过: {full_file_path}")
                continue
                
            # 加载 .mat 文件 (使用完整的路径)
            mat_data = sio.loadmat(full_file_path)
            #mat_data1 = sio.loadmat(full_file_path1)
            # ----------------------------------------
            
            # 提取数据。Python 中索引从 0 开始，所以 result(1,:,:,:) 变成 result[0,:,:,:]
            # 假设保存的变量名在 mat 中叫 'result' 和 'gt'
            r = mat_data['result'][0]
            gt1 = mat_data['gt'][0]
            
            # Reshape 确保维度为 [1024, 1024, 3]
            # 如果发现图片内容出现错位/条纹，把下面两句改成: np.reshape(..., order='F')
            r1 = np.reshape(r, (1024, 1024, 3))
            gt1 = np.reshape(gt1, (1024, 1024, 3))
            
            # --- 关键数据类型处理 ---
            # MATLAB 的 imwrite 会自动把 0~1 的浮点数转成 0~255 的图像格式
            # 在 Python 中我们需要手动转换，防止保存出全黑的图片
            if r1.dtype == np.float64 or r1.dtype == np.float32:
                if r1.max() <= 1.0:
                    r1 = (r1 * 255).astype(np.uint8)
                else:
                    r1 = r1.astype(np.uint8)
                    
            if gt1.dtype == np.float64 or gt1.dtype == np.float32:
                if gt1.max() <= 1.0:
                    gt1 = (gt1 * 255).astype(np.uint8)
                else:
                    gt1 = gt1.astype(np.uint8)
            
            # OpenCV 保存图片默认使用 BGR 通道顺序，而 MATLAB/网络输出通常是 RGB
            # 需要将 RGB 转换为 BGR，否则保存的图片颜色会反转 (比如偏蓝)
            r1_bgr = cv2.cvtColor(r1, cv2.COLOR_RGB2BGR)
            gt1_bgr = cv2.cvtColor(gt1, cv2.COLOR_RGB2BGR)
            
            # 构建保存路径并保存图像
            gen_path = os.path.join(save_dir, f"epoch_{i}_{j}_{y_patch}_{x_patch}_gen.png")
            real_path = os.path.join(save_dir, f"epoch_{i}_{j}_{y_patch}_{x_patch}_real.png")
            
            cv2.imwrite(gen_path, r1_bgr)
            cv2.imwrite(real_path, gt1_bgr)
