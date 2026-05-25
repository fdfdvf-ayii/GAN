import os
import torch
import cv2
import numpy as np
import pandas as pd
from pytorch_msssim import ssim, ms_ssim
import torch.nn.functional as F
import lpips

# ===============================
# 路径设置
# ===============================
folder = r"./data_output/result_96"
out_xlsx = os.path.join(folder, "evaluation_metrics.xlsx")

num = 40
number = 96

device = "cuda" if torch.cuda.is_available() else "cpu"
lpips_model = lpips.LPIPS(net='alex').to(device)

records = []

ssim_sum = 0
msssim_sum = 0
psnr_sum = 0
lpips_sum = 0
count = 0

# ===============================
# 主循环
# ===============================
for i in range(num):
    for j in range(0,3,2):
        for k in range(0,5,2):

            print(f"processing {i}_{j}_{k}")

            gen_path = os.path.join(folder, f"epoch_{number}_{i}_{j}_{k}_gen.png")
            real_path = os.path.join(folder, f"epoch_{number}_{i}_{j}_{k}_real.png")

            gen = cv2.imread(gen_path)
            real = cv2.imread(real_path)

            if gen is None or real is None:
                continue

            gen = cv2.cvtColor(gen, cv2.COLOR_BGR2RGB)
            real = cv2.cvtColor(real, cv2.COLOR_BGR2RGB)

            gen_tensor = torch.from_numpy(gen).permute(2,0,1).unsqueeze(0).float()/255.0
            real_tensor = torch.from_numpy(real).permute(2,0,1).unsqueeze(0).float()/255.0

            gen_tensor = gen_tensor.to(device)
            real_tensor = real_tensor.to(device)

            # ===============================
            # SSIM
            # ===============================
            ssim_val = ssim(gen_tensor, real_tensor, data_range=1.0, size_average=True).item()

            # ===============================
            # MS-SSIM
            # ===============================
            msssim_val = ms_ssim(gen_tensor, real_tensor, data_range=1.0, size_average=True).item()

            # ===============================
            # PSNR
            # ===============================
            mse_val = F.mse_loss(gen_tensor, real_tensor).item()
            psnr_val = 100 if mse_val == 0 else 10 * np.log10(1.0 / mse_val)

            # ===============================
            # LPIPS
            # ===============================
            lpips_val = lpips_model(gen_tensor*2-1, real_tensor*2-1).item()

            # ===============================
            # 累加
            # ===============================
            ssim_sum += ssim_val
            msssim_sum += msssim_val
            psnr_sum += psnr_val
            lpips_sum += lpips_val
            count += 1

            # ===============================
            # 记录
            # ===============================
            records.append({
                "i": i,
                "j": j,
                "k": k,
                "SSIM": ssim_val,
                "MS-SSIM": msssim_val,
                "PSNR": psnr_val,
                "LPIPS": lpips_val
            })

# ===============================
# DataFrame
# ===============================
df_metrics = pd.DataFrame(records)

df_summary = pd.DataFrame({
    "Metric": ["SSIM","MS-SSIM","PSNR","LPIPS"],
    "Value": [
        ssim_sum / count,
        msssim_sum / count,
        psnr_sum / count,
        lpips_sum / count
    ]
})

# ===============================
# 写入 Excel
# ===============================
with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:

    df_metrics.to_excel(writer,
                        sheet_name="per_image_metrics",
                        index=False)

    df_summary.to_excel(writer,
                        sheet_name="summary",
                        index=False)

print("✅ Evaluation metrics saved to:", out_xlsx)
