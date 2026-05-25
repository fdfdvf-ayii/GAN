import os
import torch
import cv2
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance

folder_path=[r'./data_output/result_96']
number=[96]
num=[40]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

fid = FrechetInceptionDistance(feature=2048).to(device)
kid = KernelInceptionDistance(subset_size=100).to(device)

for h in range(len(num)):
    fid.reset()
    kid.reset()
    with torch.no_grad():

        for i in range(num[h]):
            for j in range(0,3,2):
                for k in range(0,5,2):

                    gen_path = os.path.join(folder_path[h], f"epoch_{number[h]}_{i}_{j}_{k}_gen.png")
                    real_path = os.path.join(folder_path[h], f"epoch_{number[h]}_{i}_{j}_{k}_real.png")

                    gen = cv2.imread(gen_path)
                    real = cv2.imread(real_path)

                    gen = cv2.cvtColor(gen, cv2.COLOR_BGR2RGB)
                    real = cv2.cvtColor(real, cv2.COLOR_BGR2RGB)

                    gen_tensor = torch.from_numpy(gen).permute(2,0,1).unsqueeze(0).to(device).to(torch.uint8)
                    real_tensor = torch.from_numpy(real).permute(2,0,1).unsqueeze(0).to(device).to(torch.uint8)

                    fid.update(real_tensor, real=True)
                    fid.update(gen_tensor, real=False)

                    kid.update(real_tensor, real=True)
                    kid.update(gen_tensor, real=False)

    fid_score = fid.compute().item()
    kid_mean, kid_std = kid.compute()

    print(f"FID: {fid_score:.4f}")
    print(f"KID: {kid_mean.item():.4f} ± {kid_std.item():.4f}")

    result_path = os.path.join(folder_path[h], "fid_kid_results.txt")

    with open(result_path, "w") as f:
        f.write(f"FID: {fid_score:.4f}\n")
        f.write(f"KID: {kid_mean.item():.4f} ± {kid_std.item():.4f}\n")
