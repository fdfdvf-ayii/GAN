
import numpy as np
import cv2
import torch
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = '3'
from collections import OrderedDict
from torch.autograd import Variable
from losses import init_loss
import model
from Gan_model import IRCVF
import scipy.io
import torch.nn as nn
import time
from PIL import Image
import torch.profiler as profiler
from options.train_options import TrainOptions
#from util.visualizer import Visualizer
from predata.data_generator_pkl import DataGenerator
#from predata.data_generator_val import DataGenerator as DataGenerator2
from predata import datasets_processing
import torch.utils.data as Data
from util import util
from tqdm import tqdm
from predata.datasets_processing import TrainingData
from torch.utils.tensorboard import SummaryWriter
#torch.backends.cudnn.benchmark = False
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
import matplotlib.pyplot as plt
import torch.multiprocessing as mp


def val():
    
    # batch_nums = validation_data_loader.data_nums // opt.batchSize
    opt = TrainOptions().parse()
    opt.isTrain = False
    output_dir='./data_output/validation'
    os.makedirs(output_dir, exist_ok=True)
    #list1 = [str(i) for i in range(4, 29) if i % 2 == 0]
    list1=['96']
    for item in list1:
        validation_Dloss_sum = 0
        validation_msssim_sum = 0
        validation_l1_sum = 0
        opt.which_epoch = item
        model = IRCVF(opt)
        model.eval()
        epoch = int(opt.which_epoch)
        # list1=[0,4,7,18]
        num = 0
        for item in opt.validation_cross_items:
       # for item in [0]:
            #val_data_loader = DataGenerator(opt, item, False, True)
            val_data_loader = DataGenerator(opt, item, False, True)
            batch_num1 =40
            for j in range(batch_num1):
                # if j in list1:
                #   continue
                
                real, blur = val_data_loader.forward(opt)
                b420 = blur[0]
                b460 = blur[1]
                b540 = blur[2]
                b660 = blur[3]
                b780 = blur[4]

                # b960 = blur[7]
                # b540_1 = blur[7]
                # b860_1 = blur[8]
    
                real_rgb = real
    
                for i in range(1):
                    b420[i] = torch.unsqueeze(b420[i], 0)
                    b460[i] = torch.unsqueeze(b460[i], 0)
                    b540[i] = torch.unsqueeze(b540[i], 0)
                    b660[i] = torch.unsqueeze(b660[i], 0)
                    b780[i] = torch.unsqueeze(b780[i], 0)

                    # b960[i] = torch.unsqueeze(b960[i], 0)
                    # b540_1[i] = torch.unsqueeze(b540_1[i], 0)
                    # b860_1[i] = torch.unsqueeze(b860_1[i], 0)
                    real_rgb[i] = torch.unsqueeze(real_rgb[i], 0)
    
                real_rgb = torch.cat([real_rgb[i] for i in range(1)], 0)
    
                b420 = torch.cat([b420[i] for i in range(1)], 0)
                b460 = torch.cat([b460[i] for i in range(1)], 0)
                b540 = torch.cat([b540[i] for i in range(1)], 0)
                b660 = torch.cat([b660[i] for i in range(1)], 0)
                b780 = torch.cat([b780[i] for i in range(1)], 0)

                # b960 = torch.cat([b960[i] for i in range(opt.batchSize)], 0)
                b420 = torch.unsqueeze(b420[:, 0, :, :], 1)
                b460 = torch.unsqueeze(b460[:, 0, :, :], 1)
                b540 = torch.unsqueeze(b540[:, 0, :, :], 1)
                b660 = torch.unsqueeze(b660[:, 0, :, :], 1)
                b780 = torch.unsqueeze(b780[:, 0, :, :], 1)

                # b960 = torch.unsqueeze(b960[:, 0, :, :], 1)
                # b540_1 = torch.cat([b540_1[i] for i in range(opt.batchSize)], 0)
                # b860_1 = torch.cat([b860_1[i] for i in range(opt.batchSize)], 0)
                # blur_size = len(blur0)

                for y_patch in range(3):
                    for x_patch in range(5):
                        num+=1
                        model.set_input(
                                    b420[:, :, 1024 * y_patch - 512 * y_patch:1024 * (y_patch + 1) - 512 * y_patch,
                                    1024 * x_patch - 512 * x_patch:1024 * (x_patch + 1) - 512 * x_patch],
                                    b460[:, :, 1024 * y_patch - 512 * y_patch:1024 * (y_patch + 1) - 512 * y_patch,
                                    1024 * x_patch - 512 * x_patch:1024 * (x_patch + 1) - 512 * x_patch],
                                    b540[:, :, 1024 * y_patch - 512 * y_patch:1024 * (y_patch + 1) - 512 * y_patch,
                                    1024 * x_patch - 512 * x_patch:1024 * (x_patch + 1) - 512 * x_patch],
                                    b660[:, :, 1024 * y_patch - 512 * y_patch:1024 * (y_patch + 1) - 512 * y_patch,
                                    1024 * x_patch - 512 * x_patch:1024 * (x_patch + 1) - 512 * x_patch],
                                    b780[:, :, 1024 * y_patch - 512 * y_patch:1024 * (y_patch + 1) - 512 * y_patch,
                                    1024 * x_patch - 512 * x_patch:1024 * (x_patch + 1) - 512 * x_patch],

                                   
                                    real_rgb[:, :, 1024 * y_patch - 512 * y_patch:1024 * (y_patch + 1) - 512 * y_patch,
                                    1024 * x_patch - 512 * x_patch:1024 * (x_patch + 1) - 512 * x_patch])

                        print(f"processing {j}_{y_patch}_{x_patch}")

                        
                        model.validation_optimize_parameters()
                        results = model.get_current_visuals()
                        if epoch == 2:
                            scipy.io.savemat('./data_output/validation/epoch_' + str(epoch-1) + '_' + str(j) + '_' + str(
                                y_patch) + '_' + str(x_patch) + '.mat',
                                             {'b420': results['b420'], 'b460': results['b460'], 'b540': results['b540'],
                                              'b660': results['b660'],
                                              'b780': results['b780'], 'b860': results['b860'], 'b900': results['b900'],
                                              'result': results['result'], 'gt': results['gt']})
                        elif epoch % 2 == 0:
                            scipy.io.savemat('./data_output/validation/epoch_' + str(epoch) + '_' + str(j) + '_' + str(
                                y_patch) + '_' + str(x_patch) + '.mat',
                                             {'result': results['result'], 'gt': results['gt']})
                        else:
                            scipy.io.savemat('./data_output/validation/epoch_' + str(59) + '_' + str(j) + '_' + str(
                                y_patch) + '_' + str(x_patch) + '.mat',
                                             {'result': results['result']})
    
                        errors = model.get_current_errors()
                        num += 1
    
                        validation_Dloss = errors['Decoder']
                        validation_ssim = errors['Nc']
                        #validation_l1 = errors['l1']
                        validation_Dloss_sum = validation_Dloss_sum + validation_Dloss
                        validation_msssim_sum = validation_msssim_sum + validation_ssim
                        #validation_l1_sum = validation_l1_sum + validation_l1
    
            validation_Dloss_sav = validation_Dloss_sum / num
            validation_msssim_sav = validation_msssim_sum / num
            #validation_l1_sav = validation_l1_sum / num
    
            msssim = validation_msssim_sav / opt.ssim_weight
            l1 = 0
            log_file = "val_log.txt"
            headers = ["epoch", "msssim", "l1"]
            if not os.path.exists(log_file):
                with open(log_file, "w") as f:
                    f.write("\t".join(headers) + "\n")
    
            with open(log_file, "a") as f:
                line = [str(epoch), f"{msssim:.4f}", f"{l1:.4f}"]
                f.write("\t".join(line) + "\n")
            print(f'finished, total calculate {num}')


val()
