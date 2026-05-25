import numpy as np
import cv2
import torch
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = '2'
from collections import OrderedDict
from torch.autograd import Variable
from losses import init_loss
import model
from Gan_model import IRCVF
import scipy.io
import torch.nn as nn
import time
from PIL import Image
from options.train_options import TrainOptions
#from util.visualizer import Visualizer
from predata.data_generator_pkl import DataGenerator
from predata import datasets_processing
import torch.utils.data as Data
from predata.datasets_processing import TrainingData
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
#torch.backends.cudnn.benchmark = False
import matplotlib.pyplot as plt
def train():
    #datasets_processing.train_make()
    train_batch_writer = SummaryWriter(log_dir ="data_output/train_batch_tensorboad" )
    train_epoch_writer = SummaryWriter(log_dir ="data_output/train_epoch_tensorboad" )
    validation_writer = SummaryWriter(log_dir ="data_output/validation_tensorboad" )
    # test_writer = SummaryWriter(log_dir ="data_output/test_tensorboad" )
    opt = TrainOptions().parse()
    #test_data_loader = DataGenerator(opt, opt.test_cross_items,opt.isTrain)
    # visualizer = Visualizer(opt)
    total_steps = 0
    saving_flag = 0
    model = IRCVF(opt)
    model.cuda(0)
    print(opt.continue_train)
    best_D_Loss=float('inf')
    for epoch in range(1, 1001):
        train_Dloss_sum = 0
        train_Disloss_sum=0
        train_Regloss_sum=0
        epoch_start_time = time.time()
        epoch_iter = 0
        psnr_all = 0
        cnt = 0
        #batch_nums = train_data_loader.data_nums // opt.batchSize
        #print(batch_nums)
        model.train()

        #train_data = ["/home/data2/KTD/pre_train/data_input/train_matdata"]
        #train_data=["test_mat"]
        # 遍历训练数据
        #length = 0
        #for devide in train_data:
            #for filename in os.listdir(devide):
                #if filename.endswith('.mat'):
                    #length += 1
        #train_data_loader = DataGenerator(opt, train_data, True, False)  # 初始化训练数据加载器

        #loop = tqdm(range(length), desc=f"Epoch {epoch}/{1000}", unit="batch")
        for item in opt.train_cross_items:
            train_data_loader = DataGenerator(opt, item,True,False)
            batch_nums = 570
            for i in range(batch_nums):
                real, blur = train_data_loader.forward(opt)

                b420 = blur[0]
                b460 = blur[1]
                b540 = blur[2]
                b660 = blur[3]
                b780 = blur[4]
                b860 = blur[5]
                b900 = blur[6]
                b960 = blur[7]

                real_rgb = real

                for i in range(opt.batchSize):
                    b420[i] = torch.unsqueeze(b420[i], 0)
                    b460[i] = torch.unsqueeze(b460[i], 0)
                    b540[i] = torch.unsqueeze(b540[i], 0)
                    b660[i] = torch.unsqueeze(b660[i], 0)
                    b780[i] = torch.unsqueeze(b780[i], 0)
                    b860[i] = torch.unsqueeze(b860[i], 0)
                    b900[i] = torch.unsqueeze(b900[i], 0)
                    b960[i] = torch.unsqueeze(b960[i], 0)
                # b540_1[i] = torch.unsqueeze(b540_1[i], 0)
                # b860_1[i] = torch.unsqueeze(b860_1[i], 0)
                    real_rgb[i] = torch.unsqueeze(real_rgb[i], 0)

                real_rgb = torch.cat([real_rgb[i] for i in range(opt.batchSize)], 0)

                b420 = torch.cat([b420[i] for i in range(opt.batchSize)], 0)
                b460 = torch.cat([b460[i] for i in range(opt.batchSize)], 0)
                b540 = torch.cat([b540[i] for i in range(opt.batchSize)], 0)
                b660 = torch.cat([b660[i] for i in range(opt.batchSize)], 0)
                b780 = torch.cat([b780[i] for i in range(opt.batchSize)], 0)
                b860 = torch.cat([b860[i] for i in range(opt.batchSize)], 0)
                b900 = torch.cat([b900[i] for i in range(opt.batchSize)], 0)
                b960 = torch.cat([b960[i] for i in range(opt.batchSize)], 0)


                total_steps += opt.batchSize
                epoch_iter += opt.batchSize
                model.set_input(b420, b460, b540, b660, b780, b860, b900,b960, real_rgb)
                model.train_optimize_parameters()
                results = model.get_current_visuals()
                if epoch % 10 == 0:
                    scipy.io.savemat('./data_output/validation/epoch_' + str(epoch) + '_train' + str(j) + '.mat',
                                 {'b420': results['b420'], 'b460': results['b460'], 'b540': results['b540'],
                                  'b660': results['b660'],
                                  'b780': results['b780'], 'b860': results['b860'], 'b900': results['b900'],
                                  'b960': results['b960'], 'result': results['result'], 'gt': results['gt']})

                errors = model.get_current_errors()
                train_Dloss = errors['Decoder']
                train_Disloss = errors['Discriminator']
                train_Regloss = errors['Registrator']
            #print('train Dloss=%d, train_Disloss=%d', train_Dloss, train_Disloss)

                train_Dloss_sum = train_Dloss_sum + train_Dloss
                train_Disloss_sum = train_Disloss_sum + train_Disloss
                train_Regloss_sum=train_Regloss_sum+train_Regloss
                print(f'epoch={epoch},train Dloss={train_Dloss:.6f}, train Disloss={train_Disloss:.6f}, train Regloss={train_Regloss:.6f}')
                if total_steps % opt.save_latest_freq == 0:
                    print('saving the latest model (epoch %d, total_steps %d)' % (epoch, total_steps))
                    model.save('latest')    
            
            #if idx%10==0:
            #    loop.set_postfix(
            #    train_Dloss=train_Dloss,
             #   train_Disloss=train_Disloss,  
            #)  
        train_Dloss_sav = train_Dloss_sum /epoch_iter
        train_Disloss_sav = train_Disloss_sum / epoch_iter
        train_Regloss_sav = train_Regloss_sum/epoch_iter
        if epoch % opt.save_epoch_freq == 0 or saving_flag:
            print('saving the model at the end of epoch %d, iters %d' % (epoch, total_steps))
            model.save(epoch)
            saving_flag = 0
        print('End of epoch %d / %d \t Time Taken: %d sec   train Dloss_sav=%f ' %
              (epoch, opt.niter + opt.niter_decay, time.time() - epoch_start_time, train_Dloss_sav))


        #######validation阶段#######
        validation_Dloss_sum = 0
        #batch_nums = validation_data_loader.data_nums // opt.batchSize
        model.eval()
        #val_data = ["/home/data2/KTD/pre_train/data_input/test_matdata"]
        #length1 = 20
        
        #val_data_loader = DataGenerator(opt, val_data, False, True)  # 初始化训练数据加载器
        #loop = tqdm(range(length1), desc=f"Epoch {epoch}/{1000}", unit="batch")
        for item in opt.validation_cross_items:
            val_data_loader = DataGenerator(opt,item,False,True)
            batch_num1 = 40
            for j in range(batch_num1):
                real, blur = val_data_loader.forward(opt)
                b420 = blur[0]
                b460 = blur[1]
                b540 = blur[2]
                b660 = blur[3]
                b780 = blur[4]
                b860 = blur[5]
                b900 = blur[6]
                b960 = blur[7]
            # b540_1 = blur[7]
            # b860_1 = blur[8]

                real_rgb = real

                for i in range(opt.batchSize):
                    b420[i] = torch.unsqueeze(b420[i], 0)
                    b460[i] = torch.unsqueeze(b460[i], 0)
                    b540[i] = torch.unsqueeze(b540[i], 0)
                    b660[i] = torch.unsqueeze(b660[i], 0)
                    b780[i] = torch.unsqueeze(b780[i], 0)
                    b860[i] = torch.unsqueeze(b860[i], 0)
                    b900[i] = torch.unsqueeze(b900[i], 0)
                    b960[i] = torch.unsqueeze(b960[i], 0)
                # b540_1[i] = torch.unsqueeze(b540_1[i], 0)
                # b860_1[i] = torch.unsqueeze(b860_1[i], 0)
                    real_rgb[i] = torch.unsqueeze(real_rgb[i], 0)

                real_rgb = torch.cat([real_rgb[i] for i in range(opt.batchSize)], 0)

                b420 = torch.cat([b420[i] for i in range(opt.batchSize)], 0)
                b460 = torch.cat([b460[i] for i in range(opt.batchSize)], 0)
                b540 = torch.cat([b540[i] for i in range(opt.batchSize)], 0)
                b660 = torch.cat([b660[i] for i in range(opt.batchSize)], 0)
                b780 = torch.cat([b780[i] for i in range(opt.batchSize)], 0)
                b860 = torch.cat([b860[i] for i in range(opt.batchSize)], 0)
                b900 = torch.cat([b900[i] for i in range(opt.batchSize)], 0)
                b960 = torch.cat([b960[i] for i in range(opt.batchSize)], 0)
                b420 = torch.unsqueeze(b420[:, 0, :, :], 1)
                b460 = torch.unsqueeze(b460[:, 0, :, :], 1)
                b540 = torch.unsqueeze(b540[:, 0, :, :], 1)
                b660 = torch.unsqueeze(b660[:, 0, :, :], 1)
                b780 = torch.unsqueeze(b780[:, 0, :, :], 1)
                b860 = torch.unsqueeze(b860[:, 0, :, :], 1)
                b900 = torch.unsqueeze(b900[:, 0, :, :], 1)
                b960 = torch.unsqueeze(b960[:, 0, :, :], 1)
            # b540_1 = torch.cat([b540_1[i] for i in range(opt.batchSize)], 0)
            # b860_1 = torch.cat([b860_1[i] for i in range(opt.batchSize)], 0)            
            # blur_size = len(blur0)

                total_steps += opt.batchSize
                epoch_iter += opt.batchSize
                for y_patch in range(3):
                    for x_patch in range(5):
                        model.set_input(b420[:, :, 1024 * y_patch - 512 * y_patch:1024 * (y_patch + 1) - 512 * y_patch,
                                    1024 * x_patch - 512 * x_patch:1024 * (x_patch + 1) - 512 * x_patch],
                                    b460[:, :, 1024 * y_patch - 512 * y_patch:1024 * (y_patch + 1) - 512 * y_patch,
                                    1024 * x_patch - 512 * x_patch:1024 * (x_patch + 1) - 512 * x_patch],
                                    b540[:, :, 1024 * y_patch - 512 * y_patch:1024 * (y_patch + 1) - 512 * y_patch,
                                    1024 * x_patch - 512 * x_patch:1024 * (x_patch + 1) - 512 * x_patch],
                                    b660[:, :, 1024 * y_patch - 512 * y_patch:1024 * (y_patch + 1) - 512 * y_patch,
                                    1024 * x_patch - 512 * x_patch:1024 * (x_patch + 1) - 512 * x_patch],
                                    b780[:, :, 1024 * y_patch - 512 * y_patch:1024 * (y_patch + 1) - 512 * y_patch,
                                    1024 * x_patch - 512 * x_patch:1024 * (x_patch + 1) - 512 * x_patch],
                                    b860[:, :, 1024 * y_patch - 512 * y_patch:1024 * (y_patch + 1) - 512 * y_patch,
                                    1024 * x_patch - 512 * x_patch:1024 * (x_patch + 1) - 512 * x_patch],
                                    b900[:, :, 1024 * y_patch - 512 * y_patch:1024 * (y_patch + 1) - 512 * y_patch,
                                    1024 * x_patch - 512 * x_patch:1024 * (x_patch + 1) - 512 * x_patch],
                                    b960[:, :, 1024 * y_patch - 512 * y_patch:1024 * (y_patch + 1) - 512 * y_patch,
                                    1024 * x_patch - 512 * x_patch:1024 * (x_patch + 1) - 512 * x_patch],
                                    real_rgb[:, :, 1024 * y_patch - 512 * y_patch:1024 * (y_patch + 1) - 512 * y_patch,
                                    1024 * x_patch - 512 * x_patch:1024 * (x_patch + 1) - 512 * x_patch])
                        model.validation_optimize_parameters()
                        results = model.get_current_visuals()
                        if epoch == 1 and x_patch==2 and j<10:
                            scipy.io.savemat('./data_output/validation/epoch_' + str(epoch) + '_' + str(j) + '_' + str(
                                y_patch) + '_' + str(x_patch) + '.mat',
                                         {'b420': results['b420'], 'b460': results['b460'], 'b540': results['b540'],
                                          'b660': results['b660'],
                                          'b780': results['b780'], 'b860': results['b860'], 'b900': results['b900'],
                                          'b960': results['b960'], 'result': results['result'], 'gt': results['gt']})
                        elif epoch % 10 == 0 and x_patch==2 and j<10:
                            scipy.io.savemat('./data_output/validation/epoch_' + str(epoch) + '_' + str(j) + '_' + str(
                                y_patch) + '_' + str(x_patch) + '.mat',
                                         {'result': results['result']})

                errors = model.get_current_errors()

                validation_Dloss = errors['Decoder']

                validation_Dloss_sum = validation_Dloss_sum + validation_Dloss

            validation_Dloss_sav = validation_Dloss_sum / batch_num1

            validation_writer.add_scalar("validation Dloss_sav", validation_Dloss_sav, epoch)
        # psnr_avg = psnr_all / (2 * batch_nums)
            if epoch == 1:

                best_D_Loss = validation_Dloss_sav
            else:
                if best_D_Loss > validation_Dloss_sav:
                    model.save('loss_latest')

                    best_D_Loss = validation_Dloss_sav
        # if epoch == 0:
        # psnr_avg_1 = psnr_avg
        # else:
        # if psnr_avg > psnr_avg_1:
        # model.save('psnr_latest')
        # psnr_avg_1 = psnr_avg
            print(
            'End of epoch %d / %d \t Time Taken: %d sec   validation Dloss_sav=%f' %
            (epoch, opt.niter + opt.niter_decay, time.time() - epoch_start_time, validation_Dloss_sav
             ))

train()
