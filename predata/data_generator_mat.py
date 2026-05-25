#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan 10 11:05:28 2024

@author: sjf
"""
from options.train_options import TrainOptions  # 训练配置选项
import pickle
import random
import matplotlib.pyplot as plt
import cv2
import math
import torch.utils.data as Data
import torchvision.transforms as transforms
import numpy as np
import torch
import os
import time
from PIL import Image
#from . import datasets_processing
import gc
import scipy.io
def seed_torch(seed):
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed(seed)
	torch.cuda.manual_seed_all(seed) # if you are using multi-GPU.


def preprocess_image(image, transforms, seed):
    seed_torch(seed)  # 固定随机种子
    PIL_image = Image.fromarray(np.uint8(image))
    return transforms(PIL_image)

class DataGenerator():
    '''训练数据生成'''
    def __init__(self, opt, folder,is_train = True, is_validation =True):
        #self.is_training = opt.is_Train
        self.is_validation = is_validation
        self.is_train = is_train
        self.data =[]
        self.batch_size = opt.batchSize
        self.folder=folder
        for dir in self.folder:
            for filename in os.listdir(dir):
                if filename.endswith('.mat'):
                    self.data.append(os.path.join(dir, filename))
        if is_train:
             random.shuffle(self.data)
        self.count = 0
        self.data_nums = len(self.data)  #570数据长度 一个pkl文件
        print(self.data_nums)
        self.ground_truth = []#创建空数组准备存储
        self.simulate_image0 = []
        self.simulate_image1 = []
        self.simulate_image2 = []
        self.simulate_image3 = []
        self.simulate_image4 = []
        self.simulate_image5 = []
        self.simulate_image6 = []
        # self.simulate_image7 = []
        # self.simulate_image8 = []
        if is_train:
            for i in range(self.data_nums):#从1到570
                mat_data = scipy.io.loadmat(self.data[i])
                self.ground_truth.append(mat_data['gt_1'])
                self.simulate_image0.append(mat_data['img1_1'])#读入数据 保存名为下列 全部读入
            # print('self.simulate_image0:', self.simulate_image0)
                self.simulate_image1.append(mat_data['img2_1'])
                self.simulate_image2.append(mat_data['img3_1'])
                self.simulate_image3.append(mat_data['img4_1'])
                self.simulate_image4.append(mat_data['img5_1'])
                self.simulate_image5.append(mat_data['img6_1'])
                self.simulate_image6.append(mat_data['img7_1'])
            # self.simulate_image7.append(self.data[i].simulate_image7)
            # self.simulate_image8.append(self.data[i].simulate_image8)
        else:
            for i in range(self.data_nums):#从1到570
                mat_data = scipy.io.loadmat(self.data[i])
                self.ground_truth.append(mat_data['gt'])
                self.simulate_image0.append(mat_data['img1'])#读入数据 保存名为下列 全部读入
            # print('self.simulate_image0:', self.simulate_image0)
                self.simulate_image1.append(mat_data['img2'])
                self.simulate_image2.append(mat_data['img3'])
                self.simulate_image3.append(mat_data['img4'])
                self.simulate_image4.append(mat_data['img5'])
                self.simulate_image5.append(mat_data['img6'])
                self.simulate_image6.append(mat_data['img7'])
    #得到batch数据
    def forward(self, opt):
        # 定义变换
        train_transforms = transforms.Compose([transforms.Resize([1024, 1024]), transforms.ToTensor()])
        test_transforms = transforms.Compose([transforms.Resize([2048, 3072]), transforms.ToTensor()])
        gt_transforms = transforms.Compose([transforms.Resize([1024, 1024]), transforms.ToTensor()])

        transforms_map = train_transforms if self.is_train else test_transforms

        # 初始化批量数据
        simulate_image_batch = [[] for _ in range(7)]
        ground_truth_batch = []

        # 固定随机种子
        seed = np.random.randint(314159)

        # 处理当前批次数据
        for i in range(self.count, min(self.count + self.batch_size, self.data_nums)):
            # 处理通道图像
            simulate_images = [
                self.simulate_image0[i], self.simulate_image1[i], self.simulate_image2[i],
                self.simulate_image3[i], self.simulate_image4[i], self.simulate_image5[i],
                self.simulate_image6[i]
            ]
            for channel in range(len(simulate_images)):
                processed_image = preprocess_image(simulate_images[channel], transforms_map, seed)
                simulate_image_batch[channel].append(processed_image)

            # 处理 ground truth
            ground_truth_batch.append(preprocess_image(self.ground_truth[i], transforms_map, seed))

        # 更新计数器
        self.count += self.batch_size
        if self.count >= self.data_nums:
            self.count = 0
            del self.data
            gc.collect()  # Explicitly call garbage collector
            del self.simulate_image0
            gc.collect()  # Explicitly call garbage collector
            del self.simulate_image1
            gc.collect()  # Explicitly call garbage collector
            del self.simulate_image2
            gc.collect()  # Explicitly call garbage collector
            del self.simulate_image3
            gc.collect()  # Explicitly call garbage collector
            del self.simulate_image4
            gc.collect()  # Explicitly call garbage collector
            del self.simulate_image5
            del self.simulate_image6
            # del self.simulate_image7
            # del self.simulate_image8
            del self.ground_truth
            gc.collect()  # Explicitly call garbage collector

        return ground_truth_batch, simulate_image_batch

#if __name__=='__main__':
    #opt = TrainOptions().parse()
    #data=DataGenerator(opt, ['D:/pythonproject/IRCVF/1'], True, False)
    #real, blur = data.forward(opt)
    #for i in range(10):
        #print(len(real))
        #print(len(blur))
