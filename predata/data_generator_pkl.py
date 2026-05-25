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
#from . import pkl_generate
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
    def __init__(self, opt, item,is_train = True, is_validation =True):
        #self.is_training = opt.is_Train
        self.is_validation = is_validation
        self.is_train = is_train
        self.data =[]
        self.batch_size = opt.batchSize
        self.item=item
        print('item=',item)
        data_item_dir = '/home/data1/hjh/new_trans/data_input/train_pkldata/' + str(item) + '.pkl'
        
        with open(data_item_dir, 'rb') as file_object:
             self.data = pickle.load(file_object)   
        if is_train:
             random.shuffle(self.data)
        self.count = 0
        self.data_nums = len(self.data)  
        print(self.data_nums)
        self.ground_truth = []
        self.simulate_image0 = []
        self.simulate_image1 = []
        self.simulate_image2 = []
        self.simulate_image3 = []
        self.simulate_image4 = []
        self.simulate_image5 = []
        self.simulate_image6 = []
        self.simulate_image7 = []
        # self.simulate_image8 = []

        for i in range(self.data_nums):
            self.ground_truth.append(self.data[i].ground_truth)

            self.simulate_image0.append(self.data[i].simulate_image0)
            # print('self.simulate_image0:', self.simulate_image0)
            self.simulate_image1.append(self.data[i].simulate_image1)
            self.simulate_image2.append(self.data[i].simulate_image2)
            self.simulate_image3.append(self.data[i].simulate_image3)
            self.simulate_image4.append(self.data[i].simulate_image4)
            self.simulate_image5.append(self.data[i].simulate_image5)
            self.simulate_image6.append(self.data[i].simulate_image6)
            self.simulate_image7.append(self.data[i].simulate_image7)
    #得到batch数据
    def forward(self, opt):
        # 定义变换
        train_transforms = transforms.Compose([transforms.Resize([1024, 1024]), transforms.ToTensor()])
        test_transforms = transforms.Compose([transforms.Resize([2048, 3072]), transforms.ToTensor()])
        gt_transforms = transforms.Compose([transforms.Resize([1024, 1024]), transforms.ToTensor()])

        transforms_map = train_transforms if self.is_train else test_transforms

        # 初始化批量数据
        simulate_image_batch = [[] for _ in range(8)]
        ground_truth_batch = []

        # 固定随机种子
        seed = np.random.randint(314159)

        # 处理当前批次数据
        for i in range(self.count, min(self.count + self.batch_size, self.data_nums)):
            # 处理通道图像
            simulate_images = [
                self.simulate_image0[i]*255, self.simulate_image1[i]*255, self.simulate_image2[i]*255,
                self.simulate_image3[i]*255, self.simulate_image4[i]*255, self.simulate_image5[i]*255,
                self.simulate_image6[i]*255,self.simulate_image7[i]*255
            ]
            for channel in range(len(simulate_images)):
                processed_image = preprocess_image(simulate_images[channel], transforms_map, seed)
                simulate_image_batch[channel].append(processed_image)

            # 处理 ground truth
            ground_truth_batch.append(preprocess_image(self.ground_truth[i]*255, transforms_map, seed))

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
            del self.simulate_image7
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
