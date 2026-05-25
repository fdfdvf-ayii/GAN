#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan 10 11:05:28 2024

@author: sjf
"""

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
from . import datasets_processing
import gc

def seed_torch(seed):
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed(seed)
	torch.cuda.manual_seed_all(seed) # if you are using multi-GPU.



class DataGenerator():
    '''训练数据生成'''
    def __init__(self, opt, item,is_train = True, is_validation =True):
        #self.is_training = opt.is_Train
        self.is_validation = is_validation
        self.is_train = is_train
        self.data =[]
        self.batch_size = opt.batchSize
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
        # self.simulate_image7 = []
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
            # self.simulate_image7.append(self.data[i].simulate_image7)
            # self.simulate_image8.append(self.data[i].simulate_image8)
    #得到batch数据
    def forward(self,opt):
        train_data_transforms = transforms.Compose([
        transforms.Resize([1024,1024]),
        transforms.ToTensor(),
        ])
        test_data_transforms = transforms.Compose([
        transforms.Resize([2048,3072]),
        transforms.ToTensor(),
        ])
        gt_data_transforms = transforms.Compose([
        transforms.Resize([1024,1024]),
        transforms.ToTensor(),
        ])
        

        
        self.simulate_image00 = []
        self.simulate_image10 = []
        self.simulate_image20 = []
        self.simulate_image30 = []
        self.simulate_image40 = []
        self.simulate_image50 = []
        self.simulate_image60 = []
        # self.simulate_image70 = []
        # self.simulate_image80 = []

        self.ground_truth0 = []

        simulate_image_batch = [[],[],[],[],[],[],[],[]]
        ground_trunth_batch = []
 
        number = np.random.randint(314159)
        if self.count + self.batch_size > self.data_nums and self.count < self.data_nums:
            for i in range(self.count,self.data_nums):
                if self.is_train:
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image0[i]*255)) # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image00 = train_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image1[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image10= train_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image2[i]*255)) # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image20 = train_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image3[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image30= train_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image4[i]*255)) # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image40 = train_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image5[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image50= train_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image6[i]*255)) # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image60 = train_data_transforms(PIL_image)
                    #PIL_image = Image.fromarray(np.uint8(self.simulate_image7[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    # seed_torch(seed = number)
                    # self.simulate_image70= train_data_transforms(PIL_image)
                    # PIL_image = Image.fromarray(np.uint8(self.simulate_image8[i]*255)) # 这里ndarray_image为原来的numpy数组类型的输入
                    # seed_torch(seed = number)
                    # self.simulate_image80 = train_data_transforms(PIL_image)

                    
                    PIL_image = Image.fromarray(np.uint8(self.ground_truth[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.ground_truth0= gt_data_transforms(PIL_image)
                    
                    # PIL_image = Image.fromarray(np.uint8(self.real_b[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    # seed_torch(seed = number)
                    # self.real_b0= train_data_transforms(PIL_image)
                else: 
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image0[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image00 = test_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image1[i]*255) ) # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image10= test_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image2[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image20 = test_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image3[i]*255) ) # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image30= test_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image4[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image40 = test_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image5[i]*255) ) # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image50= test_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image6[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image60 = test_data_transforms(PIL_image)
                    #PIL_image = Image.fromarray(np.uint8(self.simulate_image7[i]*255) ) # 这里ndarray_image为原来的numpy数组类型的输入
                    # seed_torch(seed = number)
                    # self.simulate_image70= test_data_transforms(PIL_image)
                    # PIL_image = Image.fromarray(np.uint8(self.simulate_image8[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    # seed_torch(seed = number)
                    # self.simulate_image80 = test_data_transforms(PIL_image)

                                       
                    PIL_image = Image.fromarray(np.uint8(self.ground_truth[i]*255) ) # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.ground_truth0 = test_data_transforms(PIL_image)#array_image为原来的numpy数组类型的输入
                
                    # PIL_image = Image.fromarray(np.uint8(self.real_b[i]*255) ) # 这里ndarray_image为原来的numpy数组类型的输入
                    # seed_torch(seed = number)
                    # self.real_b0 = test_data_transforms(PIL_image)#array_image为原来的numpy数组类型的输入
                    
                simulate_image_batch[0].append(self.simulate_image00)
                simulate_image_batch[1].append(self.simulate_image10)
                simulate_image_batch[2].append(self.simulate_image20)
                simulate_image_batch[3].append(self.simulate_image30)
                simulate_image_batch[4].append(self.simulate_image40)
                simulate_image_batch[5].append(self.simulate_image50)
                simulate_image_batch[6].append(self.simulate_image60)
                # simulate_image_batch[7].append(self.simulate_image70)
                # simulate_image_batch[8].append(self.simulate_image80)
                
                ground_trunth_batch.append(self.ground_truth0)
           
             
            self.count+=1
                                  
        for i in range(self.count,self.count+self.batch_size):
            
            if self.is_train:
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image0[i]*255)) # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image00 = train_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image1[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image10= train_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image2[i]*255)) # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image20 = train_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image3[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image30= train_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image4[i]*255)) # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image40 = train_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image5[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image50= train_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image6[i]*255)) # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image60 = train_data_transforms(PIL_image)
                    # PIL_image = Image.fromarray(np.uint8(self.simulate_image7[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    # seed_torch(seed = number)
                    # self.simulate_image70= train_data_transforms(PIL_image)
                    # PIL_image = Image.fromarray(np.uint8(self.simulate_image8[i]*255)) # 这里ndarray_image为原来的numpy数组类型的输入
                    # seed_torch(seed = number)
                    # self.simulate_image80 = train_data_transforms(PIL_image)

                    
                    PIL_image = Image.fromarray(np.uint8(self.ground_truth[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.ground_truth0= gt_data_transforms(PIL_image)
            else: 
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image0[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image00 = test_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image1[i]*255) ) # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image10= test_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image2[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image20 = test_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image3[i]*255) ) # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image30= test_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image4[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image40 = test_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image5[i]*255) ) # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image50= test_data_transforms(PIL_image)
                    PIL_image = Image.fromarray(np.uint8(self.simulate_image6[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.simulate_image60 = test_data_transforms(PIL_image)
                    # PIL_image = Image.fromarray(np.uint8(self.simulate_image7[i]*255) ) # 这里ndarray_image为原来的numpy数组类型的输入
                    # seed_torch(seed = number)
                    # self.simulate_image70= test_data_transforms(PIL_image)
                    # PIL_image = Image.fromarray(np.uint8(self.simulate_image8[i]*255))  # 这里ndarray_image为原来的numpy数组类型的输入
                    # seed_torch(seed = number)
                    # self.simulate_image80 = test_data_transforms(PIL_image)

                                       
                    PIL_image = Image.fromarray(np.uint8(self.ground_truth[i]*255) ) # 这里ndarray_image为原来的numpy数组类型的输入
                    seed_torch(seed = number)
                    self.ground_truth0 = test_data_transforms(PIL_image)#array_image为原来的numpy数组类型的输入
            simulate_image_batch[0].append(self.simulate_image00)
            simulate_image_batch[1].append(self.simulate_image10)
            simulate_image_batch[2].append(self.simulate_image20)
            simulate_image_batch[3].append(self.simulate_image30)
            simulate_image_batch[4].append(self.simulate_image40)
            simulate_image_batch[5].append(self.simulate_image50)
            simulate_image_batch[6].append(self.simulate_image60)
            # simulate_image_batch[7].append(self.simulate_image70)
            # simulate_image_batch[8].append(self.simulate_image80)

            ground_trunth_batch.append(self.ground_truth0)

        self.count = self.count+self.batch_size
        #print(self.count)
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

        return ground_trunth_batch, simulate_image_batch
