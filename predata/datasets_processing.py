# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""
import pickle
import scipy.io
import os
import random
import math
import numpy as np
import sys
import glob
import matplotlib.pyplot as plt
import gc  # Import garbage collector interface

class TrainingData():
    def __init__(self, ground_truth, simulate_image0, simulate_image1, simulate_image2, simulate_image3, simulate_image4, simulate_image5, simulate_image6, simulate_image7, wavelengths, apertures):
        self.ground_truth = ground_truth
        self.simulate_image0 = simulate_image0
        self.simulate_image1 = simulate_image1
        self.simulate_image2 = simulate_image2
        self.simulate_image3 = simulate_image3
        self.simulate_image4 = simulate_image4
        self.simulate_image5 = simulate_image5
        self.simulate_image6 = simulate_image6
        self.simulate_image7 = simulate_image7
        self.wavelengths = wavelengths
        self.apertures = apertures

        
class SpectralData():
    '''数据类，导入数据等'''
    def __init__(self, spec_direction):
        # self.spec_names = sorted(os.listdir(spec_direction))
        self.spec_names = glob.glob(os.path.join(spec_direction, '*'))
        self.spectral_datas = []
        self.spec_direction = spec_direction
        print(self.spec_names)
    def load(self, datas,record_dir):  
        datas=[]
        j=28
        load_count=0
        for name in self.spec_names:
            print(name)
            load_count+=1
            if load_count%570 == 0:
                print('now we are loading ', load_count, ' data')
            #matlab_data = scipy.io.loadmat(os.path.join(self.spec_direction, name))
            matlab_data = scipy.io.loadmat(name)
            ground_truth = matlab_data['gt_1']
            simulate_image0 = matlab_data['img1_1']
            simulate_image1 = matlab_data['img2_1']
            simulate_image2 = matlab_data['img3_1']
            simulate_image3 = matlab_data['img4_1']
            simulate_image4 = matlab_data['img5_1']
            simulate_image5 = matlab_data['img6_1']
            simulate_image6 = matlab_data['img7_1']
            simulate_image7 = matlab_data['img8_1']
            wavelengths = matlab_data['wavelengths']
            apertures = matlab_data['apertures']
            # simulate_image8 = matlab_data['x860_1']
            
            simulate_image0 = np.clip(simulate_image0 / simulate_image0.max(), 0, 1)
            simulate_image1 = np.clip(simulate_image1 / simulate_image1.max(), 0, 1)
            simulate_image2 = np.clip(simulate_image2 / simulate_image2.max(), 0, 1)
            simulate_image3 = np.clip(simulate_image3 / simulate_image3.max(), 0, 1)
            simulate_image4 = np.clip(simulate_image4 / simulate_image4.max(), 0, 1)
            simulate_image5 = np.clip(simulate_image5 / simulate_image5.max(), 0, 1)
            simulate_image6 = np.clip(simulate_image6 / simulate_image6.max(), 0, 1)
            simulate_image7 = np.clip(simulate_image7 / simulate_image7.max(), 0, 1)
            # simulate_image8 = np.clip(simulate_image8 / simulate_image8.max(), 0, 1)
            
            simulate_image0 = simulate_image0.astype(np.float32)
            simulate_image1 = simulate_image1.astype(np.float32)
            simulate_image2 = simulate_image2.astype(np.float32)
            simulate_image3 = simulate_image3.astype(np.float32)
            simulate_image4 = simulate_image4.astype(np.float32)
            simulate_image5 = simulate_image5.astype(np.float32)
            simulate_image6 = simulate_image6.astype(np.float32)
            simulate_image7 = simulate_image7.astype(np.float32)
            # simulate_image8 = simulate_image8.astype(np.float32)
            
            ground_truth = np.clip(ground_truth / ground_truth.max(), 0, 1)
            ground_truth = ground_truth.astype(np.float32)       
 
            item = TrainingData(ground_truth, simulate_image0, simulate_image1, simulate_image2, simulate_image3, simulate_image4, simulate_image5, simulate_image6, simulate_image7, wavelengths, apertures)
            datas.append(item)
            
            if load_count%570==0:
                print('data was dumped now')
                training_datas_cross = cross_split(datas, 1)
                for index, cross_data in enumerate(training_datas_cross):
                    record_dir_item = record_dir + str(j) + '.pkl'
                    print('the ',j + 1,' of', len(training_datas_cross), ' training datas is', len(cross_data))     
                    data_dump(cross_data, record_dir_item)
                print('dump over')
                j = j+1
                datas=[]
                gc.collect()  # Explicitly call garbage collector
            elif load_count==len(self.spec_names):
                print('data was dumped now')
                training_datas_cross = cross_split(datas, 1)
                for index, cross_data in enumerate(training_datas_cross):
                    record_dir_item = record_dir + str(j) + '.pkl'
                    print('the ',j + 1,' of', len(training_datas_cross), ' training datas is', len(cross_data))        
                    data_dump(cross_data, record_dir_item)
                print('dump over')
                datas=[]
                gc.collect()  # Explicitly call garbage collector
                
def cross_split(datas, slice_nums):
    datas_cross = [[][:] for index in range(slice_nums)]
    random.shuffle(datas)
    number = math.ceil(len(datas)/slice_nums)
    for i in range(slice_nums):
        print('\n we are spliting ', i, ' datas')
        start = i * number
        end = min(start + number, len(datas))
        for j in range(start, end):
            datas_cross[i].append(datas[j])
            print('the ', j )
            
    return datas_cross
    
def data_dump(datas_cross, record_dir):
    with open(record_dir, 'wb') as file_object:
        pickle.dump(datas_cross, file_object, protocol=-1)    
    
    
def train_make():
    spec_dir = '/media/aa-a100/My Book/KTD/data/stomach/train'
    record_dir = '/home/data1/hjh/new_trans/data_input/train_pkldata/'
    training_datas = []
    spectral_data = SpectralData(spec_dir)
    spectral_data.load(training_datas, record_dir)


def test_make():
    spec_dir = '/home/data1/hjh/new_trans/data_input/test_mat/'
    record_dir = '/home/data1/hjh/new_trans/data_input/test_pkldata/'
    test_datas = []
    spectral_data = SpectralData(spec_dir)
    spectral_data.load(test_datas, record_dir)
    test_datas_cross = cross_split(test_datas, 1)
    print('data was dumped now')
    for item, cross_data in enumerate(test_datas_cross):
        record_dir_item = record_dir + '99.pkl'
        print('the ', item + 1, ' of', len(test_datas_cross), ' training datas is', len(cross_data))
        data_dump(cross_data, record_dir_item)
    print('dump over')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('please tell me more about the function you want, such as train_make or test_make')
        exit(-1)
    function = sys.argv[1]
    globals()[function](*sys.argv[2:])

    
    
