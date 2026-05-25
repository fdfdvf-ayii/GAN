import pickle
import random
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
import gc

def seed_torch(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.

class DataGenerator():
    '''训练数据生成'''
    def __init__(self, opt, item, is_train=True, is_validation=True):
        self.is_validation = is_validation
        self.is_train = is_train
        self.batch_size = opt.batchSize
        print('item=', item)
        data_item_dir = '/home/data1/hjh/new_trans/data_input/train_pkldata/' + str(item) + '.pkl'
        with open(data_item_dir, 'rb') as file_object:
            self.data = pickle.load(file_object)
        if is_train:
            random.shuffle(self.data)
        self.count = 0
        self.data_nums = len(self.data)
        print(self.data_nums)
        self.ground_truth = [item.ground_truth for item in self.data]
        self.simulate_images = [getattr(item, f'simulate_image{i}') for i in range(7)]  # Simulate images 0 to 6

    def _process_image(self, image_data, transform, seed):
        PIL_image = Image.fromarray(np.uint8(image_data * 255))  # Convert ndarray to PIL Image
        seed_torch(seed)
        return transform(PIL_image)

    def forward(self, opt):
        # Define transforms for training and testing
        train_data_transforms = transforms.Compose([transforms.Resize([1024, 1024]), transforms.ToTensor()])
        test_data_transforms = transforms.Compose([transforms.Resize([2048, 3072]), transforms.ToTensor()])
        gt_data_transforms = transforms.Compose([transforms.Resize([1024, 1024]), transforms.ToTensor()])

        simulate_image_batch = [[] for _ in range(7)]  # 7 simulate images
        ground_truth_batch = []

        number = np.random.randint(314159)  # Random seed

        # Process data in batches
        for i in range(self.count, self.count + self.batch_size):
            if i >= self.data_nums:
                break

            # Select appropriate transform based on training or testing
            transform = train_data_transforms if self.is_train else test_data_transforms
            gt_transform = gt_data_transforms

            # Process simulate images
            for j in range(7):
                simulate_image_batch[j].append(self._process_image(self.simulate_images[j][i], transform, number))

            # Process ground truth
            ground_truth_batch.append(self._process_image(self.ground_truth[i], gt_transform, number))

        self.count += self.batch_size
        if self.count >= self.data_nums:
            self.count = 0
            self._clear_memory()

        return ground_truth_batch, simulate_image_batch

    def _clear_memory(self):
        '''Explicitly clear the data to free memory'''
        del self.data
        gc.collect()
        for sim_img in self.simulate_images:
            del sim_img
        del self.ground_truth
        gc.collect()


