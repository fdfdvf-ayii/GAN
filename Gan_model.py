import numpy as np
import torch
import os
from collections import OrderedDict
from torch.autograd import Variable
from losses import init_loss
import model
import torch.nn as nn
import matplotlib.pyplot as plt
from util import util
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from reg.reg import Reg
from reg.transformer import Transformer_2D
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = '2'

class IRCVF(nn.Module):
    def name(self):
        return 'IRCVF'
    def __init__(self,opt):
        super(IRCVF, self).__init__()
        self.opt = opt
        self.gpu_ids = opt.gpu_ids
        self.isTrain = opt.isTrain
        self.Tensor = torch.cuda.FloatTensor if self.gpu_ids else torch.Tensor
        self.save_dir = os.path.join(opt.checkpoints_dir, opt.name)
        self.w = 3
        self.h = 3
        self.scaler = GradScaler()
        # define tensorsc
        self.input_420 = self.Tensor(opt.batchSize, 1, opt.fineSize, opt.fineSize)
        self.input_460 = self.Tensor(opt.batchSize, 1, opt.fineSize, opt.fineSize)
        self.input_540 = self.Tensor(opt.batchSize, 1, opt.fineSize, opt.fineSize)
        self.input_660 = self.Tensor(opt.batchSize, 1, opt.fineSize, opt.fineSize)
        self.input_780 = self.Tensor(opt.batchSize, 1, opt.fineSize, opt.fineSize)
        self.input_860 = self.Tensor(opt.batchSize, 1, opt.fineSize, opt.fineSize)
        self.input_900 = self.Tensor(opt.batchSize, 1, opt.fineSize, opt.fineSize)
        self.input_960 = self.Tensor(opt.batchSize, 1, opt.fineSize, opt.fineSize)
        self.real_rgb = self.Tensor(opt.batchSize, 3, opt.fineSize, opt.fineSize)
        # load/define model
        # Temp Fix for nn.parallel as nn.parallel crashes oc calculating gradient penalty

        self.criticUpdates = 5 if opt.gan_type == 'wgan-gp' else 1
        self.discriminator = model.decode()
        self.decoder = model.encoder()
        self.registrator = model.Reg()  # 注册网络
        self.spatial_transform = Transformer_2D()  # 空间变换模块

        # 添加 R 网络的优化器

        if not self.isTrain or opt.continue_train:
                self.load_network(self.decoder, 'D', opt.which_epoch)
                self.load_network(self.discriminator, 'R', opt.which_epoch)
                self.load_network(self.registrator, 'RE', opt.which_epoch)
        if self.isTrain:
            self.old_lr = opt.lr
        #self.decoder.eval()
            # initialize optimizers
        self.optimizer_D = torch.optim.Adam(self.decoder.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
        self.optimizer_R = torch.optim.Adam(self.discriminator.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
        self.optimizer_RE=torch.optim.Adam(self.registrator.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
            # define loss functions
        self.perceptual_loss, self.gan_loss = init_loss(self.opt,self.Tensor)



    def set_input(self, b420, b460, b540, b660, b780, b860, b900,b960, real_rgb):
        self.input_420.resize_(b420.size()).copy_(b420)
        self.input_460.resize_(b460.size()).copy_(b460)
        self.input_540.resize_(b540.size()).copy_(b540)
        self.input_660.resize_(b660.size()).copy_(b660)
        self.input_780.resize_(b780.size()).copy_(b780)
        self.input_860.resize_(b860.size()).copy_(b860)
        self.input_900.resize_(b900.size()).copy_(b900)
        self.input_960.resize_(b960.size()).copy_(b900)
        self.real_rgb.resize_(real_rgb.size()).copy_(real_rgb)
    def forward(self):
       # with autocast():

            self.b420 = Variable(self.input_420)   
            self.b460 = Variable(self.input_460) 
            self.b540 = Variable(self.input_540) 
            self.b660 = Variable(self.input_660)  
            self.b780 = Variable(self.input_780)  
            self.b860 = Variable(self.input_860)  
            self.b900 = Variable(self.input_900)
            self.b960 = Variable(self.input_960)
            self.real_rgb = Variable(self.real_rgb)
            self.result_rgb = self.decoder.forward(self.b420, self.b460, self.b540,self.b660, self.b780, self.b860,self.b900,self.b960)

    # no backprop gradients
    def test(self):
        with torch.no_grad():
            #with autocast():
                self.b420 = Variable(self.input_420)   
                self.b460 = Variable(self.input_460) 
                self.b540 = Variable(self.input_540) 
                self.b660 = Variable(self.input_660)  
                self.b780 = Variable(self.input_780)  
                self.b860 = Variable(self.input_860)  
                self.b900 = Variable(self.input_900)
                self.b960 = Variable(self.input_960)
                self.real_rgb = Variable(self.real_rgb)
                self.result_rgb = self.decoder.forward(self.b420, self.b460, self.b540,self.b660, self.b780, self.b860,self.b900,self.b960)

    # get image paths
    def get_image_paths(self):
        return self.image_paths

    def correct_reg(self, output_image, label_image):
        # 使用注册网络预测变换
        Trans = self.registrator(output_image, label_image)
        # 应用空间变换对标签图像进行校正
        SysRegist_A2B = self.spatial_transform(label_image, Trans)
        return SysRegist_A2B, Trans

    def backward_Decoder(self):
        #with autocast():
        self.real1_rgb, _ = self.correct_reg(self.result_rgb, self.real_rgb)
        self.loss_Decoder = self.perceptual_loss.forward(self.result_rgb, self.real1_rgb)
        self.loss_Decoder2 = self.gan_loss.get_g_loss(self.discriminator, self.result_rgb,self.real_rgb)
        self.loss_Decoder = self.loss_Decoder2 + self.loss_Decoder
        #self.loss_Decoder.backward(retain_graph=True)
        self.loss_Decoder.backward(retain_graph=True)

    def validation_backward_Decoder(self):       
        #with autocast():
        self.loss_Decoder = self.perceptual_loss.forward(self.result_rgb, self.real_rgb)
        self.loss_Decoder2 = self.gan_loss.get_g_loss(self.discriminator, self.result_rgb,self.real_rgb)
        self.loss_Decoder = self.loss_Decoder2 + self.loss_Decoder

    def backward_Discriminator(self):
        #with autocast():
        self.loss_Discriminator2 = self.gan_loss.get_loss(self.discriminator,self.result_rgb, self.real_rgb)
        self.loss_Discriminator = self.loss_Discriminator2 
        self.loss_Discriminator.backward(retain_graph=True)

    def validation_backward_Discriminator(self):
        #with autocast():
        self.loss_Discriminator2 = self.gan_loss.get_loss(self.discriminator,self.result_rgb, self.real_rgb)
        self.loss_Discriminator = self.loss_Discriminator2

    def backward_Registrator(self):
        # Ensure there are no in-place modifications
        self.result1=self.result_rgb.detach()
        self.real1_rgb, self.trans = self.correct_reg(self.result1, self.real_rgb)
        self.loss_Registrator = self.smooothing_loss(self.trans)*10
        self.loss_Registrator1 = torch.nn.functional.l1_loss(self.result1, self.real1_rgb)*20
        self.loss_Registrator2 = self.loss_Registrator1 + self.loss_Registrator
        self.loss_Registrator2.backward(retain_graph=True)

    # 训练过程，先训练G,后训练D,最后R.
    def train_optimize_parameters(self):
        torch.autograd.set_detect_anomaly(True)
        #for name, param in self.decoder.named_parameters():
        #    print(f"Parameter {name} is on device {param.device}")
        self.forward()
        for _ in range(4):
            self.optimizer_D.zero_grad()
            self.backward_Decoder()  # Backprop for the decoder
            self.optimizer_D.step()

            # Update the discriminator 1 time
        self.optimizer_R.zero_grad()
        self.backward_Discriminator()  # Backprop for the discriminator
        self.optimizer_R.step()

        # Update the registrator 1 time
        self.optimizer_RE.zero_grad()
        self.backward_Registrator()  # Backprop for the registrator
        self.optimizer_RE.step()

    def validation_optimize_parameters(self):
        self.test()
        self.optimizer_R.zero_grad()
        self.validation_backward_Discriminator()
        self.optimizer_D.zero_grad()
        self.validation_backward_Decoder()

    def get_current_errors(self):
        return OrderedDict([
                            ('Decoder', self.loss_Decoder.item()),
                            ('Discriminator', self.loss_Discriminator.item()),
                             ('Registrator',self.loss_Registrator.item())        ])

    def get_current_visuals(self):
        b420, b460, b540, b660, b780,b860,b900,b960,result, real_rgb = util.tensor2im(self.b420.data, self.b460.data, self.b540.data,self.b660.data, self.b780.data, self.b860.data,self.b900.data,self.b960.data, self.result_rgb.data, self.real_rgb.data)
        return OrderedDict([ ('b420', b420), ('b460', b460),  ('b540', b540),('b660', b660), ('b780', b780), ('b860', b860), ('b900', b900), ('b960', b960), ('result', result), ('gt', real_rgb)])

    def save(self, label):
        self.save_network(self.decoder, 'D', label, self.gpu_ids)
        self.save_network(self.discriminator, 'R', label, self.gpu_ids)
        self.save_network(self.registrator, 'RE', label, self.gpu_ids)

    def smooothing_loss(self, y_pred):
        dy = torch.abs(y_pred[:, :, 1:, :] - y_pred[:, :, :-1, :])
        dx = torch.abs(y_pred[:, :, :, 1:] - y_pred[:, :, :, :-1])
        return torch.mean(dx * dx) + torch.mean(dy * dy)

    def saliency_loss(real_image, fake_image, real_threshold=70, fake_threshold=45):
        def compute_saliency_mask(image, threshold):
            threshold_1 = (threshold / 127.5) - 1
            return 1 - torch.sigmoid((image - threshold_1) * 100)

        real_saliency_mask = compute_saliency_mask(real_image, real_threshold)
        fake_saliency_mask = compute_saliency_mask(fake_image, fake_threshold)

        loss = F.l1_loss(real_saliency_mask, fake_saliency_mask)
        return loss
    def update_learning_rate(self):
        lrd = self.opt.lr / self.opt.niter_decay
        lr = self.old_lr - lrd
        for param_group in self.optimizer_D.param_groups:
            param_group['lr'] = lr
        for param_group in self.optimizer_R.param_groups:
            param_group['lr'] = lr
        for param_group in self.optimizer_RE.param_groups:  # 添加注册器学习率更新
            param_group['lr'] = lr
        print('update learning rate: %f -> %f' % (self.old_lr, lr))
        self.old_lr = lr

    ######################################################
    # helper saving function that can be used by subclasses
    def save_network(self, network, network_label, epoch_label, gpu_ids):
        save_filename = '%s_net_%s.pth' % (epoch_label, network_label)
        save_path = os.path.join(self.save_dir, save_filename)
        torch.save(network.cpu().state_dict(), save_path)
        if len(gpu_ids) and torch.cuda.is_available():
            network.cuda(gpu_ids[0])

    # helper loading function that can be used by subclasses
    def load_network(self, network, network_label, epoch_label):
        save_filename = '%s_net_%s.pth' % (epoch_label, network_label)
        save_path = os.path.join(self.save_dir, save_filename)
        network.load_state_dict(torch.load(save_path))
    ######################################################
    ######################################################
