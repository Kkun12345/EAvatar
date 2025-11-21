import torch
import torch.nn.functional as F
from tqdm import tqdm
from utils.image_utils import psnr
from utils.loss_utils import ssim


class Reenactment():
    def __init__(self, dataloader, gaussianhead, supres, camera, recorder, gpu_id, freeview):
        self.dataloader = dataloader
        self.gaussianhead = gaussianhead
        self.supres = supres
        self.camera = camera
        self.recorder = recorder
        self.device = torch.device('cuda:%d' % gpu_id)
        self.freeview = freeview

    def run(self):
        psnr_list, ssim_list, lpips_list = [], [], []

        for idx, data in tqdm(enumerate(self.dataloader)):

            to_cuda = ['images', 'intrinsics', 'extrinsics', 'world_view_transform', 'projection_matrix', 'full_proj_transform', 'camera_center', 
                       'pose', 'scale', 'exp_coeff', 'pose_code']
            for data_item in to_cuda:
                data[data_item] = data[data_item].to(device=self.device)

            if not self.freeview:
                if idx > 0:
                    data['pose'] = pose_last * 0.5 + data['pose'] * 0.5
                    data['exp_coeff'] = exp_last * 0.5 + data['exp_coeff'] * 0.5
                pose_last = data['pose']
                exp_last = data['exp_coeff']
                
            else:
                data['pose'] *= 0
                if idx > 0:
                    data['exp_coeff'] = exp_last * 0.5 + data['exp_coeff'] * 0.5
                exp_last = data['exp_coeff']
            
            with torch.no_grad():
                data = self.gaussianhead.generate(data,1,1)
                data = self.camera.render_gaussian(data, 512)
                render_images = data['render_images']
                supres_images = self.supres(render_images)
                data['supres_images'] = supres_images

                images_coarse = data['images']

                psnr_list.append(psnr(supres_images[:, 0:3, :, :].cpu(), images_coarse.cpu()).mean())
                ssim_list.append(ssim(supres_images[:, 0:3, :, :].cpu(), images_coarse.cpu()).mean())

            log = {
                'data': data,
                'iter': idx
            }
            self.recorder.log(log)

        psnr_test = torch.stack(psnr_list).mean()
        ssim_test = torch.stack(ssim_list).mean()
        print(
            "\n PSNR {}, SSIM {}".format( psnr_test,ssim_test))
        
