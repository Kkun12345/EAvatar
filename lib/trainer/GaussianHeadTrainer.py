import torch
import torch.nn.functional as F
from tqdm import tqdm
import random
import lpips
from utils.image_utils import psnr
from utils.loss_utils import ssim


class GaussianHeadTrainer():
    def __init__(self, dataloader, delta_poses, gaussianhead, supres, camera, optimizer, recorder, gpu_id):
        self.dataloader = dataloader
        self.delta_poses = delta_poses
        self.gaussianhead = gaussianhead
        self.supres = supres
        self.camera = camera
        self.optimizer = optimizer
        self.recorder = recorder
        self.device = torch.device('cuda:%d' % gpu_id)
        self.fn_lpips = lpips.LPIPS(net='vgg').to(self.device)

        #添加分裂操作需要的参数：

        self.gaussianhead.optimizer = optimizer
        self.accum_enabled = False
        self.split_threshold = 0.15
        N = self.gaussianhead.xyz.shape[0]
        self.accum_xyz_offset = torch.zeros(N, device=self.device)
        self.accum_count = 0


    def train(self, start_epoch=0, epochs=1):
        for epoch in range(start_epoch, epochs):

            if epoch in [100,160]:
                self.accum_enabled = True
            else:
                self.accum_enabled = False

            loss_list,piplis,psnr_list, ssim_list, lpips_list ,ssim_list2048,psnr_list2048= [], [], [],[],[],[],[]
            for idx, data in tqdm(enumerate(self.dataloader)):
                
                # prepare data
                to_cuda = ['images', 'masks', 'visibles', 'images_coarse', 'masks_coarse', 'visibles_coarse', 
                           'intrinsics', 'extrinsics', 'world_view_transform', 'projection_matrix', 'full_proj_transform', 'camera_center',
                           'pose', 'scale', 'exp_coeff', 'landmarks_3d', 'exp_id']
                for data_item in to_cuda:
                    data[data_item] = data[data_item].to(device=self.device)

                images = data['images']
                visibles = data['visibles']
                if self.supres is None:
                    images_coarse = images
                    visibles_coarse = visibles
                else:
                    images_coarse = data['images_coarse']
                    visibles_coarse = data['visibles_coarse']

                resolution_coarse = images_coarse.shape[2]
                resolution_fine = images.shape[2]

                data['pose'] = data['pose'] + self.delta_poses[data['exp_id'], :].to(self.device)

                data = self.gaussianhead.generate(data,epoch,idx)
                data = self.camera.render_gaussian(data, resolution_coarse)
                render_images = data['render_images']

                # crop images for augmentation
                scale_factor = random.random() * 0.45 + 0.8
                scale_factor = int(resolution_coarse * scale_factor) / resolution_coarse
                cropped_render_images, cropped_images, cropped_visibles = self.random_crop(render_images, images, visibles, scale_factor, resolution_coarse, resolution_fine)
                data['cropped_images'] = cropped_images
                
                # generate super resolution images
                supres_images = self.supres(cropped_render_images)
                data['supres_images'] = supres_images

                # loss functions
                loss_rgb_lr = F.l1_loss(render_images[:, 0:3, :, :] * visibles_coarse, images_coarse * visibles_coarse)
                loss_rgb_hr = F.l1_loss(supres_images * cropped_visibles, cropped_images * cropped_visibles)
                left_up = (random.randint(0, supres_images.shape[2] - 512), random.randint(0, supres_images.shape[3] - 512))
                loss_vgg = self.fn_lpips((supres_images * cropped_visibles)[:, :, left_up[0]:left_up[0]+512, left_up[1]:left_up[1]+512], 
                                            (cropped_images * cropped_visibles)[:, :, left_up[0]:left_up[0]+512, left_up[1]:left_up[1]+512], normalize=True).mean()
                loss = loss_rgb_hr + loss_rgb_lr + loss_vgg * 1e-1
                loss_list.append(loss.item())
                piplis.append(loss_vgg.item())



                self.optimizer.zero_grad()
                loss.backward()


                with torch.no_grad():
                    if self.accum_enabled:
                        self.accumulate_xyz_offset(data['expsum'])

                    if self.accum_enabled and (idx == len(self.dataloader) - 1):
                        self.split_gaussians_if_needed()
                        self.accum_enabled = False


                self.optimizer.step()

                log = {
                    'data': data,
                    'delta_poses' : self.delta_poses,
                    'gaussianhead' : self.gaussianhead,
                    'supres' : self.supres,
                    'loss_rgb_lr' : loss_rgb_lr,
                    'loss_rgb_hr' : loss_rgb_hr,
                    'loss_vgg' : loss_vgg,
                    'epoch' : epoch,
                    'iter' : idx + epoch * len(self.dataloader)
                }
                self.recorder.log(log)
            epoch_loss = torch.tensor(loss_list, device='cuda').mean()  # 确保在相同设备上
            epoch_lipis = torch.tensor(piplis, device='cuda').mean()
            print(f"Epoch {epoch}, Average Loss: {epoch_loss:.4f}, Average Lipis: {epoch_lipis:.4f}")

    def random_crop(self, render_images, images, visibles, scale_factor, resolution_coarse, resolution_fine):
        render_images_scaled = F.interpolate(render_images, scale_factor=scale_factor)
        images_scaled = F.interpolate(images, scale_factor=scale_factor)
        visibles_scaled = F.interpolate(visibles, scale_factor=scale_factor)

        if scale_factor < 1:
            render_images = torch.ones([render_images_scaled.shape[0], render_images_scaled.shape[1], resolution_coarse, resolution_coarse], device=self.device)
            left_up_coarse = (random.randint(0, resolution_coarse - render_images_scaled.shape[2]), random.randint(0, resolution_coarse - render_images_scaled.shape[3]))
            render_images[:, :, left_up_coarse[0]: left_up_coarse[0] + render_images_scaled.shape[2], left_up_coarse[1]: left_up_coarse[1] + render_images_scaled.shape[3]] = render_images_scaled

            images = torch.ones([images_scaled.shape[0], images_scaled.shape[1], resolution_fine, resolution_fine], device=self.device)
            visibles = torch.ones([visibles_scaled.shape[0], visibles_scaled.shape[1], resolution_fine, resolution_fine], device=self.device)
            left_up_fine = (int(left_up_coarse[0] * resolution_fine / resolution_coarse), int(left_up_coarse[1] * resolution_fine / resolution_coarse))
            images[:, :, left_up_fine[0]: left_up_fine[0] + images_scaled.shape[2], left_up_fine[1]: left_up_fine[1] + images_scaled.shape[3]] = images_scaled
            visibles[:, :, left_up_fine[0]: left_up_fine[0] + visibles_scaled.shape[2], left_up_fine[1]: left_up_fine[1] + visibles_scaled.shape[3]] = visibles_scaled
        else:
            left_up_coarse = (random.randint(0, render_images_scaled.shape[2] - resolution_coarse), random.randint(0, render_images_scaled.shape[3] - resolution_coarse))
            render_images = render_images_scaled[:, :, left_up_coarse[0]: left_up_coarse[0] + resolution_coarse, left_up_coarse[1]: left_up_coarse[1] + resolution_coarse]

            left_up_fine = (int(left_up_coarse[0] * resolution_fine / resolution_coarse), int(left_up_coarse[1] * resolution_fine / resolution_coarse))
            images = images_scaled[:, :, left_up_fine[0]: left_up_fine[0] + resolution_fine, left_up_fine[1]: left_up_fine[1] + resolution_fine]
            visibles = visibles_scaled[:, :, left_up_fine[0]: left_up_fine[0] + resolution_fine, left_up_fine[1]: left_up_fine[1] + resolution_fine]
        
        return render_images, images, visibles

    def accumulate_xyz_offset(self, accum_deform):

        avg_offset = accum_deform
        avg_offset = avg_offset.squeeze(0)
        N = self.gaussianhead.xyz.shape[0]

        if N > self.accum_xyz_offset.shape[0]:
            old_len = self.accum_xyz_offset.shape[0]
            extend_len = N - old_len
            self.accum_xyz_offset = torch.cat([
                self.accum_xyz_offset,
                torch.zeros(extend_len, device=self.device)
            ])

        self.accum_xyz_offset[:N] += avg_offset
        self.accum_count=self.accum_count+1

    def split_gaussians_if_needed(self):
        """
        在 iteration % 100 == 0 时调用：
        - 如果 self.accum_count 全是 0，就不分裂
        - 否则计算 avg_offset 并做阈值判定
        - 分裂 + 同步后，如果高斯数变多，就扩展 accum_xyz_offset
        - 最后清零
        """
        valid_mask = self.accum_xyz_offset > 0#这里根据偏移量来确定有效值即可
        if not valid_mask.any():
            print("split_gaussians_if_needed: No valid accumulation. Skip.")
            return


        avg_offset = torch.zeros_like(self.accum_xyz_offset)
        avg_offset[valid_mask] = self.accum_xyz_offset[valid_mask] / self.accum_count


        to_split_mask = (avg_offset > self.split_threshold)  #
        num_to_split = to_split_mask.sum()
        if num_to_split > 0 and num_to_split <8000:
            print(f"Splitting {num_to_split} gaussians (iteration) ...")


            self.gaussianhead.densify_and_split(to_split_mask, N=2)
            newN = self.gaussianhead.xyz.shape[0]
            if newN > self.accum_xyz_offset.shape[0]:
                # 扩展 accum_xyz_offset, accum_count
                extend_len = newN - self.accum_xyz_offset.shape[0]
                self.accum_xyz_offset = torch.cat([
                    self.accum_xyz_offset,
                    torch.zeros(extend_len, device=self.device)
                ])

            elif newN < self.accum_xyz_offset.shape[0]:
                pass

        self.accum_xyz_offset.zero_()
        self.accum_count = 0