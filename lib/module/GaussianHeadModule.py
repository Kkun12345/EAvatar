import torch
from torch import nn
from einops import rearrange
import tqdm
from pytorch3d.ops.knn import knn_gather, knn_points
from pytorch3d.transforms import so3_exponential_map
from pytorch3d.transforms.rotation_conversions import quaternion_to_matrix, matrix_to_quaternion
from simple_knn._C import distCUDA2

from lib.network.MLP import MLP
from lib.network.PositionalEmbedding import get_embedder
from lib.utils.general_utils import inverse_sigmoid


class GaussianHeadModule(nn.Module):
    def __init__(self, cfg, xyz, feature, landmarks_3d_neutral, add_mouth_points=False):
        super(GaussianHeadModule, self).__init__()

        if add_mouth_points and cfg.num_add_mouth_points > 0:
            mouth_keypoints = landmarks_3d_neutral[48:66]
            mouth_center = torch.mean(mouth_keypoints, dim=0, keepdim=True)
            mouth_center[:, 2] = mouth_keypoints[:, 2].min()
            max_dist = (mouth_keypoints - mouth_center).abs().max(0)[0]
            points_add = (torch.rand([cfg.num_add_mouth_points, 3]) - 0.5) * 1.6 * max_dist + mouth_center
        
            xyz = torch.cat([xyz, points_add])
            feature = torch.cat([feature, torch.zeros([cfg.num_add_mouth_points, feature.shape[1]])])

        self.xyz = nn.Parameter(xyz)
        self.feature = nn.Parameter(feature)
        self.register_buffer('landmarks_3d_neutral', landmarks_3d_neutral)

        dist2 = torch.clamp_min(distCUDA2(self.xyz.cuda()), 0.0000001).cpu()
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 3)
        self.scales = nn.Parameter(scales)

        rots = torch.zeros((xyz.shape[0], 4), device=xyz.device)
        rots[:, 0] = 1
        self.rotation = nn.Parameter(rots)

        self.opacity = nn.Parameter(inverse_sigmoid(0.3 * torch.ones((xyz.shape[0], 1))))

        self.exp_color_mlp = MLP(cfg.exp_color_mlp, last_op=None)
        self.pose_color_mlp = MLP(cfg.pose_color_mlp, last_op=None)
        self.exp_attributes_mlp = MLP(cfg.exp_attributes_mlp, last_op=None)
        self.pose_attributes_mlp = MLP(cfg.pose_attributes_mlp, last_op=None)
        self.exp_deform_mlp = MLP(cfg.exp_deform_mlp, last_op=nn.Tanh())
        self.pose_deform_mlp = MLP(cfg.pose_deform_mlp, last_op=nn.Tanh())

        self.pos_embedding, _ = get_embedder(cfg.pos_freq)
        
        self.exp_coeffs_dim = cfg.exp_coeffs_dim
        self.dist_threshold_near = cfg.dist_threshold_near
        self.dist_threshold_far = cfg.dist_threshold_far
        self.deform_scale = cfg.deform_scale
        self.attributes_scale = cfg.attributes_scale

    #添加rotation处理，用于分裂
    def build_rotation(self, r):
        norm = torch.sqrt(r[:, 0] * r[:, 0] + r[:, 1] * r[:, 1] + r[:, 2] * r[:, 2] + r[:, 3] * r[:, 3])

        q = r / norm[:, None]

        R = torch.zeros((q.size(0), 3, 3), device='cuda')

        r = q[:, 0]
        x = q[:, 1]
        y = q[:, 2]
        z = q[:, 3]

        R[:, 0, 0] = 1 - 2 * (y * y + z * z)
        R[:, 0, 1] = 2 * (x * y - r * z)
        R[:, 0, 2] = 2 * (x * z + r * y)
        R[:, 1, 0] = 2 * (x * y + r * z)
        R[:, 1, 1] = 1 - 2 * (x * x + z * z)
        R[:, 1, 2] = 2 * (y * z - r * x)
        R[:, 2, 0] = 2 * (x * z - r * y)
        R[:, 2, 1] = 2 * (y * z + r * x)
        R[:, 2, 2] = 1 - 2 * (x * x + y * y)
        return R

    def prune_points(self, mask: torch.Tensor):

        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        # 更新 param
        self.xyz = optimizable_tensors["xyz"]
        assert not torch.isnan(self.xyz).any(), "NaN detected in initial xyz!"
        self.feature = optimizable_tensors["feature"]
        assert not torch.isnan(self.feature).any(), "NaN detected in initial xyz!"
        self.opacity = optimizable_tensors["opacity"]
        assert not torch.isnan(self.opacity).any(), "NaN detected in initial xyz!"
        self.scales = optimizable_tensors["scales"]
        assert not torch.isnan(self.scales).any(), "NaN detected in initial xyz!"
        self.rotation = optimizable_tensors["rotation"]
        assert not torch.isnan(self.rotation).any(), "NaN detected in initial xyz!"

    def _prune_optimizer(self, valid_points_mask):
        """
        根据有效点掩码剪枝优化器中的动态参数。
        """
        optimizable_tensors = {}

        for group in self.optimizer.param_groups:
            group_name = group.get("name", None)
            updated_params = []

            for param in group["params"]:
                if group_name in ["xyz", "feature", "opacity", "scales", "rotation"]:  # 仅对动态参数执行剪枝
                    stored_state = self.optimizer.state.get(param, None)

                    if stored_state is not None:
                        # 剪枝优化器状态
                        stored_state["exp_avg"] = stored_state["exp_avg"][valid_points_mask]
                        stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][valid_points_mask]

                        # 更新参数
                        del self.optimizer.state[param]
                        new_param = nn.Parameter(param[valid_points_mask].requires_grad_(True))
                        updated_params.append(new_param)
                        self.optimizer.state[new_param] = stored_state

                    else:
                        # 直接剪枝参数
                        new_param = nn.Parameter(param[valid_points_mask].requires_grad_(True))
                        updated_params.append(new_param)

                    # 将剪枝后的张量存储为可优化张量
                    optimizable_tensors[group_name] = updated_params[0] if len(updated_params) == 1 else updated_params

                else:
                    # 对于不需要剪枝的静态参数，直接保留原始参数
                    updated_params.append(param)

            # 更新参数组中的参数列表
            group["params"] = updated_params

        return optimizable_tensors

    def cat_tensors_to_optimizer(self, tensors_dict):
        """
        扩展现有的优化器参数并更新对应状态，同时支持动态新增参数组。
        """
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            group_name = group.get("name", None)
            if group_name not in tensors_dict:

                continue

            extension_tensor = tensors_dict[group_name]
            updated_params = []
            for param in group["params"]:
                stored_state = self.optimizer.state.get(param, None)

                if stored_state is not None:
                    stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)),
                                                        dim=0)
                    stored_state["exp_avg_sq"] = torch.cat(
                        (stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)
                    new_param = nn.Parameter(torch.cat((param, extension_tensor), dim=0).requires_grad_(True))
                    updated_params.append(new_param)

                    # 更新优化器状态
                    del self.optimizer.state[param]
                    self.optimizer.state[new_param] = stored_state
                else:
                    # 如果没有状态，直接替换参数
                    new_param = nn.Parameter(torch.cat((param, extension_tensor), dim=0).requires_grad_(True))
                    updated_params.append(new_param)

            group["params"] = updated_params
            optimizable_tensors[group_name] = updated_params[0]
        for group_name, tensor in tensors_dict.items():
            if group_name not in optimizable_tensors:
                # 新增参数组
                new_param = nn.Parameter(tensor.requires_grad_(True))
                new_param_group = {
                    "params": [new_param],
                    "lr": self.optimizer.defaults.get("lr", 1e-3),  # 默认学习率
                    "name": group_name
                }
                self.optimizer.add_param_group(new_param_group)
                optimizable_tensors[group_name] = new_param

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_feature, new_opacity, new_scaling, new_rotation):

        d = {
            "xyz": new_xyz,
            "feature": new_feature,
            "opacity": new_opacity,
            "scales": new_scaling,
            "rotation": new_rotation
        }
        optimizable_tensors = self.cat_tensors_to_optimizer(d)

        # 更新本模块的 param
        self.xyz = optimizable_tensors["xyz"]
        assert not torch.isnan(self.xyz).any(), "NaN detected in initial xyz!"
        self.feature = optimizable_tensors["feature"]
        assert not torch.isnan(self.feature).any(), "NaN detected in initial xyz!"
        self.opacity = optimizable_tensors["opacity"]
        assert not torch.isnan(self.opacity).any(), "NaN detected in initial xyz!"
        self.scales = optimizable_tensors["scales"]
        assert not torch.isnan(self.scales).any(), "NaN detected in initial xyz!"
        self.rotation = optimizable_tensors["rotation"]
        assert not torch.isnan(self.rotation).any(), "NaN detected in initial xyz!"

    def scaling_inverse_activation(self, x):
        return torch.log(x)

    def get_opacity(self,x):
        return torch.sigmoid(x)

    def get_scaling(self,x):
        return torch.exp(x)

    def get_rotation(self,x):
        return torch.nn.functional.normalize(x)

    def get_xyz(self,x):
        return x

    def densify_and_split(self, selected_pts_mask: torch.Tensor, N: int = 2):
        device = self.xyz.device
        old_xyz = self.xyz
        old_scales = self.get_scaling(self.scales)
        old_rotation = self.rotation #
        old_feature = self.feature  #√
        old_opacity = self.opacity  #√

        sum_mask = selected_pts_mask.sum()

        rots = self.build_rotation(old_rotation[selected_pts_mask]).repeat(N, 1, 1)  ### √


        stds = old_scales[selected_pts_mask].repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device="cuda")
        samples = torch.normal(mean=means, std=stds)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + old_xyz[selected_pts_mask].repeat(N, 1)#√
        assert not torch.isnan(new_xyz).any(), "NaN detected in initial xyz!"

        new_scaling = self.scaling_inverse_activation(old_scales[selected_pts_mask].repeat(N, 1) / (0.8 * N)) #√
        assert not torch.isnan(new_scaling).any(), "NaN detected in initial xyz!"
        new_rotation = old_rotation[selected_pts_mask].repeat(N, 1)  #√
        assert not torch.isnan(new_rotation).any(), "NaN detected in initial xyz!"

        # new feature
        new_feature = old_feature[selected_pts_mask].repeat(N, 1)# 这里应该是1,1吧
        assert not torch.isnan(new_feature).any(), "NaN detected in initial xyz!"

        # new opacity
        new_opacity = old_opacity[selected_pts_mask].repeat(N, 1)  #√
        assert not torch.isnan(new_opacity).any(), "NaN detected in initial xyz!"


        self.densification_postfix(new_xyz, new_feature, new_opacity, new_scaling, new_rotation)


        prune_filter = torch.cat([
            selected_pts_mask,
            torch.zeros(sum_mask * N, dtype=bool, device=device)
        ])
        self.prune_points(prune_filter)


    def compute_sparse_distances(self, ctrl_xyz, all_xyz, k, control_indices, batch_size=1024):
        M, _ = ctrl_xyz.size()
        N, _ = all_xyz.size()

        k = min(k, N - 1)

        neighbors = []
        distances = []

        for i in range(0, M, batch_size):
            ctrl_batch = ctrl_xyz[i:i + batch_size]  # 当前批次控制点 (B, 3)
            current_control_indices = control_indices[i:i + batch_size]  # 当前批次控制点在 all_xyz 中的索引 (B,)


            dist_batch = torch.cdist(ctrl_batch, all_xyz, p=2)


            dist_batch = dist_batch.clone()
            dist_batch[torch.arange(ctrl_batch.size(0), device=ctrl_xyz.device), current_control_indices] = float('inf')
            dist_batch = torch.where(dist_batch == 0.0, torch.full_like(dist_batch, float('inf')), dist_batch)


            dist_k, neigh_k = torch.topk(dist_batch, k=k, largest=False)
            distances.append(dist_k)
            neighbors.append(neigh_k)

        if neighbors and distances:
            neighbors = torch.cat(neighbors, dim=0)  # (M, k)
            distances_k = torch.cat(distances, dim=0)  # (M, k)
        else:
            raise ValueError("No neighbors found. Check input data.")

        return neighbors, distances_k


    def update_attributes_based_on_control_points(self,
                                                  delta_xyz, delta_scales,
                                                  delta_rotation, delta_opacity,
                                                  control_indices,
                                                  sigma=1.0, k=5, batch_size=1024):
        if control_indices.numel() == 0:
            return delta_xyz, delta_scales, delta_rotation, delta_opacity

        ctrl_delta_xyz = delta_xyz[control_indices, :]  # (M, 3)
        ctrl_delta_scales = delta_scales[control_indices, :]  # (M, 3)
        ctrl_delta_rotation = delta_rotation[control_indices, :]  # (M, 4)
        ctrl_delta_opacity = delta_opacity[control_indices, :]  # (M, 1)

        ctrl_xyz = self.xyz[control_indices, :]  # (M, 3)
        all_xyz = self.xyz

        neighbors, distances_k = self.compute_sparse_distances(ctrl_xyz, all_xyz, k, control_indices, batch_size)

        # 检查索引范围
        all_neighbors_flat = neighbors.view(-1)
        assert all_neighbors_flat.max() < delta_xyz.size(0), "Index out of range"

        # 计算高斯权重
        weights = torch.exp(- (distances_k ** 2) / (2 * sigma ** 2))
        weights_sum = torch.clamp(weights.sum(dim=1, keepdim=True), min=1e-6)
        weights = weights / weights_sum
        weights = weights * 0.2#每个控制点的影响力为0.3


        # 计算加权偏移量
        weighted_delta_xyz = weights.unsqueeze(2) * ctrl_delta_xyz.unsqueeze(1)
        weighted_delta_scales = weights.unsqueeze(2) * ctrl_delta_scales.unsqueeze(1)
        weighted_delta_rotation = weights.unsqueeze(2) * ctrl_delta_rotation.unsqueeze(1)
        weighted_delta_opacity = weights.unsqueeze(2) * ctrl_delta_opacity.unsqueeze(1)



        # 展平
        weighted_delta_xyz_flat = weighted_delta_xyz.view(-1, delta_xyz.size(1))
        weighted_delta_scales_flat = weighted_delta_scales.view(-1, delta_scales.size(1))
        weighted_delta_rotation_flat = weighted_delta_rotation.view(-1, delta_rotation.size(1))
        weighted_delta_opacity_flat = weighted_delta_opacity.view(-1, delta_opacity.size(1))


        # 更新属性偏移
        # 更新偏移时，确保各属性维度一致
        updated_delta_xyz = torch.zeros_like(delta_xyz)  # 形状: (N, 3)
        updated_delta_scales = torch.zeros_like(delta_scales)  # 形状: (N, 3)
        updated_delta_rotation = torch.zeros_like(delta_rotation)  # 形状: (N, 4)
        updated_delta_opacity = torch.zeros_like(delta_opacity)  # 形状: (N, 1)
        for i in range(len(neighbors)):
            for j in range(k):
                neighbor_idx = neighbors[i, j]
                weight = weights[i, j]
                updated_delta_xyz[neighbor_idx] += weight * weighted_delta_xyz_flat[i]
                updated_delta_scales[neighbor_idx] += weight * weighted_delta_scales_flat[i]
                updated_delta_rotation[neighbor_idx] += weight * weighted_delta_rotation_flat[i]
                updated_delta_opacity[neighbor_idx] += weight * weighted_delta_opacity_flat[i]

        # 将加权偏移添加到对应的属性中
        '''
        updated_delta_xyz.index_add_(0, all_neighbors_flat, weighted_delta_xyz_flat)
        updated_delta_scales.index_add_(0, all_neighbors_flat, weighted_delta_scales_flat)
        updated_delta_rotation.index_add_(0, all_neighbors_flat, weighted_delta_rotation_flat)
        updated_delta_opacity.index_add_(0, all_neighbors_flat, weighted_delta_opacity_flat)
        '''
        return updated_delta_xyz, updated_delta_scales, updated_delta_rotation, updated_delta_opacity


    
    def generate(self, data,epoch,idx):
        B = data['exp_coeff'].shape[0]

        xyz = self.xyz.unsqueeze(0).repeat(B, 1, 1)
        feature = torch.tanh(self.feature).unsqueeze(0).repeat(B, 1, 1)

        dists, _, _ = knn_points(xyz, self.landmarks_3d_neutral.unsqueeze(0).repeat(B, 1, 1))
        exp_weights = torch.clamp((self.dist_threshold_far - dists) / (self.dist_threshold_far - self.dist_threshold_near), 0.0, 1.0)
        pose_weights = 1 - exp_weights
        exp_controlled = (dists < self.dist_threshold_far).squeeze(-1)
        pose_controlled = (dists > self.dist_threshold_near).squeeze(-1)

        color = torch.zeros([B, xyz.shape[1], self.exp_color_mlp.dims[-1]], device=xyz.device)
        delta_xyz = torch.zeros_like(xyz, device=xyz.device)
        delta_attributes = torch.zeros([B, xyz.shape[1], self.scales.shape[1] + self.rotation.shape[1] + self.opacity.shape[1]], device=xyz.device)
        for b in range(B):
            feature_exp_controlled = feature[b, exp_controlled[b], :]
            exp_color_input = torch.cat([feature_exp_controlled.t(), 
                                         data['exp_coeff'][b].unsqueeze(-1).repeat(1, feature_exp_controlled.shape[0])], 0)[None]
            exp_color = self.exp_color_mlp(exp_color_input)[0].t()
            color[b, exp_controlled[b], :] += exp_color * exp_weights[b, exp_controlled[b], :]

            feature_pose_controlled = feature[b, pose_controlled[b], :]
            pose_color_input = torch.cat([feature_pose_controlled.t(), 
                                               self.pos_embedding(data['pose'][b]).unsqueeze(-1).repeat(1, feature_pose_controlled.shape[0])], 0)[None]
            pose_color = self.pose_color_mlp(pose_color_input)[0].t()
            color[b, pose_controlled[b], :] += pose_color * pose_weights[b, pose_controlled[b], :]

            exp_attributes_input = exp_color_input
            exp_delta_attributes = self.exp_attributes_mlp(exp_attributes_input)[0].t()
            delta_attributes[b, exp_controlled[b], :] += exp_delta_attributes * exp_weights[b, exp_controlled[b], :]

            pose_attributes_input = pose_color_input
            pose_attributes = self.pose_attributes_mlp(pose_attributes_input)[0].t()
            delta_attributes[b, pose_controlled[b], :] += pose_attributes * pose_weights[b, pose_controlled[b], :]


            xyz_exp_controlled = xyz[b, exp_controlled[b], :]
            exp_deform_input = torch.cat([self.pos_embedding(xyz_exp_controlled).t(), 
                                          data['exp_coeff'][b].unsqueeze(-1).repeat(1, xyz_exp_controlled.shape[0])], 0)[None]
            exp_deform = self.exp_deform_mlp(exp_deform_input)[0].t()
            delta_xyz[b, exp_controlled[b], :] += exp_deform * exp_weights[b, exp_controlled[b], :]


            abs_sum = torch.sum(torch.abs(delta_xyz), dim=2)


            scaled_sum = abs_sum * 0.3
            exp_controlPoint = scaled_sum > 0.35
            sum = exp_controlPoint.sum()
            exp_controlPoint = exp_controlPoint.squeeze(0)
            control_indices = torch.where(exp_controlPoint)[0]

            xyz_pose_controlled = xyz[b, pose_controlled[b], :]
            pose_deform_input = torch.cat([self.pos_embedding(xyz_pose_controlled).t(), 
                                           self.pos_embedding(data['pose'][b]).unsqueeze(-1).repeat(1, xyz_pose_controlled.shape[0])], 0)[None]
            pose_deform = self.pose_deform_mlp(pose_deform_input)[0].t()
            delta_xyz[b, pose_controlled[b], :] += pose_deform * pose_weights[b, pose_controlled[b], :]
            #print(f"Control_point {control_indices.numel()} gaussians (iteration) ...")


            if control_indices.numel() < 1200 and control_indices.numel() > 0:
              if  epoch < 200 and epoch > 10 and idx%100==0 and idx > 0:
                  if control_indices.numel() > 100:
                     print(f"Control_point {control_indices.numel()} gaussians (iteration) ...")

                  updated_delta_xyz, updated_delta_scales, updated_delta_rotation, updated_delta_opacity = \
                      self.update_attributes_based_on_control_points(
                          delta_xyz=delta_xyz[b],
                          delta_scales=delta_attributes[b, :, 0:3],
                          delta_rotation=delta_attributes[b, :, 3:7],
                          delta_opacity=delta_attributes[b, :, 7:8],
                          control_indices=control_indices,
                          sigma=1.0,  
                          k=5
                      )

                # 将更新后的delta_*重新赋值
                  delta_xyz = delta_xyz+updated_delta_xyz
                  delta_attributes[b, :, 0:3] = delta_attributes[b, :, 0:3] + updated_delta_scales
                  delta_attributes[b, :, 3:7] = delta_attributes[b, :, 3:7] + updated_delta_rotation
                  delta_attributes[b, :, 7:8] = delta_attributes[b, :, 7:8] + updated_delta_opacity


        xyz = xyz + delta_xyz * self.deform_scale

        delta_scales = delta_attributes[:, :, 0:3]
        scales = self.scales.unsqueeze(0).repeat(B, 1, 1) + delta_scales * self.attributes_scale
        scales = torch.exp(scales)

        delta_rotation = delta_attributes[:, :, 3:7]
        rotation = self.rotation.unsqueeze(0).repeat(B, 1, 1) + delta_rotation * self.attributes_scale
        rotation = torch.nn.functional.normalize(rotation, dim=2)

        delta_opacity = delta_attributes[:, :, 7:8]
        opacity = self.opacity.unsqueeze(0).repeat(B, 1, 1) + delta_opacity * self.attributes_scale
        opacity = torch.sigmoid(opacity)

        if 'pose' in data:
            R = so3_exponential_map(data['pose'][:, :3])
            T = data['pose'][:, None, 3:]
            S = data['scale'][:, :, None]
            xyz = torch.bmm(xyz * S, R.permute(0, 2, 1)) + T

            rotation_matrix = quaternion_to_matrix(rotation)
            rotation_matrix = rearrange(rotation_matrix, 'b n x y -> (b n) x y')
            R = rearrange(R.unsqueeze(1).repeat(1, rotation.shape[1], 1, 1), 'b n x y -> (b n) x y')
            rotation_matrix = rearrange(torch.bmm(R, rotation_matrix), '(b n) x y -> b n x y', b=B)
            rotation = matrix_to_quaternion(rotation_matrix)

            scales = scales * S

        data['exp_deform'] = exp_deform
        data['xyz'] = xyz
        data['color'] = color
        data['scales'] = scales
        data['rotation'] = rotation
        data['opacity'] = opacity
        data['expsum'] = scaled_sum
        return data
