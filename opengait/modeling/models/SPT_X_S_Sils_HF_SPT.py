import torch

import torch.nn as nn
import torch.nn.functional as F

from ..base_model import BaseModel
from ..modules import (SetBlockWrapper, HorizontalPoolingPyramid, PackSequenceWrapper,
                       SeparateFCs, SeparateBNNecks,conv3x3, conv1x1,
                       BasicBlock2D, BasicBlockP3D
                       )
from einops import rearrange
import joblib



class SPT_X_S_Sils_HF_SPT(BaseModel):
    def __init__(self, cfgs, training):
        super().__init__(cfgs, training)
        # self.y_sp_output = None

        # ==========================================================
        # 【关键点2】：在这里粘贴 run_extraction 函数
        # 把它作为类的一个方法（注意缩进，要和 forward 平级）
        # ==========================================================
    @staticmethod
    def run_extraction(model):
        """机理分析专用：执行推理并保存所有分支特征"""
        import pickle
        import os
        import numpy as np

        # 1. 初始化检查
        evaluator_cfg = model.cfgs['evaluator_cfg']
        rank = torch.distributed.get_rank()
        if torch.distributed.get_world_size() != evaluator_cfg['sampler']['batch_size']:
            raise ValueError("Batch size must equal GPUs")

        # 2. 执行推理 (OpenGait会自动收集 forward 里塞进去的所有新 key)
        with torch.no_grad():
            info_dict = model.inference(rank)

        # 3. 保存 (仅 Rank 0)
        if rank == 0:
            print(f"Extraction finished on Rank {rank}. Packing data...")

            # 收集 Meta 信息 (兼容不同版本命名)
            loader = model.test_loader
            ds = loader.dataset
            if hasattr(ds, 'label_list'): info_dict['labels'] = ds.label_list
            if hasattr(ds, 'types_list'): info_dict['types'] = ds.types_list
            if hasattr(ds, 'views_list'): info_dict['views'] = ds.views_list
            if hasattr(ds, 'seqs_list'):  info_dict['seqs'] = ds.seqs_list

            # 格式清洗 (Tensor -> Numpy)
            final_save_dict = {}
            for k, v in info_dict.items():
                if isinstance(v, torch.Tensor):
                    final_save_dict[k] = v.cpu().numpy()
                elif isinstance(v, list):
                    final_save_dict[k] = np.array(v)
                else:
                    final_save_dict[k] = v

            # 保存路径
            work_dir = model.cfgs['work_dir'] if 'work_dir' in model.cfgs else './output/embedding/'
            save_path = os.path.join(work_dir, "analysis_features_all_branches.pkl")

            print(f"Saving features to: {save_path} ...")
            try:
                with open(save_path, "wb") as f:
                    pickle.dump(final_save_dict, f)
                print("✅ Save success! File is ready for analysis.")
            except Exception as e:
                print(f"❌ Pickle failed, trying npz: {e}")
                np.savez(save_path.replace('.pkl', '.npz'), **final_save_dict)

            # 2. 修改保存部分
            # print(f"Saving features to: {save_path} ...")
            # try:
            #     # compress=3 可以压缩文件大小，缓解磁盘IO，同时通常比纯pickle省内存
            #     joblib.dump(final_save_dict, save_path, compress=3)
            #     print("✅ Save success (with joblib)!")
            # except Exception as e:
            #     print(f"❌ Save failed: {e}")
            return True
        return None
    def make_layer(self, block, planes, stride, blocks_num, mode='2d'):

        if max(stride) > 1 or self.inplanes != planes * block.expansion:
            if mode == '3d':
                downsample = nn.Sequential(
                    nn.Conv3d(self.inplanes, planes * block.expansion, kernel_size=[1, 1, 1], stride=stride,
                              padding=[0, 0, 0], bias=False), nn.BatchNorm3d(planes * block.expansion))
            elif mode == '2d':
                downsample = nn.Sequential(conv1x1(self.inplanes, planes * block.expansion, stride=stride),
                                           nn.BatchNorm2d(planes * block.expansion))
            elif mode == 'p3d':
                downsample = nn.Sequential(
                    nn.Conv3d(self.inplanes, planes * block.expansion, kernel_size=[1, 1, 1], stride=[1, *stride],
                              padding=[0, 0, 0], bias=False), nn.BatchNorm3d(planes * block.expansion))
            else:
                raise TypeError('xxx')
        else:
            downsample = lambda x: x

        layers = [block(self.inplanes, planes, stride=stride, downsample=downsample)]
        self.inplanes = planes * block.expansion
        s = [1, 1] if mode in ['2d', 'p3d'] else [1, 1, 1]
        for i in range(1, blocks_num):
            layers.append(
                block(self.inplanes, planes, stride=s)
            )
        return nn.Sequential(*layers)
    def build_network(self, model_cfg):
        # self.geHPP = GeMHPP()
        in_C, B, C = model_cfg['Backbone']['in_channels'], model_cfg['Backbone']['blocks'], model_cfg['Backbone']['C']

        self.inplanes = 32 * C

        self.sil_layer0 = SetBlockWrapper(nn.Sequential(
            conv3x3(2, self.inplanes, 1),
            nn.BatchNorm2d(self.inplanes),
            nn.ReLU(inplace=True)
        ))

        self.par_layer0 = SetBlockWrapper(nn.Sequential(
            conv3x3(1, self.inplanes, 1),
            nn.BatchNorm2d(self.inplanes),
            nn.ReLU(inplace=True)
        ))

        self.spt_layer0 = SetBlockWrapper(nn.Sequential(
            conv3x3(1, self.inplanes, 1),
            nn.BatchNorm2d(self.inplanes),
            nn.ReLU(inplace=True)
        ))

        self.sil_layer1 = SetBlockWrapper(
            self.make_layer(BasicBlock2D, 32 * C, stride=[1, 1], blocks_num=B[0], mode='2d'))
        self.par_layer1 = SetBlockWrapper(
            self.make_layer(BasicBlock2D, 32 * C, stride=[1, 1], blocks_num=B[0], mode='2d'))

        self.spt_layer1 = SetBlockWrapper(
            self.make_layer(BasicBlock2D, 32 * C, stride=[1, 1], blocks_num=B[0], mode='2d'))

        self.inplanes = 32 * C
        self.layer2_sils = self.make_layer(BasicBlockP3D, 64 * C, stride=[2, 2], blocks_num=B[1], mode='p3d')
        self.layer3_sils = self.make_layer(BasicBlockP3D, 128 * C, stride=[2, 2], blocks_num=B[2], mode='p3d')
        self.layer4_sils = self.make_layer(BasicBlockP3D, 256 * C, stride=[1, 1], blocks_num=B[3], mode='p3d')

        self.inplanes = 32 * C
        self.layer2_pars = self.make_layer(BasicBlockP3D, 64 * C, stride=[2, 2], blocks_num=B[1], mode='p3d')
        self.layer3_pars = self.make_layer(BasicBlockP3D, 128 * C, stride=[2, 2], blocks_num=B[2], mode='p3d')
        self.layer4_pars = self.make_layer(BasicBlockP3D, 256 * C, stride=[1, 1], blocks_num=B[3], mode='p3d')

        self.inplanes = 32 * C
        self.layer2_spt = self.make_layer(BasicBlockP3D, 64 * C, stride=[2, 2], blocks_num=B[1], mode='p3d')
        self.layer3_spt = self.make_layer(BasicBlockP3D, 128 * C, stride=[2, 2], blocks_num=B[2], mode='p3d')
        self.layer4_spt = self.make_layer(BasicBlockP3D, 256 * C, stride=[1, 1], blocks_num=B[3], mode='p3d')
        self.FCs_one = SeparateFCs(**model_cfg['SeparateFCs'])
        self.BNNecks_one = SeparateBNNecks(**model_cfg['SeparateBNNecks'])
        self.FCs_two = SeparateFCs(**model_cfg['SeparateFCs'])
        self.BNNecks_two = SeparateBNNecks(**model_cfg['SeparateBNNecks'])

        self.FCs_three = SeparateFCs(**model_cfg['SeparateFCs'])
        self.BNNecks_three = SeparateBNNecks(**model_cfg['SeparateBNNecks'])
        self.TP = PackSequenceWrapper(torch.max)
        self.HPP = HorizontalPoolingPyramid([16])
        # self.LPF=ConcatProjectionFusion(256)

        # Corrected line 102 in GaitZED.py
        # num_params = count_parameters(self.LPF)
        # print(f"\nConcat Fusion Parameters: {num_params:,}")





    def forward(self, inputs):
        ipts, labs, _, _, seqL = inputs
        structure_ = ipts[0]
        structure_ = structure_.transpose(1, 2).contiguous()
        structure=structure_[:,0:2]
        HF=structure_[:,2:3]
        spt= ipts[1]


        # 增加骨骼数据

        # structure = structure.unsqueeze(1)
        # HF = HF.unsqueeze(1)
        spt = spt.unsqueeze(1)
        del ipts
        # sketch = sketch.transpose(1, 2).contiguous()
        # print("))))))))))))) ",HF.size(), structure.size())

        # 卷积后的结果，

        #采用DeepGait_v2架构
        sils0 = self.sil_layer0(structure)
        sils1 = self.sil_layer1(sils0)

        out2_sils = self.layer2_sils(sils1)
        out3_sils = self.layer3_sils(out2_sils)
        out4_sils = self.layer4_sils(out3_sils)  # [n, c, s, h, w]

        pars0 = self.par_layer0(HF)
        pars1 = self.par_layer1(pars0)

        out2_pars = self.layer2_pars(pars1)
        out3_pars = self.layer3_pars(out2_pars)
        out4_pars = self.layer4_pars(out3_pars)  # [n, c, s, h, w]

        spt0 = self.spt_layer0(spt)
        spt1 = self.spt_layer1(spt0)

        out2_spt = self.layer2_spt(spt1)
        out3_spt = self.layer3_spt(out2_spt)
        out4_spt = self.layer4_spt(out3_spt)  # [n, c, s, h, w]





        #这里用全局的信息进行纠正
        # 这里计算两个尺度之间的注意力
        out4_sils = self.TP(out4_sils, seqL, dim=2, options={"dim": 2})[0]  # [n, c, h,w]
        out4_sils = self.HPP(out4_sils)  # [N,C,P]

        out4_pars = self.TP(out4_pars, seqL, dim=2, options={"dim": 2})[0]  # [n, c, h,w]
        out4_pars = self.HPP(out4_pars)  # [N,C,P]

        out4_spt = self.TP(out4_spt, seqL, dim=2, options={"dim": 2})[0]  # [n, c, h,w]
        out4_spt = self.HPP(out4_spt)  # [N,C,P]


        embed_one = self.FCs_one(out4_sils)
        _, logits_one = self.BNNecks_one(embed_one)  # [n, c+C, ps]

        embed_two = self.FCs_two(out4_pars)
        _, logits_two = self.BNNecks_two(embed_two)  # [n, c+C, ps]

        embed_three = self.FCs_three(out4_spt)
        _, logits_three = self.BNNecks_three(embed_three)  # [n, c+C, ps]


        embed_cat=torch.cat([embed_one,embed_two,embed_three],-1)
        logits_cat=torch.cat([logits_one,logits_two,logits_three],-1)

        # embed = embed_one

        n, _, s, h, w = spt.size()
        retval = {
            'training_feat': {
                'triplet': {'embeddings': embed_cat, 'labels': labs},
                'softmax': {'logits': logits_cat, 'labels': labs}
            },
            'visual_summary': {
                'image/pars': spt.reshape(n * s, 1, h, 64)
            },
            # 'inference_feat': {
            #     'embeddings': embed_cat
            # }
            'inference_feat': {
                # [兼容性]: 保持 'embeddings' 键不变，OpenGait 的标准 test.py 仍然可以跑出总 Rank-1
                'embeddings': embed_cat,

                # # [机理分析]: 新增三个键，用于提取脚本单独读取
                # # 对应 G (GPS/Silhouette)
                # 'gps_embed': embed_one,
                #
                # # 对应 P (Parsing)
                # 'parsing_embed': embed_two,
                #
                # # 对应 F (Fusion Branch only)
                # 'fused_branch_embed': embed_four
            }
        }
        return retval
class ConcatProjectionFusion(nn.Module):
    """
    简单的融合模块: 拼接特征后使用1x1卷积进行投影融合.
    旨在作为 LCL (简单场景) 的轻量级专家模块.
    """

    def __init__(self, in_channels: int):
        """
        Args:
            in_channels (int): 每个输入模态的特征通道数.
        """
        super().__init__()

        # 可选的独立映射层 (1x1 Conv + BN + ReLU)
        # 如果你认为输入特征已经足够好，可以考虑移除这两层以进一步简化
        self.map1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        self.map2 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

        # 核心：拼接后用 1x1 卷积融合 (2C -> C)
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, modality1_feat: torch.Tensor, modality2_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            modality1_feat: 第一个模态特征 ([B, C, H, W] or [B, C, S, H, W])
            modality2_feat: 第二个模态特征 ([B, C, H, W] or [B, C, S, H, W])

        Returns:
            torch.Tensor: 融合后的特征, 维度与输入模态之一相同.
        """
        # 1. 处理序列维度
        has_sequence = modality1_feat.dim() == 5
        if has_sequence:
            b, c, s, h, w = modality1_feat.shape
            # Reshape sequence into batch dimension
            m1_reshaped = rearrange(modality1_feat, 'b c s h w -> (b s) c h w')
            m2_reshaped = rearrange(modality2_feat, 'b c s h w -> (b s) c h w')
        else:
            # Keep original variable names if no sequence
            m1_reshaped = modality1_feat
            m2_reshaped = modality2_feat

        # 2. 应用可选的特征映射
        m1_p = self.map1(m1_reshaped)  # [B*S, C, H, W] or [B, C, H, W]
        m2_p = self.map2(m2_reshaped)  # [B*S, C, H, W] or [B, C, H, W]

        # 3. 拼接映射后的特征
        concat_features = torch.cat([m1_p, m2_p], dim=1)  # [B*S, 2C, H, W] or [B, 2C, H, W]

        # 4. 应用核心的1x1卷积融合
        fused_feat = self.fusion_conv(concat_features)  # [B*S, C, H, W] or [B, C, H, W]

        # 5. 如果是序列，则恢复维度
        if has_sequence:
            fused_output = rearrange(fused_feat, '(b s) c h w -> b c s h w', b=b)
        else:
            fused_output = fused_feat

        return fused_output
class AttentionFusion(nn.Module):
    def __init__(self, in_channels=64, squeeze_ratio=16):
        super(AttentionFusion, self).__init__()
        hidden_dim = int(in_channels / squeeze_ratio)
        self.conv = SetBlockWrapper(
            nn.Sequential(
                conv1x1(in_channels * 2, hidden_dim),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU(inplace=True),
                conv3x3(hidden_dim, hidden_dim),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU(inplace=True),
                conv1x1(hidden_dim, in_channels * 2),
            )
        )

    def forward(self, sil_feat, map_feat):
        '''
            sil_feat: [n, c, s, h, w]
            map_feat: [n, c, s, h, w]
        '''
        c = sil_feat.size(1)
        feats = torch.cat([sil_feat, map_feat], dim=1)
        score = self.conv(feats)  # [n, 2 * c, s, h, w]
        score = rearrange(score, 'n (d c) s h w -> n d c s h w', d=2)
        score = F.softmax(score, dim=1)
        retun = sil_feat * score[:, 0] + map_feat * score[:, 1]
        return retun
