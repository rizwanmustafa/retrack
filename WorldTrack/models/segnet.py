import torch
import torch.nn as nn
import numpy as np
import utils.geom
import utils.vox
import utils.basic

from models.encoder import Encoder_res101, Encoder_res50, Encoder_res18, Encoder_eff, Encoder_swin_t
from models.decoder import Decoder
from models.fusion import FUSION_MODES, CameraScorer, fuse_views, coverage_map
from models.query_decoder import SparseQueryDecoder, ImageCenterHead, ViewSampler


class Segnet(nn.Module):
    def __init__(self, Y, Z, X,
                 do_rgbcompress=True,
                 rand_flip=False,
                 latent_dim=256,
                 feat2d_dim=128,
                 num_classes=None,
                 num_cameras=None,
                 z_sign=1,
                 encoder_type='swin_t',
                 fusion='concat',
                 coverage_map=False,
                 fusion_hidden_dim=16,
                 sparse_queries=False,
                 num_queries=100,
                 query_layers=3,
                 query_heights=4,
                 device=None):
        """
        sparse_queries: R2. The dense BEV decoder (models/decoder.py) is replaced by sparse ground-anchored person
                        queries that also read the image features of every camera (models/query_decoder.py).
                        Everything before the decoder (encoder, lifting, camera fusion, BEV compressor) is unchanged.
        device: unused (kept for compatibility); the normalisation constants are buffers that follow the model.
        """
        super(Segnet, self).__init__()
        assert (encoder_type in ['res101', 'res50', 'effb0', 'effb4', 'res18', 'vgg11', 'swin_t'])
        assert fusion in FUSION_MODES
        self.sparse = sparse_queries
        self.query_heights = query_heights
        if sparse_queries:
            assert not rand_flip, 'R2 does not flip features'

        self.Y, self.Z, self.X = Y, Z, X
        self.do_rgbcompress = do_rgbcompress
        self.rand_flip = rand_flip
        self.latent_dim = latent_dim
        self.encoder_type = encoder_type
        self.z_sign = z_sign
        self.num_cameras = num_cameras
        self.fusion = fusion
        self.use_coverage = coverage_map

        self.register_buffer('mean', torch.as_tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.as_tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1), persistent=False)

        # Encoder
        self.feat2d_dim = feat2d_dim
        if encoder_type == 'res101':
            self.encoder = Encoder_res101(feat2d_dim)
        elif encoder_type == 'res50':
            self.encoder = Encoder_res50(feat2d_dim)
        elif encoder_type == 'effb0':
            self.encoder = Encoder_eff(feat2d_dim, version='b0')
        elif encoder_type == 'res18':
            self.encoder = Encoder_res18(feat2d_dim)
        elif encoder_type == 'swin_t':
            self.encoder = Encoder_swin_t(feat2d_dim)
        else:
            self.encoder = Encoder_eff(feat2d_dim, version='b4')

        # BEV compressor
        self.cam_compressor = None
        if self.fusion == 'concat' and self.num_cameras is not None:
            self.cam_compressor = nn.Sequential(
                nn.Conv3d(feat2d_dim * self.num_cameras, feat2d_dim, kernel_size=3, padding=1, stride=1),
                nn.InstanceNorm3d(feat2d_dim), nn.ReLU(),
                nn.Conv3d(feat2d_dim, feat2d_dim, kernel_size=1),
            )
        if self.fusion == 'weighted':
            self.cam_scorer = CameraScorer(feat2d_dim, fusion_hidden_dim, spatial_dims=3)

        self.bev_compressor = nn.Sequential(
            nn.Conv2d(self.feat2d_dim * self.Z + int(self.use_coverage), latent_dim, kernel_size=3, padding=1),
            nn.InstanceNorm2d(latent_dim), nn.ReLU(),
            nn.Conv2d(latent_dim, latent_dim, kernel_size=1),
        )

        self.temporal_bev = nn.Sequential(
            nn.Conv2d(latent_dim * 2, latent_dim, kernel_size=3, padding=1),
            nn.InstanceNorm2d(latent_dim), nn.ReLU(),
            nn.Conv2d(latent_dim, latent_dim, kernel_size=1),
        )

        # Decoder: dense BEV decoder (TrackTacular) or R2's sparse query decoder
        if self.sparse:
            self.query_decoder = SparseQueryDecoder(bev_dim=latent_dim, img_dim=feat2d_dim, num_queries=num_queries,
                                                    num_layers=query_layers, num_heights=query_heights)
            self.img_head = ImageCenterHead(feat2d_dim, n_classes=num_classes)
        else:
            self.decoder = Decoder(
                in_channels=latent_dim,
                n_classes=num_classes,
                feat2d=self.feat2d_dim,
            )

        # Weights
        self.center_weight = nn.Parameter(torch.tensor(0.0), requires_grad=True)
        self.offset_weight = nn.Parameter(torch.tensor(0.0), requires_grad=True)
        self.tracking_weight = nn.Parameter(torch.tensor(0.0), requires_grad=True)
        self.size_weight = nn.Parameter(torch.tensor(0.0), requires_grad=True)
        self.rot_weight = nn.Parameter(torch.tensor(0.0), requires_grad=True)

    def forward(self, rgb_cams, pix_T_cams, cams_T_global, vox_util, ref_T_global, prev_bev=None, cam_mask=None):
        """
        B = batch size, S = number of cameras, C = 3, H = img height, W = img width
        rgb_cams: (B,S,C,H,W)
        pix_T_cams: (B,S,4,4)
        cams_T_global: (B,S,4,4)
        vox_util: vox util object
        ref_T_global: (B,4,4)
        cam_mask: (B,S) 1 = camera working, 0 = camera switched off (its lifted features are zeroed); None = all
        rad_occ_mem0:
            - None when use_radar = False, use_lidar = False
            - (B, 1, Z, Y, X) when use_radar = True, use_metaradar = False
            - (B, 16, Z, Y, X) when use_radar = True, use_metaradar = True
            - (B, 1, Z, Y, X) when use_lidar = True
        """
        B, S, C, H, W = rgb_cams.shape
        assert (C == 3)
        # reshape tensors
        __p = lambda x: utils.basic.pack_seqdim(x, B)
        __u = lambda x: utils.basic.unpack_seqdim(x, B)
        rgb_cams_ = __p(rgb_cams)  # B*S,3,H,W
        pix_T_cams_ = __p(pix_T_cams)  # B*S,4,4
        cams_T_global_ = __p(cams_T_global)  # B*S,4,4

        global_T_cams_ = torch.inverse(cams_T_global_)  # B*S,4,4
        # fix: repeat_interleave matches pack_seqdim's b-major order (repeat() gave camera i the reference frame of
        # sample i % B, which differs between the samples of a batch by the training shift augmentation)
        ref_T_cams = torch.matmul(ref_T_global.repeat_interleave(S, dim=0), global_T_cams_)  # B*S,4,4
        cams_T_ref_ = torch.inverse(ref_T_cams)  # B*S,4,4

        # rgb encoder
        device = rgb_cams_.device
        rgb_cams_ = (rgb_cams_ - self.mean.to(device)) / self.std.to(device)
        if self.rand_flip:
            B0, _, _, _ = rgb_cams_.shape
            self.rgb_flip_index = np.random.choice([0, 1], B0).astype(bool)
            rgb_cams_[self.rgb_flip_index] = torch.flip(rgb_cams_[self.rgb_flip_index], [-1])
        feat_cams_ = self.encoder(rgb_cams_)  # B*S,128,H/4,W/4
        if self.rand_flip:
            feat_cams_[self.rgb_flip_index] = torch.flip(feat_cams_[self.rgb_flip_index], [-1])
        _, C, Hf, Wf = feat_cams_.shape

        sy = Hf / float(H)
        sx = Wf / float(W)

        Y, Z, X = self.Y, self.Z, self.X
        featpix_T_cams_ = utils.geom.scale_intrinsics(pix_T_cams_, sx, sy)

        # unproject image feature to 3d grid
        featpix_T_ref_ = utils.basic.matmul2(featpix_T_cams_, cams_T_ref_)  # B*S,4,4
        feat_mems_, valid_mems_ = vox_util.unproject_image_to_mem(
            feat_cams_,  # B*S,128,H/4,W/4
            featpix_T_ref_,  # featpix_T_ref  B*S,4,4
            cams_T_ref_, Y, Z, X,
            xyz_refA=None, z_sign=self.z_sign, return_valid=True)
        feat_mems = __u(feat_mems_)  # B, S, C, Y, Z, X
        valid_mems = __u(valid_mems_)  # B, S, 1, Y, Z, X

        # rgb_cams_raw = rgb_cams_ * self.std.to(device) + self.mean.to(device)
        # rgb_mem_ = vox_util.unproject_image_to_mem(
        #     rgb_cams_raw,  # B*S,128,H/4,W/4
        #     utils.basic.matmul2(pix_T_cams_, cams_T_ref_),  # featpix_T_ref  B*S,4,4
        #     cams_T_ref_, Y, Z, X, z_sign=self.z_sign,
        #     xyz_refA=None)
        # rgb_mems = __u(rgb_mem_)  # B, S, C, Y, Z, X
        # mask_mems = (torch.abs(rgb_mems) > 0).float()
        # rgb_mem = utils.basic.reduce_masked_mean(rgb_mems, mask_mems, dim=1)
        # import matplotlib.pyplot as plt
        # plt.imshow(rgb_mem[0, :, :, 0].permute(1, 2, 0).cpu())
        # plt.show()

        # fuse_views zeroes the features of switched-off cameras (cam_mask) before fusing
        feat_mem, mask_mems = fuse_views(feat_mems, valid_mems, cam_mask, self.fusion,
                                         cam_compressor=self.cam_compressor,
                                         scorer=getattr(self, 'cam_scorer', None))  # B, C, Y, Z, X
        coverage = coverage_map(mask_mems, height_dim=3) if self.use_coverage else None  # B, 1, Y, X

        if self.rand_flip:
            self.bev_flip1_index = np.random.choice([0, 1], B).astype(bool)
            self.bev_flip2_index = np.random.choice([0, 1], B).astype(bool)
            feat_mem[self.bev_flip1_index] = torch.flip(feat_mem[self.bev_flip1_index], [-1])
            feat_mem[self.bev_flip2_index] = torch.flip(feat_mem[self.bev_flip2_index], [-3])
            if coverage is not None:
                coverage[self.bev_flip1_index] = torch.flip(coverage[self.bev_flip1_index], [-1])
                coverage[self.bev_flip2_index] = torch.flip(coverage[self.bev_flip2_index], [-2])

        # bev compressing
        feat_bev_ = feat_mem.permute(0, 1, 3, 2, 4).reshape(B, self.feat2d_dim * Z, Y, X)
        if coverage is not None:
            feat_bev_ = torch.cat([feat_bev_, coverage.to(feat_bev_.dtype)], dim=1)
        feat_bev = self.bev_compressor(feat_bev_)

        if prev_bev is None:
            prev_bev = feat_bev
        feat_bev = torch.cat([feat_bev, prev_bev], dim=1)
        feat_bev = self.temporal_bev(feat_bev)

        # bev decoder
        if self.sparse:
            view_sampler = ViewSampler(feat_cams_, featpix_T_ref_, cams_T_ref_, cam_mask, vox_util, (Y, Z, X),
                                       self.z_sign, B, S, self.query_heights)
            out_dict = self.query_decoder(feat_bev, view_sampler)
            out_dict.update({'bev_raw': feat_bev, 'bev_feat': feat_bev, 'img_raw_feat': feat_cams_,
                             'img_center': self.img_head(feat_cams_)})
        else:
            out_dict = self.decoder(feat_bev, feat_cams_)
        if coverage is not None:
            out_dict['coverage'] = coverage

        return out_dict
