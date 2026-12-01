import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SiglipModel, SiglipVisionModel, SiglipConfig
from transformers.activations import ACT2FN
from transformers.models.siglip.modeling_siglip import lecun_normal_
from logzero import logger

from networks.dinov2 import DINOLoss, iBOTPatchLoss, KoLeoLoss, DINOHead
from networks.siglip.utils import siglip_loss_global


class CLOCHead(nn.Module):
    def __init__(self, hidden_size, intermediate_size, num_attention_heads):
        super().__init__()

        self.probe = nn.Parameter(torch.randn(1, 1, hidden_size))
        self.attention = torch.nn.MultiheadAttention(hidden_size, num_attention_heads, batch_first=True)
        self.layernorm = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, intermediate_size),
            ACT2FN['gelu_pytorch_tanh'],
            nn.Linear(intermediate_size, hidden_size),
        )

        # init
        nn.init.xavier_uniform_(self.probe.data)
        nn.init.xavier_uniform_(self.attention.in_proj_weight.data)
        nn.init.zeros_(self.attention.in_proj_bias.data)
        self.layernorm.bias.data.zero_()
        self.layernorm.weight.data.fill_(1.0)
        lecun_normal_(self.mlp[0].weight)
        nn.init.zeros_(self.mlp[0].bias)
        lecun_normal_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, hidden_state):
        batch_size = hidden_state.shape[0]
        probe = self.probe.repeat(batch_size, 1, 1)
        hidden_state = self.attention(probe, hidden_state, hidden_state, need_weights=False)[0]
        residual = hidden_state
        hidden_state = self.layernorm(hidden_state)
        hidden_state = residual + self.mlp(hidden_state)
        return hidden_state[:, 0]  # (B, D)


class SiglipEncoder(nn.Module):
    def __init__(self, options):
        super().__init__()

        self.opt = options
        pretrained_model = self.opt['pretrained_model']

        config = SiglipConfig.from_pretrained(pretrained_model)
        if self.opt['from_scratch']:
            self.encoder = SiglipModel(config)
            # https://github.com/mlfoundations/open_clip/blob/8480ac990f0eda35fa21a0757188acebb11a36e6/src/open_clip_train/main.py#L222
            self.encoder.logit_scale = nn.Parameter(torch.ones([1]) * math.log(10))
            self.encoder.logit_bias = nn.Parameter(torch.ones([1]) * -10)
        else:
            logger.info(f"Loading model from {pretrained_model}")
            self.encoder = SiglipModel.from_pretrained(pretrained_model)

        self.image_size = self.encoder.vision_model.config.image_size
        self.hidden_size = self.encoder.vision_model.config.hidden_size
        self.patch_size = self.encoder.vision_model.config.patch_size

        if self.opt['train_dinov2']:
            teacher_backbone = SiglipVisionModel(config.vision_config).vision_model
            teacher_backbone.load_state_dict(self.encoder.vision_model.state_dict())

            head_n_prototypes = 32768  # follow TIPS
            make_head = partial(
                DINOHead,
                in_dim=self.hidden_size,
                out_dim=head_n_prototypes,
                hidden_dim=2048,
                bottleneck_dim=256,
                nlayers=3,
            )
            self.dino_head = make_head()
            teacher_dino_head = make_head()
            teacher_dino_head.load_state_dict(self.dino_head.state_dict())

            self.teacher = {
                'backbone': teacher_backbone,
                'dino_head': teacher_dino_head,
            }
            self.teacher_temp = None

            self.dino_loss = DINOLoss(head_n_prototypes)

            self.do_ibot = self.opt['train_ibot']
            if self.do_ibot:
                self.mask_token = nn.Parameter(torch.zeros(1, self.hidden_size))
                self.ibot_patch_loss = iBOTPatchLoss(head_n_prototypes)
                self.ibot_head = make_head()
                teacher_ibot_head = make_head()
                teacher_ibot_head.load_state_dict(self.ibot_head.state_dict())
                self.teacher['ibot_head'] = teacher_ibot_head

            self.do_koleo = self.opt['train_koleo']
            if self.do_koleo:
                self.koleo_loss = KoLeoLoss()

            self.teacher = nn.ModuleDict(self.teacher)
            for p in self.teacher.parameters():
                p.requires_grad = False
            self.teacher.eval()

        if self.opt.get('train_cloc', False):
            self.cloc_head = CLOCHead(
                hidden_size=self.hidden_size,
                intermediate_size=self.encoder.vision_model.config.intermediate_size,
                num_attention_heads=self.encoder.vision_model.config.num_attention_heads,
            )

    def _get_corner_pe_tokens(self, coords: torch.Tensor, num_patches_w: int, round_method: str) -> torch.Tensor:
        x_coords = coords[:, 0]
        y_coords = coords[:, 1]
        if round_method == 'floor':
            patch_x = (x_coords // self.patch_size).long()
            patch_y = (y_coords // self.patch_size).long()
        elif round_method == 'ceil':
            patch_x = torch.ceil(x_coords / self.patch_size).long() - 1
            patch_y = torch.ceil(y_coords / self.patch_size).long() - 1
        else:
            raise ValueError(f"round_method must be 'floor' or 'ceil', but got {round_method}")
        patch_x = torch.clamp(patch_x, 0, num_patches_w - 1)
        patch_y = torch.clamp(patch_y, 0, num_patches_w - 1)
        patch_indices = patch_y * num_patches_w + patch_x
        return self.encoder.vision_model.embeddings.position_embedding(patch_indices).unsqueeze(1)  # (M, 1, D)

    def forward_cloc(self, patch_feat, class_embeds, bbox):
        # Clamp to 4.6052 = ln(100), as in the original CLIP/SigLIP paper.
        with torch.no_grad():
            self.encoder.logit_scale.clamp_(0, math.log(100))

        valid_bboxes = []
        batch_indices = []
        for batch_idx, bb in enumerate(bbox):
            if bb is not None and bb.shape[0] > 0:
                valid_bboxes.append(bb)
                batch_indices.append(
                    torch.full((bb.shape[0],), batch_idx, dtype=torch.long, device=patch_feat.device)
                )

        if not valid_bboxes:
            # Keep CLOC parameters & position_embedding in the autograd graph with matching dtype
            # and requires_grad=True so both forward all_gather and backward reduce_scatter stay synced.
            dummy_out = self.cloc_head(patch_feat[:1, :1])
            dummy_loss = (
                dummy_out.sum()
                + self.encoder.vision_model.embeddings.position_embedding.weight[0].sum()
            ) * 0.0
            v_embed = (dummy_out / dummy_out.norm(p=2, dim=-1, keepdim=True))[:0]
            t_embed = class_embeds.to(dtype=v_embed.dtype)
        else:
            dummy_loss = 0.0
            num_patches_w = int(math.sqrt(patch_feat.shape[1]))
            all_bboxes = torch.cat(valid_bboxes, dim=0)  # (M, 4)
            batch_idx = torch.cat(batch_indices, dim=0)  # (M,)

            top_left = self._get_corner_pe_tokens(all_bboxes[:, :2], num_patches_w, round_method='floor')
            bottom_right = self._get_corner_pe_tokens(all_bboxes[:, 2:], num_patches_w, round_method='ceil')
            v_feat = torch.cat([top_left, bottom_right, patch_feat[batch_idx]], dim=1)  # (M, N+2, D)

            v_embed = self.cloc_head(v_feat)  # (M, D)
            v_embed = v_embed / v_embed.norm(p=2, dim=-1, keepdim=True)
            t_embed = class_embeds / class_embeds.norm(p=2, dim=-1, keepdim=True)

        loss = siglip_loss_global(
            t_embed, v_embed, self.encoder.logit_scale, self.encoder.logit_bias, varlen=True
        )

        return loss + dummy_loss

    def forward_vision_with_hidden_states(self, pixel_values: torch.Tensor, interpolate_pos_encoding: bool = False):
        """Run the vision tower and return (pooler_output, all_hidden_states) across transformers versions."""
        vision_model = self.encoder.vision_model
        hidden_states = vision_model.embeddings(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding)
        all_hidden_states = (hidden_states,)
        for encoder_layer in vision_model.encoder.layers:
            layer_out = encoder_layer(hidden_states, attention_mask=None)
            hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out
            all_hidden_states = all_hidden_states + (hidden_states,)
        last_hidden_state = vision_model.post_layernorm(hidden_states)
        pooler_output = vision_model.head(last_hidden_state) if getattr(vision_model, "use_head", True) else None
        return pooler_output, all_hidden_states

    def encode_image_dense(self, images: torch.Tensor):
        interpolate = images.shape[2] != self.image_size or images.shape[3] != self.image_size
        _, features = self.forward_vision_with_hidden_states(images, interpolate_pos_encoding=interpolate)
        return features  # (L+1) x (B, N, D)

    def encode_text(self, text, normalize: bool = False):
        x = self.encoder.get_text_features(text)
        return F.normalize(x, dim=-1) if normalize else x

    def _prepare_tokens_with_masks(self, x: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        embeddings = self.encoder.vision_model.embeddings
        x = embeddings.patch_embedding(x).flatten(2).transpose(1, 2)
        x = torch.where(masks.unsqueeze(-1), self.mask_token.to(x.dtype).unsqueeze(0), x)
        if h == self.image_size and w == self.image_size:
            x = x + embeddings.position_embedding(embeddings.position_ids)
        else:
            x = x + embeddings.interpolate_pos_encoding(x, h, w)
        return x

    def forward_dinov2(
        self,
        global_crops,
        local_crops,
        student_global_cls_tokens,
        masks,
        mask_indices_list,
        masks_weight,
        **kwargs,
    ):
        n_local_crops = local_crops.shape[0] // global_crops.shape[0]
        n_masked_patches = mask_indices_list.shape[0]

        @torch.no_grad()
        def get_teacher_output():
            teacher_out = self.teacher.backbone(global_crops)
            teacher_cls_tokens = teacher_out.pooler_output
            teacher_cls_tokens_after_head = self.teacher.dino_head(teacher_cls_tokens)

            teacher_dino_softmaxed_centered_list = self.dino_loss.softmax_center_teacher(
                teacher_cls_tokens_after_head, teacher_temp=self.teacher_temp
            ).view(1, -1, *teacher_cls_tokens_after_head.shape[1:])
            self.dino_loss.update_center(teacher_cls_tokens_after_head)

            if self.do_ibot:
                masked_teacher_tokens = torch.index_select(
                    teacher_out.last_hidden_state.flatten(0, 1), dim=0, index=mask_indices_list
                )
                teacher_ibot_3d = self.teacher.ibot_head(masked_teacher_tokens).unsqueeze(0)
                masked_teacher_ibot_softmaxed_centered = self.ibot_patch_loss.softmax_center_teacher(
                    teacher_ibot_3d, teacher_temp=self.teacher_temp
                ).squeeze(0)
                self.ibot_patch_loss.update_center(teacher_ibot_3d)
            else:
                masked_teacher_ibot_softmaxed_centered = None

            return teacher_dino_softmaxed_centered_list, masked_teacher_ibot_softmaxed_centered

        teacher_dino_softmaxed_centered_list, masked_teacher_ibot_softmaxed_centered = get_teacher_output()

        # Student local crops CLS tokens
        student_local_cls_tokens = self.encoder.vision_model(local_crops, interpolate_pos_encoding=True)["pooler_output"]
        student_local_cls_tokens_after_head = self.dino_head(student_local_cls_tokens)
        dino_local_crops_loss = self.dino_loss(
            student_output_list=student_local_cls_tokens_after_head.chunk(n_local_crops),
            teacher_out_softmaxed_centered_list=teacher_dino_softmaxed_centered_list,
        ) / n_local_crops

        koleo_loss = self.koleo_loss(student_global_cls_tokens) if self.do_koleo else 0

        # Student global crops masked patch tokens (iBOT)
        if self.do_ibot:
            student_global_input = self._prepare_tokens_with_masks(global_crops, masks)
            ibot_student_patch_tokens = self.encoder.vision_model.encoder(student_global_input).last_hidden_state
            masked_student_tokens = torch.index_select(
                ibot_student_patch_tokens.flatten(0, 1), dim=0, index=mask_indices_list
            )
            student_global_masked_patch_tokens_after_head = self.ibot_head(masked_student_tokens)
            ibot_patch_loss = self.ibot_patch_loss.forward_masked(
                student_global_masked_patch_tokens_after_head,
                masked_teacher_ibot_softmaxed_centered,
                student_masks_flat=masks,
                n_masked_patches=n_masked_patches,
                masks_weight=masks_weight,
            )
        else:
            ibot_patch_loss = 0

        return dino_local_crops_loss, ibot_patch_loss, koleo_loss

    def update_teacher(self, m):
        student_param_list = []
        teacher_param_list = []
        with torch.no_grad():
            student_param_list += self.encoder.vision_model.parameters()
            student_param_list += self.dino_head.parameters()
            teacher_param_list += self.teacher.backbone.parameters()
            teacher_param_list += self.teacher.dino_head.parameters()
            if self.do_ibot:
                student_param_list += self.ibot_head.parameters()
                teacher_param_list += self.teacher.ibot_head.parameters()
            torch._foreach_mul_(teacher_param_list, m)
            torch._foreach_add_(teacher_param_list, student_param_list, alpha=1 - m)
