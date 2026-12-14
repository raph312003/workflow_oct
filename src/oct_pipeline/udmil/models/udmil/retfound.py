import timm.models.vision_transformer
import torch
import torch.nn as nn
from functools import partial

class VisionTransformer(timm.models.vision_transformer.VisionTransformer):
    """ Vision Transformer with support for global average pooling
    """
    def __init__(self, global_pool=False, **kwargs):
        super(VisionTransformer, self).__init__(**kwargs)

        self.global_pool = global_pool
        if self.global_pool:
            norm_layer = kwargs['norm_layer']
            embed_dim = kwargs['embed_dim']
            self.fc_norm = norm_layer(embed_dim)

            del self.norm  # remove the original norm

    def forward_features(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)

        if self.global_pool:
            # x = x[:, 1:, :].mean(dim=1,keepdim=True)  # global pool without cls token
            x = x[:, 1:, :].mean(dim=1)  # global pool without cls token
            outcome = self.fc_norm(x)
            # renvoi # [4, 1, 1024] # problème
            # moyenne des 196 tokens

        else:
            x = self.norm(x)
            outcome = x[:, 0]
            # Récupère les 197 tokens 

        return outcome # shape [B, 1, 1024] if global_pool else [B, 197, 1024]


def RETFound_mae(**kwargs):
    model = VisionTransformer(
        patch_size=16, embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)

    model.head = nn.Identity()
    return model


def interpolate_pos_embed(state_dict, backbone):


    pos_embed = state_dict["pos_embed"]
    # # [1, 197, 1024]

    # Séparer le token CLS et les patches
    cls_token = pos_embed[:, :1, :]
    patch_tokens = pos_embed[:, 1:, :]

    embed_dim = patch_tokens.shape[-1]

    # Grille originale : 14 x 14
    patch_tokens = patch_tokens.reshape(
        1, 14, 14, embed_dim
    ).permute(0, 3, 1, 2)

    # [1, 196, 1024]
    #     |
    #     | reshape
    #     v
    # [1, 14, 14, 1024]
    #     |
    #     | permute
    #     v
    # [1, 1024, 14, 14]

    # Dimensions de la nouvelle grille
    # backbone.patch_embed.img_size
    # # (256, 160)

    # backbone.patch_embed.patch_size
    # # (16, 16)

    new_h = backbone.patch_embed.img_size[0] // backbone.patch_embed.patch_size[0]
    new_w = backbone.patch_embed.img_size[1] // backbone.patch_embed.patch_size[1]

    # new_h = 256 // 16  # 16
    # new_w = 160 // 16  # 10

    patch_tokens = torch.nn.functional.interpolate(
        patch_tokens,
        size=(new_h, new_w),
        mode="bicubic",
        align_corners=False
    )

    # Avant
    # [1, 1024, 14, 14]

    # # Après
    # [1, 1024, 16, 10]

    patch_tokens = patch_tokens.permute(0, 2, 3, 1)
    # [1, 16, 10, 1024]
    patch_tokens = patch_tokens.reshape(
        1, new_h * new_w, embed_dim
    )
    # [1, 160, 1024]

    state_dict["pos_embed"] = torch.cat(
        [cls_token, patch_tokens],
        dim=1
    )

     # [1, 161, 1024]

    return state_dict