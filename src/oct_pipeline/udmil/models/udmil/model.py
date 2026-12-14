
from torchvision import models
import torch.nn as nn
from torch.nn import functional as F
import torch
from torchvision.models.resnet import Bottleneck, BasicBlock



class ResNet18Features(models.ResNet):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # Désactiver la couche renvoie en sortie le tensor quelle recoit
        self.fc = nn.Identity()
        self.avgpool = nn.Identity()

    def forward(self, x):

        # self.fc = nn.Identity()
        # self.avgpool = nn.Identity()

        # Initilaisation of the ResNet50 model
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # Différents blocs de convolution de ResNet50
        # Avec différents bottlenecks

        layer1 = self.layer1(x)
        layer2 = self.layer2(layer1)
        layer3 = self.layer3(layer2)
        layer4 = self.layer4(layer3)

        # Ne pas inclure la tête de classification (fc) et le pooling global
        # car nous voulons récupérer les features spatiales
        # x = self.avgpool(x)
        # x = torch.flatten(x, 1)
        # x = self.fc(x)

        return {
            "layer1": layer1,
            "layer2": layer2,
            "layer3": layer3,
            "layer4": layer4
        }


def RESnet18(**kwargs):

    original_model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    # Récupérer la première convolution
    # old_conv = model.conv1

    # Créer une convolution à un seul canal
    # new_conv = nn.Conv2d(
    #     in_channels=1,
    #     out_channels=old_conv.out_channels,
    #     kernel_size=old_conv.kernel_size,
    #     stride=old_conv.stride,
    #     padding=old_conv.padding,
    #     bias=False
    # )

    # Initialiser avec les poids pré-entraînés
    # with torch.no_grad():
    #     new_conv.weight.copy_(
    #         old_conv.weight.mean(dim=1, keepdim=True)
    #     )

    # model.conv1 = new_conv

    # Supprimer la tête de classification  ImageNet
    # model.fc = nn.Identity()
    # model.avgpool = nn.Identity()

    # Indiquer le nombre de botlenecks dans chaque bloc de ResNet50
    # model = ResNet18Features(
    #     block=Bottleneck,
    #     layers=[2, 2, 2, 2]
    # )

    model = ResNet18Features(
        block=BasicBlock,
        layers=[2, 2, 2, 2]
    )

    weights = original_model.state_dict()

    # Supprimer les poids de la tête de classification
    weights.pop("fc.weight")
    weights.pop("fc.bias")

    # Garder les couches jusqu'à layer4
    model.load_state_dict(
        weights,
        strict=True
    )

    return model


class InstanceClassifier(nn.Module):

    def __init__(
        self, 
        backbone, 
        output_backbone_feature=1024, 
        feature_dim=512, 
        arch="resnet"
    ):
        super().__init__()

        self.arch = arch
        self.backbone = backbone

        # Réduire la dim de sortie
        # self.projection = nn.Sequential(
        #     nn.Linear(output_backbone_feature, feature_dim),
        #     nn.GELU(),
        #     nn.Dropout(0.2)
        # )
        
        self.classifier = nn.Linear(
            output_backbone_feature,
            # feature_dim,
            1
        )
        # return probability

    def forward_features_bis(self, images):

        if self.arch == "resnet":
            features = self.backbone(images)
            features = features["layer4"]

            features = F.adaptive_avg_pool2d(
                features, (1, 1)
            ).flatten(1)

        if self.arch == "retfound":
            features = self.backbone.forward_features(images)
        # tokens shape = [B, 197, 1024] 
        #     patch_size = self.backbone.patch_embed.patch_size

        #     if isinstance(patch_size, tuple):
        #         patch_h, patch_w = patch_size
        #     else :
        #         patch_h = patch_w = patch_size

        #     tokens_h = images.shape[2] // patch_h
        #     tokens_w = images.shape[3] // patch_w

        #     B = tokens.shape[0]
        #     cls = tokens[:, 0, :] 
        #     features = tokens[:, 1:, :]  # [B, 196, 1024]
        #     features = features.transpose(1, 2).reshape(B, 1024, tokens_h, tokens_w)
        #     # [B, 1024, 14, 14]

        # features = F.adaptive_avg_pool2d(
        #     features, (1, 1)
        # ).flatten(1)
        # features = self.fc_norm(features)

        # features = torch.flatten(features, 1)

        # print("features.shape", features.shape)

        return features # features

    def forward(self, images, return_features=False):

        features = self.forward_features_bis(images)

        # projection_features = self.projection(features)

        logits = self.classifier(features)

        if return_features:
            return logits, features

        return logits



import torch
import torch.nn as nn

from torch.nn.utils.rnn import (
    pad_sequence,
    pack_padded_sequence,
)


class RNN_classifier(nn.Module):

    def __init__(
        self,
        feature_dim=1024,
        hidden_dim=256,
        fc_hidden_dim=128,
        num_classes=2,
        dropout=0.5,
    ):
        super().__init__()

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )

        # Dropout after LSTM
        self.dropout_lstm = nn.Dropout(dropout)

        # First FC layer
        self.fc1 = nn.Linear(
            hidden_dim,
            fc_hidden_dim
        )

        self.relu = nn.ReLU()

        # Dropout after first FC
        self.dropout_fc = nn.Dropout(dropout)

        # Final FC layer
        self.fc2 = nn.Linear(
            fc_hidden_dim,
            num_classes
        )

    def update_instance(self, instance_features, hidden_state=None):
        """
        Process one or several consecutive B-scans.

        instance_features: [B, 1, feature_dim]
        hidden_state: (hidden, cell)
        """

        output, hidden_state = self.lstm(
            instance_features,
            hidden_state
        )

        return output, hidden_state

    def forward(
        self,
        instance_features,
        bag_ids,
        scan_indices,
        num_bags=None,
    ):
        """
        instance_features: [N, feature_dim]
        bag_ids:           [N]
        scan_indices:      [N]
        """

        if num_bags is None:
            num_bags = int(bag_ids.max().item()) + 1

        # --------------------------------
        # 1. Reconstruct each OCT volume
        # --------------------------------

        sequences = []

        for bag_idx in range(num_bags):

            # Select B-scans belonging to this volume
            mask = bag_ids == bag_idx

            volume_features = instance_features[mask]
            volume_indices = scan_indices[mask]

            # Sort B-scans according to their scan index
            sorted_indices = torch.argsort(volume_indices)

            volume_features = volume_features[sorted_indices]
            # print("volume_features.shape", volume_features.shape)

            sequences.append(volume_features)

        # --------------------------------
        # 2. Handle variable sequence length
        # --------------------------------

        lengths = torch.tensor(
            [len(seq) for seq in sequences],
            dtype=torch.long
        )
        # Savoir la véritable longueur de chaque séquence

        padded_sequences = pad_sequence(
            sequences,
            batch_first=True,
        )
        # Faire en sorte que tous les séquences (volumes) aient la même longueur
        # Shape: [num_bags, max_scans, feature_dim]

        # print("sequences.shape:", sequences)
        # print("lengths:", lengths)
        # print("lengths min:", lengths.min())
        # print("lengths max:", lengths.max())

        packed_sequences = pack_padded_sequence(
            padded_sequences,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        # --------------------------------
        # 3. LSTM
        # --------------------------------

        _, (hidden, cell) = self.lstm(
            packed_sequences
        )
        # hidden -> représentation de l'information mémorisé
        # ct -> mémoire interne qui permet de mémoriser les infos

        # Last hidden state
        # Shape: [num_bags, hidden_dim]
        # Récupérer le dernier état caché B1->B2->B3->B4->B5 B5
        bag_features = hidden[-1]
        # bag_features shape volume

        bag_features = self.dropout_lstm(bag_features)

        # --------------------------------
        # 4. Fully connected layers
        # --------------------------------

        x = self.fc1(bag_features)
        x = self.relu(x)

        x = self.dropout_fc(x)

        logits = self.fc2(x)

        return logits

    def predict_proba(
        self,
        instance_features,
        bag_ids,
        scan_indices,
        num_bags=None,
    ):

        logits = self.forward(
            instance_features,
            bag_ids,
            scan_indices,
            num_bags,
        )

        return torch.softmax(logits, dim=1)

class OCT_RNN_Model(nn.Module):

    def __init__(
        self, 
        udmil, 
        rnn, 
        state,
        target_layer,
        target_class
    ):
        super().__init__()

        self.udmil = udmil
        self.rnn = rnn
        self.state = state
        self.target_layer = target_layer
        # self.target_class = target_class

    def rwcam_bag(self, target_class=None, mode="layer4"):

        # ----------------------------------
        # 1. Relevance depuis la sortie RNN
        # ----------------------------------

        R_features, z = self.rnn.rwcam_bag(
            target_class=target_class,
            alpha=1,
        )

        # R_features : [num_bags, max_scans, feature_dim]

        # ----------------------------------
        # 2. Remettre les instances dans
        #    leur ordre initial
        # ----------------------------------

        R_instances = torch.zeros_like(
            self.rnn.last_input_features
        )

        for bag_idx, positions in enumerate(
            self.rnn.last_sorted_positions
        ):

            seq_len = len(positions)

            R_instances[positions] = R_features[
                bag_idx, :seq_len
            ]

        # R_instances : [N, feature_dim]

        # R = R_instances
        R = R_instances

        # Projection head : 256 -> 512
        # R = self.udmil.projection.relprop(R, 1)

        # ----------------------------------
        # 4. Propagation dans pooling
        # ----------------------------------

        R = R.reshape_as(
            self.udmil.backbone.avgpool.Y
        )

        R4 = self.udmil.backbone.avgpool.relprop(
            R,
            1,
        )

        # ----------------------------------
        # 5. RWCAM layer4
        # ----------------------------------

        if mode == "layer4":

            r_weight4 = R4.mean(
                dim=(2, 3),
                keepdim=True,
            )

            r_cam4 = (
                self.udmil.last_layer4 * r_weight4
            ).sum(dim=1, keepdim=True)

            return r_cam4, z

        # ----------------------------------
        # 6. Propagation layer3
        # ----------------------------------

        R3 = self.udmil.backbone.layer4.relprop(R4, 1)

        if mode == "layer3":

            r_weight3 = R3.mean(
                dim=(2, 3),
                keepdim=True,
            )

            r_cam3 = (
                self.udmil.last_layer3 * r_weight3
            ).sum(dim=1, keepdim=True)

            return r_cam3, z

        # ----------------------------------
        # 7. Propagation layer2
        # ----------------------------------

        R2 = self.udmil.backbone.layer3.relprop(R3, 1)

        if mode == "layer2":

            r_weight2 = R2.mean(
                dim=(2, 3),
                keepdim=True,
            )

            r_cam2 = (
                self.udmil.last_layer2 * r_weight2
            ).sum(dim=1, keepdim=True)

            return r_cam2, z

        raise ValueError(
            "mode doit être layer2, layer3 ou layer4"
        )

    def forward(
        self,
        images,
        bag_ids,
        scan_indices,
        num_bags=None,
        
    ):

        # CNN feature extraction
        # [N, 3, 224, 224] -> [N, feature_dim]
        # with torch.no_grad():

        # _, instance_features = self.udmil(
        #     images,
        #     return_features=True
        # ) 

        # logit instance
        
        if self.state == "eval":
            with torch.enable_grad():
                # =====================================
                # 1. CNN : extraction des features
                # =====================================
                instance_logits, instance_features = self.udmil(
                    images,
                    return_features=True
                )

                print("Features:", instance_features.requires_grad)
                print("Features grad_fn:", instance_features.grad_fn)

                # =====================================
                # 2. RNN : classification bag-level
                # =====================================
                bags_logits = self.rnn(
                    instance_features=instance_features,
                    bag_ids=bag_ids,
                    scan_indices=scan_indices,
                    num_bags=num_bags,
                )

                predictions = torch.argmax(bags_logits, dim=1)

                # =====================================
                # 3. CAM bag-level : RNN -> CNN
                # =====================================
                rcam_bag, _ = self.rwcam_bag(
                    target_class=predictions,
                    mode=self.target_layer,
                )

                # =====================================
                # 4. Nouveau forward CNN
                # =====================================
                instance_logits, _ = self.udmil(
                    images,
                    return_features=True
                )

                # =====================================
                # 5. CAM instance-level
                # =====================================
                instance_probabilities = torch.sigmoid(instance_logits)

                instance_predictions = (
                    instance_probabilities >= 0.5
                ).int()

                rcam_instance, _ = self.udmil.rwcam_instance(
                    images=images,
                    target_class=instance_predictions.cpu(),
                    mode=self.target_layer
                )
    
        if self.state == "train":
            with torch.no_grad():
                instance_logits, instance_features = self.udmil(
                    images,
                    return_features=True
                ) 

            bags_logits = self.rnn(
                instance_features=instance_features,
                bag_ids=bag_ids,
                scan_indices=scan_indices,
                num_bags=num_bags,
            )

        if self.state == "eval1":
            # with torch.no_grad():
            instance_logits, instance_features = self.udmil(
                images,
                return_features=True
            ) 

                # instance_probabilities = torch.sigmoid(instance_logits)
                
                # instance_predictions = (
                #     instance_probabilities >= 0.5
                # ).int()

            bags_logits = self.rnn(
                instance_features=instance_features,
                bag_ids=bag_ids,
                scan_indices=scan_indices,
                num_bags=num_bags,
            )

        if self.state == "eval":
            return rcam_instance, rcam_bag, instance_logits, bags_logits
        if self.state == "eval1":
            return instance_logits, bags_logits
        if self.state == "train":
            return bags_logits



class GradCAMWrapper(nn.Module):

    def __init__(self, model):
        super().__init__()
        self.model = model

        self.bag_ids = None
        self.scan_indices = None
        self.num_bags = None

    def forward(self, images):

        return self.model(
            images=images,
            bag_ids=self.bag_ids,
            scan_indices=self.scan_indices,
            num_bags=self.num_bags
        )

class UDMILGradCAMWrapper(nn.Module):

    def __init__(self, udmil):
        super().__init__()
        self.udmil = udmil

    def forward(self, images):

        # Forward UD-MIL
        logits = self.udmil(
            images,
            return_features=False
        )

        # Retourner les logits instance-level
        return logits

class UDMILRNNGradCAMWrapper(nn.Module):
    def __init__(self, combine_model, name_arch):
        super().__init__()
        self.combine_model = combine_model
        self.name_arch = name_arch

        self.bag_ids = None
        self.scan_indices = None
        self.num_bags = None
    
    def forward(self, images):
        if self.name_arch== "resnet":
        
            _,_,instance_logits, bags_logits = self.combine_model(
                images=images,
                bag_ids=self.bag_ids,
                scan_indices=self.scan_indices,
                num_bags=self.num_bags
            )

        elif self.name_arch== "retfound":
            instance_logits, bags_logits = self.combine_model(
                images=images,
                bag_ids=self.bag_ids,
                scan_indices=self.scan_indices,
                num_bags=self.num_bags
            )
        else :
            raise NotImplementedError(
                f"Architecture non supportée : {self.name_arch}"
            )

        return bags_logits
