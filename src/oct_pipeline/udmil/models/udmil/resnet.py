import torch.nn as nn
import torch.utils.model_zoo as model_zoo
from torch.nn import functional as F
import torch
from torchvision.models.resnet import Bottleneck, BasicBlock

from src.oct_pipeline.layers import *
import torch
from torchvision import models
from torch.nn.utils.rnn import (
    pad_sequence,
    pack_padded_sequence,
)

# device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.clone = Clone()

        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

        self.relu1 = ReLU(inplace=True)
        self.relu2 = ReLU(inplace=True)

        self.add = Add()

        self.register_forward_hook(forward_hook)

    def forward(self, x):
        x1, x2 = self.clone(x, 2)

        out = self.conv1(x1)
        out = self.bn1(out)
        out = self.relu1(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            x2 = self.downsample(x2)

        out = self.add([out, x2])
        out = self.relu2(out)

        return out

    def relprop(self, R, alpha):
        out = self.relu2.relprop(R, alpha)
        out, x2 = self.add.relprop(out, alpha)

        if self.downsample is not None:
            x2 = self.downsample.relprop(x2, alpha)

        out = self.bn2.relprop(out, alpha)
        out = self.conv2.relprop(out, alpha)

        out = self.relu1.relprop(out, alpha)
        out = self.bn1.relprop(out, alpha)
        x1 = self.conv1.relprop(out, alpha)

        return self.clone.relprop([x1, x2], alpha)

    def m_relprop(self, R, pred, alpha):
        out = self.relu2.m_relprop(R, pred, alpha)
        out, x2 = self.add.m_relprop(out, pred, alpha)

        if self.downsample is not None:
            x2 = self.downsample.m_relprop(x2, pred, alpha)

        out = self.bn2.m_relprop(out, pred, alpha)
        out = self.conv2.m_relprop(out, pred, alpha)

        out = self.relu1.m_relprop(out, pred, alpha)
        out = self.bn1.m_relprop(out, pred, alpha)
        x1 = self.conv1.m_relprop(out, pred, alpha)

        return self.clone.m_relprop([x1, x2], pred, alpha)
    
    def RAP_relprop(self, R):
        out = self.relu2.RAP_relprop(R)
        out, x2 = self.add.RAP_relprop(out)

        if self.downsample is not None:
            x2 = self.downsample.RAP_relprop(x2)

        out = self.bn2.RAP_relprop(out)
        out = self.conv2.RAP_relprop(out)

        out = self.relu1.RAP_relprop(out)
        out = self.bn1.RAP_relprop(out)
        x1 = self.conv1.RAP_relprop(out)

        return self.clone.RAP_relprop([x1, x2])

class ResNet(nn.Module):

    def __init__(self, block, layers):
        super().__init__()

        self.inplanes = 64

        self.conv1 = Conv2d(
            3, 64, kernel_size=7, stride=2,
            padding=3, bias=False
        )
        self.bn1 = BatchNorm2d(64)
        self.relu = ReLU(inplace=True)
        self.maxpool = MaxPool2d(
            kernel_size=3, stride=2, padding=1
        )

        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # Conserver le pooling compatible LRP
        self.avgpool = AdaptiveAvgPool2d((1, 1))

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Zero-initialize the last BN in each residual branch,
        # so that the residual branch starts with zeros, and each residual block behaves like an identity.
        # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
        # if zero_init_residual:
        #     for m in self.modules():
        #         if isinstance(m, Bottleneck):
        #             nn.init.constant_(m.bn3.weight, 0)
        #         elif isinstance(m, BasicBlock):
        #             nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return Sequential(*layers)

    def forward(self, x):

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        layer1 = self.layer1(x)
        layer2 = self.layer2(layer1)
        layer3 = self.layer3(layer2)
        layer4 = self.layer4(layer3)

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

    model = ResNet(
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
        output_backbone_feature=512,
        feature_dim=258,
        arch="resnet"
    ):
        super().__init__()

        self.arch = arch
        self.backbone = backbone

        # projection ...
        self.projection = Sequential(
            Linear(output_backbone_feature, feature_dim),
            ReLU(),
            Dropout(0.2)
        )

        # Linear compatible avec LRP
        self.classifier = Linear(
            # output_backbone_feature,
            feature_dim,
            1
        )

        self.last_logits = None
        self.last_layer2 = None
        self.last_layer3 = None
        self.last_layer4 = None

    def forward_features_bis(self, images):

        if self.arch == "resnet":

            features = self.backbone(images)
            layer2 = features["layer2"]
            layer3 = features["layer3"]
            layer4 = features["layer4"]

            # AdaptiveAvgPool2d compatible LRP
            pooled = self.backbone.avgpool(layer4)

            features = pooled.flatten(1)

            return features, layer2, layer3, layer4

        elif self.arch == "retfound":
            features = self.backbone.forward_features(images)
            return features

        else:
            raise NotImplementedError(
                f"Architecture non supportée : {self.arch}"
            )

    def forward(self, images, return_features=False):

        if self.arch == "resnet":
            features, layer2, layer3, layer4 = self.forward_features_bis(images)

            projection_features = self.projection(features)
            
            logits = self.classifier(projection_features)

            self.last_logits = logits
            self.last_layer2 = layer2
            self.last_layer3 = layer3
            self.last_layer4 = layer4

            if return_features:
                return logits, features
    
            return logits

        elif self.arch == "retfound":
            features = self.forward_features_bis(images)

            projection_features = self.projection(features)

            logits = self.classifier(projection_features)

            if return_features:
                return logits, features
    
            return logits

        else:
            raise NotImplementedError(
                f"Architecture non supportée : {self.arch}"
            )


        

    def rwcam_instance(self, images, target_class, mode="layer4"):

        if mode not in ("layer2", "layer3", "layer4"):
            raise ValueError(
                "mode doit être 'layer2', 'layer3' ou 'layer4'"
            )

        liste_rcam = []
        liste_logits = []

        for i in range(images.shape[0]):

            # Un seul B-scan
            image_i = images[i:i+1]

            # Forward individuel : actualise les caches internes
            logits = self(image_i)

            liste_logits.append(logits)

            instance_class = int(target_class[i].item())

            if instance_class == 1:
                R = logits.clone()
            elif instance_class == 0:
                R = -logits.clone()
            else:
                raise ValueError("target_class doit être 0 ou 1")

            # Classifier
            R = self.classifier.relprop(R, 1)

            # Projection
            R = self.projection.relprop(R, 1)

            # Average pooling
            R = R.reshape_as(self.backbone.avgpool.Y)
            R4 = self.backbone.avgpool.relprop(R, 1)

            if mode == "layer4":

                activation = self.last_layer4
                weights = R4.mean(dim=(2, 3), keepdim=True)
                r_cam = (activation * weights).sum(dim=1, keepdim=True)

            elif mode == "layer3":

                R3 = self.backbone.layer4.relprop(R4, 1)

                activation = self.last_layer3
                weights = R3.mean(dim=(2, 3), keepdim=True)
                r_cam = (activation * weights).sum(dim=1, keepdim=True)

            else:

                R3 = self.backbone.layer4.relprop(R4, 1)
                R2 = self.backbone.layer3.relprop(R3, 1)

                activation = self.last_layer2
                weights = R2.mean(dim=(2, 3), keepdim=True)
                r_cam = (activation * weights).sum(dim=1, keepdim=True)

            liste_rcam.append(r_cam)

        return torch.cat(liste_rcam, dim=0), torch.cat(liste_logits, dim=0)

    def relprop(self, R, alpha, flag = 'inter'):
        if self.long:
            R = self.fc.relprop(R, alpha)
            R = R.reshape_as(self.avgpool.Y)
            R = self.avgpool.relprop(R, alpha)
            R = self.layer4.relprop(R, alpha)
            R = self.layer3.relprop(R, alpha)
            R = self.layer2.relprop(R, alpha)
            R = self.layer1.relprop(R, alpha)
            R = self.maxpool.relprop(R, alpha)
            R = self.relu.relprop(R, alpha)
            R = self.bn1.relprop(R, alpha)
            R = self.conv1.relprop(R, alpha)
        else:
            R = self.fc.relprop(R, alpha)
            R = R.reshape_as(self.avgpool.Y)
            R = self.avgpool.relprop(R, alpha)
            if flag == 'layer4': return R
            R = self.layer4.relprop(R, alpha)
            if flag == 'layer3': return R
            R = self.layer3.relprop(R, alpha)
            if flag == 'layer2': return R
            R = self.layer2.relprop(R, alpha)
            if flag == 'layer1': return R

        return R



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
        self.lstm = RelPropLSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )

        # Dropout after LSTM
        self.dropout_lstm = Dropout(dropout)

        # First FC layer
        self.fc1 = Linear(
            hidden_dim,
            fc_hidden_dim
        )

        self.relu = ReLU()

        # Dropout after first FC
        self.dropout_fc = Dropout(dropout)

        # Final FC layer
        self.fc2 = Linear(
            fc_hidden_dim,
            num_classes
        )

        self.last_logits = None
        self.last_features = None
        self.last_bag_ids = None
        self.last_scan_indices = None
        self.last_lengths = None
        self.last_sorted_indices = None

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

        if num_bags is None:
            num_bags = int(bag_ids.max().item()) + 1

        sequences = []
        sorted_positions = []

        for bag_idx in range(num_bags):

            mask = bag_ids == bag_idx

            # Positions des instances dans le batch initial
            original_positions = torch.where(mask)[0]

            volume_features = instance_features[mask]
            volume_indices = scan_indices[mask]

            sorted_indices = torch.argsort(volume_indices)

            volume_features = volume_features[sorted_indices]

            sequences.append(volume_features)

            sorted_positions.append(
                original_positions[sorted_indices]
            )

        lengths = torch.tensor(
            [len(seq) for seq in sequences],
            dtype=torch.long,
            device="cpu",
        )

        padded_sequences = pad_sequence(
            sequences,
            batch_first=True,
        )

        # Forward LSTM
        bag_features = self.lstm(
            padded_sequences,
            lengths,
        )

        bag_features = self.dropout_lstm(bag_features)

        x = self.fc1(bag_features)
        x = self.relu(x)
        x = self.dropout_fc(x)

        logits = self.fc2(x)

        # Sauvegarder les informations pour relprop
        self.last_logits = logits
        self.last_lengths = lengths
        self.last_sorted_positions = sorted_positions
        self.last_input_features = instance_features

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

    def rwcam_bag(self, target_class=None, alpha=1):

        if self.last_logits is None:
            raise RuntimeError("Effectue un forward avant la RWCAM.")

        z = self.last_logits

        # [num_bags, num_classes]
        if target_class is None:
            target_class = z.argmax(dim=1)

        target_class = target_class.to(z.device).long().reshape(-1)

        # Initialisation de la relevance sur le logit ciblé
        R = torch.zeros_like(z)

        R.scatter_(
            1,
            target_class.unsqueeze(1),
            z.gather(1, target_class.unsqueeze(1)),
        )

        # Propagation FC2 -> FC1
        R = self.fc2.relprop(R, alpha)
        R = self.dropout_fc.relprop(R, alpha)
        R = self.relu.relprop(R, alpha)
        R = self.fc1.relprop(R, alpha)

        # Propagation vers les features temporelles
        R = self.dropout_lstm.relprop(R, alpha)
        R_features = self.lstm.relprop(R, alpha)

        return R_features, z

    def relprop(self, R, alpha=1):

        # FC2
        R = self.fc2.relprop(R, alpha)

        # Dropout FC
        R = self.dropout_fc.relprop(R, alpha)

        # ReLU
        R = self.relu.relprop(R, alpha)

        # FC1
        R = self.fc1.relprop(R, alpha)

        # Dropout LSTM
        R = self.dropout_lstm.relprop(R, alpha)

        # LSTM
        R = self.lstm.relprop(R, alpha)

        return R