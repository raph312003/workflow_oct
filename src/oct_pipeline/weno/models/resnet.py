# device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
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

import math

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

    def __init__(self, block, layers, return_features):
        super().__init__()

        self.return_features = return_features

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

        if self.return_features:
            pooled = self.avgpool(layer4)
            
            features = pooled.flatten(1)
            return features
        
        else:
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
        layers=[2, 2, 2, 2],
        return_features=kwargs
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

class Bag_Classifier_Attention_Head(nn.Module):
    def __init__(self, num_classes, init=True, withoutAtten=False, input_feat_dim=512):
        super(Bag_Classifier_Attention_Head, self).__init__()
        self.withoutAtten=withoutAtten
        self.classifier = Sequential(Dropout(0.5),
                            Linear(input_feat_dim, 1024),
                            ReLU(inplace=True),
                            Dropout(0.5),
                            Linear(1024, 1024),
                            ReLU(inplace=True))
        self.L = 1024
        self.D = 512
        self.K = 1

        self.attention = nn.Sequential(
            Linear(self.L, self.D),
            Tanh(),
            Linear(self.D, self.K)
        )
        self.headcount = len(num_classes)
        self.return_features = False
        self.top_layer = Linear(1024, num_classes[0])
        if init:
            self._initialize_weights()

    def forward(self, x, returnBeforeSoftMaxA=False, scores_replaceAS=None):
        x = self.classifier(x)

        # Attention module
        A_ = self.attention(x)  # NxK
        A_ = torch.transpose(A_, 1, 0)  # KxN A_.shape = [60, 1] -> [1, 60]
        A = F.softmax(A_, dim=1)  # softmax over N proba socre attention

        if scores_replaceAS is not None:
            A_ = scores_replaceAS
            A = F.softmax(A_, dim=1)  # softmax over N

        if self.withoutAtten:
            x = torch.mean(x, dim=0, keepdim=True)
        else:
            x = torch.mm(A, x)  # KxL Multiplication matricielle [1, 60]*[60, 1024] = [1,1024]

        if self.return_features: # switch only used for CIFAR-experiments
            return x

        x = self.top_layer(x)
        if returnBeforeSoftMaxA:
            return x, torch.zeros_like(x), A, A_.squeeze(0)
        return x, 0, A

    def _initialize_weights(self):
        for y, m in enumerate(self.modules()):
            if isinstance(m, Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                for i in range(m.out_channels):
                    m.weight.data[i].normal_(0, math.sqrt(2. / n))
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, Linear):
                m.weight.data.normal_(0, 0.01)
                m.bias.data.zero_()

class Instance_Classifier_Head(nn.Module):
    def __init__(self, num_classes, init=True, input_feat_dim=512):
        super(Instance_Classifier_Head, self).__init__()
        self.classifier = Sequential(
            Dropout(0.5),
            Linear(input_feat_dim, 4096),
            ReLU(inplace=True),
            Dropout(0.5),
            Linear(4096, 4096),
            ReLU(inplace=True)
        )
        self.headcount = len(num_classes)
        self.return_features = False
        self.top_layer = Linear(4096, num_classes[0])
        if init:
            self._initialize_weights()

    def forward(self, x):
        x = self.classifier(x)
        if self.return_features: # switch only used for CIFAR-experiments
            return x
        if self.top_layer: # this way headcount can act as switch.
            x = self.top_layer(x)
        return x

    def _initialize_weights(self):
        for y, m in enumerate(self.modules()):
            if isinstance(m, Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                for i in range(m.out_channels):
                    m.weight.data[i].normal_(0, math.sqrt(2. / n))
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, Linear):
                m.weight.data.normal_(0, 0.01)
                m.bias.data.zero_()

class InstanceClassifierStudent(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()

        self.backbone = backbone
        self.head = head

    def forward(self, x):

        # Extraction des features spatiales
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        self.backbone.last_layer2 = x

        x = self.backbone.layer3(x)
        self.backbone.last_layer3 = x

        x = self.backbone.layer4(x)
        self.backbone.last_layer4 = x

        # Average pooling
        x = self.backbone.avgpool(x)

        # Features vector
        x = torch.flatten(x, 1)

        # Classification
        
        features = self.head.classifier(x)
        logits = self.head.top_layer(features)


        return logits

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

            # instance_class = int(target_class[i].item())
            # if instance_class == 1:
            #     R = logits.clone()
            # elif instance_class == 0:
            #     R = -logits.clone()
            # else:
            #     raise ValueError("target_class doit être 0 ou 1")
            R = torch.zeros_like(logits)

            R[0, target_class] = logits[0, target_class]

            # Classifier
            R = self.head.top_layer.relprop(R, 1)
            R = self.head.classifier.relprop(R, 1)

            # Average pooling
            R = R.reshape_as(self.backbone.avgpool.Y)
            R4 = self.backbone.avgpool.relprop(R, 1)

            if mode == "layer4":

                activation = self.backbone.last_layer4
                weights = R4.mean(dim=(2, 3), keepdim=True)
                r_cam = (activation * weights).sum(dim=1, keepdim=True)

            elif mode == "layer3":

                R3 = self.backbone.layer4.relprop(R4, 1)

                activation = self.backbone.last_layer3
                weights = R3.mean(dim=(2, 3), keepdim=True)
                r_cam = (activation * weights).sum(dim=1, keepdim=True)

            else:

                R3 = self.backbone.layer4.relprop(R4, 1)
                R2 = self.backbone.layer3.relprop(R3, 1)

                activation = self.backbone.last_layer2
                weights = R2.mean(dim=(2, 3), keepdim=True)
                r_cam = (activation * weights).sum(dim=1, keepdim=True)

            liste_rcam.append(r_cam)

        return torch.cat(liste_rcam, dim=0)#, torch.cat(liste_logits, dim=0)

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


class InstanceClassifierTeacher(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()

        self.backbone = backbone
        self.head = head

    def forward(self, x, returnBeforeSoftMaxA=False, scores_replaceAS=None):

        # Extraction des features spatiales
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        self.backbone.last_layer2 = x

        x = self.backbone.layer3(x)
        self.backbone.last_layer3 = x

        x = self.backbone.layer4(x)
        self.backbone.last_layer4 = x

        # Average pooling
        x = self.backbone.avgpool(x)

        # Features vector
        x = torch.flatten(x, 1)

        # Classification
        x = self.head.classifier(x)

        # Attention module
        A_ = self.head.attention(x)  # NxK
        A_ = torch.transpose(A_, 1, 0)  # KxN A_.shape = [60, 1] -> [1, 60]
        A = F.softmax(A_, dim=1)  # softmax over N proba socre attention

        if scores_replaceAS is not None:
            A_ = scores_replaceAS
            A = F.softmax(A_, dim=1)  # softmax over N

        if self.head.withoutAtten:
            x = torch.mean(x, dim=0, keepdim=True)
        else:
            x = torch.mm(A, x)  # KxL Multiplication matricielle [1, 60]*[60, 1024] = [1,1024]

        if self.head.return_features: # switch only used for CIFAR-experiments
            return x

        x = self.head.top_layer(x)
        if returnBeforeSoftMaxA:
            return x, torch.zeros_like(x), A, A_.squeeze(0)
        return x, 0, A

    def rwcam_instance(self, cube, target_class, mode="layer4"):
    
        if mode not in ("layer2", "layer3", "layer4"):
            raise ValueError(
                "mode doit être 'layer2', 'layer3' ou 'layer4'"
            )

        logits, bag_features, A, _ = self.forward(
            cube,
            returnBeforeSoftMaxA=True
        )
        
        R = torch.zeros_like(logits)

        R[0, target_class] = logits[0, target_class]

        # Classifier
        R = self.head.top_layer.relprop(R, 1)

        R = A.transpose(1, 0) * R

        R = self.head.classifier.relprop(R, 1)

        # Average pooling
        R = R.reshape_as(self.backbone.avgpool.Y)
        R4 = self.backbone.avgpool.relprop(R, 1)

        if mode == "layer4":

            activation = self.backbone.last_layer4
            weights = R4.mean(dim=(2, 3), keepdim=True)
            r_cam = (activation * weights).sum(dim=1, keepdim=True)

        elif mode == "layer3":

            R3 = self.backbone.layer4.relprop(R4, 1)

            activation = self.backbone.last_layer3
            weights = R3.mean(dim=(2, 3), keepdim=True)
            r_cam = (activation * weights).sum(dim=1, keepdim=True)

        else:

            R3 = self.backbone.layer4.relprop(R4, 1)
            R2 = self.backbone.layer3.relprop(R3, 1)

            activation = self.backbone.last_layer2
            weights = R2.mean(dim=(2, 3), keepdim=True)
            r_cam = (activation * weights).sum(dim=1, keepdim=True)


        return r_cam


def teacher_Attention_head(bn=True, num_classes=[2], init=False, input_feat_dim=512):
    model = Bag_Classifier_Attention_Head(num_classes, init=init, withoutAtten=False, input_feat_dim=input_feat_dim)
    return model


def student_attention_head(bn=True, num_classes=[2], init=False, input_feat_dim=512):
    model = Instance_Classifier_Head(num_classes, init=init, input_feat_dim=input_feat_dim)
    return model

class GradCAMWrapperTeacher(nn.Module):
    def __init__(self, model_encoder, model_head, arch):
        super().__init__()
        self.model_encoder = model_encoder
        self.model_head = model_head
        self.arch = arch

    def forward(self, x): # x: [N,3,H,W] = tout le volume
        if self.arch == "ViT-Retfound":
            feats = self.model_encoder.forward_features(x)
        elif self.arch == "CNN-Resnet18":
            feats = self.model_encoder(x)
        else:
            raise NotImplementedError(
                f"Architecture non supportée : {self.arch}"
            )
        logits, _, _, _ = self.model_head(feats, returnBeforeSoftMaxA=True)  # [1,2]
        return logits.expand(x.shape[0], -1)# astuce : N copies pour pytorch_grad_cam

class GradCAMWrapperTeacherWithStudent(nn.Module):
    def __init__(self, model_encoder, model_teacherHead, model_studentHead, arch):
        super().__init__()
        self.model_encoder = model_encoder
        self.model_teacherHead = model_teacherHead
        self.model_studentHead = model_studentHead
        self.arch = arch

    def forward(self, x):
        if self.arch == "ViT-Retfound":
            feats = self.model_encoder.forward_features(x)
        elif self.arch == "CNN-Resnet18":
            feats = self.model_encoder(x)
        else:
            raise NotImplementedError(
                f"Architecture non supportée : {self.arch}"
            )

        s = self.model_studentHead(feats)
        score = s[:, 1].unsqueeze(0)
        # score = (s[:, 1] - s[:, 0]).unsqueeze(0)          # logits, [1, N]
        logits, _, _, _ = self.model_teacherHead(
            feats, returnBeforeSoftMaxA=True, scores_replaceAS=score
        )
        return logits.expand(x.shape[0], -1)

class GradCAMWrapperStudent(nn.Module):
    def __init__(self, model_encoder, model_head, arch):
        super().__init__()
        self.model_encoder = model_encoder
        self.model_head = model_head
        self.arch = arch

    def forward(self, x):
        if self.arch == "ViT-Retfound":
            feats = self.model_encoder.forward_features(x)
        elif self.arch == "CNN-Resnet18":
            feats = self.model_encoder(x)
        else:
            raise NotImplementedError(
                f"Architecture non supportée : {self.arch}"
            )
        logits = self.model_head(feats)
        
        # print("Features:", features.shape)
        # print("Logits:", logits.shape)

        return logits # [N,2]

