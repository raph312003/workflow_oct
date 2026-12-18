import argparse
import warnings

import numpy as np

import torch
import torch.optim
import torch.nn as nn
import torch.utils.data
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Subset

import yaml
import pandas as pd
import argparse
import random
import wandb
import os

from src.oct_pipeline.weno.training.testing import weno_testing_all
from src.oct_pipeline.weno.models.resnet import RESnet18, teacher_Attention_head, student_attention_head, GradCAMWrapperStudent, GradCAMWrapperTeacher, GradCAMWrapperTeacherWithStudent, InstanceClassifierStudent, InstanceClassifierTeacher
from src.oct_pipeline.weno.models.retfound import RETFound_mae

from src.oct_pipeline.weno.data.load_data import OCTDataset, collate_bags
from src.oct_pipeline.loading import intranet_connect

from pytorch_grad_cam import GradCAM

def reshape_transform_vit(tensor):

    # print("Before:", tensor.shape)

    # Suppression du token CLS
    tensor = tensor[:, 1:, :]

    B, N, D = tensor.shape

    assert N == 196, f"Unexpected number of tokens: {N}"
    # assert N == 160, f"Unexpected number of tokens: {N}"

    # Reconstruction de la grille spatiale
    # tensor = tensor.reshape(B, 10, 16, D)
    tensor = tensor.reshape(B, 14, 14, D)

    # [B, D, H, W] -> B, 10, 16, 1024
    tensor = tensor.permute(0, 3, 1, 2)

    return tensor

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract dataset in csv file")
    parser.add_argument("--config", default="configs/weno/evaluation.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    client = intranet_connect(config["username"], config["password"], config["url"])
    #transform = build_transform(is_train, args)

    inv = pd.read_csv(config["dataset"])

    # patient_data_opt_test = inv[inv["split"] == "test"]#.reset(drop=True)
    patient_data_opt_test = inv[inv["split"] == "test"]#.reset(drop=True)

    resnet = config["resnet"]
    retfound = config["retfound"]

    wandb_config = config["wandb"]

    # if wandb_config["enabled"]:
    #     run = wandb.init(
    #         project=wandb_config["projet"],
    #         job_type="evaluation"

    #     )

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    np.random.seed(config["seed"])

    # Setup model
    if resnet["enabled"]:
        model_encoder = RESnet18(return_features = resnet["return_features"]).to(device)
        size = resnet["size"]
        name_model = resnet["name"]
        reshape_transform = None
        output_backbone_feature = resnet["output_backbone_feature"]
        # name_udmil = resnet["name"]
        # name_arch = "resnet"

    if retfound["enabled"]:
        model_encoder = RETFound_mae(
            # inverser width, height -> height, width
            img_size = retfound["size"][::-1],
            in_chans = retfound["in_chans"],
            global_pool = retfound["global_pool"]
        ).to(device)
        size = retfound["size"]
        output_backbone_feature = retfound["output_backbone_feature"]
        name_model = retfound["name"]

        checkpoint = torch.load(
            retfound["path_retfound"],
            map_location="cpu",
            weights_only=False
        )

        state_dict = checkpoint["model"]

        # Supprimer les têtes du décodeur MAE du checkpoint
        state_dict.pop("head.weight", None)
        state_dict.pop("head.bias", None)

        # Supprimer les poids du décodeur MAE
        encoder_weights = {
            k: v
            for k, v in state_dict.items()
            if not k.startswith((
                "mask_token",
                "decoder_"
            ))
        }

        # encoder_weights = interpolate_pos_embed(
        #     encoder_weights, 
        #     backbone
        # )

        model_encoder.load_state_dict(
            encoder_weights,
            strict=False
        )

        reshape_transform = reshape_transform_vit

   
    model_teacherHead = teacher_Attention_head(input_feat_dim=output_backbone_feature).to(device)
    model_studentHead = student_attention_head(input_feat_dim=output_backbone_feature).to(device)

    # Load .pth avec wandb ou pas
    if wandb_config["enabled"]:
        api = wandb.Api()
        artifact= api.artifact(
            wandb_config["weno_model"],
            type="model"
        )
        artifact_dir = artifact.download()

        # checkpoint_path = os.path.join(artifact_dir, "udmil_best.pth")
        checkpoint_path = os.path.join(artifact_dir, "weno_best.pth")
    else :
        print("No checkpoint available")

    
    best_weights_dict = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    # print("\n--- CHECKPOINT MODEL_ENCODER ---")
    
    # for key, value in best_weights_dict["model_studentHead"].items():
    #     print(key, value.shape)

    # print("\n--- MODEL ENCODER ---")
    # for key, value in model_encoder.state_dict().items():
    #     print(key, value.shape)

    model_encoder.load_state_dict(best_weights_dict["model_encoder"])
    model_teacherHead.load_state_dict(best_weights_dict["model_teacherHead"])
    model_studentHead.load_state_dict(best_weights_dict["model_studentHead"])

    # Setup loaders
        
    dataset_train_bags = OCTDataset(
        df=patient_data_opt_test,
        client=client,
        size = size,
        return_bags=True,
    )

    dataset_train_instances = OCTDataset(
        df=patient_data_opt_test,
        client=client,
        size = size,
        return_bags=False,
    )

    test_loader_instance = DataLoader(dataset_train_instances, batch_size=config["batch_size_student"], shuffle=True, drop_last=False)
    test_loader_bag = DataLoader(dataset_train_bags, batch_size=config["batch_size_teacher"], shuffle=True, drop_last=False, collate_fn=collate_bags)

    # Cam
    cam_model_teacher = GradCAMWrapperTeacher(model_encoder, model_teacherHead, name_model)
    
    cam_model_student= GradCAMWrapperStudent(model_encoder, model_studentHead, name_model)

    cam_model_teacher_wstudent = GradCAMWrapperTeacherWithStudent(model_encoder, model_teacherHead, model_studentHead, name_model)

    relevance_student = InstanceClassifierStudent(model_encoder, model_studentHead)
    relevance_teacher = InstanceClassifierTeacher(model_encoder, model_teacherHead)

    # target layer cam
    if resnet["enabled"]:
        layer_name = config["target_layer"]

        target_layers = [
            getattr(model_encoder, layer_name)[-1].conv1
        ]

    if retfound["enabled"]:
        target_layers = [
            model_encoder.blocks[-1].norm1,
            # model_encoder.blocks[-2].norm1,
            # model_encoder.blocks[-3].norm1,
            # model_encoder.blocks[-4].norm1,
        ]

        # layer_name = config["target_layer"]

        # target_layers = [
        #     getattr(model_encoder, layer_name)[-1].conv1
        # ]

    cam_teacher = GradCAM(
        model = cam_model_teacher, # Architecture complet
        target_layers = target_layers, # layer à analyser
        reshape_transform=reshape_transform # transformation spécifique activation
    ) 
    cam_teacher_wstudent = GradCAM(
        model = cam_model_teacher_wstudent, # Architecture complet
        target_layers = target_layers, # layer à analyser
        reshape_transform=reshape_transform # transformation spécifique activation
    ) 
    cam_student = GradCAM(
        model = cam_model_student, # Architecture complet
        target_layers = target_layers, # layer à analyser
        reshape_transform=reshape_transform # transformation spécifique activation
    ) 

    weno_testing_all(
        test_loader_instance,
        test_loader_bag,
        cam_teacher,
        cam_student,
        cam_teacher_wstudent,
        relevance_student,
        relevance_teacher,
        device,
        model_encoder,
        model_teacherHead,
        model_studentHead,
        checkpoint_dir = config["display_dir"],
        arch=name_model,
        target_layer = config["target_layer"]
    )
    