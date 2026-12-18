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


from src.oct_pipeline.weno.training.training import Optimizer
from src.oct_pipeline.weno.models.resnet import Bag_Classifier_Attention_Head, Instance_Classifier_Head, RESnet18, teacher_Attention_head, student_attention_head
from src.oct_pipeline.weno.models.retfound import RETFound_mae
from src.oct_pipeline.weno.data.load_data import OCTDataset, collate_bags
from src.oct_pipeline.loading import intranet_connect

def init_wandb(config, model_name, project):

    run = wandb.init(
        project=project,
        name=model_name,
        config=config,
        reinit="finish_previous"
    )

    return run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract dataset in csv file")
    parser.add_argument("--config", default="configs/weno/train.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    client = intranet_connect(config["username"], config["password"], config["url"])
    #transform = build_transform(is_train, args)

    inv = pd.read_csv(config["dataset"])

    patient_data_opt_train = inv[inv["split"] == "train"]#.reset(drop=True)
    patient_data_opt_val = inv[inv["split"] == "val"]#.reset(drop=True)

    data_augmentation = config["data_augmentation"]

    resnet = config["resnet"]
    retfound = config["retfound"]

    if data_augmentation["enabled"]:
    
        train_transform = A.Compose(
            [  
                A.Rotate(limit=5, p=1.0),
                # Scaling : facteur entre 0.9 et 1.1
                A.Affine(
                    scale=(0.9, 1.1),
                    translate_percent=(-0.05, 0.05),
                    p=0.5,
                ),
                # Brightness +- 10%, contrast +- 10%
                A.RandomBrightnessContrast(
                    brightness_limit=0.1,
                    contrast_limit=0.1,
                    p=0.5,
                ),
                # A.Normalize(
                #     mean=[0.0, 0.0, 0.0],
                #     std=[1.0, 1.0, 1.0],
                #     max_pixel_value=255.0,
                # ),
                A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225), max_pixel_value=255.0),
                ToTensorV2(),        
            ],
        )

    else :
        train_transform = None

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
        # output_backbone_feature = resnet["output_backbone_feature"]
        # name_udmil = resnet["name"]
        # name_arch = "resnet"

        imput_features = resnet["output_backbone_feature"]

        optimizer_encoder = torch.optim.AdamW([
            {
                "params": #list(model_encoder.layer3.parameters()) +
                        list(model_encoder.layer4.parameters()),
                "lr": config["lr"]
            }
        ])
    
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

        optimizer_encoder = torch.optim.AdamW([
            {
                "params": model_encoder.blocks[-1:].parameters(),
                "lr": config["lr"],
            },
        ])

        imput_features = retfound["output_backbone_feature"]
   
    model_teacherHead = teacher_Attention_head(input_feat_dim=imput_features).to(device)
    model_studentHead = student_attention_head(input_feat_dim=imput_features).to(device)

    # optimizer_encoder = torch.optim.Adam(model_encoder.parameters(), lr=config["lr"])
    # optimizer_teacherHead = torch.optim.Adam(model_teacherHead.parameters(), lr=config["lr"])
    # optimizer_studentHead = torch.optim.Adam(model_studentHead.parameters(), lr=config["lr"])

    
    
    optimizer_teacherHead = torch.optim.AdamW([
        {
            "params": model_teacherHead.parameters(),
            "lr": config["lr"],
            "weight_decay": 0
        },
    ])

    optimizer_studentHead = torch.optim.AdamW([
        {
            "params": model_studentHead.parameters(),
            "lr": config["lr"],
            "weight_decay": 0
        }  
    ])
    
    criterion_teacher = nn.CrossEntropyLoss()
    criterion_student = nn.CrossEntropyLoss()

    # Setup loaders

    dataset_train_bags = OCTDataset(
        df=patient_data_opt_train,
        client=client,
        size = size,
        return_bags=True,
        transform = train_transform
    )

    dataset_val_bags = OCTDataset(
        df=patient_data_opt_val,
        client=client,
        size = size,
        return_bags=True,
        transform = None
    )

    dataset_train_instances = OCTDataset(
        df=patient_data_opt_train,
        client=client,
        size = size,
        return_bags=False,
        transform = train_transform
    )

    dataset_val_instances = OCTDataset(
        df=patient_data_opt_val,
        client=client,
        size = size,
        return_bags=False,
        transform = None
    )

    train_loader_instance = DataLoader(dataset_train_instances, batch_size=config["batch_size"], shuffle=True, drop_last=False)
    train_loader_bag = DataLoader(dataset_train_bags, batch_size=2, shuffle=True, drop_last=False, collate_fn=collate_bags)
    val_loader_instance = DataLoader(dataset_val_instances, batch_size=config["batch_size"], shuffle=False, drop_last=False)
    val_loader_bag = DataLoader(dataset_val_bags, batch_size=2, shuffle=False, drop_last=False, collate_fn=collate_bags)

    # if torch.cuda.device_count() > 1:
    #     print("Let's use", len(args.modeldevice), "GPUs for the model")
    #     if len(args.modeldevice) == 1:
    #         print('single GPU model', flush=True)
    #     else:
    #         model_encoder = nn.DataParallel(model_encoder, device_ids=list(range(len(args.modeldevice))))
    #         model_teacherHead = nn.DataParallel(model_teacherHead, device_ids=list(range(len(args.modeldevice))))
    #         optimizer_studentHead = nn.DataParallel(optimizer_studentHead, device_ids=list(range(len(args.modeldevice))))

    run_weno = init_wandb(config, name_model, config["project_wandb"])

    # Setup optimizer
    o = Optimizer(
        model_encoder=model_encoder, 
        model_teacherHead=model_teacherHead, 
        model_studentHead=model_studentHead,
        optimizer_encoder=optimizer_encoder, 
        optimizer_teacherHead=optimizer_teacherHead, 
        optimizer_studentHead=optimizer_studentHead,
        train_bagloader=train_loader_bag, 
        train_instanceloader=train_loader_instance,
        test_bagloader=val_loader_bag, 
        test_instanceloader=val_loader_instance, 
        criterion_teacher=criterion_teacher,
        criterion_student=criterion_student,
        device = device,
        checkpoint=config["checkpoint_dir"],
        early_stopping=config["early_stopping"],
        run=run_weno,
        num_epoch=config["epochs"],
        # PLPostProcessMethod=args.PLPostProcessMethod, 
        # StuFilterType=args.StuFilterType, 
        # smoothE=args.smoothE,
        # stu_loss_weight_neg=args.stu_loss_weight_neg, 
        # stuOptPeriod=args.stuOptPeriod
    )

    try :
        # Optimize
        o.optimize()

    finally:
        run_weno.finish()
    