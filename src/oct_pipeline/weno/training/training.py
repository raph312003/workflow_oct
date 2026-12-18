import argparse
import warnings
import os
import time
import numpy as np

import torch
import torch.optim
import torch.nn as nn
import torch.utils.data
import datetime
import random
from tqdm import tqdm
import copy
from src.oct_pipeline.weno.utliz import cal_auc

from scipy.stats import pearsonr, spearmanr
import torch
import wandb

def compare_teacher_student(teacher, student):

    teacher = teacher.detach().cpu().flatten()
    student = student.detach().cpu().flatten()

    mae = torch.mean(torch.abs(teacher - student)).item()
    mse = torch.mean((teacher - student) ** 2).item()

    # pearson, _ = pearsonr(
    #     teacher.numpy(), student.numpy()
    # )

    # spearman, _ = spearmanr(
    #     teacher.numpy(), student.numpy()
    # )

    return mae, mse#, pearson, spearman


class Optimizer:
    def __init__(
        self, 
        model_encoder, 
        model_teacherHead, 
        model_studentHead,
        optimizer_encoder, 
        optimizer_teacherHead, 
        optimizer_studentHead,
        train_bagloader, 
        train_instanceloader, 
        test_bagloader, 
        test_instanceloader,
        criterion_teacher,
        criterion_student,
        device,
        checkpoint,
        early_stopping,
        run,
        num_epoch=100,
        PLPostProcessMethod='NegGuide', 
        StuFilterType='ReplaceAS', 
        smoothE=100,
        stu_loss_weight_neg=0.1, 
        stuOptPeriod=1
    ):
        
        self.model_encoder = model_encoder
        self.model_teacherHead = model_teacherHead
        self.model_studentHead = model_studentHead
        self.optimizer_encoder = optimizer_encoder
        self.optimizer_teacherHead = optimizer_teacherHead
        self.optimizer_studentHead = optimizer_studentHead
        self.train_bagloader = train_bagloader
        self.train_instanceloader = train_instanceloader
        self.test_bagloader = test_bagloader
        self.test_instanceloader = test_instanceloader
        self.num_epoch = num_epoch
        self.device = device
        self.checkpoint = checkpoint
        self.early_stopping = early_stopping
        self.run=run
        self.log_period = 10
        self.PLPostProcessMethod = PLPostProcessMethod
        self.StuFilterType = StuFilterType
        self.smoothE = smoothE
        self.stu_loss_weight_neg = stu_loss_weight_neg
        self.stuOptPeriod = stuOptPeriod
        self.criterion_teacher = criterion_teacher
        self.criterion_student = criterion_student

    def optimize(self):
        self.Bank_all_Bags_label = None
        self.Bank_all_instances_pred_byTeacher = None
        self.Bank_all_instances_feat_byTeacher = None
        self.Bank_all_instances_pred_processed = None

        self.Bank_all_instances_pred_byStudent = None

        os.makedirs(self.checkpoint, exist_ok=True)
        checkpoint_path = os.path.join(
            self.checkpoint,
            f"weno_best.pth"
        )

        # Load pre-extracted SimCLR features
        # pre_trained_SimCLR_feat = self.train_instanceloader.dataset.ds_data_simCLR_feat[self.train_instanceloader.dataset.idx_all_slides].to(self.dev)
        # best_val_loss = float("+inf")
        best_score = float("-inf")
        patience_counter = 0

        for epoch in range(self.num_epoch):
            self.optimize_teacher(epoch)
            self.optimize_student(epoch)
            

            if epoch % self.stuOptPeriod == 0:
                (
                    val_loss_teacher, 
                    val_loss_student, 
                    bag_auc_ByTeacher_withAttnScore, 
                    bag_auc_ByTeacher_withStudentPred,
                    score
                ) = self.evaluate_teacher(epoch)
    
                # if val_loss_teacher < best_val_loss:
                #     best_val_loss = val_loss_teacher
                #     patience_counter=0
                if score > best_score:
                    best_score = score
                    patience_counter = 0
                    # sauvegarde
            
                    last_epoch = epoch
                    last_val_loss_teacher = val_loss_teacher
                    last_val_loss_student = val_loss_student
                    last_bag_auc_ByTeacher_withAttnScore = bag_auc_ByTeacher_withAttnScore
                    last_bag_auc_ByTeacher_withStudentPred = bag_auc_ByTeacher_withStudentPred
    
                    torch.save({
                        "model_encoder": self.model_encoder.state_dict(),
                        "model_teacherHead": self.model_teacherHead.state_dict(),
                        "model_studentHead": self.model_studentHead.state_dict(),
                    }, checkpoint_path)
                    print(f"model has been save in {checkpoint_path}")
    
                else:
                    patience_counter+=1
    
                if patience_counter >= self.early_stopping:
                    break
                self.evaluate_student(epoch)

        # récapitulatig
        print("--------Recap--------")
        print("last model save epoch", last_epoch)
        # print("best_val_loss_teacher (early stopping)", best_val_loss)
        print("score (early stopping)", score)
        print("last_val_loss_teacher", last_val_loss_teacher)
        print("last_val_loss_student", last_val_loss_student)
        print("last_bag_auc_ByTeacher_withAttnScore", last_bag_auc_ByTeacher_withAttnScore)
        print("last_bag_auc_ByTeacher_withStudentPred", last_bag_auc_ByTeacher_withStudentPred)

        # Création d'un artifact W&B
        artifact = wandb.Artifact(
            name="weno-best-model",
            type="model"
        )
    
        artifact.add_file(checkpoint_path)
    
        # Envoi vers W&B
        self.run.log_artifact(artifact)

        return 0

    def optimize_teacher(self, epoch):

        self.model_encoder.eval()
        # for block in self.model_encoder.blocks[-1:]:
        #     block.train()
        # self.model_encoder.fc_norm.train()
        self.model_teacherHead.train()
        self.model_studentHead.eval()
        
        for param in self.model_encoder.parameters():
            param.requires_grad = False
    
        # for block in self.model_encoder.blocks[-1:]:
        #     for param in block.parameters():
        #         param.requires_grad = True
    
        # for param in self.model_encoder.fc_norm.parameters():
        #     param.requires_grad = True
    
        for param in self.model_teacherHead.parameters():
            param.requires_grad = True
    
        for param in self.model_studentHead.parameters():
            param.requires_grad = False

        # self.model_encoder.eval()
        # self.model_encoder.layer1.eval()
        # self.model_encoder.layer2.eval()
        # self.model_encoder.layer3.train()
        # self.model_encoder.layer4.train()
        # self.model_teacherHead.train()
        # self.model_studentHead.eval()

        # for param in self.model_encoder.parameters():
        #     param.requires_grad = False

        # for param in self.model_studentHead.parameters():
        #     param.requires_grad = False

        # for layer in [self.model_encoder.layer3, self.model_encoder.layer4]:
        #     for param in layer.parameters():
        #         param.requires_grad = True

        # for param in self.model_teacherHead.parameters():
        #     param.requires_grad = True
        ## optimize teacher with bag-dataloader
        # 1. change loader to bag-loader
        loader = self.train_bagloader
        # 2. optimize
        patch_label_gt = []
        patch_label_pred = []
        bag_label_gt = []
        bag_label_pred = []
        total_loss = 0.0

        # Train-bar
        train_bar_teacher = tqdm(
            loader,
            desc=f"Train Teacher {epoch + 1}/{self.num_epoch}"
        )

        for iter, batch in enumerate(train_bar_teacher):
            data = batch["images"].to(self.device)
            bag_labels = batch["bag_labels"].to(self.device)
            # print("-------bag labels--------", bag_labels)
            instance_labels = batch["instance_labels"].to(self.device)
            bag_ids = batch["bag_ids"].to(self.device)
            scan_indices = batch["scan_indices"].to(self.device)

            # print("data.shape", data.shape)
            # feat = self.model_encoder(data)  
            feat = self.model_encoder.forward_features(data)             

            bag_predictions = []
            all_instance_attn = []
            # use_hpm = epoch >= self.smoothE   # warm-up : le student doit d'abord être entraîné

            # for idx in range(bag_labels.shape[0]):
            #     mask = bag_ids == idx
            #     feature_bag = feat[mask]
            #     n = feature_bag.shape[0]

            #     if use_hpm and bag_labels[idx].item() == 1:
            #         with torch.no_grad():
            #             p_stu = torch.softmax(self.model_studentHead(feature_bag), dim=1)[:, 1]
            #         keep = torch.where(p_stu <= self.hpm_thre)[0]   # on retire les positifs "faciles"
            #         if keep.numel() == 0:
            #             keep = torch.topk(p_stu, k=1)[1]
            #         pred, _, _, attn_kept = self.model_teacherHead(
            #             feature_bag[keep], returnBeforeSoftMaxA=True, scores_replaceAS=None)
            #         attn = attn_kept.new_full((n,), attn_kept.min().item())
            #         attn[keep] = attn_kept
            #     else:
            #         pred, _, _, attn = self.model_teacherHead(
            #             feature_bag, returnBeforeSoftMaxA=True, scores_replaceAS=None)
            #     bag_predictions.append(pred)
            #     all_instance_attn.append(attn)

            # if epoch > self.smoothE:
            #     if torch.rand(1) > -999:
            #         if "FilterNegInstance" in self.StuFilterType:
            #             # using student prediction to remove negative instance feat in the positive bag
            #             if label[1] == 1:
            #                 with torch.no_grad():
            #                     pred_byStudent = self.model_studentHead(feat)
            #                     pred_byStudent = torch.softmax(pred_byStudent, dim=1)[:, 1]
            #                 if '_Top' in self.StuFilterType:
            #                     # strategy A: remove the topK most negative instance
            #                     idx_to_keep = torch.topk(-pred_byStudent, k=int(self.StuFilterType.split('_Top')[-1]))[1]
            #                 elif '_ThreProb' in self.StuFilterType:
            #                     # strategy B: remove the negative instance above prob K
            #                     idx_to_keep = torch.where(pred_byStudent <= int(self.StuFilterType.split('_ThreProb')[-1])/100.0)[0]
            #                     if idx_to_keep.shape[0] == 0:  # if all instance are dropped, keep the most positive one
            #                         idx_to_keep = torch.topk(pred_byStudent, k=1)[1]
            #                 feat_removedNeg = feat[idx_to_keep]
            #                 bag_prediction, _, _, instance_attn_score = self.model_teacherHead(feat_removedNeg, returnBeforeSoftMaxA=True, scores_replaceAS=None)
            #                 instance_attn_score = torch.cat([instance_attn_score, instance_attn_score.min()*torch.ones(1, feat.shape[0]-instance_attn_score.shape[1]).to(instance_attn_score.device)], dim=1)
            #                 # with torch.no_grad():
            #                 #     _, _, _, instance_attn_score = self.model_teacherHead(feat, returnBeforeSoftMaxA=True, scores_replaceAS=None)
            #             else:
            #                 bag_prediction, _, _, instance_attn_score = self.model_teacherHead(feat, returnBeforeSoftMaxA=True, scores_replaceAS=None)
            #         else:
            #             bag_prediction, _, _, instance_attn_score = self.model_teacherHead(feat, returnBeforeSoftMaxA=True, scores_replaceAS=None)
            #     else:
            #         bag_prediction, _, _, instance_attn_score = self.model_teacherHead(feat, returnBeforeSoftMaxA=True, scores_replaceAS=None)
            # else:
            for idx in range(bag_labels.shape[0]):
                mask = bag_ids == idx

                feature_bag = feat[mask]

                bag_prediction, _, _, instance_attn_score = self.model_teacherHead(feature_bag, returnBeforeSoftMaxA=True, scores_replaceAS=None)

                bag_predictions.append(bag_prediction)
                all_instance_attn.append(instance_attn_score)

            # Prédictions de tous les volumes [B,2] car 2 logits
            bag_logits = torch.cat(bag_predictions, dim=0)

            # Loss sur tous les volumes
            loss_teacher = self.criterion_teacher(bag_logits, bag_labels)

            # loss_teacher = -1. * (bag_labels * torch.log(bag_prediction[0, 1]+1e-5) + (1. - bag_labels) * torch.log(1. - bag_prediction[0, 1]+1e-5))

            self.optimizer_encoder.zero_grad()
            self.optimizer_teacherHead.zero_grad()
            loss_teacher.backward()
            self.optimizer_encoder.step()
            self.optimizer_teacherHead.step()

            # Probabilités pour les métriques transforme logit en probas
            bag_probs = torch.softmax(bag_logits.detach(), dim=1)
            # un score continue indiquant la probabilité d'appartenir à cette classe
            bag_label_pred.append(bag_probs[:, 1].cpu())

            # Récupération de toutes les attentions
            instance_attn = torch.cat(all_instance_attn, dim=0)
            patch_label_pred.append(instance_attn.cpu())

            # Garder uniquement les probas de la classe positive
            # Utilisation des vrais labels score 0 et 1
            bag_label_gt.append(bag_labels.cpu())

            total_loss+=loss_teacher.item()

            train_bar_teacher.set_postfix(
                loss=f"{loss_teacher.item():.4f}"
            )

        # Concaténation des prédictions de toute les epochs
        patch_label_pred = torch.cat(patch_label_pred)
        bag_label_pred = torch.cat(bag_label_pred)
        bag_label_gt = torch.cat(bag_label_gt)

        # Normalisation des scores d'attention
        self.estimated_AttnScore_norm_para_min = patch_label_pred.min()
        self.estimated_AttnScore_norm_para_max = patch_label_pred.max()

        # récupérer les score d'attention et les normaliser
        # patch_label_pred_normed = self.norm_AttnScore2Prob(
        #     patch_label_pred
        # )

        # AUC au niveau des volumes
        bag_auc_ByTeacher = cal_auc(
            bag_label_gt.reshape(-1),
            bag_label_pred.reshape(-1)
        )

        # print("patch_label_pred_normed",patch_label_pred_normed)
        train_teacher_loss = total_loss/len(loader)
        print(f"train_loss_teacher = {train_teacher_loss:.4f} | bag_auc_ByTeacher", bag_auc_ByTeacher)
        self.run.log({
            "Epoch" : epoch + 1,
            "train_loss_teacher" : train_teacher_loss,
            "bag_auc_ByTeacher" : bag_auc_ByTeacher,
        })

        return 0


    def norm_AttnScore2Prob(self, attn_score):
        prob = (attn_score - self.estimated_AttnScore_norm_para_min) / (self.estimated_AttnScore_norm_para_max - self.estimated_AttnScore_norm_para_min)
        return prob

    def optimize_student(self, epoch):

        self.model_encoder.eval()
        # for block in self.model_encoder.blocks[-1:]:
        #     block.train()
        # self.model_encoder.fc_norm.train()
        self.model_teacherHead.eval()
        self.model_studentHead.train()

        for param in self.model_encoder.parameters():
            param.requires_grad = False
    
        # for block in self.model_encoder.blocks[-1:]:
        #     for param in block.parameters():
        #         param.requires_grad = True
    
        # for param in self.model_encoder.fc_norm.parameters():
        #     param.requires_grad = True
    
        for param in self.model_teacherHead.parameters():
            param.requires_grad = False
    
        for param in self.model_studentHead.parameters():
            param.requires_grad = True

        # self.model_encoder.eval()
        # self.model_encoder.layer1.eval()
        # self.model_encoder.layer2.eval()
        # self.model_encoder.layer3.eval()
        # self.model_encoder.layer4.eval()
        # self.model_teacherHead.eval()
        # self.model_studentHead.train()

        # for param in self.model_encoder.parameters():
        #     param.requires_grad = False

        # for param in self.model_studentHead.parameters():
        #     param.requires_grad = True

        # for layer in [self.model_encoder.layer3, self.model_encoder.layer4]:
        #     for param in layer.parameters():
        #         param.requires_grad = True

        # for param in self.model_teacherHead.parameters():
        #     param.requires_grad = False
        ## optimize teacher with instance-dataloader
        # 1. change loader to instance-loader
        loader = self.train_instanceloader
        # 2. optimize
        patch_label_gt = torch.zeros([loader.dataset.__len__(), 1]).float().to(self.device)  # only for patch-label available dataset
        patch_label_pred = torch.zeros([loader.dataset.__len__(), 1]).float().to(self.device)
        bag_label_gt = torch.zeros([loader.dataset.__len__(), 1]).long().to(self.device)
        patch_corresponding_slide_idx = torch.zeros([loader.dataset.__len__(), 1]).long().to(self.device)

        train_bar_student = tqdm(
            loader,
            desc=f"Train Student {epoch + 1}/{self.num_epoch}"
        )

        total_loss = 0.0
        
        for iter, (data, label, selected) in enumerate(train_bar_student):
            # print("iter", iter)
            for i, j in enumerate(label):
                if torch.is_tensor(j):
                    label[i] = j.to(self.device)
            selected = selected

            data = data.to(self.device)

            # print(data.shape)

            # get teacher output of instance
            # feat = self.model_encoder(data)  
            feat = self.model_encoder.forward_features(data)  

            with torch.no_grad():
                _, _, _, instance_attn_score = self.model_teacherHead(feat, returnBeforeSoftMaxA=True)
                pseudo_instance_label = self.norm_AttnScore2Prob(instance_attn_score).clamp(min=1e-5, max=1-1e-5).squeeze(0)
                # set true negative patch label to [1, 0]
                # Si volume = 0 alors instances = 0
                pseudo_instance_label[label[1] == 0] = 0
            # # DEBUG: Assign GT patch label
            # pseudo_instance_label = label[0]
            # get student output of instance
            patch_prediction = self.model_studentHead(feat)
            patch_prediction = torch.softmax(patch_prediction, dim=1)

            # cal loss
            # loss_student = self.criterion_student(patch_prediction, pseudo_instance_label)
            
            loss_student = -1. * torch.mean(self.stu_loss_weight_neg * (1-pseudo_instance_label) * torch.log(patch_prediction[:, 0] + 1e-5) +
                                            (1-self.stu_loss_weight_neg) * pseudo_instance_label * torch.log(patch_prediction[:, 1] + 1e-5))
            
            self.optimizer_encoder.zero_grad()
            self.optimizer_studentHead.zero_grad()
            loss_student.backward()
            self.optimizer_encoder.step()
            self.optimizer_studentHead.step()

            total_loss+=loss_student.item()
            
            train_bar_student.set_postfix(
                loss=f"{loss_student.item():.4f}"
            )

            # probs_patch_prediction = torch.softmax(patch_prediction, dim=1)
            patch_corresponding_slide_idx[selected, 0] = label[2]
            patch_label_pred[selected, 0] = patch_prediction.detach()[:, 1]
            # patch_label_gt[selected, 0] = label[0]

            patch_label_gt[selected, 0] = pseudo_instance_label.detach()
            bag_label_gt[selected, 0] = label[1]

        # train_mae, train_mse = compare_teacher_student(
        #     patch_label_gt,
        #     patch_label_pred
        # )

        # cal bag-level auc
        # récupérer les porbas les plus élevés pour chaque bag et calculer sont AUC
        # Hypothèse si au moin un bscan à une forte probabilité alors tous les bscans ont cette proba
        bag_label_gt_coarse = []
        bag_label_prediction = []
        available_bag_idx = patch_corresponding_slide_idx.unique()
        for bag_idx_i in available_bag_idx:
            idx_same_bag_i = torch.where(patch_corresponding_slide_idx == bag_idx_i)
            if bag_label_gt[idx_same_bag_i].max() != bag_label_gt[idx_same_bag_i].max():
                raise
            bag_label_gt_coarse.append(bag_label_gt[idx_same_bag_i].max())
            bag_label_prediction.append(patch_label_pred[idx_same_bag_i].max())
        bag_label_gt_coarse = torch.tensor(bag_label_gt_coarse)
        bag_label_prediction = torch.tensor(bag_label_prediction)
        bag_auc_ByStudent = cal_auc(bag_label_gt_coarse.reshape(-1), bag_label_prediction.reshape(-1))

        train_student_loss = total_loss /len(loader)

        print(f"train_loss_student = {train_student_loss:.4f} | train_bag_AUC_byStudent {bag_auc_ByStudent}")

        self.run.log({
            "Epoch" : epoch + 1,
            "train_loss_student" : train_student_loss,
            "train_bag_AUC_byStudent" : bag_auc_ByStudent,
            # "MAE" : train_mae,
            # "mse" : train_mse,
        })

        return 0

    def evaluate_teacher(self, epoch):
        self.model_encoder.eval()
        self.model_teacherHead.eval()
        self.model_studentHead.eval()
        for param in self.model_encoder.parameters():
            param.requires_grad = False

        for param in self.model_studentHead.parameters():
            param.requires_grad = False

        for param in self.model_teacherHead.parameters():
            param.requires_grad = False
        ## optimize teacher with bag-dataloader
        # 1. change loader to bag-loader
        loader = self.test_bagloader
        # 2. optimize
        patch_label_gt = []
        patch_label_pred = []
        bag_label_gt = []
        bag_label_prediction_withAttnScore = []
        bag_label_prediction_withStudentPred = []

        val_bar = tqdm(
            loader,
            desc=f"Val Teacher {epoch + 1}/{self.num_epoch}"
        )

        total_loss_teacher = 0.0
        total_loss_student = 0.0
        
        for iter, batch in enumerate(val_bar):
            # for i, j in enumerate(label):
            #     if torch.is_tensor(j):
            #         label[i] = j.to(self.dev)
            data = batch["images"].to(self.device)
            bag_labels = batch["bag_labels"].to(self.device)
            instance_labels = batch["instance_labels"].to(self.device)
            bag_ids = batch["bag_ids"].to(self.device)
            scan_indices = batch["scan_indices"].to(self.device)
        
            with torch.no_grad():
                # feat = self.model_encoder(data)
                feat = self.model_encoder.forward_features(data)  
                
                ## In evaluation: replace Attention Scores with student prediction
                # bag_prediction, _, _, instance_attn_score = self.model_teacherHead(feat, returnBeforeSoftMaxA=True, scores_replaceAS=None)
                # bag_prediction = torch.softmax(bag_prediction, 1)
                bags_prediction_withAttnScore = []
                bags_prediction_withStudentPred = []
                instances_attn_score = []
                for idx in range(bag_labels.shape[0]):
                    mask = bag_ids == idx
    
                    feature_bag = feat[mask]
    
                    # patch_prediction_byStudent = self.model_studentHead(feature_bag)[:, 1].unsqueeze(0) # prediction instance que pour les positifs
                    # A : logits
                    student_logits = self.model_studentHead(feature_bag)
                    patch_prediction_byStudent = student_logits[:, 1].unsqueeze(0)

                    # B : probabilités
                    # student_probs = torch.softmax(student_logits, dim=1)
                    # patch_prediction_byStudent = student_probs[:, 1].unsqueeze(0)

                    bag_prediction_withAttnScore, _, _, instance_attn_score = self.model_teacherHead(feature_bag, returnBeforeSoftMaxA=True, scores_replaceAS=None)
                    bag_prediction_withStudentPred, _, _, _ = self.model_teacherHead(feature_bag, returnBeforeSoftMaxA=True, scores_replaceAS=patch_prediction_byStudent)
    
                    bags_prediction_withAttnScore.append(bag_prediction_withAttnScore)
                    bags_prediction_withStudentPred.append(bag_prediction_withStudentPred)
                    instances_attn_score.append(instance_attn_score)

                
            # Prédictions de tous les volumes [B,2] car 2 logits
            bags_prediction_withAttnScore = torch.cat(bags_prediction_withAttnScore, dim=0)
            bags_prediction_withStudentPred = torch.cat(bags_prediction_withStudentPred, dim=0)
            instances_attn_score = torch.cat(instances_attn_score, dim=0)

            # Loss sur tous les volumes
            # Cross entropy
            # Manual Binary cross entropy
            loss_teacher = self.criterion_teacher(bags_prediction_withAttnScore, bag_labels)
            loss_student = self.criterion_teacher(bags_prediction_withStudentPred, bag_labels)

            # Softmax
            bag_prediction_withAttnScore = torch.softmax(bag_prediction_withAttnScore, 1)
            bag_prediction_withStudentPred = torch.softmax(bag_prediction_withStudentPred, 1)

            patch_label_pred.append(instances_attn_score.detach().squeeze(0))
            patch_label_gt.append(instance_labels.squeeze(0))

            # print(len(patch_label_pred))
            # print(len(patch_label_gt))
            bag_label_prediction_withAttnScore.append(bags_prediction_withAttnScore.detach()[:, 1])
            bag_label_prediction_withStudentPred.append(bags_prediction_withStudentPred.detach()[:, 1])
            bag_label_gt.append(bag_labels)

            total_loss_teacher += loss_teacher.item()
            total_loss_student += loss_student.item()

        patch_label_pred = torch.cat(patch_label_pred)
        patch_label_gt = torch.cat(patch_label_gt)
        
        bag_label_prediction_withAttnScore = torch.cat(bag_label_prediction_withAttnScore, dim=0)
        bag_label_prediction_withStudentPred = torch.cat(bag_label_prediction_withStudentPred, dim=0)
        bag_label_gt = torch.cat(bag_label_gt)

        # patch_label_pred_normed = (patch_label_pred - patch_label_pred.min()) / (patch_label_pred.max() - patch_label_pred.min())
        # print(patch_label_pred_normed.shape)
        # print("patch_label_gt",patch_label_gt)
        # instance_auc_ByTeacher = cal_auc(patch_label_gt.reshape(-1), patch_label_pred_normed.reshape(-1))
        bag_auc_ByTeacher_withAttnScore = cal_auc(bag_label_gt.reshape(-1), bag_label_prediction_withAttnScore.reshape(-1))
        bag_auc_ByTeacher_withStudentPred = cal_auc(bag_label_gt.reshape(-1), bag_label_prediction_withStudentPred.reshape(-1))

        # print('test_instance_AUC_byTeacher', instance_auc_ByTeacher)
        val_loss_teacher = total_loss_teacher / len(loader)
        val_loss_student = total_loss_student / len(loader)
        # Dans le cas ou on a un batch_size tout seul
        # batch_size = bag_labels.size(0)

        # total_loss_teacher += loss_teacher.item() * batch_size
        # total_loss_student += loss_student.item() * batch_size

        # total_bags += batch_size
        auc = 0.5 * bag_auc_ByTeacher_withAttnScore + 0.5 * bag_auc_ByTeacher_withStudentPred   # ou seulement auc_student
        score = auc - 0.1 * val_loss_student           # la loss sert de départage léger

        print(f"score {score}, val_loss_byTeacher {val_loss_teacher:.4f} | val_loss_byTeacher_withStudentPred {val_loss_student:.4f} | test_bag_AUC_byTeacher {bag_auc_ByTeacher_withAttnScore} | test_bag_AUC_byTeacher_withStudentPred {bag_auc_ByTeacher_withStudentPred}")
        self.run.log({
            "Epoch" : epoch + 1,
            "val_loss_byTeacher" : val_loss_teacher,
            "val_loss_byTeacher_withStudentPred" : val_loss_student,
            "test_bag_AUC_byTeacher" : bag_auc_ByTeacher_withAttnScore,
            "test_bag_AUC_byTeacher_withStudentPred" : bag_auc_ByTeacher_withStudentPred,
        })
        return val_loss_teacher, val_loss_student, bag_auc_ByTeacher_withAttnScore, bag_auc_ByTeacher_withStudentPred, score

    def evaluate_student(self, epoch):
        self.model_encoder.eval()
        self.model_studentHead.eval()
        for param in self.model_encoder.parameters():
            param.requires_grad = False

        for param in self.model_studentHead.parameters():
            param.requires_grad = False

        for param in self.model_teacherHead.parameters():
            param.requires_grad = False
        ## optimize teacher with instance-dataloader
        # 1. change loader to instance-loader
        loader = self.test_instanceloader
        # 2. optimize
        patch_label_gt = torch.zeros([loader.dataset.__len__(), 1]).float().to(self.device)  # only for patch-label available dataset
        patch_label_pred = torch.zeros([loader.dataset.__len__(), 1]).float().to(self.device)
        bag_label_gt = torch.zeros([loader.dataset.__len__(), 1]).long().to(self.device)
        patch_corresponding_slide_idx = torch.zeros([loader.dataset.__len__(), 1]).long().to(self.device)

        val_bar = tqdm(
            loader,
            desc=f"Val Student {epoch + 1}/{self.num_epoch}"
        )

        total_loss = 0.0
        
        for iter, (data, label, selected) in enumerate(val_bar):
            for i, j in enumerate(label):
                if torch.is_tensor(j):
                    label[i] = j.to(self.device)
            selected = selected

            data = data.to(self.device)

            # get student output of instance
            with torch.no_grad():
                # feat = self.model_encoder(data)  
                feat = self.model_encoder.forward_features(data)  

                _, _, _, instance_attn_score = self.model_teacherHead(feat, returnBeforeSoftMaxA=True)
                pseudo_instance_label = self.norm_AttnScore2Prob(instance_attn_score).clamp(min=1e-5, max=1-1e-5).squeeze(0)
                # set true negative patch label to [1, 0]
                # Si volume = 0 alors instances = 0
                pseudo_instance_label[label[1] == 0] = 0

                
                patch_prediction = self.model_studentHead(feat)
                patch_prediction = torch.softmax(patch_prediction, dim=1)

            # cal loss
            # loss_student = self.criterion_student(patch_prediction, pseudo_instance_label)
            loss_student = -1. * torch.mean(self.stu_loss_weight_neg * (1-pseudo_instance_label) * torch.log(patch_prediction[:, 0] + 1e-5) +
                        (1-self.stu_loss_weight_neg) * pseudo_instance_label * torch.log(patch_prediction[:, 1] + 1e-5))

            # probs_patch_prediction = torch.softmax(patch_prediction, dim=1)
            patch_corresponding_slide_idx[selected, 0] = label[2]
            patch_label_pred[selected, 0] = patch_prediction.detach()[:, 1]
            # patch_label_gt[selected, 0] = label[0]
            patch_label_gt[selected, 0] = pseudo_instance_label.detach()
            bag_label_gt[selected, 0] = label[1]

            total_loss += loss_student.item()

        # print("patch_label_gt", patch_label_gt)
        # print("patch_label_pred", patch_label_pred)
        # print("bag_label_gt", bag_label_gt)
        # print("patch_corresponding_slide_idx", patch_corresponding_slide_idx)

        # instance_auc_ByStudent = cal_auc(patch_label_gt.reshape(-1), patch_label_pred.reshape(-1))
        # print('test_instance_AUC_byStudent', instance_auc_ByStudent, epoch)

        # val_mae, val_mse = compare_teacher_student(
        #     patch_label_gt,
        #     patch_label_pred
        # )

        val_loss_student = total_loss/len(loader)
        
        # cal bag-level auc
        bag_label_gt_coarse = []
        bag_label_prediction = []
        available_bag_idx = patch_corresponding_slide_idx.unique()
        for bag_idx_i in available_bag_idx:
            idx_same_bag_i = torch.where(patch_corresponding_slide_idx == bag_idx_i)
            if bag_label_gt[idx_same_bag_i].max() != bag_label_gt[idx_same_bag_i].max():
                raise
            bag_label_gt_coarse.append(bag_label_gt[idx_same_bag_i].max())
            bag_label_prediction.append(patch_label_pred[idx_same_bag_i].max())
        bag_label_gt_coarse = torch.tensor(bag_label_gt_coarse)
        bag_label_prediction = torch.tensor(bag_label_prediction)
        bag_auc_ByStudent = cal_auc(bag_label_gt_coarse.reshape(-1), bag_label_prediction.reshape(-1))

        # print(f"val_instance_loss_student {val_loss_student:.4f} | test_bag_AUC_byStudent {bag_auc_ByStudent} | MAE: {val_mae:.4f} | MSE: {val_mse:.4f}")
        print(f"val_instance_loss_student {val_loss_student:.4f} | test_bag_AUC_byStudent {bag_auc_ByStudent}")
        self.run.log({
            "Epoch" : epoch + 1,
            "val_loss_student" : val_loss_student,
            "test_bag_AUC_byStudent" : bag_auc_ByStudent,
            # "mae" : val_mae,
            # "mse" : val_mse,
        })
        return 0

