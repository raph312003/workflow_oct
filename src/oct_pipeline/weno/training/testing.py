import os
import torch
from tqdm import tqdm

from sklearn.metrics import f1_score, accuracy_score
# from src.oct_pipeline.display import show_oct_cam_retfound, show_oct_cam_resnet
from src.oct_pipeline.weno.display import show_oct_cam_resnet, show_oct_cam_retfound
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import gc
from src.oct_pipeline.weno.utliz import cal_auc
# Calcul des métriques
from sklearn.metrics import f1_score, accuracy_score

def print_mps_memory(patient_id):

    if torch.backends.mps.is_available():

        torch.mps.synchronize()

        allocated = torch.mps.current_allocated_memory() / 1024**3
        driver = torch.mps.driver_allocated_memory() / 1024**3

        print(
            f"Patient {patient_id} | "
            f"Allocated: {allocated:.2f} GB | "
            f"Driver: {driver:.2f} GB"
        )

# def clear_cam(cam):
#     # libère le graphe gardé par pytorch_grad_cam
#     if hasattr(cam, "outputs"):
#         cam.outputs = None
#     ag = cam.activations_and_grads
#     ag.activations.clear()
#     ag.gradients.clear()

# def free_mps():
#     gc.collect()
#     if torch.backends.mps.is_available():
#         torch.mps.synchronize()
#         torch.mps.empty_cache()

def norm_AttnScore2Prob(self, attn_score):
    prob = (attn_score - self.estimated_AttnScore_norm_para_min) / (self.estimated_AttnScore_norm_para_max - self.estimated_AttnScore_norm_para_min)
    return prob


def weno_testing_all(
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
    checkpoint_dir,
    arch,
    target_layer
):

    os.makedirs(checkpoint_dir, exist_ok=True)

    # model.load_state_dict(best_weights_udmil)
    model_encoder.eval()
    model_teacherHead.eval()
    model_studentHead.eval()

    list_teacher_bag_pred_withAttnScore = []
    list_teacher_bag_pred_withStudentPred = []
    list_teacher_instance_label_pred = []
    list_bag_label_gt = []

    list_b_teacher_bag_pred_withAttnScore = []
    list_b_teacher_bag_pred_withStudentPred = []
    list_b_bag_label_gt = []
    list_student_patch_preds_byStudents = []


    with torch.no_grad():

        # ----------- Teacher test -----------
        for iter, batch in enumerate(test_loader_bag):
            

            data = batch["images"].to(device)
            bag_labels = batch["bag_labels"].to(device)
            instance_labels = batch["instance_labels"].to(device)
            bag_ids = batch["bag_ids"].to(device)
            scan_indices = batch["scan_indices"].to(device)
            patient_id = batch["patient_ids"]#.to(device)
            volume_ids = batch["volume_ids"]
            ps = batch["pixel_spacing"]#.to(device)

            if arch == "ViT-Retfound":
                feat = model_encoder.forward_features(data)
            elif arch == "CNN-Resnet18":
                feat = model_encoder(data)
            else:
                raise NotImplementedError(
                    f"Architecture non supportée : {arch}"
                )
            # feat = model_encoder.forward_features(data)     

            bag_prediction_withAttnScores = []
            bag_prediction_withStudentPreds = []
            all_instance_attns = []
            patch_prediction_byStudents = []

            for idx in range(bag_labels.shape[0]):
                mask = bag_ids == idx

                feature_bag = feat[mask]

                patch_prediction_byStudent = model_studentHead(feature_bag)# prediction instance que pour les positifs
                positive_patch_prediction_byStudent = patch_prediction_byStudent[:, 1].unsqueeze(0)
                bag_prediction_withAttnScore, _, _, instance_attn_score = model_teacherHead(feature_bag, returnBeforeSoftMaxA=True, scores_replaceAS=None)
                bag_prediction_withStudentPred, _, _, _ = model_teacherHead(feature_bag, returnBeforeSoftMaxA=True, scores_replaceAS=positive_patch_prediction_byStudent)

                bag_prediction_withAttnScores.append(bag_prediction_withAttnScore)
                bag_prediction_withStudentPreds.append(bag_prediction_withStudentPred)
                all_instance_attns.append(instance_attn_score)
                patch_prediction_byStudents.append(patch_prediction_byStudent)

            bag_logits_withAttnScore = torch.cat(bag_prediction_withAttnScores, dim=0)
            bag_logits_withStudentPred = torch.cat(bag_prediction_withStudentPreds, dim=0)
            patch_logits_byStudents = torch.cat(patch_prediction_byStudents, dim=0)

            bag_probs_withAttnScore = torch.softmax(bag_logits_withAttnScore.detach(), dim=1)
            bag_probs_withStudentPred = torch.softmax(bag_logits_withStudentPred.detach(), dim=1)
            patch_probs_byStudents = torch.softmax(patch_logits_byStudents.detach(), dim=1)
            # print("iter", iter, "frames", data.shape[0])
            # print("bag_probs_withAttnScore", bag_probs_withAttnScore)
            # print("bag_probs_withStudentPred", bag_probs_withStudentPred)

            if arch == "CNN-Resnet18":
                with torch.enable_grad():
                    relevance_cam_teacher = relevance_teacher.rwcam_instance(data, target_class=1, mode=target_layer)
                    relevance_cam_student = relevance_student.rwcam_instance(data, target_class=1, mode=target_layer)
                # print("relevance_cam_student",type(relevance_cam_student))
                # print("relevance_cam_teacher",type(relevance_cam_teacher))

            instance_attn = torch.cat(all_instance_attns, dim=0)
            list_teacher_instance_label_pred.append(instance_attn.cpu())

            # un score continue indiquant la probabilité d'appartenir à cette classe
            list_teacher_bag_pred_withAttnScore.append(bag_probs_withAttnScore[:, 1].cpu())
            list_teacher_bag_pred_withStudentPred.append(bag_probs_withStudentPred[:, 1].cpu())
            list_bag_label_gt.append(bag_labels.cpu())
            list_student_patch_preds_byStudents.append(patch_probs_byStudents[:, 1].cpu())

            # un score binaire indiquant la probabilité d'appartenir à cette classe
            predictions_withAttnScore =  (bag_probs_withAttnScore[:, 1].cpu() >= 0.5).int() #torch.argmax(bag_probs_withAttnScore.cpu(), dim=1) argmax ou >= 0.5 pareil
            predictions_withStudentPred = (bag_probs_withStudentPred[:, 1].cpu() >= 0.5).int() #torch.argmax(bag_probs_withStudentPred.cpu(), dim=1) argmax ou >= 0.5 pareil
            predictions_student_patch = (patch_probs_byStudents[:, 1].cpu() >= 0.5).int()
            bag_labels_gt = bag_labels.cpu() #(bag_labels.cpu()>= 0.5).int()

            list_b_teacher_bag_pred_withAttnScore.append(predictions_withAttnScore)
            list_b_teacher_bag_pred_withStudentPred.append(predictions_withStudentPred)
            list_b_bag_label_gt.append(bag_labels_gt)


            if arch == "ViT-Retfound":
                show_oct_cam_retfound(
                    cube=data,
                    cam_teacher=cam_teacher,
                    cam_student=cam_student,
                    cam_teacher_wstudent=cam_teacher_wstudent,
                    patient_dir=checkpoint_dir,
                    bag_labels_gt=bag_labels_gt,
                    predictions_withAttnScore=predictions_withAttnScore,
                    predictions_withStudentPred=predictions_withStudentPred,
                    predictions_student_patch=predictions_student_patch,
                    patient_id=patient_id,
                    volume_ids=volume_ids,
                    ps=ps,
                )
            
            elif arch == "CNN-Resnet18":
                show_oct_cam_resnet(
                    cube=data,
                    cam_teacher=cam_teacher,
                    cam_student=cam_student,
                    cam_teacher_wstudent=cam_teacher_wstudent,
                    relevance_cam_teacher=relevance_cam_teacher,
                    relevance_cam_student=relevance_cam_student,
                    patient_dir=checkpoint_dir,
                    bag_labels_gt=bag_labels_gt,
                    predictions_withAttnScore=predictions_withAttnScore,
                    predictions_withStudentPred=predictions_withStudentPred,
                    predictions_student_patch=predictions_student_patch,
                    patient_id=patient_id,
                    volume_ids=volume_ids,
                    ps=ps,
                )
            else:
                raise NotImplementedError(
                    f"Architecture non supportée : {arch}"
                )
            
        # Pred & Gt for every testind set
        t_teacher_bag_pred_withAttnScore = torch.cat(list_teacher_bag_pred_withAttnScore)
        t_teacher_bag_pred_withStudentPred = torch.cat(list_teacher_bag_pred_withStudentPred)
        t_bag_label_gt = torch.cat(list_bag_label_gt)
        t_teacher_instance_label_pred=torch.cat(list_teacher_instance_label_pred)

        bag_auc_ByTeacher_withAttnScore = cal_auc(t_bag_label_gt.reshape(-1), t_teacher_bag_pred_withAttnScore.reshape(-1))
        bag_auc_ByTeacher_withStudentPred = cal_auc(t_bag_label_gt.reshape(-1), t_teacher_bag_pred_withStudentPred.reshape(-1))
        print("bag_auc_ByTeacher_withAttnScore", bag_auc_ByTeacher_withAttnScore)
        print("bag_auc_ByTeacher_withStudentPred", bag_auc_ByTeacher_withStudentPred)

        # ----------- Student test -----------

        # patch_label_gt = torch.zeros([test_loader_instance.dataset.__len__(), 1]).float().to(device)  # only for patch-label available dataset
        # patch_label_pred = torch.zeros([test_loader_instance.dataset.__len__(), 1]).float().to(device)
        # bag_label_gt = torch.zeros([test_loader_instance.dataset.__len__(), 1]).long().to(device)
        # patch_corresponding_slide_idx = torch.zeros([test_loader_instance.dataset.__len__(), 1]).long().to(device)

        # for iter, (data, label, selected) in enumerate(test_loader_instance):
        #     for i, j in enumerate(label):
        #         if torch.is_tensor(j):
        #             label[i] = j.to(device)
        #     selected = selected

        #     data = data.to(device)
        #     # get teacher output of instance
        #     feat = model_encoder(data)
            
        #     _, _, _, instance_attn_score = model_teacherHead(feat, returnBeforeSoftMaxA=True)
        #     pseudo_instance_label = norm_AttnScore2Prob(instance_attn_score).clamp(min=1e-5, max=1-1e-5).squeeze(0)
        #     # set true negative patch label to [1, 0]
        #     # Si volume = 0 alors instances = 0
        #     pseudo_instance_label[label[1] == 0] = 0
        #     # # DEBUG: Assign GT patch label
        #     # pseudo_instance_label = label[0]
        #     # get student output of instance
        #     patch_prediction = model_studentHead(feat)
        #     patch_prediction = torch.softmax(patch_prediction, dim=1)

        #     patch_corresponding_slide_idx[selected, 0] = label[2]
        #     patch_label_pred[selected, 0] = patch_prediction.detach()[:, 1]
        #     # patch_label_gt[selected, 0] = label[0]

        #     patch_label_gt[selected, 0] = pseudo_instance_label.detach()
        #     bag_label_gt[selected, 0] = label[1]

        #     # Génération des deux Grad-CAM
            
    all_labels_withAttnScore = list_b_teacher_bag_pred_withAttnScore
    all_predictions_teacher = list_b_bag_label_gt

    all_labels_withStudentPred = list_b_teacher_bag_pred_withStudentPred
    all_predictions_student = list_b_bag_label_gt

    # print("list_teacher_bag_pred_withAttnScore", list_b_teacher_bag_pred_withAttnScore)
    # print("list_bag_label_gt", list_b_bag_label_gt)
    # print("list_teacher_bag_pred_withStudentPred", list_b_teacher_bag_pred_withStudentPred)

    f1_withAttnScore = f1_score(
        all_predictions_teacher,
        all_labels_withAttnScore,
        zero_division=0
    )

    accuracy_withAttnScore = accuracy_score(
        all_predictions_teacher,
        all_labels_withAttnScore,
    )

    cm_withAttnScore = confusion_matrix(
        all_predictions_teacher,
        all_labels_withAttnScore,
        labels=[0, 1]
    )

    disp_withAttnScore = ConfusionMatrixDisplay(
        confusion_matrix=cm_withAttnScore,
        display_labels=["Negative (0)", "Positive (1)"]
    )

    f1_withStudentPred = f1_score(
        all_predictions_student,
        all_labels_withStudentPred,
        zero_division=0
    )

    accuracy_withStudentPred= accuracy_score(
        all_predictions_student,
        all_labels_withStudentPred,
    )

    cm_withStudentPred = confusion_matrix(
        all_predictions_student,
        all_labels_withStudentPred,
        labels=[0, 1]
    )

    disp_withStudentPred = ConfusionMatrixDisplay(
        confusion_matrix=cm_withStudentPred,
        display_labels=["Negative (0)", "Positive (1)"]
    )

    print("f1_withAttnScore",f1_withAttnScore)
    print("accuracy_withStudentPred",accuracy_withAttnScore)

    disp_withAttnScore.plot(cmap="Blues", values_format="d")

    plt.title("Confusion Matrix Teacher withAttnScore")
    plt.tight_layout()
    plt.show()

    print("f1_withStudentPred",f1_withStudentPred)
    print("accuracy_withAttnScore",accuracy_withStudentPred)

    disp_withStudentPred.plot(cmap="Blues", values_format="d")

    plt.title("Confusion Matrix Teachern withStudentPred")
    plt.tight_layout()
    plt.show()
