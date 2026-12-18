import matplotlib.pyplot as plt
import torch
import numpy as np
import os
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import cv2 
import gc

# class PositiveTarget:
#     def __call__(self, model_output):
#         return model_output[0]

# class NegativeTarget:
#     def __call__(self, model_output):
#         return -model_output[0]

class BinaryMarginTarget:
    def __call__(self, model_output):
        return model_output[1] - model_output[0]

from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

def clear_cam(cam):
    # libère le graphe gardé par pytorch_grad_cam
    if hasattr(cam, "outputs"):
        cam.outputs = None
    ag = cam.activations_and_grads
    ag.activations.clear()
    ag.gradients.clear()

def free_mps():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()



def select_uniform_slices(n, n_slices=5):
    """
    Sélectionne uniformément n_slices B-scans parmi n B-scans.
    Inclut toujours le premier et le dernier B-scan.
    """
    if n_slices <= 0:
        raise ValueError("n_slices doit être supérieur à 0")

    if n_slices >= n:
        return list(range(n))

    idx = np.linspace(0, n - 1, n_slices, dtype=int)

    return idx.tolist()

def tensor2image(x, i=0, p=99):
    x = x[i, 0].detach().cpu().float().clamp(min=0).numpy()
    x = cv2.resize(x, (224, 224), interpolation=cv2.INTER_LINEAR)
    x = np.clip(x / (np.percentile(x, p) + 1e-8), 0, 1)
    return x


def show_oct_cam_resnet(
    cube,
    cam_teacher,
    cam_student,
    cam_teacher_wstudent,
    relevance_cam_teacher,
    relevance_cam_student,
    patient_dir,
    bag_labels_gt,
    predictions_withAttnScore,
    predictions_withStudentPred,
    predictions_student_patch,
    patient_id,
    volume_ids,
    ps,


):

    prediction_bags_withAttnScore = predictions_withAttnScore.cpu().item() if torch.is_tensor(predictions_withAttnScore) else predictions_withAttnScore
    prediction_bags_withStudentPred = predictions_withStudentPred.cpu().item() if torch.is_tensor(predictions_withStudentPred) else predictions_withStudentPred
    # predictions_student_patch = predictions_student_patch.cpu().item() if torch.is_tensor(predictions_withStudentPred) else predictions_withStudentPred

    n = cube.shape[0]

    idx = select_uniform_slices(n, n_slices=15)
    #flattent list
    ps = [item for sublist in ps for item in sublist]
    # patient_id = [item for sublist in patient_id for item in sublist]
    # volume_ids = [item for sublist in volume_ids for item in sublist]
    asp = (ps[0] / ps[1]) if ps else "auto"

    with torch.enable_grad():
        N = cube.shape[0]
        # Ce qui a poussé le modèle vers la classe k
        targets = [ClassifierOutputTarget(1)] * N
        # targets = [BinaryMarginTarget] * N

        grayscale_cam_withAttnScore = cam_teacher(
            input_tensor=cube,
            targets=targets
        )

        grayscale_cam_withStudentPred = cam_teacher_wstudent(
            input_tensor=cube,
            targets=targets
        )

        cams_student = cam_student(
            input_tensor=cube, 
            targets=targets
        ) 

    prediction_volume = int(torch.any(predictions_student_patch == 1).item())

    print(
        "Patient_id", volume_ids,
        "prediction_volume_with_1_positive_instance", prediction_volume
    )

    for i in range(cube.shape[0]):
        prediction_instance = predictions_student_patch[i]
        print(
            "Patient_id", volume_ids,
            "prediction_instance", int(prediction_instance)
        )

    fig, axes = plt.subplots(
        len(idx),
        7,#5 6
        figsize=(18, 4 * len(idx))
    )

    if len(idx) == 1:
        axes = axes[np.newaxis, :]

    for row, i_n in enumerate(idx):

        # Image OCT
        bscan = cube[i_n, 0].detach().cpu().numpy()

        # CAM correspondante
        cam_instance_withAttnScore = grayscale_cam_withAttnScore[i_n]
        cam_instance_withStudentPred = grayscale_cam_withStudentPred[i_n]
        cam_instance_StudentPred = cams_student[i_n]
        # print(cam)
        
        relevance_cam_teacher_1 = tensor2image(relevance_cam_teacher, i_n)
        relevance_cam_student_1 = tensor2image(relevance_cam_student, i_n)

        # pred_i = instance_preds[i_n]

        # Seuils pour les masques
        threshold = 0.8

        # mask_0 = (cam_0 >= threshold).astype(np.uint8)
        # mask_1 = (cam_1 >= threshold).astype(np.uint8)
        mask = (relevance_cam_teacher_1 >= threshold).astype(np.uint8)

        # Original
        axes[row, 0].imshow(
            bscan,
            cmap="gray",
            aspect=asp
        )
        axes[row, 0].set_title(f"OCT - B-scan {i_n}")
        axes[row, 0].axis("off")

        # Grad-CAM Target 0
        axes[row, 1].imshow(
            bscan,
            cmap="gray",
            aspect=asp
        )
        axes[row, 1].imshow(
            cam_instance_withAttnScore,
            cmap="jet",
            alpha=0.5,
            vmin=0,
            vmax=1,
            aspect=asp
        )
        axes[row, 1].set_title(f"Grad-CAM, wAttnScore : {prediction_bags_withAttnScore}")
        axes[row, 1].axis("off")

        axes[row, 2].imshow(
            bscan,
            cmap="gray",
            aspect=asp
        )
        axes[row, 2].imshow(
            cam_instance_withStudentPred,
            cmap="jet",
            alpha=0.5,
            vmin=0,
            vmax=1,
            aspect=asp
        )
        axes[row, 2].set_title(f"Grad-CAM, wStudentPred : {prediction_bags_withStudentPred}")
        axes[row, 2].axis("off")

        axes[row, 3].imshow(
            bscan,
            cmap="gray",
            aspect=asp
        )
        axes[row, 3].imshow(
            cam_instance_StudentPred,
            cmap="jet",
            
            alpha=0.5,
            vmin=0,
            vmax=1,
            aspect=asp
        )
        axes[row, 3].set_title(f"Grad-CAM, StudentPred : {predictions_student_patch[i_n]}")
        axes[row, 3].axis("off")

        axes[row, 4].imshow(
            bscan,
            cmap="gray",
            aspect=asp
        )
        axes[row, 4].imshow(
            relevance_cam_teacher_1,
            cmap="jet",
            alpha=0.5,
            vmin=0,
            vmax=1,
            aspect=asp
        )
        axes[row, 4].set_title(f"Relevant teacher : {prediction_bags_withStudentPred}")
        axes[row, 4].axis("off")

        axes[row, 5].imshow(
            bscan,
            cmap="gray",
            aspect=asp
        )
        axes[row, 5].imshow(
            relevance_cam_student_1,
            cmap="jet",
            alpha=0.5,
            vmin=0,
            vmax=1,
            aspect=asp
        )
        axes[row, 5].set_title(f"Relevant student : {predictions_student_patch[i_n]}")
        axes[row, 5].axis("off")

        #Masque Target 0
        axes[row, 6].imshow(
            mask,
            cmap="gray",
            aspect=asp
        )
        axes[row, 6].set_title(f"Mask from Relevant teacher")
        axes[row, 6].axis("off")

    fig.suptitle(
        f"OPT - Volume {int(patient_id[0])} | Patient {patient_id}\n"
        # f"Shape={cube.shape} | "
        f"Label={int(bag_labels_gt[0])} | "
        f"Prediction={prediction_bags_withAttnScore} | "
        f"Prediction={prediction_bags_withStudentPred} | "
        f"Spacing={ps}"
    )

    plt.tight_layout()

    fig.savefig(
        os.path.join(
            patient_dir,
            f"OPT_cam_{int(patient_id[0])}_{volume_ids}_label_{int(bag_labels_gt[0])}_pred_wAttnScore{prediction_bags_withAttnScore}_wStudentPred{prediction_bags_withStudentPred}.png"
            # f"OPT_cam_{id_p}_{id_v}_label_{bag_labels_gt}_pred_{prediction_bags_withAttnScore}.png"
        ),
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def show_oct_cam_retfound(
    cube,
    cam_teacher,
    cam_student,
    cam_teacher_wstudent,
    patient_dir,
    bag_labels_gt,
    predictions_withAttnScore,
    predictions_withStudentPred,
    predictions_student_patch,
    patient_id,
    volume_ids,
    ps,

):

    prediction_bags_withAttnScore = predictions_withAttnScore.cpu().item() if torch.is_tensor(predictions_withAttnScore) else predictions_withAttnScore
    prediction_bags_withStudentPred = predictions_withStudentPred.cpu().item() if torch.is_tensor(predictions_withStudentPred) else predictions_withStudentPred
    # predictions_student_patch = predictions_student_patch.cpu().item() if torch.is_tensor(predictions_withStudentPred) else predictions_withStudentPred

    n = cube.shape[0]

    idx = select_uniform_slices(n, n_slices=15)
    #flattent list
    ps = [item for sublist in ps for item in sublist]
    # patient_id = [item for sublist in patient_id for item in sublist]
    # volume_ids = [item for sublist in volume_ids for item in sublist]
    asp = (ps[0] / ps[1]) if ps else "auto"

    with torch.enable_grad():
        N = cube.shape[0]
        # Ce qui a poussé le modèle vers la classe k
        targets = [ClassifierOutputTarget(1)] * N
        # targets = [BinaryMarginTarget] * N

        # grayscale_cam_withAttnScore = cam_teacher(
        #     input_tensor=cube,
        #     targets=targets
        # )

        grayscale_cam_withStudentPred = cam_teacher_wstudent(
            input_tensor=cube,
            targets=targets
        )

        # cams_student = cam_student(
        #     input_tensor=cube, 
        #     targets=targets
        # ) 

        clear_cam(cam_teacher_wstudent)
        
        free_mps()

    prediction_volume = int(torch.any(predictions_student_patch == 1).item())

    print(
        "Patient_id", volume_ids,
        "prediction_volume_with_1_positive_instance", prediction_volume
    )

    for i in range(cube.shape[0]):
        prediction_instance = predictions_student_patch[i]
        print(
            "Patient_id", volume_ids,
            "prediction_instance", int(prediction_instance)
        )

    fig, axes = plt.subplots(
        len(idx),
        2,#5 6
        figsize=(18, 4 * len(idx))
    )

    if len(idx) == 1:
        axes = axes[np.newaxis, :]

    for row, i_n in enumerate(idx):

        # Image OCT
        bscan = cube[i_n, 0].detach().cpu().numpy()

        # CAM correspondante
        # cam_instance_withAttnScore = grayscale_cam_withAttnScore[i_n]
        cam_instance_withStudentPred = grayscale_cam_withStudentPred[i_n]
        # cam_instance_StudentPred = cams_student[i_n]
        # print(cam)

        # pred_i = instance_preds[i_n]

        # Seuils pour les masques
        threshold = 0.8

        # mask_0 = (cam_0 >= threshold).astype(np.uint8)
        # mask_1 = (cam_1 >= threshold).astype(np.uint8)
        # mask = (cam_instance_withAttnScore >= threshold).astype(np.uint8)

        # Original
        axes[row, 0].imshow(
            bscan,
            cmap="gray",
            aspect=asp
        )
        axes[row, 0].set_title(f"OCT - B-scan {i_n}")
        axes[row, 0].axis("off")

        # Grad-CAM Target 0
        # axes[row, 1].imshow(
        #     bscan,
        #     cmap="gray",
        #     aspect=asp
        # )
        # axes[row, 1].imshow(
        #     cam_instance_withAttnScore,
        #     cmap="jet",
        #     alpha=0.5,
        #     vmin=0,
        #     vmax=1,
        #     aspect=asp
        # )
        # axes[row, 1].set_title(f"Grad-CAM, cam_instance_withAttnScore -> {prediction_bags_withAttnScore}")
        # axes[row, 1].axis("off")

        axes[row, 1].imshow(
            bscan,
            cmap="gray",
            aspect=asp
        )
        axes[row, 1].imshow(
            cam_instance_withStudentPred,
            cmap="jet",
            alpha=0.5,
            vmin=0,
            vmax=1,
            aspect=asp
        )
        axes[row, 1].set_title(f"Grad-CAM, cam_instance_withStudentPred -> {prediction_bags_withStudentPred}")
        axes[row, 1].axis("off")

        # axes[row, 3].imshow(
        #     bscan,
        #     cmap="gray",
        #     aspect=asp
        # )
        # axes[row, 3].imshow(
        #     cam_instance_StudentPred,
        #     cmap="jet",
            
        #     alpha=0.5,
        #     vmin=0,
        #     vmax=1,
        #     aspect=asp
        # )
        # axes[row, 3].set_title(f"Grad-CAM, cam_instance_StudentPred -> {predictions_student_patch[i_n]}")
        # axes[row, 3].axis("off")

        # axes[row, 4].imshow(
        #     bscan,
        #     cmap="gray",
        #     aspect=asp
        # )

        # Masque Target 0
        # axes[row, 5].imshow(
        #     mask,
        #     cmap="gray",
        #     aspect=asp
        # )
        # axes[row, 5].set_title(f"bags pred={prediction_bags}, target={bag_labels}")
        # axes[row, 5].axis("off")

    fig.suptitle(
        f"OPT - Volume {int(patient_id[0])} | Patient {patient_id}\n"
        # f"Shape={cube.shape} | "
        f"Label={int(bag_labels_gt[0])} | "
        f"Prediction={prediction_bags_withAttnScore} | "
        f"Prediction={prediction_bags_withStudentPred} | "
        f"Spacing={ps}"
    )

    plt.tight_layout()

    fig.savefig(
        os.path.join(
            patient_dir,
            f"OPT_cam_{int(patient_id[0])}_{volume_ids}_label_{int(bag_labels_gt[0])}_pred_wAttnScore{prediction_bags_withAttnScore}_wStudentPred{prediction_bags_withStudentPred}.png"
            # f"OPT_cam_{id_p}_{id_v}_label_{bag_labels_gt}_pred_{prediction_bags_withAttnScore}.png"
        ),
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

