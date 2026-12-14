import os
import torch
from tqdm import tqdm

from sklearn.metrics import f1_score, accuracy_score
from src.oct_pipeline.display import show_oct_cam_retfound, show_oct_cam_resnet
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import gc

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

def udmil_testing_all(
    test_loader,
    cam_1,
    cam_model_1,
    cam_0,
    cam_model_0,
    device,
    model,
    checkpoint_dir,
    best_weights_udmil,
    name_arch,
    threshold=0.5
):

    os.makedirs(checkpoint_dir, exist_ok=True)

    # model.load_state_dict(best_weights_udmil)
    model.eval()

    all_predictions = []
    all_labels = []
    all_instance_logits = []
    y_pred_udmil = []

    for batch in test_loader:

        images = batch["images"].to(device)

        bag_labels = batch["bag_labels"].to(device)
        bag_ids = batch["bag_ids"].to(device)
        scan_indices = batch["scan_indices"].to(device)

        num_bags = len(bag_labels)
        # print(num_bags)

        # Prédiction sans calcul des gradients
        with torch.no_grad():

            if name_arch == "resnet":
                rcam_instance, rcam_bag, instance_logits, bags_logits = model(
                    images=images,
                    bag_ids=bag_ids,
                    scan_indices=scan_indices,
                    num_bags=num_bags,
                )
            elif name_arch == "retfound":
                instance_logits, bags_logits = model(
                    images=images,
                    bag_ids=bag_ids,
                    scan_indices=scan_indices,
                    num_bags=num_bags,
                )
            else :
                raise NotImplementedError(
                    f"Architecture non supportée : {name_arch}"
                )

            predictions = torch.argmax(bags_logits, dim=1)

        all_instance_logits.extend(instance_logits.cpu().tolist())
        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(bag_labels.cpu().tolist())
        

        # Grad-CAM pour chaque patient
        for idx in range(num_bags):

            print(f"Grad-CAM patient {idx + 1}/{num_bags}")

            # Sélection des instances du patient
            # recupère l'indice idx de bag_ids
            indice = bag_ids == idx
            # print(bag_ids)
            # print(indice)

            # récupérer indice du volume
            cube = images[indice]
            # print("cube.shape[0]", cube.shape[0])
            # print("cube.shape[1]", cube.shape[1])
            # print("images", images)
            # print("cube", cube)

            cube_bag_ids = bag_ids[indice]
            # récupérer les premiers scna indice True
            # print("bag_ids", bag_ids) 
            # print("cube_bag_ids", cube_bag_ids)

            cube_scan_indices = scan_indices[indice]
            # récupérer les premiers scna indice True
            # print("cube_scan_indices", bag_ids)
            # print("cube_scan_indices", cube_bag_ids)

            # Informations patient
            ps = batch["pixel_spacing"][idx]
            id_p = batch["patient_ids"][idx]
            id_v = batch["volume_ids"][idx]

            
            prediction = predictions[idx]
            label = bag_labels[idx]

            cube_bag_ids = torch.zeros_like(bag_ids[indice])

            cam_model_0.bag_ids = cube_bag_ids
            cam_model_0.scan_indices = cube_scan_indices
            cam_model_0.num_bags = 1

            # print_mps_memory(id_p)
            # print("\n========== PATIENT ==========")
            # print("Patient:", id_p)
            # print("Cube:", cube.shape)
            # print("Dtype:", cube.dtype)
            # print("Device:", cube.device)
            # print("Contiguous:", cube.is_contiguous())
        
            # print(
            #     "Allocated:",
            #     torch.mps.current_allocated_memory() / 1024**3,
            #     "GB"
            # )
        
            # print(
            #     "Driver:",
            #     torch.mps.driver_allocated_memory() / 1024**3,
            #     "GB"
            # )

            # Génération des deux Grad-CAM
            if name_arch == "retfound":
                prediction_volume, prediction_bags = show_oct_cam_retfound(
                    cube=cube,
                    cam_0=cam_0,
                    cam_1=cam_1,
                    patient_dir=checkpoint_dir,
                    id_p=id_p,
                    id_v=id_v,
                    ps=ps,
                    bag_labels=label,
                    prediction=prediction,
                    bag_ids=cube_bag_ids,
                    scan_indices=cube_scan_indices,
                    instance_logits=instance_logits[indice]
                )
            elif name_arch == "resnet":
                prediction_volume, prediction_bags = show_oct_cam_resnet(
                    cube=cube,
                    cam_0=cam_0,
                    cam_1=cam_1,
                    patient_dir=checkpoint_dir,
                    id_p=id_p,
                    id_v=id_v,
                    ps=ps,
                    bag_labels=label,
                    prediction=prediction,
                    bag_ids=cube_bag_ids,
                    scan_indices=cube_scan_indices,
                    rcam_bag=rcam_bag[indice],
                    rcam_instance=rcam_instance[indice],
                    instance_logits=instance_logits[indice]
                )
            else :
                raise NotImplementedError(
                    f"Architecture non supportée : {name_arch}"
                )

            # y_true.append(int(label))
            y_pred_udmil.append(int(prediction_volume))
            # y_pred_rnn.append(int(prediction_bags))

        # del cube, cube_bag_ids, cube_scan_indices
        # free_mps()
        # print_mps_memory(id_p) 

    # Calcul des métriques
    from sklearn.metrics import f1_score, accuracy_score

    f1_rnn = f1_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    accuracy_rnn = accuracy_score(
        all_labels,
        all_predictions
    )

    f1_udmil = f1_score(
        all_labels,
        y_pred_udmil,
        zero_division=0
    )

    accuracy_udmil = accuracy_score(
        all_labels,
        y_pred_udmil
    )

    cm_rnn = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1]
    )

    cm_udmil = confusion_matrix(
        all_labels,
        y_pred_udmil,
        labels=[0, 1]
    )

    disp_rnn = ConfusionMatrixDisplay(
        confusion_matrix=cm_rnn,
        display_labels=["Negative (0)", "Positive (1)"]
    )

    disp_udmil = ConfusionMatrixDisplay(
        confusion_matrix=cm_udmil,
        display_labels=["Negative (0)", "Positive (1)"]
    )

    disp_rnn.plot(cmap="Blues", values_format="d")

    plt.title("Confusion Matrix rnn")
    plt.tight_layout()
    plt.show()

    disp_udmil.plot(cmap="Blues", values_format="d")

    plt.title("Confusion Matrix udmil")
    plt.tight_layout()
    plt.show()

    return f1_rnn, accuracy_rnn, f1_udmil, accuracy_udmil


    

        
        