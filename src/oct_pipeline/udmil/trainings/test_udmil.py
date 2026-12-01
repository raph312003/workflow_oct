import os
import torch
from tqdm import tqdm

from sklearn.metrics import f1_score, accuracy_score
from src.oct_pipeline.display import show_oct_cam



def udmil_testing_all(
    test_loader,
    cam,
    cam_model,
    device,
    model,
    checkpoint_dir,
    best_weights_udmil,
    threshold=0.5
):

    os.makedirs(checkpoint_dir, exist_ok=True)

    model.load_state_dict(best_weights_udmil)
    model.eval()

    all_predictions = []
    all_labels = []

    for batch in test_loader:

        images = batch["images"].to(device)

        bag_labels = batch["bag_labels"].to(device)
        bag_ids = batch["bag_ids"].to(device)
        scan_indices = batch["scan_indices"].to(device)

        num_bags = len(bag_labels)
        print(num_bags)

        # Prédiction sans calcul des gradients
        with torch.no_grad():

            logits = model(
                images=images,
                bag_ids=bag_ids,
                scan_indices=scan_indices,
                num_bags=num_bags,
            )

            predictions = torch.argmax(logits, dim=1)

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

            # Configuration du wrapper pour un seul patient
            # print("indice.sum():", indice.sum())
            # print("bag_ids[indice]:", bag_ids[indice])

            cube_bag_ids = torch.zeros_like(bag_ids[indice])

            # print("cube_bag_ids:", cube_bag_ids)
            # print("scan_indices:", scan_indices[indice])

            cam_model.bag_ids = cube_bag_ids
            cam_model.scan_indices = cube_scan_indices
            cam_model.num_bags = 1
            

            # Génération des deux Grad-CAM
            show_oct_cam(
                cube=cube,
                cam=cam,
                patient_dir=checkpoint_dir,
                id_p=id_p,
                id_v=id_v,
                ps=ps,
                bag_labels=label,
                prediction=prediction,
                bag_ids=cube_bag_ids,
                scan_indices=cube_scan_indices
            )

    # Calcul des métriques
    from sklearn.metrics import f1_score, accuracy_score

    f1 = f1_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    return f1, accuracy


    

        
        