import argparse
import pickle
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms, models
import openslide
from tqdm import tqdm

CLASS_NAMES = ['negative', 'itc', 'micro', 'macro']
NUM_CLASSES = len(CLASS_NAMES)


def load_model(checkpoint_path, device):
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.to(device)

    state = torch.load(checkpoint_path, map_location=device)
    new_state = {}
    for k, v in state.items():
        new_state[k.replace("module.", "")] = v
    model.load_state_dict(new_state, strict=True)

    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(
        description="Run multiclass inference on slides.")
    parser.add_argument("--index", required=True, help="Index pkl for slides.")
    parser.add_argument("--model", required=True, help="Path to trained model .pt.")
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--out", default="inference_multiclass_results.pkl")
    args = parser.parse_args()

    device = (
        torch.device('cuda') if torch.cuda.is_available()
        else torch.device('mps') if hasattr(torch.backends, 'mps')
             and torch.backends.mps.is_available()
        else torch.device('cpu')
    )

    model = load_model(args.model, device)

    with open(args.index, 'rb') as f:
        slide_index = pickle.load(f)

    base_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    slide_results = {}

    for slide_id, info in slide_index.items():
        slide_path = info["slide_path"]
        level = info["level"]
        patches = info["patches"]

        print(f"\nProcessing slide: {slide_id} ({len(patches)} patches)")

        slide = openslide.OpenSlide(slide_path)
        downsample = slide.level_downsamples[level]

        probs_list = []
        preds_list = []

        for patch_data in tqdm(patches, desc=slide_id):
            y, x = patch_data[0], patch_data[1]
            loc = (int(x * downsample), int(y * downsample))
            patch = slide.read_region(loc, level,
                                      (args.patch_size, args.patch_size)).convert("RGB")

            tensor = base_tf(patch).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = model(tensor)
                probs = F.softmax(logits, dim=1)[0].cpu().tolist()
                pred = int(np.argmax(probs))

            probs_list.append(probs)
            preds_list.append(pred)

        slide.close()

        slide_results[slide_id] = {
            "probs": probs_list,       # list of [p_neg, p_itc, p_micro, p_macro]
            "preds": preds_list,       # list of int class indices
            "pred_names": [CLASS_NAMES[p] for p in preds_list],
            **{k: v for k, v in info.items() if k != "patches"}
        }

    with open(args.out, "wb") as f:
        pickle.dump(slide_results, f)

    print(f"\nInference complete. Saved results to {args.out}")


if __name__ == "__main__":
    main()
