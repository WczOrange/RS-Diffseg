import numpy as np
from tqdm import tqdm
import argparse
import os

import torch
import torch.nn as nn
from PIL import Image

from diffusers import DiffSegPipeline,DiffSegXLPipeline
from accelerate import infer_auto_device_map, init_empty_weights

# cityscapes and coco dataset code not currently used
# from data_process import cityscapes_data
# from data_process import coco_data
from data_process import rs_data

from segmentor import DiffSeg,RS_DiffSeg
from diffseg_utils import hungarian_matching, cluster_to_label_matching, build_class_nouns_from_tokens

def _parse_use_timesteps(v: str):
    """
    Parse --use_timesteps from the command line.

    Supports: 300, 300,650, [300,650], or "300 650" (via nargs="+").
    Returns int or List[int].
    """
    if v is None:
        return None

    if isinstance(v, int):
        return v

    if isinstance(v, (list, tuple)):
        out = []
        for x in v:
            if x is None:
                continue
            if isinstance(x, int):
                out.append(x)
                continue
            s = str(x).strip()
            if not s:
                continue
            out.append(int(s))
        if len(out) == 0:
            return None
        return out[0] if len(out) == 1 else out

    s = str(v).strip()
    if not s:
        return None

    s = s.strip().strip("[](){}").strip()
    if not s:
        return None

    # Normalize delimiters to spaces
    for ch in [",", ";", "\n", "\t", "|"]:
        s = s.replace(ch, " ")

    parts = [p for p in s.split(" ") if p]
    ints = [int(p) for p in parts]

    if len(ints) == 0:
        return None
    return ints[0] if len(ints) == 1 else ints

def parse_args():
    p = argparse.ArgumentParser(description="DiffSeg: image segmentation inference script (saves single-channel class-id masks)")
    p.add_argument("--task", required=True, help="task type: val or test")
    p.add_argument("--segmentor", type=str, default="RS-Diffseg", help="segmentor type: Diffseg or RS-Diffseg")
    p.add_argument("--data_root", required=True, help="dataset root directory")
    p.add_argument("--data_type", required=True, help="dataset type: coco, cityscapes, or rs")
    p.add_argument("--outdir", default="./output/", help="output directory (saves .png masks named by input file)")
    p.add_argument("--mission_tag", default=None, help="tag for naming the output folder")
    p.add_argument("--sd_category", default="sd1.5",choices=["sd1.5", "sdxl"], help="diffusion model: sd1.5 or sdxl")
    p.add_argument("--sd_path", default=None, help="path or HuggingFace name of the StableDiffusion model")
    p.add_argument("--lora_model_path", default=None, help="path to fine-tuned LoRA weights")
    p.add_argument("--batch_size", type=int, default=1, help="batch size")
    p.add_argument("--num_inference_steps", type=int, default=50, help="total diffusion steps")
    p.add_argument("--kl_threshold", type=str, default="0.9,0.9,0.9", help="KL thresholds separated by commas, e.g. '1.5,0.9,0.4' (progressive merging)")
    p.add_argument("--refinement", type=bool , default=False, help="whether to run post-processing / refinement")
    p.add_argument("--num_points", type=int, default=16, help="number of sampling points (if required by algorithm)")

    p.add_argument(
        "--use_timesteps",
        type=str,
        default="300",
        help="Specific diffusion steps. Supports '300' or '300,650' or '[300,650]'. "
             "If two values are given: step 1 returns weights, step 2 returns x_weights (supported for XL).",
    )

    args = p.parse_args()
    args.use_timesteps = _parse_use_timesteps(args.use_timesteps)
    return args

def main():
    args = parse_args()

    ### 1. Build prompt consistent with LoRA training using class names
    dataset_classes = {
        "coco": "person, car, tree, building",
        "cityscapes": "road, sidewalk, car, pedestrian",
        "rs": 'urban, agriculture, forest, water, barren',
        # "rs": "building, road, water, barren, forest, agriculture" , # loveda rural
        # "rs": "building, road, water, barren, forest, agriculture" , # loveda urban
        # "rs": "impervious_surface, building, low_vegetation, tree, car", # potsdam
    }

    class_tokens = dataset_classes.get(args.data_type, "")
    class_names = [t.strip() for t in class_tokens.split(",") if t.strip()]
    num_classes = len(class_names)

    if args.segmentor == "Diffseg":
        prompt = ""
        synonym_groups = None
        print("### segmentor=Diffseg: prompt disabled")
    else:
        if args.data_type == "rs":
            prompt, synonym_groups = rs_data.build_weighted_synonym_prompt_and_groups(
                class_names,
                synonym_table=rs_data.RS_CLASS_SYNONYMS,
                topk_synonyms=3,
            )
        else:
            synonym_groups = None
            prompt = f"an image containing: {class_tokens}."

        print("### using prompt: ", prompt)
        if synonym_groups is not None:
            print("### synonym groups:")
            for g in synonym_groups:
                print("  -", g["class_name"], "=>", list(zip(g["terms"], g["weights"])))

    ### 2. Load diffusion model (sd1.5 or sdxl)
    if args.sd_category == "sd1.5":
        resolution = 512
        if args.sd_path is not None:
            sd_repo = args.sd_path
        else:
            sd_repo = "runwayml/stable-diffusion-v1-5"

        diffseg_pipe = DiffSegPipeline.from_pretrained(
            sd_repo,
            torch_dtype=torch.float32,
        )
        if args.lora_model_path is not None:
            diffseg_pipe.unet.load_attn_procs(args.lora_model_path)
        diffseg_pipe = diffseg_pipe.to("cuda:0")

    elif args.sd_category == "sdxl":
        resolution = 1024
        if args.sd_path is not None:
            sd_repo = args.sd_path
        else:
            sd_repo = "stabilityai/stable-diffusion-xl-base-1.0"

        diffseg_pipe = DiffSegXLPipeline.from_pretrained(
            sd_repo,
            torch_dtype=torch.float32,
        )
        if args.lora_model_path is not None:
            diffseg_pipe.unet.load_attn_procs(args.lora_model_path)
        diffseg_pipe.enable_model_cpu_offload()

    # Disable safety checker
    if hasattr(diffseg_pipe, "safety_checker"):
        diffseg_pipe.safety_checker = None
    print("model and segmentor loaded successfully.")

    ### 3. Load segmentor
    kl_list = [float(x) for x in args.kl_threshold.split(",")]
    seg_device = "cpu" if args.sd_category == "sdxl" else "cuda"  # sd1.5 fits on 4090 GPU
    if args.segmentor == "Diffseg":
      segmentor = DiffSeg(kl_list, args.refinement, args.num_points ,resolution, device = seg_device)
    elif args.segmentor == "RS-Diffseg":
      segmentor = RS_DiffSeg(kl_list, args.num_points, resolution, device = seg_device,
                            merge_rounds=len(kl_list),
                            dist='kl')

    ### 4. Prepare dataset
    if args.data_type=="coco":
      pass
    elif args.data_type=="cityscapes":
      pass

    elif args.data_type=="rs":
      fine_to_coarse_map = rs_data.get_fine_to_coarse()
      image_list, label_list = rs_data.create_path(args.data_root, args.task)
      val_dataset = rs_data.prepare_dataset(
          image_list, label_list, batch_size=args.batch_size, task=args.task, resolution=resolution)

    ### 5. Prepare output directory
    if args.mission_tag is not None:
      save_path = os.path.join(args.outdir, args.task+"_"+args.mission_tag)
    else:
      save_path = os.path.join(args.outdir, args.task)
    while os.path.exists(save_path):
        save_path += "1"

    ### 6. Inference
    TP = np.zeros(num_classes)
    FP = np.zeros(num_classes)
    FN = np.zeros(num_classes)
    ALL = 0
    CLU_CORRECT = 0
    CLU_TOTAL = 0
    CLU_AREA_CORRECT = 0
    CLU_AREA_TOTAL = 0

    save_idx = 0

    pbar = tqdm(total=len(image_list), desc="inference", unit="img", leave=True)

    for batch_idx, batch in enumerate(val_dataset):
        images = batch["images"]  # torch.Tensor, (B,3,H,W) or numpy
        if isinstance(images, torch.Tensor):
            images = images.to(device="cuda", dtype=torch.float32)
        else:  # numpy
            images = images.astype("float32")

        pipe_outputs = diffseg_pipe(
            prompt=prompt,
            image=images,
            num_inference_steps=int(args.num_inference_steps),
            use_timesteps=args.use_timesteps,
            guidance_scale=(1.0 if args.segmentor == "Diffseg" else 7.5),
            height=resolution,
            width=resolution,
        )
        latents = pipe_outputs.images  # (B, C, h, w)
        all_nouns = getattr(pipe_outputs, "nouns", None)
        B = images.shape[0]
        weight_list = []
        x_weight_list = []
        x_weight_list_uncond = []
        for w, xw in zip(pipe_outputs.weights, pipe_outputs.x_weights):
            if w is None or xw is None:
                continue
            w = w.detach().to(seg_device, dtype=torch.float16)
            xw = xw.detach().to(seg_device, dtype=torch.float16)
            weight_list.append(w)
            x_weight_list.append(xw)
        # Collect unconditional branch x_weights if available
        xw_uncond_avail = getattr(pipe_outputs, "x_weights_uncond", None)
        if xw_uncond_avail is not None:
            for xw_u in xw_uncond_avail:
                if xw_u is not None:
                    xw_u = xw_u.detach().to(seg_device, dtype=torch.float16)
                    x_weight_list_uncond.append(xw_u)
        if batch_idx == 0:
            print("=== SD1.5/SDXL weight_list shapes (before reshape) ===")
            for idx, (w, xw) in enumerate(zip(weight_list, x_weight_list)):
                print(f"  level {idx}: w={tuple(w.shape)}, xw={tuple(xw.shape)}, range=({w.min().item():.4f},{w.max().item():.4f})")

        for i in range(len(weight_list)):
            w = weight_list[i]
            xw = x_weight_list[i]
            C = w.shape[0] // B
            new_shape_w = (B, C) + w.shape[1:]
            new_shape_xw = (B, C) + xw.shape[1:]
            weight_list[i] = w.reshape(new_shape_w)
            x_weight_list[i] = xw.reshape(new_shape_xw)
        for i in range(len(x_weight_list_uncond)):
            xw_u = x_weight_list_uncond[i]
            C = xw_u.shape[0] // B
            new_shape = (B, C) + xw_u.shape[1:]
            x_weight_list_uncond[i] = xw_u.reshape(new_shape)
        if batch_idx == 0:
            print("=== weight_list shapes (after reshape) ===")
            for idx, (w, xw) in enumerate(zip(weight_list, x_weight_list)):
                print(f"  level {idx}: w={tuple(w.shape)}, xw={tuple(xw.shape)}")

        # Segment using DiffSeg.
        pred = segmentor.segment(weight_list , latents)
        bsz = int(pred.shape[0])

        if args.segmentor == "Diffseg":
            remapped_pred = pred  # no semantic mapping; save raw cluster-id masks
        elif args.segmentor == "RS-Diffseg":
            remapped_pred = np.zeros_like(pred)

            if synonym_groups is not None:
                nouns = build_class_nouns_from_tokens(all_nouns, [t for g in synonym_groups for t in g["terms"]])
            else:
                nouns = build_class_nouns_from_tokens(all_nouns, class_names)

            if batch_idx == 0:
                print("### nouns all: ",all_nouns)
                print("### tokenized nouns: ", nouns)

            for i in range(bsz):
                batch_i_xweights = [xweight[i] for xweight in x_weight_list]
                batch_i_xweights_uncond = (
                    [xw_u[i] for xw_u in x_weight_list_uncond]
                    if x_weight_list_uncond else None
                )
                remapped_pred[i] = segmentor.get_semantics(
                        pred[i],
                        batch_i_xweights,
                        nouns[i],
                        synonym_groups=synonym_groups,
                        class_names=class_names,
                        x_weight_list_uncond=batch_i_xweights_uncond,
                    )

        if args.task =="val":
            labels = batch["labels"]  # numpy or torch, shape (B,H,W)
            if isinstance(labels, torch.Tensor):
                labels_np = labels.cpu().numpy()
            else:
                labels_np = labels
            labels_np = fine_to_coarse_map(labels_np)
            tp, fp, fn, all, cluster_acc, cluster_acc_weighted, clu_correct, clu_total, clu_area_correct, clu_area_total = \
                cluster_to_label_matching(remapped_pred, labels_np, num_classes, ignore_label=-1, strategy="max_intersection")

            TP += tp
            FP += fp
            FN += fn
            ALL += all
            CLU_CORRECT += clu_correct
            CLU_TOTAL += clu_total
            CLU_AREA_CORRECT += clu_area_correct
            CLU_AREA_TOTAL += clu_area_total

            if (batch_idx+1) % 30 == 0:
                acc = TP.sum()/ALL
                iou = TP / (TP + FP + FN)
                miou = np.nanmean(iou)
                global_cluster_acc = (CLU_CORRECT / CLU_TOTAL) if CLU_TOTAL > 0 else float("nan")
                global_cluster_acc_weighted = ((CLU_AREA_CORRECT / CLU_AREA_TOTAL) if CLU_AREA_TOTAL > 0 else float("nan"))
                tqdm.write(
                    "pixel accuracy:{}, mIoU:{}, cluster_acc:{}, cluster_acc_pix_weighted:{}".format(
                        acc, miou, global_cluster_acc, global_cluster_acc_weighted
                    )
                )
            del labels_np, labels, tp, fp, fn, all

        for b in range(bsz):
            # Lazy-create output dir once the first image succeeds
            if os.path.exists(save_path)==False:
                print("### result image will save on: ", save_path)
                os.makedirs(save_path)
                log_path = os.path.join(save_path, "000_log.txt")
                with open(log_path, "w", encoding="utf-8") as f:
                    f.write("=== DiffSeg Inference Arguments ===\n")
                    for k, v in vars(args).items():
                        f.write(f"{k}: {v}\n")
                    f.write("\n")

            img_path = image_list[save_idx + b]
            base = os.path.splitext(os.path.basename(img_path))[0]
            out_path = os.path.join(save_path, f"{base}.png")

            mask = remapped_pred[b]
            if mask.dtype != np.uint8:
                mask = mask.astype(np.uint8)
            Image.fromarray(mask).save(out_path)

        save_idx += bsz
        pbar.update(bsz)

        # Release intermediate references after each batch
        del images, pipe_outputs, weight_list, x_weight_list, pred, remapped_pred, batch

    pbar.close()
    print("merge time", RS_DiffSeg.mask_merge_time_avg_ms)

    ### 7. Eval
    if args.task =="val":
        acc = TP.sum()/ALL
        iou = TP / (TP + FP + FN)
        miou = np.nanmean(iou)
        global_cluster_acc = (CLU_CORRECT / CLU_TOTAL) if CLU_TOTAL > 0 else float("nan")
        global_cluster_acc_weighted = (CLU_AREA_CORRECT / CLU_AREA_TOTAL) if CLU_AREA_TOTAL > 0 else float("nan")
        print("final pixel accuracy:{}, mIoU:{}".format(acc, miou))
        print(f"final cluster_acc(global): {global_cluster_acc}")
        print(f"final cluster_acc_weighted(global): {global_cluster_acc_weighted}")
        print("### result image saved on: ", save_path)

        with open(log_path, "a", encoding="utf-8") as f:
            f.write("=== Evaluation Results (val) ===\n")
            f.write(f"pixel accuracy: {acc}\n")
            f.write("IoU per class: " + ", ".join([f"{x:.4f}" if not np.isnan(x) else "nan" for x in iou]) + "\n")
            f.write(f"mIoU: {miou}\n")
            f.write(f"cluster_acc(global): {global_cluster_acc}\n")
            f.write(f"cluster_acc_weighted(global): {global_cluster_acc_weighted}\n")

if __name__ == "__main__":

  torch.set_grad_enabled(False)
  main()
