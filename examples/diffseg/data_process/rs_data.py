import os
import pickle
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

FINETUNE_PROMPT_TEMPLATE = (
    "a high-resolution satellite remote sensing image, top-down view. "
    "land cover categories: {cls}. "
    "each region belongs to exactly one category."
)
######################################################################
# ===== dataset: DeepGlobe =====
DEEP_CLASS_SYNONYMS = {
    "urban": [("urban", 1.00), ("city", 0.50), ("buildings", 0.35)],
    "agriculture": [("agriculture", 1.00), ("farmland", 0.50), ("fields", 0.15)],
    "forest": [("forest", 1.00), ("woodland", 0.55), ("trees", 0.25)],
    "water": [("water", 1.00), ("wetland", 0.40), ("river", 0.20)],
    "barren": [("barren", 1.00), ("bareland", 0.30), ("sand", 0.20)],
}
# rangeland is merged into barren/forest via fine_to_coarse
DEEP_FINE_TO_COARSE_LABEL_DICT = {
    0: 0,
    1: 1,
    2: 4,
    3: 2,
    4: 3,
    5: 4,
    6: 6,
    -1: -1,
    255: -1,
}
# ===== dataset: LoveDA Rural =====
LOVE_RURAL_CLASS_SYNONYMS = {
    "building": [("building", 1.0), ("house", 0.4), ("roof", 0.25)],
    "road": [("road", 1.0), ("street", 0.45), ("highway", 0.2)],
    "water": [("water", 1.0), ("river", 0.3), ("lake", 0.3)],
    "barren": [("barren", 1.0), ("baresoil", 0.2), ("sand", 0.1)],
    "forest": [("forest", 1.0), ("trees", 0.5), ("woodland", 0.4)],
    "agriculture": [("agriculture", 1.0), ("farmland", 0.35), ("fields", 0.3)],
}
LOVE_RURAL_FINE_TO_COARSE_LABEL_DICT = {
    -1: -1,
    0: -1,
    1: 0,
    2: 1,
    3: 2,
    4: 3,
    5: 4,
    6: 5,
    255: -1,
}

LOVE_URBAN_CLASS_SYNONYMS = {
    "building": [("building", 1.0), ("house", 0.4), ("roof", 0.25)],
    "road": [("road", 1.0), ("street", 0.45), ("highway", 0.2)],
    "water": [("water", 1.0), ("river", 0.3), ("lake", 0.3)],
    "barren": [("barren", 1.0), ("baresoil", 0.2), ("sand", 0.1)],
    "forest": [("forest", 1.0), ("trees", 0.5), ("woodland", 0.4)],
    "agriculture": [("agriculture", 1.0), ("farmland", 0.35), ("fields", 0.3)],
}
LOVE_URBAN_FINE_TO_COARSE_LABEL_DICT = {
    -1: -1,
    0: -1,
    1: 0,
    2: 1,
    3: 2,
    4: 3,
    5: 4,
    6: 5,
    255: -1,
}

# ===== dataset: Potsdam =====
POTSDAM_CLASS_SYNONYMS = {
    "impervious_surface": [("impervious surface", 1.0), ("pavement", 0.35), ("asphalt", 0.25)],
    "building": [("building", 1.0), ("roof", 0.35), ("house", 0.25)],
    "low_vegetation": [("low vegetation", 1.0), ("grass", 0.4), ("lawn", 0.35)],
    "tree": [("tree", 1.0), ("trees", 0.6), ("woodland", 0.25)],
    "car": [("car", 1.0), ("vehicle", 0.55), ("automobile", 0.25)],
    "background": [("background", 1.0), ("clutter", 0.45), ("misc", 0.2)],
}
POTSDAM_FINE_TO_COARSE_LABEL_DICT = {
    0: 0,
    1: 1,
    2: 2,
    3: 2,
    4: 3,
    5: -1,
    255: -1,
}
######################################################################

# Set active dataset here
RS_CLASS_SYNONYMS = DEEP_CLASS_SYNONYMS
RS_FINE_TO_COARSE_LABEL_DICT = DEEP_FINE_TO_COARSE_LABEL_DICT

################################################################################################
def build_finetune_prompt(cls: str) -> str:
    return FINETUNE_PROMPT_TEMPLATE.format(cls=cls)

def build_weighted_synonym_prompt_and_groups(
    class_names,
    synonym_table=None,
    topk_synonyms: int = 4,
):
    """
    Build a prompt string and per-class synonym groups for LoRA training.

    Args:
        class_names: List[str], e.g. ["urban","agriculture","forest","water","barren"]
        synonym_table: dict like RS_CLASS_SYNONYMS
        topk_synonyms: max number of synonyms per class (including the primary term)

    Returns:
        prompt: str for the diffusion model
        groups: List[dict], each: {"class_name":..., "terms":[...], "weights":[...]}
    """
    if synonym_table is None:
        synonym_table = RS_CLASS_SYNONYMS

    groups = []
    all_terms = []
    for c in class_names:
        key = c.strip()
        items = synonym_table.get(key, [(key, 1.0)])
        items = items[: max(1, int(topk_synonyms))]
        terms = [t for t, _ in items]
        weights = [float(w) for _, w in items]
        groups.append({"class_name": key, "terms": terms, "weights": weights})
        all_terms.extend(terms)

    cls_str = ", ".join(all_terms)
    prompt = FINETUNE_PROMPT_TEMPLATE.format(cls=cls_str)
    return prompt, groups

def get_fine_to_coarse():
  """Map fine label indexing to coarse label indexing."""
  label_dict = RS_FINE_TO_COARSE_LABEL_DICT
  def _map(x):
    return label_dict.get(int(x), -1)

  return np.vectorize(_map)

def load_imdb(imdb_path):
  with open(imdb_path, "r") as f:
    imdb = tuple(f)
    imdb = [id_.rstrip() for id_ in imdb]
    return imdb

def create_path(root, split="val"):
  """Create data loading paths. For test split, labels are filled with the image itself as placeholder."""
  image_path = []
  label_path = []

  image_folder = "imgs/"+split
  if split=="val":
    label_folder = "labels/" + split
  elif split=="test":
    label_folder = "imgs/"+split

  file_list = os.listdir(os.path.join(root, image_folder))
  for file in file_list:
    image_path.append(os.path.join(root, image_folder, file))
    if os.path.exists(os.path.join(root, label_folder)):
      label_path.append(os.path.join(root, label_folder, file))
  return image_path, label_path

def _center_crop_square(img_np):
  h, w = img_np.shape[:2]
  c = min(h, w)
  w_start = (h - c) // 2
  h_start = (w - c) // 2
  return img_np[w_start:w_start + c, h_start:h_start + c, ...]

def _resize_np(img_np, size):
  img = torch.from_numpy(img_np)
  if img.ndim == 2:
      img = img[None, None, ...].float()
  else:
      img = img.permute(2, 0, 1).unsqueeze(0).float()
  img = F.interpolate(img, size=size, mode="bilinear", align_corners=False)
  if img.shape[1] == 1:
      out = img[0, 0].cpu().numpy()
  else:
      out = img[0].permute(1, 2, 0).cpu().numpy()
  return out

def process_image_label(image_path, label_path, resolution=1024):
  """Read, center-crop, and resize an image-label pair. Returns torch tensors."""
  image = np.array(Image.open(image_path).convert("RGB"))
  label = np.array(Image.open(label_path).convert("L"))

  image = _center_crop_square(image)
  image = _resize_np(image, (resolution, resolution)).astype(np.float32)
  image = image / 255.0

  label = _center_crop_square(label[..., None])
  label_t = torch.from_numpy(label).permute(2, 0, 1).unsqueeze(0).float()
  label_t = F.interpolate(label_t, size=(resolution, resolution), mode="nearest")
  label = label_t[0, 0].cpu().numpy().astype(np.uint8)

  image_t = torch.from_numpy(image).permute(2, 0, 1)  # (3,H,W)
  label_t = torch.from_numpy(label)  # (H,W)
  return image_t, label_t

def process_image(image_path, label_path, resolution=512):
  """Read and resize an image; label is set to zeros (for test mode)."""
  image = np.array(Image.open(image_path).convert("RGB"))
  image = _center_crop_square(image)
  image = _resize_np(image, (resolution, resolution)).astype(np.float32)
  image = image / 255.0
  image_t = torch.from_numpy(image).permute(2, 0, 1)
  label_t = torch.zeros((resolution, resolution), dtype=torch.uint8)
  return image_t, label_t

def apply_augmentation(image_batch, label_batch):
  """Placeholder augmentation hook."""
  return image_batch, label_batch

def prepare_dict(image_batch, label_batch):
  return {
      "images": image_batch,
      "labels": label_batch,
  }

def prepare_dataset(image_paths, label_paths, batch_size=1, task="val", resolution=512):
  """Generator that yields dict batches compatible with the original interface."""
  assert len(image_paths) == len(label_paths)
  n = len(image_paths)

  def _batch_iter():
    idx = 0
    while idx < n:
      batch_imgs = []
      batch_labels = []
      for _ in range(batch_size):
        if idx >= n:
          break
        img_p = image_paths[idx]
        lab_p = label_paths[idx]
        if task == "test":
          img, lab = process_image(img_p, lab_p, resolution)
        else:  # "val"
          img, lab = process_image_label(img_p, lab_p, resolution)
        img, lab = apply_augmentation(img, lab)
        batch_imgs.append(img)
        batch_labels.append(lab)
        idx += 1
      if not batch_imgs:
        break
      images_batch = torch.stack(batch_imgs, dim=0)  # (B,3,H,W)
      labels_batch = torch.stack(batch_labels, dim=0)  # (B,H,W)
      yield prepare_dict(images_batch, labels_batch)

  return _batch_iter()
