#Copyright 2023 Google LLC
#Use of this source code is governed by an MIT-style
#license that can be found in the LICENSE file or at
#https://opensource.org/licenses/MIT.

import matplotlib.pyplot as plt
import PIL

import numpy as np
from scipy.optimize import linear_sum_assignment as LinearSumAssignment

def find_edges(M):
  edges = np.zeros((512,512))
  m1 = M[1:510,1:510] != M[0:509,1:510]
  m2 = M[1:510,1:510] != M[2:511,1:510]
  m3 = M[1:510,1:510] != M[1:510,0:509]
  m4 = M[1:510,1:510] != M[1:510,2:511]
  edges[1:510,1:510] = (m1 | m2 | m3 | m4).astype(int)
  x_new = np.linspace(0, 511, 512)
  y_new = np.linspace(0, 511, 512)
  x_new,y_new=np.meshgrid(x_new,y_new)
  x_new = x_new[edges==1]
  y_new = y_new[edges==1]
  return x_new,y_new

def vis_without_label(M,image,index=None,save=False,dir=None,num_class=26):
  fig = plt.figure(figsize=(20, 20))
  ax = plt.subplot(1, 3, 1)
  ax.imshow(image)
  ax.set_title("Input",fontdict={"fontsize":30})
  plt.axis("off")

  x,y = find_edges(M)
  ax = plt.subplot(1, 3, 2)
  ax.imshow(image)
  ax.imshow(M,cmap='jet',alpha=0.5, vmin=-1, vmax=num_class)
  ax.scatter(x,y,color="blue", s=0.5)
  ax.set_title("Overlay",fontdict={"fontsize":30})
  plt.axis("off")

  ax = plt.subplot(1, 3, 3)
  ax.imshow(M, cmap='jet',alpha=0.5, vmin=-1, vmax=num_class),
  ax.set_title("Segmentation",fontdict={"fontsize":30})
  plt.axis("off")

  if save:
    fig.savefig(open(dir+"/example_{}.png".format(index), 'wb'), format='png',bbox_inches='tight', dpi=200)
    plt.close(fig)

def _norm_clip_token(s: str) -> str:
    """Normalize a CLIP token string: lowercase, strip leading space and whitespace."""
    if s is None:
        return ""
    s = s.lower().strip()
    if s.startswith(" "):
        s = s[1:]
    return s


def _split_phrase_words(phrase: str):
    """
    Split a phrase into a word sequence for contiguous token matching.

    Only uses lightweight space/hyphen splitting (no extra dependencies).

    Example:
      "built-up area" -> ["built", "up", "area"]
      "bare land" -> ["bare", "land"]
    """
    p = phrase.lower().strip()
    for ch in ["-", "_", "/", "\\", ","]:
        p = p.replace(ch, " ")
    parts = [x for x in p.split(" ") if x]
    return parts


def build_class_nouns_from_tokens(token_info_batch, class_names, allow_overlap: bool = False):
    """
    Improved token-to-class matching with phrase support.

    - Supports multi-word phrases (e.g. "built-up area", "bare land") that get split by the tokenizer.
    - Uses token continuity: slides the phrase's word sequence over the token sequence for contiguous matches.
    - Also supports single-word matching via substring fallback (e.g. "forest" in "forest</w>").

    Args:
        token_info_batch: List[ token_info ] where token_info: List[(pos, tok_str, tok_id)]
        class_names: List[str], may include multi-word phrases (with spaces/hyphens)
        allow_overlap: if True, a token may match multiple classes/phrases (default: longer phrases
            consume their token span exclusively).

    Returns:
        all_nouns: List[ List[(class_name, [token_positions...])] ]
    """
    all_nouns = []

    # Sort class_names by word count descending so longer phrases are matched first.
    cname_specs = []
    for cname in class_names:
        words = _split_phrase_words(cname)
        cname_specs.append((cname, words))
    cname_specs.sort(key=lambda x: len(x[1]), reverse=True)

    for token_info in token_info_batch:
        class_to_indices = {c: [] for c in class_names}

        # 1) Build position and normalized token lists
        positions = []
        toks = []
        for pos, tok_str, tok_id in token_info:
            positions.append(int(pos))
            toks.append(_norm_clip_token(tok_str))

        n = len(toks)
        used = [False] * n

        # 2) Contiguous phrase match: slide word sequence over token sequence.
        #    A match requires each phrase word to be contained in the corresponding token (allows </w> suffixes).
        for cname, words in cname_specs:
            if len(words) == 0:
                continue

            L = len(words)
            for i in range(0, n - L + 1):
                if (not allow_overlap) and any(used[i : i + L]):
                    continue

                ok = True
                for j, w in enumerate(words):
                    if not w:
                        ok = False
                        break
                    tj = toks[i + j]
                    if not tj:
                        ok = False
                        break
                    if w not in tj:
                        ok = False
                        break

                if ok:
                    class_to_indices[cname].extend(positions[i : i + L])
                    if not allow_overlap:
                        for k in range(i, i + L):
                            used[k] = True

        # 3) Fallback: substring match on remaining tokens (single-word class names only)
        for idx in range(n):
            if (not allow_overlap) and used[idx]:
                continue
            s = toks[idx]
            if not s:
                continue
            for cname, words in cname_specs:
                if len(words) != 1:
                    continue
                w = words[0]
                if w and (w in s):
                    class_to_indices[cname].append(positions[idx])
                    if not allow_overlap:
                        used[idx] = True
                    break

        # 4) Deduplicate and sort positions within each class
        nouns_single = []
        for c in class_names:
            if len(class_to_indices[c]) == 0:
                nouns_single.append((c, []))
            else:
                uniq = sorted(set(class_to_indices[c]))
                nouns_single.append((c, uniq))

        all_nouns.append(nouns_single)

    return all_nouns

def semantic_mask(image, pred, label_to_mask):
  num_fig = len(label_to_mask)
  plt.figure(figsize=(20, 20))
  for i,label in enumerate(label_to_mask.keys()):
      ax = plt.subplot(1, num_fig, i+1)
      image = image.reshape(512*512,-1)
      bin_mask = np.zeros_like(image)
      for mask in label_to_mask[label]:
        bin_mask[(pred.reshape(512*512)==mask).flatten(),:] = 1
      ax.imshow((image*bin_mask).reshape(512,512,-1))
      ax.set_title(label,fontdict={"fontsize":30})
      ax.axis("off")

def _fast_hist(label_true, label_pred, n_class):
    # Adapted from https://github.com/janghyuncho/PiCIE/blob/c3aa029283eed7c156bbd23c237c151b19d6a4ad/utils.py#L99
    pred_n_class = np.maximum(n_class,label_pred.max()+1)
    mask = (label_true >= 0) & (label_true < n_class) # Exclude unlabelled data.
    hist = np.bincount(pred_n_class * label_true[mask] + label_pred[mask],\
                       minlength=n_class * pred_n_class).reshape(n_class, pred_n_class)
    return hist

def hungarian_matching(pred,label,n_class):
  # X,Y: b x 512 x 512
  batch_size = pred.shape[0]
  tp = np.zeros(n_class)
  fp = np.zeros(n_class)
  fn = np.zeros(n_class)
  all = 0
  for i in range(batch_size):
    hist = _fast_hist(label[i].flatten(),pred[i].flatten(),n_class)
    row_ind, col_ind = LinearSumAssignment(hist,maximize=True)
    all += hist.sum()
    fn += (np.sum(hist, 1) - hist[row_ind,col_ind])
    tp += hist[row_ind,col_ind]
    hist = hist[:, col_ind] # re-order hist to align labels to calculate FP
    fp += (np.sum(hist, 0) - np.diag(hist))
  return tp,fp,fn,all

def cluster_to_label_matching(pred, label, n_class, ignore_label: int = -1, strategy: str = "max_intersection"):
  """
  Many-to-one matching: when the number of predicted clusters > n_class, assign each cluster
  to the most relevant GT class.

  Args:
    pred:  (B,H,W) int, predicted cluster ids (may be more than n_class)
    label: (B,H,W) int, GT class ids in [0, n_class-1]; pixels equal to ignore_label are skipped
    n_class: number of GT classes
    ignore_label: label value to ignore (default -1)
    strategy:
      - "max_intersection": assign each cluster to the class with the most overlapping pixels (stable default)
      - "max_iou":          assign each cluster to the class with the highest IoU

  Returns:
    tp, fp, fn, all: same meanings as hungarian_matching (all is an int)
    cluster_acc: correct clusters / total clusters (macro)
    cluster_acc_weighted: pixel-weighted cluster accuracy
  """
  pred = np.asarray(pred)
  label = np.asarray(label)

  if pred.shape != label.shape:
    raise ValueError(f"pred/label shape mismatch: pred={pred.shape}, label={label.shape}")

  batch_size = pred.shape[0]
  tp = np.zeros(n_class, dtype=np.float64)
  fp = np.zeros(n_class, dtype=np.float64)
  fn = np.zeros(n_class, dtype=np.float64)
  all_pix = 0

  clu_correct = 0
  clu_total = 0
  clu_area_correct = 0
  clu_area_total = 0

  for i in range(batch_size):
    p = pred[i].reshape(-1)
    y = label[i].reshape(-1)

    valid = (y != ignore_label) & (y >= 0) & (y < n_class)
    if valid.sum() == 0:
      continue

    p = p[valid]
    y = y[valid]
    all_pix += int(valid.sum())

    # Compress cluster ids via np.unique to avoid memory blowup from bincount
    clusters, inv = np.unique(p, return_inverse=True)   # inv in [0..K-1]
    K = int(clusters.shape[0])

    # hist[c, k] = count of pixels where GT=c and cluster_idx=k
    hist = np.zeros((n_class, K), dtype=np.int64)
    np.add.at(hist, (y.astype(np.int64), inv.astype(np.int64)), 1)

    gt_area = hist.sum(axis=1)          # (n_class,)
    cl_area = hist.sum(axis=0)          # (K,)

    if strategy == "max_intersection":
      assign = hist.argmax(axis=0)      # (K,) each cluster assigned to class with max intersection
    elif strategy == "max_iou":
      inter = hist.astype(np.float64)
      denom = (gt_area[:, None].astype(np.float64) + cl_area[None, :].astype(np.float64) - inter)
      iou = np.divide(inter, denom, out=np.zeros_like(inter), where=(denom > 0))
      assign = iou.argmax(axis=0)
    else:
      raise ValueError(f"Unknown strategy={strategy}")

    # Accumulate TP/FP/FN based on many-to-one mapping.
    # For GT class c:
    #   TP_c = sum_{k assigned to c} hist[c,k]
    #   FP_c = sum_{k assigned to c} (cluster_area[k] - hist[c,k])
    #   FN_c = gt_area[c] - TP_c
    for c in range(n_class):
      ks = np.where(assign == c)[0]
      if ks.size == 0:
        fn[c] += gt_area[c]
        continue

      inter_c = hist[c, ks].sum()
      area_pred_c = cl_area[ks].sum()

      tp[c] += inter_c
      fp[c] += (area_pred_c - inter_c)
      fn[c] += (gt_area[c] - inter_c)

    # Predicted semantic class = clusters[k]; GT semantic class = assign[k] (many-to-one match result).
    # Only count clusters in [0, n_class-1]; skip out-of-range.
    for k in range(K):
      pred_class = int(clusters[k])
      if pred_class < 0 or pred_class >= n_class:
        continue
      gt_class_for_cluster = int(assign[k])
      area_k = int(cl_area[k])

      clu_total += 1
      clu_area_total += area_k
      if pred_class == gt_class_for_cluster:
        clu_correct += 1
        clu_area_correct += area_k

  cluster_acc = (clu_correct / clu_total) if clu_total > 0 else float("nan")
  cluster_acc_weighted = (clu_area_correct / clu_area_total) if clu_area_total > 0 else float("nan")

  return (
    tp,
    fp,
    fn,
    all_pix,
    cluster_acc,
    cluster_acc_weighted,
    clu_correct,
    clu_total,
    clu_area_correct,
    clu_area_total,
  )
