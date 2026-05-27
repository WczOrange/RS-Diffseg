import copy
from sklearn.cluster import KMeans
import numpy as np
import os
import matplotlib.pyplot as plt
from collections import defaultdict
import time
import threading

import torch
import torch.nn.functional as F

class DiffSeg:
  # mask_merge timing stats (ms), shared across instances
  mask_merge_time_avg_ms: float = 0.0
  _mask_merge_time_total_s: float = 0.0
  _mask_merge_time_calls: int = 0
  _mask_merge_time_lock = threading.Lock()

  def __init__(self, kl_threshold, refine, num_points, resolution, device='cuda'):
    self.kl_threshold = np.array(kl_threshold)
    self.refine = refine
    self.device = device
    self.resolution = resolution

    self.grid = self.generate_sampling_grid(num_points)

  def generate_sampling_grid(self,num_of_points):
    segment_len = (64-1)//(num_of_points-1)
    total_len = segment_len*(num_of_points-1)
    start_point = (64-1 - total_len)//2
    x_new = np.linspace(start_point, total_len+start_point, num_of_points)
    y_new = np.linspace(start_point, total_len+start_point, num_of_points)
    x_new,y_new=np.meshgrid(x_new,y_new,indexing='ij')
    points = np.concatenate(([x_new.reshape(-1,1),y_new.reshape(-1,1)]),axis=-1).astype(int)
    return points

  def get_weight_ratio(self, weight_list):
    sizes = []
    for weights in weight_list:
      sizes.append(np.sqrt(weights.shape[-2]))
    denom = np.sum(sizes)
    return sizes / denom

  def aggregate_weights(self, weight_list, weight_ratio=None):
    if weight_ratio is None:
      weight_ratio = self.get_weight_ratio(weight_list)

    aggre_weights = torch.zeros((64, 64, 64, 64), dtype=torch.float16, device=self.device)

    for index,weights in enumerate(weight_list):
      size = int(np.sqrt(weights.shape[-1]))
      ratio = int(64/size)
      weights = weights.mean(dim=0).reshape(-1, size, size)  # (C, H, W)
      weights = weights.unsqueeze(0)  # (1, C, H, W)
      weights = F.interpolate(
          weights,
          size=(64, 64),
          mode="bilinear",
          align_corners=False
      )  # (1, C, 64, 64)
      weights = weights.squeeze(0)    # (C, 64, 64)
      weights = weights.reshape(size, size, 64, 64)

      sum_map = weights.sum(dim=(2, 3), keepdim=True)
      sum_map = torch.clamp(sum_map, min=1e-8)
      weights = weights / sum_map

      weights = weights.repeat_interleave(ratio, dim=0)
      weights = weights.repeat_interleave(ratio, dim=1)

      w = float(weight_ratio[index])
      aggre_weights = aggre_weights + weights * w

    return aggre_weights

  def aggregate_x_weights(self, weight_list, weight_ratio=None):
    if weight_ratio is None:
      weight_ratio = self.get_weight_ratio(weight_list)

    aggre_weights = torch.zeros((self.resolution, self.resolution, 77), dtype=torch.float16, device=self.device)

    for index,weights in enumerate(weight_list):
      size = int(np.sqrt(weights.shape[-2]))
      ratio = int(self.resolution/size)

      weights = weights.mean(dim=0).reshape(1, size, size, -1)  # (1, H, W, C)
      weights = weights.permute(0, 3, 1, 2)  # (1, C, H, W)
      weights = F.interpolate(
          weights,
          size=(self.resolution, self.resolution),
          mode="bilinear",
          align_corners=False
      )  # (1, C, 512, 512)
      weights = weights.permute(0, 2, 3, 1).squeeze(0)  # (512, 512, C)

      sum_map = weights.sum(dim=-1, keepdim=True)
      sum_map = torch.clamp(sum_map, min=1e-8)
      weights = weights / sum_map

      w = float(weight_ratio[index])
      aggre_weights = aggre_weights + weights * w

      del weights, sum_map
    return aggre_weights

  def KL(self, x, Y):
      """
      x, Y: torch.Tensor with last two dims (H, W); leading dims broadcast.
      Returns symmetric KL summed over the last two dims.
      """
      qoutient = torch.log(x) - torch.log(Y)
      kl_1 = (x * qoutient).sum(dim=(-2, -1)) / 2.0
      kl_2 = -(Y * qoutient).sum(dim=(-2, -1)) / 2.0
      return kl_1 + kl_2

  def mask_merge(self, iter, attns, kl_threshold, grid=None):
    thr = float(kl_threshold[iter])

    if iter == 0:
      grid_t = torch.from_numpy(grid).to(device=self.device, dtype=torch.long)

      anchors = attns[grid_t[:, 0], grid_t[:, 1], :, :]  # (256, 64, 64)
      anchors = anchors.unsqueeze(1)        # 256 x 1 x 64 x 64
      attns_reshaped = attns.reshape(1, 4096, 64, 64)  # 1 x 4096 x 64 x 64

      split = int(np.sqrt(grid.shape[0]))
      kl_bin_list = []
      for i in range(split):
        a = anchors[i*split:(i+1)*split].to(torch.float16)  # (split, 1, 64, 64)
        b = attns_reshaped.to(torch.float16)                # (1, 4096, 64, 64)

        kl_val = self.KL(a, b)          # (split, 4096)
        temp = (kl_val < thr)
        kl_bin_list.append(temp)

      kl_bin = torch.cat(kl_bin_list, dim=0).to(torch.float16)  # 256 x 4096
      attns_flat = attns.reshape(4096, 64*64)   # 4096 x 4096
      denom = kl_bin.sum(dim=1, keepdim=True)
      denom = torch.clamp(denom, min=1e-8)
      merged = kl_bin @ attns_flat / denom               # 256 x 4096
      new_attns = merged.reshape(-1, 64, 64)           # 256 x 64 x 64

      del anchors, attns_reshaped, kl_bin_list, kl_bin, attns_flat, denom, merged, grid_t

      return new_attns

    else:
      matched = torch.zeros(attns.shape[0], dtype=torch.bool, device=self.device)
      new_attns = []
      for i in range(attns.shape[0]):
        if matched[i]:
          continue
        matched[i] = True

        anchor = attns[i]   # 64 x 64
        kl_val = self.KL(anchor.unsqueeze(0), attns) # (N,)
        kl_bin = (kl_val < thr)

        if kl_bin.sum() > 0:
          matched = matched | kl_bin
          aggregated_attn = attns[kl_bin].mean(0)
          new_attns.append(aggregated_attn.unsqueeze(0))
    new_attns_t = torch.cat(new_attns, dim=0)

    del matched, new_attns, anchor, kl_val, kl_bin, aggregated_attn

    return new_attns_t

  def generate_masks(self, attns, kl_threshold, grid):
    cuda_sync = False
    try:
      device_obj = self.device if isinstance(self.device, torch.device) else torch.device(self.device)
      cuda_sync = (device_obj.type == 'cuda') and torch.cuda.is_available()
    except Exception:
      cuda_sync = False

    for i in range(len(kl_threshold)):
      if i == 0:
        if cuda_sync:
          torch.cuda.synchronize()
        t0 = time.perf_counter()
        attns_merged = self.mask_merge(i, attns, kl_threshold, grid=grid)
        if cuda_sync:
          torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t0

        cls = type(self)
        with cls._mask_merge_time_lock:
          cls._mask_merge_time_total_s += float(elapsed_s)
          cls._mask_merge_time_calls += 1
          cls.mask_merge_time_avg_ms = (cls._mask_merge_time_total_s / max(cls._mask_merge_time_calls, 1)) * 1000.0
      else:
        if cuda_sync:
          torch.cuda.synchronize()
        t0 = time.perf_counter()
        attns_merged = self.mask_merge(i, attns_merged, kl_threshold)
        if cuda_sync:
          torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t0

        cls = type(self)
        with cls._mask_merge_time_lock:
          cls._mask_merge_time_total_s += float(elapsed_s)
          cls._mask_merge_time_calls += 1
          cls.mask_merge_time_avg_ms = (cls._mask_merge_time_total_s / max(cls._mask_merge_time_calls, 1)) * 1000.0

    # KMeans refinement (optional, for better visual consistency)
    if self.refine:
      attns_np = attns.reshape(-1,64*64).detach().cpu().numpy()
      attns_merged_np = attns_merged.reshape(attns_merged.shape[0], -1).detach().cpu().numpy()

      kmeans = KMeans(n_clusters=attns_merged.shape[0], init=attns_merged_np, n_init=1).fit(attns_np)
      clusters = kmeans.labels_
      merged_list = []
      for i in range(len(set(clusters))):
        cluster = (i == clusters)
        merged_list.append(attns[cluster,:].mean(0).reshape(64,64))
      attns_merged = torch.from_numpy(np.stack(merged_list, axis=0)).to(self.device, dtype=torch.float16)

      del attns_np, attns_merged_np, kmeans, clusters, merged_list, cluster

    # Upsampling
    attns_merged = attns_merged.unsqueeze(1)  # (M, 1, 64, 64)
    upsampled = F.interpolate(
        attns_merged,
        size=(self.resolution, self.resolution),
        mode="bilinear",
        align_corners=False
    )  # (M, 1, 512, 512)

    # Non-Maximum Suppression: argmax over mask dimension
    upsampled = upsampled.squeeze(1)  # (M, 512, 512)
    M_final = torch.argmax(upsampled, dim=0)  # (512, 512)

    del attns, attns_merged, upsampled

    return M_final.detach().cpu().numpy()

  def segment(self, weight_list, weight_ratio = None):
    M_list = []
    for i in range(len(weight_list[0])):
      batch_i_weights = [w[i] for w in weight_list]  # each w[b]: (C, L) or (C, H, W)
      weights = self.aggregate_weights(batch_i_weights, weight_ratio=weight_ratio)

      M_final = self.generate_masks(weights, self.kl_threshold, self.grid)
      M_list.append(M_final)

      del batch_i_weights, weights, M_final

    return np.array(M_list)

  def get_semantics(self, pred, x_weight, nouns, voting="majority"):
        pred_t = torch.from_numpy(pred).to(self.device)

        indices = [item[0]+1 for item in nouns]  # skip the first BOS token
        prompt_list = [item[1] for item in nouns]
        x_weight = x_weight[:, :, indices]  # size x size x N

        H, W, N = x_weight.shape
        x_weight = x_weight.reshape(H * W, N)  # (H*W, N)

        norm = torch.linalg.norm(x_weight, dim=0, keepdim=True)
        norm = torch.clamp(norm, min=1e-8)
        x_weight = x_weight / norm

        pred_t = pred_t.reshape(H * W, -1)
        if pred_t.shape[1] != 1:
          pred_t = pred_t[:, 0:1]
        pred_t = pred_t.squeeze(-1)  # (H*W,)

        label_to_mask = defaultdict(list)

        unique_labels = torch.unique(pred_t).detach().cpu().tolist()
        for i in unique_labels:
          mask = (pred_t == i)  # (H*W,)

          if voting == "majority":
            logits = x_weight[mask, :]  # M x N
            if logits.numel() == 0:
              continue
            index = torch.argmax(logits, dim=-1)  # M
            median_idx = int(torch.median(index).item())
            category = prompt_list[median_idx]
          else:
            logits = x_weight[mask, :]  # M x N
            if logits.numel() == 0:
              continue
            logit_mean = logits.mean(dim=0)  # N
            max_idx = int(torch.argmax(logit_mean).item())
            category = prompt_list[max_idx]

          label_to_mask[category].append(i)

        return label_to_mask

  def visualize_attn_maps(self, attns: torch.Tensor, save_dir: str, prefix: str = "attn", global_max: float = None):
    """
    Save (M, H, W) attention maps as color-coded images using matplotlib colormaps.

    Accepts:
      - (H, W)         : single attention map
      - (M, H, W)      : M attention maps
      - (H, W, C)      : channels-last (saved per channel)
    """
    os.makedirs(save_dir, exist_ok=True)

    if attns.dim() == 2:
      attns = attns.unsqueeze(0)
    elif attns.dim() == 3:
      if attns.shape[0] == attns.shape[1] and attns.shape[2] != attns.shape[1]:
        attns = attns.permute(2, 0, 1)
    else:
      raise ValueError(f"visualize_attn_maps expects 2D/3D tensor, got shape={tuple(attns.shape)}")

    attns = attns.detach().cpu().float()  # (M, H, W)

    M = attns.shape[0]

    for i in range(M):
      attn_map = attns[i]  # (64, 64)
      attn_map = torch.nan_to_num(attn_map, nan=0.0, posinf=0.0, neginf=0.0)

      if global_max is not None:
        vmin = 0.0
        vmax = float(global_max)
      else:
        vmin = float(attn_map.min())
        vmax = float(attn_map.max())

      if not np.isfinite(vmax):
        vmax = float(attn_map.max())
      if not np.isfinite(vmin):
        vmin = float(attn_map.min())
      if vmax - vmin < 1e-8:
        vmax = vmin + 1e-8

      norm_map = (attn_map - vmin) / (vmax - vmin)
      norm_map = norm_map.clamp(0.0, 1.0)

      save_path = os.path.join(save_dir, f"{prefix}_{i:03d}.png")

      try:
        fig, ax = plt.subplots(figsize=(3, 3), dpi=100)
        ax.axis("off")
        ax.imshow(
          norm_map.numpy(),
          cmap="viridis",
          vmin=0.0,
          vmax=1.0,
          interpolation="nearest",
        )
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        fig.savefig(save_path, pad_inches=0)
        plt.close(fig)
      except Exception:
        try:
          plt.imsave(save_path, norm_map.numpy(), cmap="viridis", vmin=0.0, vmax=1.0)
        finally:
          plt.close("all")

from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

class RS_DiffSeg(DiffSeg):
  mask_merge_time_avg_ms: float = 0.0
  _mask_merge_time_total_s: float = 0.0
  _mask_merge_time_calls: int = 0
  _mask_merge_time_lock = threading.Lock()

  # Whether to save per-member-token attention maps in cut_x_weights (off by default)
  save_cut_xw_token_vis: bool = False
  cut_xw_token_vis_dir: str = "./attn_vis/x_weight/cut_x_weights_tokens/"

  def __init__(
      self,
      kl_threshold,
      num_points,
      resolution,
      refine = False,
      device='cuda',
      upsample=True,
      linkage='average',
      merge_rounds: int = 3,
      dist = 'kl'
  ):

      super().__init__(kl_threshold, refine, num_points, resolution, device)
      self.linkage_method = linkage
      self.upsample = upsample
      self.num_points = num_points
      self.merge_rounds = max(int(merge_rounds), 1)

      grid_np = self.generate_sampling_grid(num_points)
      self.grid = torch.from_numpy(grid_np.astype(np.int64))
      self.dist = dist.lower()
      assert self.dist in ['kl', 'js', 'cos'], "dist must be 'kl', 'js', or 'cos'"

########## Utility functions ##########
  def _pairwise_symmetric_kl(self, attns_flat: torch.Tensor, chunk_size: int = 256) -> np.ndarray:
    """
    Compute pairwise symmetric KL distances between N attention maps.

    Flattened and vectorized; chunked to avoid OOM.

    Args:
      attns_flat : (N, D) tensor, D = 64*64, each row is a flattened normalized attention map
      chunk_size : chunk size to limit peak GPU memory

    Returns:
      (N*(N-1)//2,) numpy array in scipy condensed distance format
    """
    N = attns_flat.shape[0]
    log_attns = torch.log(attns_flat.clamp(min=1e-12))  # (N, D)

    condensed = []

    for i in range(0, N, chunk_size):
      i_end = min(i + chunk_size, N)
      p = attns_flat[i:i_end]          # (chunk_i, D)
      log_p = log_attns[i:i_end]       # (chunk_i, D)

      for j in range(0, N, chunk_size):
        j_end = min(j + chunk_size, N)

        q = attns_flat[j:j_end]        # (chunk_j, D)
        log_q = log_attns[j:j_end]     # (chunk_j, D)

        # sym_kl(p, q) = 0.5 * [ sum(p*log_p) - sum(p*log_q) + sum(q*log_q) - sum(q*log_p) ]
        p_log_p = (p * log_p).sum(dim=1)          # (chunk_i,)
        q_log_q = (q * log_q).sum(dim=1)          # (chunk_j,)
        p_log_q = p @ log_q.T                      # (chunk_i, chunk_j)
        q_log_p = q @ log_p.T                      # (chunk_j, chunk_i)

        kl_matrix = 0.5 * (
            p_log_p.unsqueeze(1)
            - p_log_q
            + q_log_q.unsqueeze(0)
            - q_log_p.T
        )

        kl_np = kl_matrix.detach().cpu().float().numpy()

        for local_r in range(i_end - i):
          global_r = i + local_r
          col_start = max(0, global_r + 1 - j)
          if col_start < (j_end - j):
            condensed.append(kl_np[local_r, col_start:])

        del p_log_q, q_log_p, kl_matrix, kl_np

      del p, log_p

    del log_attns

    condensed = np.concatenate(condensed).astype(np.float64)
    condensed = np.maximum(condensed, 0.0)
    return condensed

  def _pairwise_js_divergence(self, attns_flat: torch.Tensor, chunk_size: int = 256) -> np.ndarray:
    """
    Compute pairwise Jensen-Shannon divergence between N attention maps.
    JS is a true metric (after sqrt), bounded and numerically stable.
    """
    N = attns_flat.shape[0]
    condensed = []

    for i in range(0, N, chunk_size):
      i_end = min(i + chunk_size, N)
      p = attns_flat[i:i_end]  # (chunk_i, D)

      for j in range(0, N, chunk_size):
        j_end = min(j + chunk_size, N)
        q = attns_flat[j:j_end]  # (chunk_j, D)

        p_exp = p.unsqueeze(1)  # (chunk_i, 1, D)
        q_exp = q.unsqueeze(0)  # (1, chunk_j, D)
        m = 0.5 * (p_exp + q_exp)  # (chunk_i, chunk_j, D)
        m = m.clamp(min=1e-12)

        log_m = torch.log(m)
        kl_pm = (p_exp * (torch.log(p_exp.clamp(min=1e-12)) - log_m)).sum(dim=-1)  # (ci, cj)
        kl_qm = (q_exp * (torch.log(q_exp.clamp(min=1e-12)) - log_m)).sum(dim=-1)  # (ci, cj)
        js = 0.5 * (kl_pm + kl_qm)  # (chunk_i, chunk_j)

        js_np = js.detach().cpu().float().numpy()
        for local_r in range(i_end - i):
          global_r = i + local_r
          col_start = max(0, global_r + 1 - j)
          if col_start < (j_end - j):
            condensed.append(js_np[local_r, col_start:])

        del p_exp, q_exp, m, log_m, kl_pm, kl_qm, js, js_np
      del p

    condensed = np.concatenate(condensed).astype(np.float64)
    return np.maximum(condensed, 0.0)

  def _pairwise_cosine_distance(self, attns_flat: torch.Tensor, chunk_size: int = 256) -> np.ndarray:
    """
    Compute pairwise cosine distance: d = 1 - cosine_sim.
    Returns condensed (scipy) format.
    """
    N, D = attns_flat.shape
    x = attns_flat.float().to(self.device)
    x = x / x.norm(dim=1, keepdim=True).clamp(min=1e-8)

    condensed = []
    for i in range(0, N, chunk_size):
      i_end = min(i + chunk_size, N)
      a = x[i:i_end]                      # (ci, D)
      sim = torch.matmul(a, x.t())        # (ci, N)
      dist = (1.0 - sim).clamp(min=0.0)   # (ci, N)

      dist_np = dist.detach().cpu().float().numpy()
      for local_r in range(i_end - i):
        global_r = i + local_r
        condensed.append(dist_np[local_r, global_r + 1:])

      del a, sim, dist, dist_np

    condensed = np.concatenate(condensed).astype(np.float64)
    condensed = np.maximum(condensed, 0.0)
    return condensed

  def crop_border_and_upsample(self, attns: torch.Tensor) -> torch.Tensor:
    """
    Crop one-pixel border from 64x64 attention maps (to 62x62) then upsample back to 64x64.

    Accepts:
      - (64, 64)
      - (N, 64, 64)
    """
    single = False
    if attns.dim() == 2:
      single = True
      attns = attns.unsqueeze(0)

    if attns.dim() != 3 or attns.shape[1] != 64 or attns.shape[2] != 64:
      raise ValueError(f"Expected shape (64,64) or (N,64,64), got {attns.shape}")

    x = attns.unsqueeze(1)  # (N, 1, 64, 64)
    x_cropped = x[:, :, 1:-1, 1:-1]  # (N, 1, 62, 62)
    x_upsampled = F.interpolate(
        x_cropped,
        size=(64, 64),
        mode="bilinear",
        align_corners=False,
    )  # (N, 1, 64, 64)

    out = x_upsampled.squeeze(1)  # (N, 64, 64)
    if single:
      out = out.squeeze(0)

    return out

  def _debug_plot_elbow(self, merge_dists: np.ndarray, thr: float, save_path: str):
    """
    Debug: plot hierarchical clustering merge_dists curve with the selected threshold marked.

    Args:
        merge_dists: (L,) distances from Z[:, 2]
        thr: selected distance threshold
        save_path: e.g. "./attn_vis/elbow/elbow_000.png"
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    L = merge_dists.size
    ks = np.arange(L, dtype=np.float64)

    plt.figure(figsize=(5, 4))
    plt.plot(ks, merge_dists, marker='o', linewidth=1, markersize=2, label='merge_dists')

    idx_thr = int(np.argmin(np.abs(merge_dists - thr)))
    plt.scatter([idx_thr], [merge_dists[idx_thr]], color='red', s=30, label=f'thr≈{thr:.4f}')

    plt.xlabel("merge step (k)")
    plt.ylabel("distance")
    plt.title("Hierarchical clustering merge distances")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

########## Core algorithm ##########
  def generate_sampling_grid2(self, num_of_points):
    """
    Center-dense, edge-sparse anchor point generation (no overlap).

    Uses half of num_of_points to uniformly sample anchors over the full 64x64 image,
    and the other half uniformly over a center region.

    Args:
        num_of_points : number of sampling points per side
        center_size   : side length of the center region in pixels (default 48, range [4, 62])

    Returns:
        (K, 2) array of (i, j) pixel coordinates, 0 <= i,j < 64.
    """
    num_global = num_of_points // 2
    num_center = num_of_points - num_global

    # Full-image 64x64 uniform sampling
    if num_global > 1:
      seg_g = 64 // (num_global)
      total_g = seg_g * (num_global - 1) + 1
      start_g = (64 - 1 - total_g) // 2

      global_coords_1d = np.linspace(start_g, start_g + total_g, num_global).astype(int)
      xg, yg = np.meshgrid(global_coords_1d, global_coords_1d, indexing='ij')
      global_pts = np.stack([xg.ravel(), yg.ravel()], axis=-1)  # (num_global^2, 2)
    else:
      raise ValueError("num_of_points too small for full-image grid. Use at least num_of_points >= 4.")

    print(f"global grid: num_global={num_global}, seg_g={seg_g}, total_g={total_g}, start_g={start_g}")
    print(global_coords_1d)

    # Center region sampling (avoid overlap with global grid)
    center_start_coord = global_coords_1d[1]
    center_end_coord = global_coords_1d[-2]
    center_size = center_end_coord - center_start_coord + 1
    if num_center > 1:
      seg_c = center_size // (num_center)
      total_c = seg_c * (num_center - 1) + 1
      start_c = center_start_coord + (center_size - 1 - total_c) // 2

      center_coords_1d = np.linspace(start_c, start_c + total_c, num_center).astype(int)
      # Offset any accidental overlap with global coords
      for i in range(len(center_coords_1d)):
        if center_coords_1d[i] in global_coords_1d:
          center_coords_1d[i] = center_coords_1d[i] + seg_c // 2

      xc, yc = np.meshgrid(center_coords_1d, center_coords_1d, indexing='ij')
      center_pts = np.stack([xc.ravel(), yc.ravel()], axis=-1)
    else:
      raise ValueError("num_of_points too small for center grid. Use at least num_of_points >= 4.")

    print(f"center grid: num_center={num_center}, seg_c={seg_c}, total_c={total_c}, start_c={start_c}")
    print(center_coords_1d)

    all_pts = np.vstack([global_pts, center_pts])

    return all_pts.astype(int)

  def generate_kmeansPP_anchors(self, attns: torch.Tensor, k: int, seed: int = 0) -> torch.Tensor:
    """
    K-Means++ style anchor selection in attention space.

    Args:
        attns : (H, W, 64, 64)
        k     : desired number of anchors
    """
    device = attns.device
    H, W = attns.shape[:2]
    N = H * W
    k = min(k, N)

    attns_flat = attns.reshape(N, -1)           # (N, 4096)
    log_attns = torch.log(attns_flat.clamp(min=1e-12))  # (N, D)

    anchors_lin = torch.empty(k, dtype=torch.long, device=device)
    anchors_lin[0] = 0  # first anchor fixed to top-left corner

    min_kl = torch.full((N,), float('inf'), device=device)

    for anchor_id in range(1, k):
      a_idx = anchors_lin[anchor_id - 1]
      p = attns_flat[a_idx:a_idx+1]     # (1, D)
      log_p = log_attns[a_idx:a_idx+1]  # (1, D)

      q = attns_flat                    # (N, D)
      log_q = log_attns                 # (N, D)
      diff = p - q                      # (N, D)
      diff_log = log_p - log_q          # (N, D)
      kl = 0.5 * (diff * diff_log).sum(dim=1)  # (N,)

      min_kl = torch.minimum(min_kl, kl)

      probs = (min_kl.clamp(min=0.0) + 1e-12)
      probs_sum = probs.sum()
      if probs_sum <= 0:
        anchors_lin[anchor_id:] = torch.arange(anchor_id, k, device=device) % N
        break

      probs = probs / probs_sum
      next_idx = torch.multinomial(probs, 1)[0]
      anchors_lin[anchor_id] = next_idx

    # Linear index -> (i, j) coordinates
    anchors_lin_cpu = anchors_lin.detach().cpu()
    coords = torch.empty((k, 2), dtype=torch.long)
    for t, idx in enumerate(anchors_lin_cpu):
      idx_int = int(idx.item())
      i = idx_int // W
      j = idx_int % W
      coords[t, 0] = i
      coords[t, 1] = j

    anchors_ij = coords.to(device)

    del attns_flat, log_attns, min_kl, anchors_lin, anchors_lin_cpu, coords
    return anchors_ij  # (k, 2)

  def initial_merge_with_anchors(
    self,
    attns: torch.Tensor,
    chunk_size: int = 256,
    sigma: float = 1,
    top_k: int = 16,
  ) -> torch.Tensor:
    """
    1) Chunked distance from all pixels to all anchors.
    2) For each anchor j, select the top_k nearest pixels and apply soft weights
       (column-normalized so each anchor sums to 1).
    3) Weighted average of the top_k attention maps -> merged anchor result.
    """
    dist = self.dist.lower()
    if dist not in ("kl", "js", "cos"):
      raise ValueError(f"dist must be 'kl', 'js', or 'cos', got {dist}")

    H, W = attns.shape[:2]
    N = H * W
    D = 64 * 64

    attns_flat = attns.reshape(N, D).float().to(self.device)  # (N, D)

    grid_t = self.grid.to(self.device).long()  # (k, 2)
    k = grid_t.shape[0]

    anchor_indices = grid_t[:, 0] * W + grid_t[:, 1]  # (k,)
    anchors = attns_flat[anchor_indices]  # (k, D)

    if dist in ("kl", "js"):
      p_all = attns_flat.clamp(min=1e-12)
      q_all = anchors.clamp(min=1e-12)
      log_p_all = torch.log(p_all)
      log_q_all = torch.log(q_all)

    elif dist == "cos":
      p_all = attns_flat
      q_all = anchors
      p_all_norm = p_all / p_all.norm(dim=1, keepdim=True).clamp(min=1e-8)
      q_all_norm = q_all / q_all.norm(dim=1, keepdim=True).clamp(min=1e-8)

    # -------- 1. Chunked distances from all pixels to all anchors --------
    all_distances = torch.zeros((N, k), device=self.device)

    for start in range(0, N, chunk_size):
      end = min(start + chunk_size, N)

      if dist == "kl":
        p = p_all[start:end]
        log_p = log_p_all[start:end]
        p_log_p = (p * log_p).sum(dim=1)                 # (chunk_n,)
        q_log_q = (q_all * log_q_all).sum(dim=1)         # (k,)
        p_log_q = p @ log_q_all.T                        # (chunk_n, k)
        q_log_p = q_all @ log_p.T                        # (k, chunk_n)

        dist_matrix = 0.5 * (
            p_log_p.unsqueeze(1)
            - p_log_q
            + q_log_q.unsqueeze(0)
            - q_log_p.T
        )
        del p, log_p, p_log_p, q_log_q, p_log_q, q_log_p

      elif dist == "js":
        p = p_all[start:end]
        log_p = log_p_all[start:end]
        q = q_all.unsqueeze(0)          # (1, k, D)
        p_exp = p.unsqueeze(1)          # (chunk_n, 1, D)
        m = 0.5 * (p_exp + q)           # (chunk_n, k, D)
        m = m.clamp(min=1e-12)
        log_m = torch.log(m)            # (chunk_n, k, D)

        kl_pm = (p_exp * (log_p.unsqueeze(1) - log_m)).sum(dim=-1)  # (chunk_n, k)
        kl_qm = (q * (log_q_all.unsqueeze(0) - log_m)).sum(dim=-1)  # (chunk_n, k)

        dist_matrix = 0.5 * (kl_pm + kl_qm)  # (chunk_n, k)

        del q, p_exp, m, log_m, kl_pm, kl_qm

      else:  # dist == "cos"
        p = p_all_norm[start:end]
        sim = torch.matmul(p, q_all_norm.t())         # (chunk_n, k)
        dist_matrix = (1.0 - sim)                     # (chunk_n, k)
        del p, sim

      all_distances[start:end] = dist_matrix
      del dist_matrix

    # -------- 2. Per-anchor top_k selection & soft weight aggregation --------
    merged_list = []
    top_k_eff = min(int(top_k), N)

    for j in range(k):
      distances_j = all_distances[:, j]

      topk_vals, topk_idx = torch.topk(-distances_j, k=top_k_eff, largest=True)

      d_j = distances_j[topk_idx]
      d_j_shift = d_j - d_j.min()
      w_j = torch.exp(-d_j_shift / (2 * sigma ** 2))
      w_j = w_j / w_j.sum().clamp(min=1e-8)

      attns_topk = attns_flat[topk_idx]
      weighted_sum = (attns_topk * w_j.unsqueeze(1)).sum(dim=0)
      merged_list.append(weighted_sum.unsqueeze(0))

      del distances_j, topk_vals, topk_idx, d_j, d_j_shift, w_j, attns_topk, weighted_sum

    merged = torch.cat(merged_list, dim=0)            # (k, D)
    new_attns = merged.reshape(-1, 64, 64)

    del attns_flat, all_distances, merged_list, merged, grid_t, anchors, anchor_indices

    return new_attns

  def adaptive_threshold_elbow(self, Z: np.ndarray, N: int) -> float:
    """
    Elbow-based threshold selection for hierarchical clustering (finds the start of
    the flat-to-steep transition rather than the maximum gradient point):

    1. Extract merge_dists from Z (monotonically non-decreasing).
    2. Normalize x (k) and y (merge_dists) to [0,1].
    3. Find the point k_elbow farthest from the line (0,0)->(1,1), marking where
       the curve starts to deviate noticeably from linear growth.
    4. Average of merge_dists[k_elbow] and merge_dists[k_elbow+1] as the final threshold.
    """
    merge_dists = Z[:, 2].astype(np.float64)  # (N-1,)
    L = merge_dists.size

    if L == 0:
      return 0.0
    if L == 1:
      return float(merge_dists[0])

    # ---------- 1. Normalize x and y ----------
    ks = np.arange(L, dtype=np.float64)
    k_norm = ks / max(L - 1, 1)

    d_min = float(merge_dists[0])
    d_max = float(merge_dists[-1])
    if d_max - d_min < 1e-12:
      return d_min

    d_norm = (merge_dists - d_min) / (d_max - d_min)

    # ---------- 2. Elbow: point farthest from the line y=x (from (0,0) to (1,1)) ----------
    dist_to_line = np.abs(d_norm - k_norm)
    k_elbow = int(dist_to_line.argmax())

    # ---------- 3. Threshold from the elbow neighborhood ----------
    if k_elbow < L - 1:
      thr = 0.5 * (merge_dists[k_elbow] + merge_dists[k_elbow + 1])
    else:
      thr = merge_dists[k_elbow]

    return float(thr)

  def mask_merge(self, attns):
    """
    Two-stage merging:
      Stage 1: Anchor-based merging (4096 -> K = num_points^2)
      Stage 2: Hierarchical clustering on the K merged maps (K -> M)
    """
    usr_thr = float(self.kl_threshold) if not hasattr(self.kl_threshold, '__len__') else float(self.kl_threshold[-1])

    # --- Step 0: Crop border then upsample each attention map ---
    H, W = attns.shape[:2]
    D1, D2 = attns.shape[2:]
    assert H == 64 and W == 64 and D1 == 64 and D2 == 64, \
        f"Expected attns shape (64,64,64,64), got {attns.shape}"
    attns_reshaped = attns.reshape(H * W, D1, D2)
    attns_reshaped = self.crop_border_and_upsample(attns_reshaped)
    attns = attns_reshaped.reshape(H, W, D1, D2)

    # ---- Stage 1: Anchor merge ----
    self.grid = self.generate_kmeansPP_anchors(attns, k=int(self.num_points * self.num_points))
    attns_anchored = self.initial_merge_with_anchors(attns)
    N_anchored = attns_anchored.shape[0]

    # ---- Stage 2: Hierarchical clustering (K -> M) ----
    attns_flat = attns_anchored.reshape(N_anchored, 64 * 64).float()
    current_round = 0

    while current_round < self.merge_rounds and attns_flat.shape[0] > 1:
      N_cur = attns_flat.shape[0]
      # 2.1 Pairwise distance
      if self.dist == 'js':
        condensed_dist = self._pairwise_js_divergence(attns_flat, chunk_size=256)
      elif self.dist == 'kl':
        condensed_dist = self._pairwise_symmetric_kl(attns_flat, chunk_size=256)
      elif self.dist == 'cos':
        condensed_dist = self._pairwise_cosine_distance(attns_flat, chunk_size=256)
      else:
        raise ValueError(f"Unknown dist={self.dist}")
      Z = linkage(condensed_dist, method=self.linkage_method)

      thr = self.adaptive_threshold_elbow(Z, N_cur)

      labels = fcluster(Z, t=thr, criterion='distance') - 1
      n_clusters = len(set(labels))

      if n_clusters >= N_cur:  # no actual merging happened; stop early
        del condensed_dist, Z, labels
        break

      # 2.3 Cluster-mean aggregation
      labels_t = torch.from_numpy(labels).to(self.device)
      merged_list = []
      for c in range(n_clusters):
        mask = (labels_t == c)
        cluster_mean = attns_flat[mask].mean(dim=0)
        merged_list.append(cluster_mean)

      attns_flat = torch.stack(merged_list, dim=0)  # (n_clusters, D)

      del condensed_dist, Z, labels, labels_t, merged_list
      current_round += 1

    new_attns_t = attns_flat.reshape(-1, 64, 64)

    return new_attns_t

  def segment(self, weight_list, latents, weight_ratio = None):
    M_list = []
    for i in range(len(weight_list[0])):
      batch_i_weights = [w[i] for w in weight_list]
      weights = self.aggregate_weights(batch_i_weights, weight_ratio=weight_ratio)
      with torch.no_grad(): self.global_max = float(weights.max().item())

      M_Merged = self.mask_merge(weights)

      # Step 3 Upsampling
      if self.upsample:
        M_Merged = M_Merged.unsqueeze(1)  # (M, 1, 64, 64)
        M_Merged = F.interpolate(
            M_Merged,
            size=(self.resolution, self.resolution),
            mode="bilinear",
            align_corners=False
        ).squeeze(1)  # (M, 512, 512)

      # Step 4 NMS
      M_final = torch.argmax(M_Merged, dim=0)

      M_list.append(M_final.detach().cpu().numpy())

    return np.array(M_list)


  ########## Semantic processing ##########
  def _build_weighted_token_groups(self, nouns, synonym_groups):
    """
    Convert nouns and synonym_groups into weighted groups for x_weight cutting.

    Args:
        nouns: output format from build_class_nouns_from_tokens, i.e. [(token, [idx_list]), ...]
        synonym_groups: result of rs_data.build_weighted_synonym_prompt_and_groups

    Returns:
        weighted_groups: List[dict], each:
            {"class_name": ..., "members": [{"token": str, "idx": [int...], "w": float}, ...]}
    """
    if synonym_groups is None:
      return None

    token2idx = {}
    for item in nouns:
      if item is None:
        continue
      token = item[0]
      idxs = item[1]
      token2idx[token] = idxs

    weighted_groups = []
    for g in synonym_groups:
      members = []
      for term, w in zip(g["terms"], g["weights"]):
        idxs = token2idx.get(term, [])
        members.append({"token": term, "idx": idxs, "w": float(w)})
      weighted_groups.append({"class_name": g["class_name"], "members": members})
    return weighted_groups

  def cut_x_weights(self, x_weight_list, nouns, synonym_groups=None, save_token_vis=False, token_vis_dir=False):
    """
    Slice out semantically meaningful tokens from the full x_weight and package them.

    Returns:
        token_list: List[str] (length N)
        x_weight_classes_list: List[Tensor], each (H, W, N) on self.device
        N: int (reserved)
    """
    device = torch.device(self.device) if not isinstance(self.device, torch.device) else self.device

    weighted_groups = self._build_weighted_token_groups(nouns, synonym_groups)

    x_weight_classes_list = []

    if weighted_groups is None:
      token_list = [item[0] for item in nouns]
      indices_lists = [item[1] for item in nouns]
      N = len(token_list)

      for x_weight in x_weight_list:
        x_weight = x_weight.to(device)
        H, W, C = x_weight.shape
        x_weight_classes = torch.zeros((H, W, N), device=device, dtype=x_weight.dtype)

        for ci, idx_list in enumerate(indices_lists):
          if idx_list is None or len(idx_list) == 0:
            continue
          maps = x_weight[:, :, idx_list]
          x_weight_classes[:, :, ci] = maps.mean(-1)

        x_weight_classes_list.append(x_weight_classes)

    else:
      token_list = [g["class_name"] for g in weighted_groups]
      N = len(token_list)

      enable_vis = bool(save_token_vis)
      vis_dir = str(token_vis_dir)

      vis_step = int(getattr(self, "_cut_xw_token_vis_counter", 0))
      if enable_vis:
        os.makedirs(vis_dir, exist_ok=True)

      def _safe_name(s: str) -> str:
        return (
          str(s)
          .replace(" ", "_")
          .replace("/", "_")
          .replace("\\", "_")
          .replace(":", "_")
        )

      for lvl, x_weight in enumerate(x_weight_list):
        x_weight = x_weight.to(device)
        H, W, C = x_weight.shape
        x_weight_classes = torch.zeros((H, W, N), device=device, dtype=x_weight.dtype)

        level_gmax = float(x_weight.detach().max().item()) if x_weight.numel() > 0 else None

        for ci, g in enumerate(weighted_groups):
          num = None
          den = 0.0

          class_name = str(g.get("class_name", f"class{ci}"))
          class_safe = _safe_name(class_name)

          for mi, m in enumerate(g["members"]):
            idx_list = m.get("idx", None)
            w = float(m.get("w", 0.0))
            if idx_list is None or len(idx_list) == 0 or w <= 0:
              continue

            term = str(m.get("token", f"token{mi}"))
            term_safe = _safe_name(term)
            w_str = f"{w:.2f}".replace(".", "p")

            term_map = x_weight[:, :, idx_list].mean(-1)  # (heads, L_flat)
            if enable_vis:
              size = int(np.sqrt(term_map.shape[1]))
              term_map_vis = term_map.mean(dim=0).reshape(size, size)
              self.visualize_attn_maps(
                term_map_vis.detach().cpu().float(),
                save_dir=vis_dir,
                prefix=f"s{vis_step:06d}_lvl{lvl:02d}_c{ci:02d}_{class_safe}_m{mi:02d}_{term_safe}_w{w_str}",
              )
            num = term_map * w if num is None else (num + term_map * w)
            den += w

          if num is None or den == 0.0:
            continue

          x_weight_classes[:, :, ci] = num / den

        x_weight_classes_list.append(x_weight_classes)

      if enable_vis:
        setattr(self, "_cut_xw_token_vis_counter", vis_step + 1)

    return token_list, x_weight_classes_list, N

  def aggregate_x_weights(self, weight_list, weight_ratio=None):
    if weight_ratio is None:
      weight_ratio = [1.0 / len(weight_list)] * len(weight_list)

    aggre_weights = torch.zeros((self.resolution, self.resolution, weight_list[0].shape[-1]), dtype=torch.float16, device=self.device)

    for index,weights in enumerate(weight_list):
      size = int(np.sqrt(weights.shape[-2]))
      ratio = int(self.resolution/size)

      weights = weights.mean(dim=0).reshape(1, size, size, -1)  # (1, H, W, C)
      weights = weights.permute(0, 3, 1, 2)  # (1, C, H, W)
      weights = F.interpolate(
          weights,
          size=(self.resolution, self.resolution),
          mode="bilinear",
          align_corners=False
      )  # (1, C, H_res, W_res)
      weights = weights.permute(0, 2, 3, 1).squeeze(0)  # (H_res, W_res, C)

      w = float(weight_ratio[index])
      aggre_weights = aggre_weights + weights * w

      del weights
    return aggre_weights

  def activate_x_weight(
      self,
      x_weight: torch.Tensor,            # (H, W, N)
      activation: str = "sigmoid_zscore",
      tau: float = 1.0,
      gamma: float = 2.0,
      topq: float = 0.15,
  ) -> torch.Tensor:
    """
    Apply per-class spatial activation to x_weight. Returns x_act: (H, W, N) float tensor.
    """
    device = x_weight.device
    H, W, N = x_weight.shape
    P = H * W

    x = x_weight.float().reshape(P, N)

    if activation == "softmax_spatial":
      tau = float(tau)
      if tau <= 0:
        raise ValueError(f"tau must be > 0, got tau={tau}")
      x_act = torch.softmax(x / tau, dim=0)

    elif activation == "sigmoid_zscore":
      mean = x.mean(dim=0, keepdim=True)
      var = x.var(dim=0, keepdim=True, unbiased=False)
      z = (x - mean) / torch.sqrt(var.clamp(min=1e-8))
      x_act = torch.sigmoid(z)

    elif activation == "minmax_gamma":
      vmin = x.min(dim=0, keepdim=True).values
      vmax = x.max(dim=0, keepdim=True).values
      x01 = (x - vmin) / (vmax - vmin).clamp(min=1e-8)
      gamma = float(gamma)
      if gamma <= 0:
        raise ValueError(f"gamma must be > 0, got gamma={gamma}")
      x_act = x01.clamp(0, 1) ** gamma

    elif activation == "rank":
      topq = float(topq)
      if not (0.0 < topq < 1.0):
        raise ValueError(f"topq must be in (0,1), got topq={topq}")
      thr = torch.quantile(x, 1.0 - topq, dim=0, keepdim=True)
      x_act = torch.where(x >= thr, x, torch.zeros_like(x))
      vmax = x_act.max(dim=0, keepdim=True).values.clamp(min=1e-8)
      x_act = x_act / vmax
    else:
      raise ValueError(f"Unknown activation={activation}")

    return x_act.reshape(H, W, N)

  def mask_sem_merge(
      self,
      x_act: torch.Tensor,     # (H, W, N) activated x_weight
      pred_t: torch.Tensor,    # (H, W) or (P,)
      token_list,
      pooling: str = "topk",
      topk_ratio: float = 0.2,
  ):
    """
    Within-mask aggregation of activated x_weights: compute per-mask class scores
    and argmax to get mask->class assignments.

    Returns:
        label_to_mask: dict[token_name, List[mask_id]]
    """
    device = x_act.device
    H, W, N = x_act.shape
    P = H * W

    if pred_t.dim() == 2:
      pred_flat = pred_t.reshape(P)
    else:
      pred_flat = pred_t.reshape(-1)
    pred_flat = pred_flat.to(device)

    x = x_act.float().reshape(P, N)

    label_to_mask = defaultdict(list)
    unique_labels = torch.unique(pred_flat).detach().cpu().tolist()

    for m_id in unique_labels:
      mask = (pred_flat == m_id)
      if mask.sum() == 0:
        continue

      vals = x[mask, :]
      if vals.numel() == 0:
        continue

      if pooling == "mean":
        score = vals.mean(dim=0)
      elif pooling == "topk":
        M = vals.shape[0]
        k = max(1, int(M * float(topk_ratio)))
        topk_vals, _ = torch.topk(vals, k=k, dim=0, largest=True)
        score = topk_vals.mean(dim=0)
      else:
        raise ValueError(f"Unknown pooling={pooling}")

      max_idx = int(torch.argmax(score).item())
      category = token_list[max_idx]
      label_to_mask[category].append(m_id)

    return label_to_mask

  def get_semantic_mask(self,prompt_list, pred_t, label_to_mask):
    if not torch.is_tensor(pred_t):
        raise TypeError(f"pred_t must be a torch.Tensor, got {type(pred_t)}")

    pred_long = pred_t.long()
    remapped = torch.zeros_like(pred_long, dtype=torch.long)

    prompt2id = {p: i for i, p in enumerate(prompt_list)}

    for prompt, masks in label_to_mask.items():
        class_id = prompt2id.get(prompt, None)
        if class_id is None:
            continue
        if masks is None or len(masks) == 0:
            continue

        for m in masks:
            m_id = int(m)
            remapped[pred_long == m_id] = int(class_id)

    return remapped

  @torch.no_grad()
  def remap_semantics(
      self,
      sem_merged_pred: torch.Tensor,   # (H,W) long, region ids
      act_x_weights: torch.Tensor,     # (H,W,N) float, activated cross-attn
      token_list=None,
      metric: str = "cosine",
      binarize_attn: bool = False,
      attn_topq: float = 0.15,
      eps: float = 1e-8,
  ) -> torch.Tensor:
    """
    1) For each region id in sem_merged_pred, build a binary mask.
    2) Measure similarity between the mask and each channel of act_x_weights.
    3) The most similar channel index becomes the final class for that region.
    """
    if not torch.is_tensor(sem_merged_pred):
      raise TypeError(f"sem_merged_pred must be a torch.Tensor, got {type(sem_merged_pred)}")
    if not torch.is_tensor(act_x_weights):
      raise TypeError(f"act_x_weights must be a torch.Tensor, got {type(act_x_weights)}")

    device = act_x_weights.device
    sem = sem_merged_pred.to(device).long()
    x = act_x_weights.float()
    H, W, N = x.shape
    P = H * W

    sem_flat = sem.reshape(P)
    x_flat = x.reshape(P, N)
    A = x_flat.t().contiguous()       # (N,P)

    if binarize_attn:
      topq = float(attn_topq)
      if not (0.0 < topq < 1.0):
        raise ValueError(f"attn_topq must be in (0,1), got {attn_topq}")
      thr = torch.quantile(A, 1.0 - topq, dim=1, keepdim=True)
      A_bin = (A >= thr).to(torch.float32)
      A = A_bin

    if metric == "cosine":
      A_norm = A / (A.norm(dim=1, keepdim=True).clamp(min=eps))
    elif metric in ("dice", "iou"):
      A_pos = A.clamp(min=0.0)
      A_sum = A_pos.sum(dim=1)
    elif metric == "ncc":
      A0 = A - A.mean(dim=1, keepdim=True)
      A_norm = A0 / (A0.norm(dim=1, keepdim=True).clamp(min=eps))
    else:
      raise ValueError(f"Unknown metric={metric}")

    new_sem = sem_flat.clone()
    region_ids = torch.unique(sem_flat).detach().cpu().tolist()

    for rid in region_ids:
      rid = int(rid)
      idx = (sem_flat == rid)
      area = int(idx.sum().item())
      if area == 0:
        continue

      m = idx.to(torch.float32)

      if metric == "cosine":
        m_norm = m / (m.norm().clamp(min=eps))
        sims = torch.matmul(A_norm, m_norm)
      elif metric == "ncc":
        m0 = m - m.mean()
        m_norm = m0 / (m0.norm().clamp(min=eps))
        sims = torch.matmul(A_norm, m_norm)
      elif metric == "dice":
        inter = torch.matmul(A_pos, m)
        sims = (2.0 * inter) / (A_sum + m.sum() + eps)
      elif metric == "iou":
        inter = torch.matmul(A_pos, m)
        union = A_sum + m.sum() - inter
        sims = inter / (union + eps)

      new_c = int(torch.argmax(sims).item())
      new_sem[idx] = new_c

    return new_sem.reshape(H, W)


  def get_semantics(self,pred,x_weight_list,nouns,synonym_groups=None,class_names=None,
                     x_weight_list_uncond=None):

    # ===== 0. Input & slice to relevant tokens =====
    pred_t = torch.from_numpy(pred).to(self.device)

    token_list, x_weight_classes_list, N = self.cut_x_weights(
      x_weight_list=x_weight_list,
      nouns=nouns,
      synonym_groups=synonym_groups,
      save_token_vis=False,
      token_vis_dir="./attn_vis/x_weight/x_weights_tokens/",
    )

    # ===== 1. Cross-attention aggregation =====
    aggre_weights = self.aggregate_x_weights(x_weight_classes_list)  # (H, W, N)

    # Per-class spatial activation: intra-class noise suppression.
    # Inter-class competition is handled by mask_sem_merge's top-k pooling + argmax.
    act_x_weights = self.activate_x_weight(
      x_weight=aggre_weights,
      activation="sigmoid_zscore",
    )

    # ===== 2. Merge semantically consistent mask fragments via cross-attention =====
    label_to_mask = self.mask_sem_merge(
      x_act=act_x_weights,
      pred_t=pred_t,
      token_list=token_list,
      pooling="topk",
      topk_ratio=0.2,
    )
    sem_merged_pred = self.get_semantic_mask(class_names, pred_t, label_to_mask)

    return sem_merged_pred.detach().cpu().numpy()
