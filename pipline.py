#!/usr/bin/env python3
"""
Cellpose 分割 + ConvNeXt 分类 + ICPR2014 评估集成脚本
包含分割覆盖检查（检测 Cellpose 是否漏掉真实有丝分裂点）
支持置信度阈值筛选阳性检测
"""

import numpy as np
import cv2
from pathlib import Path
import torch
from tqdm import tqdm
from scipy.spatial import KDTree
from cellpose import models, core, io
from mmpretrain import init_model

# 方案二：手动导入变换类
from mmpretrain.datasets.transforms import ResizeEdge, CenterCrop, PackInputs

# ===================== 用户配置 =====================
IMAGE_DIR = Path("/home/hyw/dataset/chendawei/train-classification/ICPR-2014/train-val-test/test-original-img")
IMAGE_EXT = ".tiff"

CELLPOSE_WEIGHT = "/home/hyw/chendawei/cellpose-weight/cpsam_v2"
FLOW_THRESHOLD = 1.0
CELLPROB_THRESHOLD = -1.0
TILE_NORM_BLOCKSIZE = 0

CONFIG_FILE = "/home/hyw/chendawei/cellpose-4.2.1.1/mmpretrain-main/configs/convnext_v2/my1-convnext-v2-tiny_32xb32_in1k.py"
CHECKPOINT_FILE = "/home/hyw/chendawei/cellpose-4.2.1.1/mmpretrain-main/tools/work_dirs/my1-convnext-v2-tiny_32xb32_in1k/best_single-label_f1-score_epoch_297.pth"
CLASSES = ["0_normal", "1_mitosis"]

GT_DIR = Path("/home/hyw/dataset/chendawei/train-classification/ICPR-2014/mitosis_csv")

RES_APERIO = 0.2455
RES_HAMAMATSU_H = 0.227299
RES_HAMAMATSU_V = 0.227531
DIST_THRESHOLD_UM = 8.0

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MIN_CELL_AREA = 10
EXPAND_PIXELS = 10

CELLPOSE_BATCH_SIZE = 8

CONFIDENCE_THRESHOLD = 0.9

# ---------- 快速测试模式（限制处理图片数量） ----------
MAX_TEST_IMAGES = 10   # 设为 None 则处理全部
# ===================================================

def get_pixel_size(image_name):
    if image_name.startswith('A'):
        return RES_APERIO, RES_APERIO
    elif image_name.startswith('H'):
        return RES_HAMAMATSU_H, RES_HAMAMATSU_V
    else:
        return RES_APERIO, RES_APERIO

def load_cellpose_model():
    use_gpu = core.use_gpu()
    print(f"GPU available: {use_gpu}")
    return models.CellposeModel(gpu=use_gpu, pretrained_model=CELLPOSE_WEIGHT)

def load_classifier():
    """加载模型并返回模型对象和配置"""
    from mmengine.config import Config
    cfg = Config.fromfile(CONFIG_FILE)
    model = init_model(CONFIG_FILE, CHECKPOINT_FILE, device=DEVICE)
    model.eval()
    return model, cfg

def segment_images_batch(model_cp, image_paths):
    imgs = [io.imread(p) for p in image_paths]
    masks, _, _ = model_cp.eval(imgs,
                                batch_size=len(imgs),
                                flow_threshold=FLOW_THRESHOLD,
                                cellprob_threshold=CELLPROB_THRESHOLD,
                                normalize={"tile_norm_blocksize": TILE_NORM_BLOCKSIZE})
    return masks

def extract_cells_from_mask(mask, original_img_bgr, expand=EXPAND_PIXELS, min_area=MIN_CELL_AREA):
    h, w = original_img_bgr.shape[:2]
    cells = []
    labels = np.unique(mask)
    labels = labels[labels != 0]
    for label in labels:
        ys, xs = np.where(mask == label)
        if len(ys) < min_area:
            continue
        cx = np.mean(xs)
        cy = np.mean(ys)
        y1, y2 = ys.min(), ys.max() + 1
        x1, x2 = xs.min(), xs.max() + 1
        y1 = max(0, y1 - expand)
        y2 = min(h, y2 + expand)
        x1 = max(0, x1 - expand)
        x2 = min(w, x2 + expand)
        roi = original_img_bgr[y1:y2, x1:x2]
        cells.append({
            'label': label,
            'bbox': (x1, y1, x2, y2),
            'roi_bgr': roi,
            'cx': cx,
            'cy': cy
        })
    return cells

def classify_cells_batch(model, roi_bgr_list, cfg):
    """
    使用官方的变换类手动构建 pipeline，不依赖 Compose，
    保证与配置文件完全一致，且无注册表问题。
    """
    if not roi_bgr_list:
        return [], []

    # 从 cfg.test_pipeline 提取参数，构建变换实例
    transforms = []
    for t in cfg.test_pipeline:
        t_type = t['type']
        params = {k: v for k, v in t.items() if k != 'type'}
        if t_type == 'ResizeEdge':
            transforms.append(ResizeEdge(**params))
        elif t_type == 'CenterCrop':
            transforms.append(CenterCrop(**params))
        elif t_type == 'PackInputs':
            transforms.append(PackInputs(**params))
        # 如有其他变换可在此添加

    data_list = []
    for roi_bgr in roi_bgr_list:
        data = {'img': roi_bgr, 'img_shape': roi_bgr.shape}
        for transform in transforms:
            data = transform(data)
        data_list.append(data)

    # 使用模型的 data_preprocessor 批量处理（自动 to_rgb, 归一化, 转tensor）
    batch_data = model.data_preprocessor(data_list, training=False)

    with torch.no_grad():
        with torch.cuda.amp.autocast():
            logits = model(batch_data['inputs'], mode='tensor')

    probs = torch.softmax(logits, dim=1).cpu().numpy()
    preds = np.argmax(probs, axis=1).tolist()
    confs = probs[:, 1].tolist()
    return preds, confs

def load_ground_truth(gt_dir, image_stem):
    gt_file = gt_dir / f"{image_stem}_mitosis.csv"
    if not gt_file.exists():
        return None
    points = []
    with open(gt_file, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 2:
                x = float(parts[0])
                y = float(parts[1])
                points.append((x, y))
    return points

def match_detections(detections, gts, threshold_px):
    if not detections:
        return 0, 0, len(gts) if gts else 0
    if not gts:
        return 0, len(detections), 0
    tree = KDTree(detections)
    matched_det = set()
    tp = 0
    for gx, gy in gts:
        dist, idx = tree.query([gx, gy])
        if dist <= threshold_px:
            if idx not in matched_det:
                matched_det.add(idx)
                tp += 1
    fp = len(detections) - len(matched_det)
    fn = len(gts) - tp
    return tp, fp, fn

def main():
    print("Loading Cellpose...")
    model_cp = load_cellpose_model()
    print("Loading classifier...")
    model, cfg = load_classifier()

    image_files = list(IMAGE_DIR.glob("*" + IMAGE_EXT))
    if not image_files:
        raise FileNotFoundError(f"No images with extension {IMAGE_EXT} in {IMAGE_DIR}")
    print(f"Total images: {len(image_files)}")

    valid_files = []
    for f in image_files:
        gts = load_ground_truth(GT_DIR, f.stem)
        if gts is not None:
            valid_files.append((f, gts))
    print(f"Images with GT: {len(valid_files)}")

    # ========== 快速测试模式 ==========
    if MAX_TEST_IMAGES is not None and len(valid_files) > MAX_TEST_IMAGES:
        valid_files = valid_files[:MAX_TEST_IMAGES]
        print(f"[快速测试模式] 只处理前 {MAX_TEST_IMAGES} 张图片")
    # =================================

    total_tp = total_fp = total_fn = 0
    total_gt = 0
    segmentation_miss_total = 0

    batch_size_cp = CELLPOSE_BATCH_SIZE
    pbar = tqdm(range(0, len(valid_files), batch_size_cp), desc="Processing batches")
    for start_idx in pbar:
        batch_items = valid_files[start_idx:start_idx+batch_size_cp]
        batch_paths = [item[0] for item in batch_items]
        batch_gts_list = [item[1] for item in batch_items]

        masks_list = segment_images_batch(model_cp, batch_paths)

        for img_path, gts, mask in zip(batch_paths, batch_gts_list, masks_list):
            if not isinstance(mask, np.ndarray):
                mask = np.array(mask)
            img_name = img_path.name
            total_gt += len(gts)

            for gx, gy in gts:
                if mask[int(gy), int(gx)] == 0:
                    segmentation_miss_total += 1

            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                print(f"Warning: Cannot read {img_path}, skipping.")
                continue

            cells = extract_cells_from_mask(mask, img_bgr)

            if cells:
                roi_list = [cell['roi_bgr'] for cell in cells]
                preds, confs = classify_cells_batch(model, roi_list, cfg)
            else:
                preds, confs = [], []

            detections = []
            for cell, pred, conf in zip(cells, preds, confs):
                if pred == 1 and conf >= CONFIDENCE_THRESHOLD:
                    detections.append((cell['cx'], cell['cy']))

            h_res, v_res = get_pixel_size(img_name)
            pixel_size = (h_res + v_res) / 2.0 if img_name.startswith('H') else h_res
            threshold_px = DIST_THRESHOLD_UM / pixel_size

            tp, fp, fn = match_detections(detections, gts, threshold_px)
            total_tp += tp
            total_fp += fp
            total_fn += fn

        pbar.set_postfix({
            'TP': total_tp,
            'FP': total_fp,
            'FN': total_fn,
            'Mem': f"{torch.cuda.memory_allocated()/1024**2:.0f}MB"
        })

    print("\n========== EVALUATION SUMMARY ==========")
    print(f"Confidence Threshold = {CONFIDENCE_THRESHOLD}")
    print(f"Processed images: {len(valid_files)}")
    print(f"Total GT points: {total_gt}")
    seg_miss_ratio = segmentation_miss_total / total_gt if total_gt > 0 else 0
    print(f"Segmentation miss (GT not covered): {segmentation_miss_total} ({seg_miss_ratio:.2%})")
    classification_fn = total_fn - segmentation_miss_total
    print(f"Classification misses (segmented but pred normal): {classification_fn}")

    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    fmeasure = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print(f"\nTotal TP = {total_tp}, FP = {total_fp}, FN = {total_fn}")
    print(f"Recall    = {recall:.4f}")
    print(f"Precision = {precision:.4f}")
    print(f"F-measure = {fmeasure:.4f}")
    print("==========================================")

if __name__ == "__main__":
    main()