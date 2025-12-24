import openslide
import numpy as np
import cv2
from patchify import patchify
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image, ImageDraw
import xml.etree.ElementTree as ET
import os
import glob
import pickle
import argparse
import logging

# configure logging once at module level
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def get_annotations(annot_path, slide, level):

    """returns list of polygon coordinates of tumor annotations from xml file"""

    tree = ET.parse(annot_path)
    root = tree.getroot()

    downsample = slide.level_downsamples[level]

    polygons = []
    for annot in root.findall('.//Annotation'):
        if annot.get('PartOfGroup') != 'None':
            continue
        coords = []
        for c in annot.findall('.//Coordinate'):
            x = float(c.get('X')) / downsample
            y = float(c.get('Y')) / downsample
            coords.append((x, y))
        if coords:
            polygons.append(coords)
    
    return polygons

def get_tumor_mask(polygons, slide, level):

    """returns tumor mask of slide as np array"""

    level_dims = slide.level_dimensions[level]
    downsample = slide.level_downsamples[level]
    mask = Image.new('L', level_dims, 0)
    draw = ImageDraw.Draw(mask)

    for poly in polygons:
        draw.polygon(poly, outline=255, fill=255)

    mask_array = np.array(mask, dtype=np.uint8)

    return mask_array

def get_tissue_mask(slide, level):

    thumbnail_dims = slide.level_dimensions[level]
    slide_thumbnail  = np.array(slide.read_region([0,0], level, thumbnail_dims))
    slide_hsv = cv2.cvtColor(slide_thumbnail, cv2.COLOR_RGB2HSV)
    val, mask_thumbnail = cv2.threshold(slide_hsv[:,:,1], 0, 255, cv2.THRESH_OTSU)
    mask_thumbnail = cv2.morphologyEx(mask_thumbnail, cv2.MORPH_CLOSE, np.ones((5, 5)))

    return mask_thumbnail

def get_tiles(slide, mask_thumbnail, tumor_mask=None, level=6, target_level=4,
              patch_size=256, tissue_thresh=0.2):

    thumbnail_dims = slide.level_dimensions[level]
    dims_target = slide.level_dimensions[target_level]
    scale = thumbnail_dims[0] / dims_target[0]
    low_mag_patch = int(np.ceil(patch_size * scale))

    low_mag_patches = patchify(mask_thumbnail, (low_mag_patch, low_mag_patch), step=low_mag_patch)

    if tumor_mask is None:
        tumor_mask = np.zeros_like(mask_thumbnail)

    tissue_patches = []
    low_mag_coords = []
    total_px = low_mag_patch ** 2

    # Define central 50% region boundaries
    inner_start = int(low_mag_patch * 0.25)
    inner_end   = int(low_mag_patch * 0.75)

    for i in range(low_mag_patches.shape[0]):
        for j in range(low_mag_patches.shape[1]):

            patch = low_mag_patches[i, j]

            # Check tissue %
            if np.count_nonzero(patch) > tissue_thresh * total_px:

                # Get target-level coordinates
                y = int(i * low_mag_patch / scale)
                x = int(j * low_mag_patch / scale)

                # --- NEW LOGIC: check only the central 50% region ---
                # Compute pixel coordinates inside the tumor mask
                top    = i * low_mag_patch + inner_start
                bottom = i * low_mag_patch + inner_end
                left   = j * low_mag_patch + inner_start
                right  = j * low_mag_patch + inner_end

                # Bound check
                top = max(0, top)
                left = max(0, left)
                bottom = min(tumor_mask.shape[0], bottom)
                right = min(tumor_mask.shape[1], right)

                # Extract center region of the mask
                inner_region = tumor_mask[top:bottom, left:right]

                # Tumor present if ANY pixel ≥ 1 inside this 128×128 equivalent
                is_tumor = np.any(inner_region > 0)

                # Store
                tissue_patches.append((y, x, is_tumor))
                low_mag_coords.append((i, j, is_tumor))

    return tissue_patches, low_mag_coords





def build_slide_index(images_dir, annotations_dir, level, target_level, patch_size, base_mag = 40.0):

    slide_index = {}

    slide_paths = glob.glob(os.path.join(images_dir, '**', '*.tif'),
                        recursive=True)

    print(f"🔎 Found {len(slide_paths)} .tif files under {images_dir!r}")
    logger.info(f"🔎 Found {len(slide_paths)} .tif files under {images_dir!r}")
    for p in slide_paths[:10]:
        logger.info("  %s", p)


    for slide_path in slide_paths:
        try:
            fname = os.path.basename(slide_path)
            slide_id, _ = os.path.splitext(fname)
            # Slide-level label is still extracted from slide_id (if you want)
            label = slide_id.split('_')[0]   # fine, or remove if unnecessary

            # Annotations-all has NO subdirectories — files are directly inside the folder
            annot_path = os.path.join(annotations_dir, slide_id + '.xml')
            if not os.path.exists(annot_path):
                annot_path = None

            slide = openslide.OpenSlide(slide_path)
            downsample = slide.level_downsamples[target_level]
            mag_at_level = base_mag / downsample

            mask_thumb = get_tissue_mask(slide, level)
            tumor_mask = None
            if annot_path:
                tumor_mask = get_tumor_mask(
                    get_annotations(annot_path, slide, level),
                    slide, 
                    level)
            
            patches, vis_coords =  get_tiles(
                slide = slide,
                mask_thumbnail = mask_thumb,
                tumor_mask= tumor_mask,
                level = level,
                target_level= target_level,
                patch_size = patch_size
            )

            slide_index[slide_id] = {
                'slide_path': slide_path,
                'label': label,
                'annotation_path': annot_path,
                'level': target_level,
                'work_level': level,
                'visualisation_coords': vis_coords,
                'magnification': mag_at_level,
                'patches': patches,
            }
        except Exception as e:
            logger.error("Failed to process slide %s: %s", slide_path, e,
                         exc_info=True)
            # continue to next slide
            continue

    
    return slide_index




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build slide index from WSI and annotation data.")
    parser.add_argument('--images_dir', type=str, required=True,
                        help="Directory containing .tif slide images (can be recursive)")
    parser.add_argument('--annotations_dir', type=str, required=True,
                        help="Directory containing annotation .xml files")
    parser.add_argument('--working_level', type=int, default=7,
                        help="Level used to compute tissue/tumor masks (default: 7)")
    parser.add_argument('--patch_size', type=int, default=256,
                        help="Patch size in pixels at target level (default: 256)")
    parser.add_argument('--base_mag', type=float, default=40.0,
                        help="Base magnification (usually 40.0)")
    parser.add_argument('--out_dir', type=str, default='.',
                        help="Directory to save output pickle files")
    parser.add_argument('--max_target_level', type=int, default=6,
                        help="Highest target level (will run from 0 to this level inclusive)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    for target_level in range(0, args.max_target_level + 1):
        index = build_slide_index(
            images_dir     = args.images_dir,
            annotations_dir= args.annotations_dir,
            level          = args.working_level,
            target_level   = target_level,
            patch_size     = args.patch_size,
            base_mag       = args.base_mag
        )

        fname = f'index_level_{target_level}.pkl'
        fpath = os.path.join(args.out_dir, fname)
        with open(fpath, 'wb') as f:
            pickle.dump(index, f)

        print(f"✅ Saved {fname} ({len(index)} slides indexed)")