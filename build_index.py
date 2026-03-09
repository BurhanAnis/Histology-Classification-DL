import openslide
import numpy as np
import cv2
import pandas as pd
from patchify import patchify
from PIL import Image
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from shapely import STRtree
import xml.etree.ElementTree as ET
import os
import glob
import pickle
import argparse
import logging

# configure logging once at module level
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

TUMOR_GROUPS = {'Tumor', 'metastases'}
EXCLUSION_GROUPS = {'Exclusion'}


def load_slide_labels(labels_xlsx):
    """Load slide-level labels from the Camelyon+(4-classes).xlsx file.

    Returns:
        dict mapping slide_id -> tumor_type (negative/itc/micro/macro)
    """
    df = pd.read_excel(labels_xlsx)
    return dict(zip(df['slide'], df['label']))


def parse_annotations(annot_path, is_tumor_slide=False):
    """Parse ASAP XML and return tumor and exclusion polygons in level-0 coordinates.

    The Camelyon+ dataset uses three conventions for tumor annotations:
      - PartOfGroup='metastases' (original CAMELYON17 patient slides)
      - PartOfGroup='Tumor' (original CAMELYON16/test slides)
      - PartOfGroup='None' (new annotations added by Camelyon+ for previously
        unannotated tumor slides)

    When is_tumor_slide=True (slide has a positive label in the xlsx), polygons
    with PartOfGroup='None' are treated as tumor annotations.

    Returns:
        tumor_polys:     list of Shapely Polygon objects (tumor regions)
        exclusion_polys: list of Shapely Polygon objects (regions to subtract)
    """
    tree = ET.parse(annot_path)
    root = tree.getroot()

    tumor_polys = []
    exclusion_polys = []

    # Check if this XML has any explicit tumor group annotations
    has_explicit_tumor = any(
        annot.get('PartOfGroup', '') in TUMOR_GROUPS
        for annot in root.findall('.//Annotation')
    )

    for annot in root.findall('.//Annotation'):
        group = annot.get('PartOfGroup', '')

        if group in TUMOR_GROUPS:
            target = tumor_polys
        elif group in EXCLUSION_GROUPS:
            target = exclusion_polys
        elif group == 'None' and is_tumor_slide and not has_explicit_tumor:
            # Camelyon+ added tumor annotations with PartOfGroup='None'
            # Only treat as tumor if slide is labeled positive AND there are
            # no explicit tumor groups (to avoid misinterpreting tissue contours)
            target = tumor_polys
        else:
            continue

        coords = []
        for c in annot.findall('.//Coordinate'):
            coords.append((float(c.get('X')), float(c.get('Y'))))

        if len(coords) >= 3:
            poly = Polygon(coords)
            if poly.is_valid:
                target.append(poly)
            else:
                # attempt to fix self-intersections
                fixed = poly.buffer(0)
                if not fixed.is_empty:
                    target.append(fixed)

    return tumor_polys, exclusion_polys


def build_tumor_geometry(tumor_polys, exclusion_polys):
    """Union tumor polygons and subtract exclusion regions.

    Returns a single Shapely geometry (may be empty) in level-0 coordinates.
    """
    if not tumor_polys:
        return None

    tumor_geom = unary_union(tumor_polys)

    if exclusion_polys:
        exclusion_geom = unary_union(exclusion_polys)
        tumor_geom = tumor_geom.difference(exclusion_geom)

    if tumor_geom.is_empty:
        return None

    return tumor_geom


def get_tissue_mask(slide, level):
    """Otsu threshold on saturation channel to detect tissue."""
    thumbnail_dims = slide.level_dimensions[level]
    slide_thumbnail = np.array(slide.read_region([0, 0], level, thumbnail_dims))
    slide_hsv = cv2.cvtColor(slide_thumbnail, cv2.COLOR_RGB2HSV)
    _, mask_thumbnail = cv2.threshold(slide_hsv[:, :, 1], 0, 255, cv2.THRESH_OTSU)
    mask_thumbnail = cv2.morphologyEx(mask_thumbnail, cv2.MORPH_CLOSE, np.ones((5, 5)))
    return mask_thumbnail


def get_tiles(slide, mask_thumbnail, tumor_geom, slide_tumor_type,
              level, target_level, patch_size=256, tissue_thresh=0.2):
    """Identify tissue patches and label them via geometric intersection.

    Tissue detection uses the low-res mask_thumbnail at `level`.
    Tumor labeling uses Shapely intersection against `tumor_geom` in level-0
    coordinate space — no rasterization, no resolution loss.

    Returns:
        tissue_patches: list of (y, x, is_tumor, tumor_type) at target_level coords
        low_mag_coords: list of (row, col, is_tumor, tumor_type) at work_level
    """
    thumbnail_dims = slide.level_dimensions[level]
    dims_target = slide.level_dimensions[target_level]
    scale = thumbnail_dims[0] / dims_target[0]
    low_mag_patch = int(np.ceil(patch_size * scale))

    low_mag_patches = patchify(mask_thumbnail, (low_mag_patch, low_mag_patch),
                               step=low_mag_patch)

    # Build spatial index for fast intersection queries
    if tumor_geom is not None:
        tree = STRtree([tumor_geom])
    else:
        tree = None

    target_downsample = slide.level_downsamples[target_level]
    total_px = low_mag_patch ** 2

    tissue_patches = []
    low_mag_coords = []

    for i in range(low_mag_patches.shape[0]):
        for j in range(low_mag_patches.shape[1]):
            patch = low_mag_patches[i, j]

            if np.count_nonzero(patch) <= tissue_thresh * total_px:
                continue

            # Target-level coordinates
            y = int(i * low_mag_patch / scale)
            x = int(j * low_mag_patch / scale)

            # Tumor check: build level-0 bounding box for this patch
            is_tumor = False
            if tree is not None:
                x0 = x * target_downsample
                y0 = y * target_downsample
                x1 = (x + patch_size) * target_downsample
                y1 = (y + patch_size) * target_downsample
                patch_box = box(x0, y0, x1, y1)
                is_tumor = bool(tree.query(patch_box, predicate='intersects').size > 0)

            tumor_type = slide_tumor_type if is_tumor else 'negative'

            tissue_patches.append((y, x, is_tumor, tumor_type))
            low_mag_coords.append((i, j, is_tumor, tumor_type))

    return tissue_patches, low_mag_coords


def build_slide_index(images_dir, annotations_dir, level, target_level,
                      patch_size, slide_labels, base_mag=40.0):

    slide_index = {}

    slide_paths = glob.glob(os.path.join(images_dir, '**', '*.tif'),
                            recursive=True)

    logger.info("Found %d .tif files under %r", len(slide_paths), images_dir)
    for p in slide_paths[:10]:
        logger.info("  %s", p)

    for slide_path in slide_paths:
        try:
            fname = os.path.basename(slide_path)
            slide_id, _ = os.path.splitext(fname)

            # Look up slide-level label from xlsx
            slide_tumor_type = slide_labels.get(slide_id, 'negative')

            annot_path = os.path.join(annotations_dir, slide_id + '.xml')
            if not os.path.exists(annot_path):
                annot_path = None

            slide = openslide.OpenSlide(slide_path)
            downsample = slide.level_downsamples[target_level]
            mag_at_level = base_mag / downsample

            mask_thumb = get_tissue_mask(slide, level)

            tumor_geom = None
            if annot_path:
                is_tumor_slide = slide_tumor_type != 'negative'
                tumor_polys, exclusion_polys = parse_annotations(annot_path, is_tumor_slide)
                tumor_geom = build_tumor_geometry(tumor_polys, exclusion_polys)
                if tumor_geom is not None:
                    logger.info("  %s: %d tumor polys, %d exclusion polys",
                                slide_id, len(tumor_polys), len(exclusion_polys))

            patches, vis_coords = get_tiles(
                slide=slide,
                mask_thumbnail=mask_thumb,
                tumor_geom=tumor_geom,
                slide_tumor_type=slide_tumor_type,
                level=level,
                target_level=target_level,
                patch_size=patch_size,
            )

            n_tumor = sum(1 for p in patches if p[2])
            n_normal = len(patches) - n_tumor
            logger.info("  %s: %d patches (%d tumor [%s], %d normal)",
                        slide_id, len(patches), n_tumor, slide_tumor_type, n_normal)

            slide_index[slide_id] = {
                'slide_path': slide_path,
                'slide_label': slide_tumor_type,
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
            continue

    return slide_index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build slide index from WSI and annotation data.")
    parser.add_argument('--images_dir', type=str, required=True,
                        help="Directory containing .tif slide images (can be recursive)")
    parser.add_argument('--annotations_dir', type=str, required=True,
                        help="Directory containing annotation .xml files")
    parser.add_argument('--labels_xlsx', type=str, required=True,
                        help="Path to Camelyon+(4-classes).xlsx with slide-level labels")
    parser.add_argument('--working_level', type=int, default=7,
                        help="Level used to compute tissue masks (default: 7)")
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

    slide_labels = load_slide_labels(args.labels_xlsx)
    logger.info("Loaded labels for %d slides from %s", len(slide_labels), args.labels_xlsx)

    for target_level in range(0, args.max_target_level + 1):
        index = build_slide_index(
            images_dir=args.images_dir,
            annotations_dir=args.annotations_dir,
            level=args.working_level,
            target_level=target_level,
            patch_size=args.patch_size,
            slide_labels=slide_labels,
            base_mag=args.base_mag,
        )

        fname = f'index_level_{target_level}.pkl'
        fpath = os.path.join(args.out_dir, fname)
        with open(fpath, 'wb') as f:
            pickle.dump(index, f)

        total_patches = sum(len(info['patches']) for info in index.values())
        total_tumor = sum(
            sum(1 for p in info['patches'] if p[2])
            for info in index.values()
        )
        print(f"Saved {fname} ({len(index)} slides, "
              f"{total_patches} patches, {total_tumor} tumor)")
