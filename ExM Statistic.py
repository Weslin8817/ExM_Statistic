import os
import glob
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, maximum_filter, label, center_of_mass, map_coordinates
from scipy.interpolate import interp1d
from scipy.signal import find_peaks

# ================= Configuration =================
INPUT_FOLDER = 'input_images'
OUTPUT_FOLDER = 'output_results'
FILE_EXTS = ['*.tif', '*.jpg', '*.png', '*.jpeg']

ORIGINAL_RES = 5.0
UPSCALE_FACTOR = 10
PIXEL_SIZE = ORIGINAL_RES / UPSCALE_FACTOR

MIN_COMPONENT_AREA_PX = 50
MORPH_CLOSE_KERNEL = 50

SPHERE_DIAM_MIN_NM = 10
PROFILE_WIDTH_NM = 20

MIN_PEAK_PROMINENCE = 3
EXTENSION_LENGTH_NM = 50
PROFILE_SAMPLING_STEP = 0.1
EDGE_MARGIN_NM = 10

def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def sort_centroids(centroids):
    """
    Sort centroid points into a coherent path.
    Uses PCA to project points onto the main axis and avoid path backtracking.
    """
    if len(centroids) < 2:
        return centroids
    
    # 1. Center the points
    mean = np.mean(centroids, axis=0)
    centered = centroids - mean
    
    # 2. PCA: covariance matrix
    cov = np.cov(centered.T)
    
    # Eigen decomposition (ascending eigenvalues)
    evals, evecs = np.linalg.eigh(cov)
    
    # 3. Main axis
    principal_axis = evecs[:, -1]
    
    # 4. Project onto main axis
    projections = np.dot(centered, principal_axis)
    
    # 5. Sort by projection
    sort_idxs = np.argsort(projections)
    ordered = centroids[sort_idxs]
    
    # 6. Ensure left-to-right direction
    if ordered[0][0] > ordered[-1][0]:
        ordered = ordered[::-1]
        
    return ordered

def get_thick_profile(img, path_points, width_px):
    """
    Sample a thick intensity profile along the path.
    """
    # 1. Parameterize the path by cumulative distance
    dists = np.sqrt(np.sum(np.diff(path_points, axis=0)**2, axis=1))
    dists = np.cumsum(np.concatenate(([0], dists)))
    total_len = dists[-1]
    
    if len(path_points) < 2:
        return np.array([]), np.array([])
        
    interp_kind = 'linear' if len(path_points) == 2 else 'cubic'
    try:
        f_x = interp1d(dists, path_points[:, 0], kind=interp_kind)
        f_y = interp1d(dists, path_points[:, 1], kind=interp_kind)
    except:
        f_x = interp1d(dists, path_points[:, 0], kind='linear')
        f_y = interp1d(dists, path_points[:, 1], kind='linear')

    # Dense sampling
    t_new = np.arange(0, total_len, PROFILE_SAMPLING_STEP)
    xs = f_x(t_new)
    ys = f_y(t_new)
    
    profile_values = []
    
    # 2. Sample across the normal direction
    for i in range(len(t_new)):
        if i < len(t_new) - 1:
            dx = xs[i+1] - xs[i]
            dy = ys[i+1] - ys[i]
        else:
            dx = xs[i] - xs[i-1]
            dy = ys[i] - ys[i-1]
            
        norm_len = np.sqrt(dx**2 + dy**2)
        if norm_len == 0: continue
        
        # Normal vector (-dy, dx)
        nx = -dy / norm_len
        ny = dx / norm_len
        
        half_w = width_px / 2
        sample_range = np.linspace(-half_w, half_w, int(width_px))
        
        sample_x = xs[i] + sample_range * nx
        sample_y = ys[i] + sample_range * ny
        
        # map_coordinates expects (y, x) for (row, col)
        coords = np.vstack((sample_y, sample_x))
        vals = map_coordinates(img, coords, order=1, mode='nearest')
        
        profile_values.append(np.mean(vals))
        
    return t_new, np.array(profile_values), xs, ys

def process_single_image(filepath, index):
    img_gray = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        print(f"Cannot read: {filepath}")
        return []

    h, w = img_gray.shape
    new_dim = (w * UPSCALE_FACTOR, h * UPSCALE_FACTOR)
    img_high = cv2.resize(img_gray, new_dim, interpolation=cv2.INTER_CUBIC)
    
    blur_sigma = (10 / PIXEL_SIZE) / 2.355 
    img_blur = gaussian_filter(img_high.astype(float), sigma=blur_sigma)
    
    thresh_val, mask = cv2.threshold(img_high, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    k = max(3, MORPH_CLOSE_KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))

    num_labels, labels, stats, centroids_blob = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = np.where(labels == largest_label, 255, 0).astype(np.uint8)
    
    neighborhood_size = int(SPHERE_DIAM_MIN_NM / PIXEL_SIZE)
    local_max = maximum_filter(img_blur, size=neighborhood_size)
    
    peaks_mask = (img_blur == local_max) & (mask > 0) & (img_blur > thresh_val)
    
    labeled_peaks, num_peaks = label(peaks_mask)
    if num_peaks == 0:
        print(f"No spheres detected: {filepath}")
        return []
        
    centroids = np.array(center_of_mass(img_blur, labeled_peaks, range(1, num_peaks + 1)))
    centroids = centroids[:, ::-1]

    h_high, w_high = img_high.shape
    margin_px = EDGE_MARGIN_NM / PIXEL_SIZE
    inside_mask = (
        (centroids[:, 0] > margin_px) &
        (centroids[:, 0] < (w_high - margin_px)) &
        (centroids[:, 1] > margin_px) &
        (centroids[:, 1] < (h_high - margin_px))
    )
    centroids = centroids[inside_mask]
    if len(centroids) == 0:
        print(f"No valid centroids after edge filtering: {filepath}")
        return []
    
    sorted_centroids = sort_centroids(centroids)
    
    ext_px = EXTENSION_LENGTH_NM / PIXEL_SIZE
    
    start_pt = sorted_centroids[0]
    end_pt = sorted_centroids[-1]

    if len(sorted_centroids) >= 2:
        start_dir_vec = sorted_centroids[0] - sorted_centroids[1]
    else:
        start_dir_vec = np.array([1.0, 0.0])
    start_norm = np.linalg.norm(start_dir_vec)
    start_dir_unit = start_dir_vec / start_norm if start_norm != 0 else np.array([1.0, 0.0])

    if len(sorted_centroids) >= 2:
        end_dir_vec = sorted_centroids[-1] - sorted_centroids[-2]
    else:
        end_dir_vec = np.array([1.0, 0.0])
    end_norm = np.linalg.norm(end_dir_vec)
    end_dir_unit = end_dir_vec / end_norm if end_norm != 0 else np.array([1.0, 0.0])

    left_ext = start_pt + start_dir_unit * ext_px
    right_ext = end_pt + end_dir_unit * ext_px

    path_points = np.vstack(([left_ext], sorted_centroids, [right_ext]))
    
    profile_width_px = PROFILE_WIDTH_NM / PIXEL_SIZE
    dist_axis, intensities, trace_x, trace_y = get_thick_profile(img_high, path_points, profile_width_px)
    
    min_dist_indices = (neighborhood_size / 4) / PROFILE_SAMPLING_STEP
    peaks, properties = find_peaks(intensities, prominence=MIN_PEAK_PROMINENCE, distance=min_dist_indices)

    if len(peaks) > 0:
        peak_x = trace_x[peaks]
        peak_y = trace_y[peaks]
        edge_mask = (
            (peak_x > margin_px) &
            (peak_x < (w_high - margin_px)) &
            (peak_y > margin_px) &
            (peak_y < (h_high - margin_px))
        )
        peaks = peaks[edge_mask]
    
    peak_distances_nm = []
    if len(peaks) > 1:
        peak_locs = dist_axis[peaks]
        diffs = np.diff(peak_locs)
        peak_distances_nm = diffs * PIXEL_SIZE
        
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 8))
    
    ax1.imshow(img_high, cmap='gray')
    ax1.plot(trace_x, trace_y, 'y-', linewidth=1, alpha=0.7, label='Profile Path')
    ax1.scatter(sorted_centroids[:, 0], sorted_centroids[:, 1], c='r', s=10, marker='x', label='Centroids')
    ax1.set_title(f"Processed: {os.path.basename(filepath)}")
    ax1.legend(loc='upper right', fontsize='small')
    ax1.axis('off')
    
    ax2.plot(dist_axis * PIXEL_SIZE, intensities, 'b-')
    ax2.plot(dist_axis[peaks] * PIXEL_SIZE, intensities[peaks], 'rx')
    if len(peaks) > 1:
        for i in range(len(peaks) - 1):
            x1 = dist_axis[peaks[i]] * PIXEL_SIZE
            x2 = dist_axis[peaks[i + 1]] * PIXEL_SIZE
            mid_x = (x1 + x2) / 2
            base_y = min(intensities[peaks[i]], intensities[peaks[i + 1]])
            ax2.text(
                mid_x,
                base_y + 0.05 * (np.max(intensities) - np.min(intensities) + 1),
                f"{peak_distances_nm[i]:.2f} nm",
                ha='center',
                va='bottom',
                fontsize=8,
                color='green',
                bbox=dict(facecolor='white', alpha=0.6, edgecolor='none')
            )
    ax2.set_xlabel('Distance (nm)')
    ax2.set_ylabel('Intensity (au)')
    ax2.set_title(f'Profile (Peaks: {len(peaks)})')
    
    out_name = os.path.splitext(os.path.basename(filepath))[0] + '_analysis.png'
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, out_name), dpi=150)
    plt.close()
    
    filename = os.path.basename(filepath)
    results = []
    
    if len(peak_distances_nm) == 0:
        results.append({
            'Index': index,
            'Image': filename,
            'Num_Peaks': len(peaks),
            'Peak_Distance_nm': None
        })
    else:
        for dist in peak_distances_nm:
            results.append({
                'Index': index,
                'Image': filename,
                'Num_Peaks': len(peaks),
                'Peak_Distance_nm': round(dist, 2)
            })
            
    return results

def main():
    create_dir(OUTPUT_FOLDER)
    files = []
    for ext in FILE_EXTS:
        files.extend(glob.glob(os.path.join(INPUT_FOLDER, ext)))
    
    if not files:
        print("No images found. Please check the input_images folder.")
        return

    all_data = []
    
    print(f"Start processing {len(files)} images...")
    
    for idx, f in enumerate(files, 1):
        print(f"Processing [{idx}/{len(files)}]: {os.path.basename(f)}")
        try:
            res = process_single_image(f, idx)
            if res:
                all_data.extend(res)
        except Exception as e:
            print(f"Error processing {f}: {e}")
            import traceback
            traceback.print_exc()

    if all_data:
        df = pd.DataFrame(all_data)
        df = df[['Index', 'Image', 'Num_Peaks', 'Peak_Distance_nm']]
        
        excel_path = os.path.join(OUTPUT_FOLDER, 'Statistics_Results.xlsx')
        df.to_excel(excel_path, index=False)
        print(f"\nDone.\nData saved to: {excel_path}\nAnalysis images saved to: {OUTPUT_FOLDER}")
    else:
        print("No valid data generated.")

if __name__ == '__main__':
    main()