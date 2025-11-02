# python
import os
import SimpleITK as sitk
import numpy as np
import cv2
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

case_path = r'../../../data/raw/CAMUS/CAMUS/training/patient0001/patient0001_4CH_sequence.mhd'  # 图像路径

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

if not os.path.exists(case_path):
    raise FileNotFoundError(f"文件不存在: {case_path}")

itkimage = sitk.ReadImage(case_path)
image_stack = sitk.GetArrayFromImage(itkimage)  # shape: (frames, H, W) 或 (H, W)

# 规范成 (N, H, W)
if image_stack.ndim == 2:
    image_stack = image_stack[np.newaxis, :, :]

def to_uint8(img):
    arr = img.astype(np.float32)
    mn, mx = arr.min(), arr.max()
    if mx == mn:
        return np.zeros_like(arr, dtype=np.uint8)
    norm = (arr - mn) / (mx - mn) * 255.0
    return norm.astype(np.uint8)

def degrade_image(img, scale=0.5, jpeg_quality=20):
    """降采样再放大 + JPEG 压缩模拟"""
    h, w = img.shape
    u8 = to_uint8(img)
    # downsample
    small_w = max(1, int(w * scale))
    small_h = max(1, int(h * scale))
    small = cv2.resize(u8, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    # upsample back
    up = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    # jpeg compress in-memory
    _, enc = cv2.imencode('.jpg', up, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return dec

# 初始索引（可变）
idx = [0]

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
ax_l, ax_r = axes
orig_im = to_uint8(image_stack[idx[0]])
degraded_im = degrade_image(orig_im, scale=0.4, jpeg_quality=15)

im_left = ax_l.imshow(orig_im, cmap='gray', vmin=0, vmax=255)
ax_l.set_title(f'原图 {idx[0]+1}/{image_stack.shape[0]}')
ax_l.axis('off')

im_right = ax_r.imshow(degraded_im, cmap='gray', vmin=0, vmax=255)
ax_r.set_title('降质图')
ax_r.axis('off')

def on_click(event):
    # 仅在鼠标点击时切换帧（不区分左右子图）
    idx[0] += 1
    if idx[0] >= image_stack.shape[0]:
        plt.close(fig)
        return
    frame = image_stack[idx[0]]
    u8 = to_uint8(frame)
    im_left.set_data(u8)
    im_right.set_data(degrade_image(u8, scale=0.4, jpeg_quality=15))
    ax_l.set_title(f'原图 {idx[0]+1}/{image_stack.shape[0]}')
    fig.canvas.draw()

fig.canvas.mpl_connect('button_press_event', on_click)
plt.tight_layout()
plt.show()
