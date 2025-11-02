import matplotlib
matplotlib.use('TkAgg')  # <-- 添加此行，强制使用 TkAgg 后端
import SimpleITK as sitk
import matplotlib.pyplot as plt

case_path = r'../../../data/raw/CAMUS/CAMUS/training/patient0001/patient0001_4CH_sequence.mhd'  # 图像路径

itkimage = sitk.ReadImage(case_path)
image = sitk.GetArrayFromImage(itkimage)

# 从第0张开始，单击查看下一张
idx = [0]
fig, ax = plt.subplots()
im = ax.imshow(image[idx[0], :, :], cmap='gray')
ax.set_title(f'Slice {idx[0]+1}/{image.shape[0]}')
plt.axis('off')

def on_click(event):
    idx[0] += 1
    if idx[0] >= image.shape[0]:
        plt.close(fig)
        return
    im.set_data(image[idx[0], :, :])
    ax.set_title(f'Slice {idx[0]+1}/{image.shape[0]}')
    fig.canvas.draw()

fig.canvas.mpl_connect('button_press_event', on_click)
plt.show()

# TODO