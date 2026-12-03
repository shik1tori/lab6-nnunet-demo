import nibabel as nib, matplotlib.pyplot as plt, glob, os
from pathlib import Path
home = Path.home()
pred_path = sorted(glob.glob(str(home/"nnunet_data/pred_2d/*.nii.gz")))[0]
name = os.path.basename(pred_path)
img = nib.load(home/"nnunet_data/Task04_Hippocampus/imagesTs"/name).get_fdata()
seg = nib.load(pred_path).get_fdata()
z = int(seg.sum(axis=(0,1)).argmax())     # срез с максимумом маски
fig, ax = plt.subplots(1, 2, figsize=(9,4))
ax[0].imshow(img[:,:,z].T, cmap="gray", origin="lower"); ax[0].set_title("Image")
ax[1].imshow(img[:,:,z].T, cmap="gray", origin="lower")
ax[1].imshow(seg[:,:,z].T, alpha=0.5, cmap="jet", origin="lower"); ax[1].set_title("nnU-Net prediction")
plt.savefig("demo_result.png", dpi=150, bbox_inches="tight")
