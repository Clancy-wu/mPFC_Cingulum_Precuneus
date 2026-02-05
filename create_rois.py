import os
from glob import glob
import numpy as np
from nilearn import image

harvard = '/usr/local/fsl/data/atlases/HarvardOxford/HarvardOxford-cort-maxprob-thr50-2mm.nii.gz'
harv_data = image.get_data(harvard)
np.unique(harv_data)

#<label index="24" x="45" y="84" z="27">Frontal Medial Cortex</label>
# <label index="28" x="45" y="61" z="57">Cingulate Gyrus, anterior division</label>
# <label index="29" x="44" y="42" z="54">Cingulate Gyrus, posterior division</label>
# <label index="30" x="45" y="31" z="55">Precuneous Cortex</label>

# New label index
# mPFC: 25, ACC: 29, PCC: 30, Precuneus: 31
new_data = np.zeros_like(harv_data)
new_data[harv_data == 25] = 1
file_out = 'mPFC_fsl.nii.gz'
image.new_img_like(ref_niimg=harvard, data=new_data, copy_header=True).to_filename(file_out)

new_data = np.zeros_like(harv_data)
new_data[harv_data == 29] = 1
file_out = 'ACC_fsl.nii.gz'
image.new_img_like(ref_niimg=harvard, data=new_data, copy_header=True).to_filename(file_out)

new_data = np.zeros_like(harv_data)
new_data[harv_data == 30] = 1
file_out = 'PCC_fsl.nii.gz'
image.new_img_like(ref_niimg=harvard, data=new_data, copy_header=True).to_filename(file_out)

new_data = np.zeros_like(harv_data)
new_data[harv_data == 31] = 1
file_out = 'Precuneus_fsl.nii.gz'
image.new_img_like(ref_niimg=harvard, data=new_data, copy_header=True).to_filename(file_out)

####################
jhu = '/usr/local/fsl/data/atlases/JHU/JHU-ICBM-labels-2mm.nii.gz'
jhu_data = image.get_data(jhu)
np.unique(jhu_data)
# <label index="35" x="83" y="132" z="105">Cingulum (cingulate gyrus) R</label>
# <label index="36" x="97" y="110" z="108">Cingulum (cingulate gyrus) L</label>
# L: 35, R: 36
new_data = np.zeros_like(jhu_data)
new_data[jhu_data == 35] = 1
file_out = 'dCC-L_fsl.nii.gz'
image.new_img_like(ref_niimg=jhu, data=new_data, copy_header=True).to_filename(file_out)

new_data = np.zeros_like(jhu_data)
new_data[jhu_data == 36] = 1
file_out = 'dCC-R_fsl.nii.gz'
image.new_img_like(ref_niimg=jhu, data=new_data, copy_header=True).to_filename(file_out)

####################
import ants
all_roi = glob('./*.nii.gz')

roi_file = 'dCC-L_fsl.nii.gz'
file_out = 'dCC-L_a2009s.nii.gz'

def fsl_2009a(roi_file, file_out):
    trans = '/home/clancy/TemplateFlow/tpl-MNI152NLin2009cAsym/tpl-MNI152NLin2009cAsym_from-MNI152NLin6Asym_mode-image_xfm.h5'
    ref_2009a = '/home/clancy/TemplateFlow/tpl-MNI152NLin2009cAsym/tpl-MNI152NLin2009cAsym_res-02_desc-brain_mask.nii.gz'

    fixed = ants.image_read(ref_2009a) # target space
    moving = ants.image_read(roi_file) # original space

    warped = ants.apply_transforms(
        fixed=fixed,   # target space
        moving=moving,        # image to be transformed
        transformlist=[trans],
        interpolator="nearestNeighbor"    # use "nearestNeighbor" for labels/masks/parcellations
    )

    return ants.image_write(warped, file_out)

for roi in all_roi:
    roi_out = roi.replace('fsl', 'a2009s')
    roi_out = roi_out.replace('./', '')
    fsl_2009a(roi, roi_out)

##############33
# seperate to L+R

def seperate_lr(file):
    file_data = image.get_data(file)
    ## seperate to L+R
    mid = file_data.shape[0] // 2   # 48
    # In RAS: low x = Left, high x = Right
    L_new = np.zeros_like(file_data)
    R_new = np.zeros_like(file_data)
    L_new[:mid, :, :]   = file_data[:mid, :, :]   # x = 0..47  (Left hemisphere)
    R_new[mid+1:, :, :] = file_data[mid+1:, :, :] # x = 49..96 (Right hemisphere)

    L_new_out = file.replace('a2009s.nii.gz', 'a2009s_L.nii.gz')
    R_new_out = file.replace('a2009s.nii.gz', 'a2009s_R.nii.gz')

    image.new_img_like(ref_niimg=file, data=L_new, copy_header=True).to_filename(L_new_out)
    image.new_img_like(ref_niimg=file, data=R_new, copy_header=True).to_filename(R_new_out)

    return 0

a2009_files = glob('*_a2009s.nii.gz')
for file in a2009_files:
    seperate_lr(file)




