"""
Central path configuration for the NeuroTrace handwriting project.
Edit DATA_DIR (or the individual roots) to point at your local datasets.
After running download_data.py these defaults will already be correct.
"""
import os
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# HandPD meander set: expects subfolders MeanderControl/ and MeanderPatients/
MEANDER_ROOT = os.path.join(DATA_DIR, "meander-handpd")
# Archive-3: expects spiral/ and wave/ each with training/ and testing/ (healthy, parkinson)
ARCH3_ROOT   = os.path.join(DATA_DIR, "parkinsons-archive-3")
# Extra handwriting dataset ("Parkinson Dataset/dataset")
PDHW_ROOT    = os.path.join(DATA_DIR, "parkinsons-dataset-handwriting")
# Optional demo screenshot figures
FIG_DIR      = os.path.join(DATA_DIR, "figures")

for _p in (MEANDER_ROOT, ARCH3_ROOT, PDHW_ROOT, FIG_DIR):
    os.makedirs(_p, exist_ok=True)
