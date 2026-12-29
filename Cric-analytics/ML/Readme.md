# CrickIQ bowling dataset

Source: ActionBowl (CC BY 4.0 as listed on Kaggle)
https://www.kaggle.com/datasets/bigyansubedi/cricket-bowling-action-recognition

Classes: fast_left, fast_right, leg_left, leg_right, off_left, off_right
CricShot10 (batting): not yet requested

## Run (from ML/)
pip install ultralytics lap opencv-python numpy
python sort_clips.py
python build_dataset.py manifest
python group_mirrors.py
python exclude.py
python build_bowler_dataset.py build --limit 20

## Limitations
Many clips are mirrored copies; split train/test by source_video.
Only the first batch (120 clips) has been built and spot-checked.