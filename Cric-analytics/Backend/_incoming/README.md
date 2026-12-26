# CrickIQ backend (Python 3.12)

1. Copy `pose_landmarker_full.task` into `models/` (yours is currently in `cricklm/`).
2. `pip install -r requirements-dev.txt`
3. `python -m pytest -q`
4. `uvicorn main:app --reload`
