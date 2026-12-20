"""
The hand_landmaker.mask model will be tested with this file
"""


import mediapipe as mp

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path="models/hand_landmarker.task"
    ),
    num_hands=2
)

with mp.tasks.vision.HandLandmarker.create_from_options(options) as model:
    print("Hand Landmarker model loaded successfully!")