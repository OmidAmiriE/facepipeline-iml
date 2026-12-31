"""
facepipeline
============

Interactive Machine Learning (IML) pipeline for personalized speech-driven
facial animation (MSc Creative Robotics thesis, UAL Creative Computing Institute).

Subpackages:
    facepipeline.config          - shared constants and local settings loader
    facepipeline.io              - CSV/JSON/.faceanim project I/O helpers
    facepipeline.capture         - webcam/mic recording, MediaPipe tracking, UDP streaming
    facepipeline.audio_features  - openSMILE eGeMAPS acoustic feature extraction
    facepipeline.speech_to_text  - Whisper (stable-ts) transcription & script alignment
    facepipeline.emotion         - speech (SpeechBrain), text (NRC VAD/VADER), face (HSEmotion), and FACS emotion
    facepipeline.facial_au       - MediaPipe blendshape & OpenFace Action Unit extraction
    facepipeline.lipsync         - Rhubarb Lip Sync viseme-to-ARKit blending
    facepipeline.models          - personalized KNN and Gaussian Process emotion & face models
    facepipeline.live            - real-time microphone/camera inference session
    facepipeline.panel           - Tkinter enrollment, correction, 3D preview, and training UI
"""
