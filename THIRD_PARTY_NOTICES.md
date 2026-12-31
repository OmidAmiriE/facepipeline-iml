# Third-Party Dependencies & Model Licenses

The [MIT License](LICENSE) in this repository applies solely to the original source code written for FacePipeline.

External libraries, pretrained models, datasets, and optional tools used by this pipeline are **not bundled** (unless explicitly noted) and remain governed by their own licenses, several of which include **research-only or non-commercial** restrictions:

| Component | Role | License / Terms |
|---|---|---|
| **MediaPipe Face Landmarker** (Google) | 51 ARKit blendshapes & head pose | Apache-2.0 |
| **SpeechBrain / wav2vec 2.0 IEMOCAP** | Speech emotion recognition | Apache-2.0 / MIT (IEMOCAP dataset: research) |
| **OpenAI Whisper & stable-ts** | Speech-to-text & word timestamps | MIT |
| **openSMILE** (audEERING) | eGeMAPS acoustic voice features | Open-source / Research license (commercial use restricted) |
| **HSEmotion** (AffectNet weights) | Facial expression emotion recognition | Apache-2.0 (AffectNet dataset: non-commercial research) |
| **OpenFace 2.2** *(optional)* | FACS Action Unit extraction | Non-commercial academic research license |
| **Rhubarb Lip Sync** *(optional)* | Post-process mouth viseme shapes | MIT |
| **NRC VAD Lexicon** *(optional, external file)* | Word-level valence/arousal lookup | Research-only (non-redistributable) |
| **VADER Sentiment** | Fallback lexical sentiment | MIT |
| **RAVDESS** *(frame in `docs/images/enrollment_panel.png`)* | UI screenshot illustration | CC BY-NC-SA 4.0 (Livingstone & Russo, 2018) |

Please review the respective upstream licenses before any commercial deployment.
