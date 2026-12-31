# Design Note: Voice vs. Face Emotion Fusion

## Current inputs and outputs
- Emotion model (EmotionKNN): voice features + voice emotion guess + text emotion -> final feeling (valence, arousal). Trained on my corrected feeling curve.
- Face model (PersonalizedKNN): voice features + final feeling -> 52 blendshapes + head pose. Trained on blendshapes tracked from the video.
- Face emotion guess (HSEmotion): not an input or output of either model. It only enters training through the starting curve (start_mix: face 35%, FACS 35%, voice 25%) before I correct it.

## Idea
Compare the voice guess and the face guess against my corrections, separately for valence and arousal (and per region of the map), to see where each source is better. Expected from the literature: voice better for arousal, face better for valence.

## How it could improve the pipeline
- No new model needed: playback is voice-only, so the gain comes through better training labels.
- Per-dimension start mix: separate start_mix weights for valence and arousal (e.g. valence leans on face, arousal on voice). Better starting curves = fewer corrections, better labels.
- Optional: fit those weights from my corrections (small linear regression per dimension) instead of setting them by hand.
- A new model (voice + face fusion) would only be needed if the face were used at playback, which it isn't.

## Caveats
- My corrections were made while seeing both guesses, so they may lean towards the one I trusted.
- HSEmotion is noisy while talking (mouth movement reads as expression).

## Related terms
- Training-serving skew: information available in training (face) but not at playback.
- Diffusion models: handle one-to-many (same voice, several valid faces) by sampling instead of averaging. Future-work comparison; needs much more data.
