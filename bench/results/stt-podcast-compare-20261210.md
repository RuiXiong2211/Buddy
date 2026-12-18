# STT podcast comparison, 2026-12-10 (one-off, output of stt-podcast-compare-20261210.py.txt)

Clip: bench/fixtures/podcast/excerpt-3min.wav (first 3 min). Reference-ish: first 180 s of the MERaLiON transcript
(bench/results/meralion-transcript-meralion-20261209T220350+0800.txt). MERaLiON is not ground truth. "agree" = SequenceMatcher
word overlap with it, fillers removed on both sides. um/uh = regex count of um/uh/er/ah/hmm in the text.

MERaLiON (reference-ish)           words= 619 um/uh= 13 lah-type=  1
Parakeet offline                   words= 539 um/uh=  0 lah-type=  0 agree=0.879 2.2s
Parakeet streaming 160ms chunks    words= 228 um/uh=  0 lah-type=  0 agree=0.054 109.2s fin=91ms
Parakeet streaming 1000ms chunks   words= 430 um/uh=  3 lah-type=  0 agree=0.654 18.1s fin=117ms
Nemotron offline                   words= 584 um/uh= 14 lah-type=  1 agree=0.907
Nemotron streaming 320ms           words= 578 um/uh= 13 lah-type=  1 agree=0.897 18.8s fin=16ms
Nemotron streaming 560ms           words= 583 um/uh= 12 lah-type=  1 agree=0.911 12.3s fin=17ms

Nemotron model: mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit (multilingual, 8-bit). Parakeet: mlx-community/parakeet-tdt-0.6b-v2.
