# Write-up

## Model choice

I fine-tuned Ultralytics YOLO11n (2.6 M parameters, pretrained on COCO), exported it to ONNX and run it with ONNX Runtime on the CPU. I chose it because the tooling covers training, validation and export in a few commands, the exported file is small (10.9 MB against the 25 MB limit), and it runs quickly on 2 CPU cores. Its AGPL-3.0 license is noted in the README.

Rejected, without benchmarking them: YOLOX and NanoDet (more setup and less tooling for the time I had), SSD-MobileNet (generally weaker on small objects), RT-DETR (likely too heavy for 2 CPU cores and 500 ms).

## Data

- **Collection.**  1 session 5 different backgrounds 151 phone photos of my own, black desk - wooden floor - gray rug - white background - colorful rug, a mix of good lighting and dim lighting, a distance range between 30cm and 100cm, shot from above and a side angle, including some non screw items like nuts, washers pointed screws and other household items. no public dataset images were used.
- **Labeling.** One class, `screw`. A screw needs a visible head, a visible threaded shank and a flat end, so screws seen end-on are not labeled (`docs/labeling_rules.md`). I labeled with Roboflow's AI-assisted labeling. I reviewed all the AI labels by hand, and corrected around 20 images of the 150, typical mistakes where small screws not noticed when bunched closely between bigger screws, Result: 4,251 boxes.
- **Time.** 240 minutes spent photographing, labeling and training.
- **Shortcuts.** AI-assisted labels (above). The validation split is a contiguous block of the last 20% of photos by file name (30 images, 823 boxes), which approximates a split by scene. An early pipeline test on 200 rendered images was discarded when the reviewer ruled out generated images. None of it is in the final data.

## Fitting the budget

- **Input size 960.** The screws are thin and small in phone photos, so I trained and run at 960 px instead of 640. The pixel count is 2.25 times higher, and I did not benchmark 640 on this data.
- **Export.** ONNX, run with ONNX Runtime on the CPU with 2 threads, so the image contains no PyTorch (image size 178 MB).
- **Quantization.** Not used. The model already met the limits with margin.
- **Settings.** Confidence 0.48 (the F1 peak) and NMS overlap 0.7 (the setting the model was evaluated with).

## Results

Held-out validation: model trained on 121 photos (`real960`), evaluated on the other 30 photos (823 screws), 960 px input. Precision and recall are at the F1-optimal confidence of 0.481.

| Metric | Value |
|---|---|
| Precision | 0.860 |
| Recall | 0.701 |
| mAP@0.5 | 0.777 |
| mAP@0.5:0.95 | 0.592 |

The shipped model (`final960`) was retrained on all 151 photos, so it has no held-out score. The numbers above are from the held-out run.

Speed and memory (Docker with `--cpus=2 --memory=1g --memory-swap=1g`, Intel i7-12700H, not the reviewer's M2), measured on the shipped model (`final960`): about 230 ms average over 10 images (first excluded), about 260 MiB peak memory (`docker stats`), image size was 178 MB. Startup: the app was ready 1.3 to 1.6 s after the container started (3 runs). one wall-clock measurement including Docker Desktop on Windows was 23.7 s

## Failure cases

The model fails badly on one scene: a colourful mosaic rug with many thin screws, several touching. In the 8 validation photos from that scene there are 233 labeled screws, and the model found 50 at confidence 0.25. Because of the file-order split, this whole background was in validation and absent from training, so it is a worst case for an unseen background. Likely contributors (hypotheses, not tested separately): the background resembles the screws in colour and texture, the screws are thin at 960 px, and the cluster is dense.

## Next steps

With more time:
- Photograph many more backgrounds, camera angles up to 45° and screw types, and split strictly by scene so validation is a true unseen-scene test.
- Compare input sizes and tiling on the hardest scenes, and measure speed on the target M2.

For a live video feed on real edge hardware:
- Use a runtime optimized for the device, for example ONNX Runtime with ARM acceleration, NCNN or a vendor NPU, and try INT8 quantization against the accuracy cost.
- Smooth results over frames and track objects instead of detecting each frame independently.
- Fix the camera and lighting to limit blur and glare.
- Budget for sustained load: heat, power, and the memory held by several frames.
