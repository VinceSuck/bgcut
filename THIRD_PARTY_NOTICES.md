# Third-party notices

BgCut itself is licensed under the MIT License. It uses the following free and
open-source components at build time or runtime. No proprietary components,
telemetry, or cloud services are used.

## GTK 3

- Project: https://www.gtk.org/
- License: LGPL-2.1-or-later
- Use: native user interface; Wayland and X11 backends.

## OpenCV

- Project: https://opencv.org/
- License: Apache-2.0
- Use: image decoding, resizing, and ONNX model inference through the DNN module.

## U²-Net / U²-Netp

- Project: https://github.com/xuebinqin/U-2-Net
- Authors: Xuebin Qin, Zichen Zhang, Chenyang Huang, Masood Dehghan,
  Osmar R. Zaiane, Martin Jagersand
- License: Apache-2.0
- Use: salient-object segmentation model.
- Bundled weights: `models/u2netp.onnx`, the lightweight U²-Netp variant.
- Weight file obtained from:
  https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx
- SHA-256:
  `309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8`

## rembg

- Project: https://github.com/danielgatis/rembg
- License: MIT
- Use: reference implementation and distribution source for the U²-Netp ONNX
  weights.

The full text of the Apache-2.0 and LGPL-2.1-or-later licenses is available at
https://www.apache.org/licenses/LICENSE-2.0 and
https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html respectively.
