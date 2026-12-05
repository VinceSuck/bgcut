# BgCut

A tiny, offline background remover for Linux. Open or drag in an image, BgCut
removes its background automatically, and you save a transparent PNG.

Built for **Artix** (and other Arch-based systems), with a **native Wayland**
UI. No accounts, no uploads, no telemetry, no Electron or Python runtime.

## Features

- Automatic background removal with the lightweight **U²-Netp** model
- Drag-and-drop or file picker
- Before/after preview with a transparency checkerboard
- Saves full-resolution transparent PNGs
- Runs entirely offline, including the bundled model
- Native GTK3 UI that uses Wayland automatically
- Native KWin window decorations plus KDE Plasma color-scheme and font integration
- One small C++ binary; no daemon, web view, or service

## Requirements

Artix / Arch:

```sh
sudo pacman -S --needed base-devel gtk3 opencv pkgconf
```

Both `opencv4` and `opencv5` are supported by the Makefile.

## Build and run

```sh
make
./build/bgcut
```

Open an image directly:

```sh
./build/bgcut photo.jpg
```

The model is found automatically in `models/` when running from the source
tree. You can also override it explicitly:

```sh
BGCUT_MODEL=/path/to/u2netp.onnx ./build/bgcut
```

## Install

```sh
sudo make install            # installs to /usr/local
# or
sudo make install PREFIX=/usr
```

For an Artix/Arch package built from this checkout:

```sh
makepkg -si
```

The `PKGBUILD` uses the local source and bundle, so it does not download
anything.

## Usage

| Action | Shortcut |
| --- | --- |
| Open image | `Ctrl+O` |
| Save transparent PNG | `Ctrl+S` |
| Compare with original | `Space` |
| Quit | `Ctrl+Q` |

Drag an image anywhere onto the window to open it. Background removal starts
as soon as the image is loaded.

## Wayland

The UI uses GTK3 and only portable GTK/GDK APIs; there are no X11-specific
calls. Under a Wayland session it runs natively:

```sh
GDK_BACKEND=wayland ./build/bgcut
```

GTK3 is also used on X11, so the same binary works in both sessions.

## Window decorations and desktop theme

BgCut uses **server-side window decorations**. On Wayland it requests the
server-side decoration mode, so **KWin draws the title bar, buttons, borders
and spacing** using whichever window decoration theme is currently selected
(e.g. Breeze). There is no custom title bar and no frameless window hint.

BgCut also reads the active **KDE Plasma/Qt color scheme** from
`~/.config/kdeglobals` and applies its window, view, selection, accent, tooltip
and inactive colors to the toolbar, image workspace and status bar, plus the
desktop font. Colors are derived from the current scheme rather than hard-coded.

- Falls back to the normal GTK theme when no KDE configuration is present.
- `BGCUT_THEME=none` disables the Qt/KDE palette integration.
- `BGCUT_THEME_FILE=/path/to/kdeglobals` uses a specific scheme file.
- Theme changes are picked up the next time BgCut starts.

## How it works

The bundle includes `models/u2netp.onnx` (4.4 MB), the lightweight variant of
the U²-Net salient-object segmentation model. Images are normalized and run
through OpenCV's DNN module on the CPU. The resulting 320×320 mask is resized
to the source resolution, combined with any existing alpha channel, and
exported as PNG.

No image or model data leaves the machine.

## Free and open-source stack

| Component | License |
| --- | --- |
| BgCut | MIT |
| GTK 3 | LGPL-2.1-or-later |
| OpenCV | Apache-2.0 |
| U²-Net / U²-Netp | Apache-2.0 |

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for sources, weight
checksums, and attribution.

## Limitations

- U²-Netp is a salient-object model: it works best on a clear foreground
  subject (people, animals, products). Complex scenes may need manual cleanup.
- Inference runs on the CPU and processes one image at a time.
- Output is PNG only, because JPEG cannot store transparency.

## Project layout

```text
src/main.cpp                 GTK UI + OpenCV inference
models/u2netp.onnx           bundled segmentation model
data/org.bgcut.BgCut.desktop  desktop entry
data/org.bgcut.BgCut.svg      application icon
Makefile                     build/install
PKGBUILD                     Artix/Arch package recipe
```
