# Third-party notices

## Apple Design Skill

The interface uses `assets/apple-style.css` from
[dickwu/apple-design-skill](https://github.com/dickwu/apple-design-skill), with a separate,
product-specific layout stylesheet. Its palette is a web approximation proposed by that
project, not an official Apple UI implementation. The source stylesheet is retained as
`web/apple-style.css`. The following license applies to that stylesheet:

MIT License

Copyright (c) 2026 Peilin Wu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## MediaPipe camera checks

Local camera checks use the MediaPipe package and Google's Hand Landmarker and Pose
Landmarker Lite model bundles. The downloader records their versioned official URLs and
verifies SHA-256 checksums. Downloaded bundles are ignored by Git. See the upstream
[MediaPipe project](https://github.com/google-ai-edge/mediapipe) and the
[Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
and [Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)
documentation for model information and applicable upstream terms. Third-party Python
packages retain their own licenses.
