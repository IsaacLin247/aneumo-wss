# Minimal vessel-flow viewer

Live: https://isaaclin247.github.io/aneumo-flow-demo/

The page contains five tabs — Vessel shape, Prediction, CFD reference, Error, Compare — a box with the full-field relative L2 error, and the planned physics-informed loss equation. The planned loss adds continuity and steady incompressible momentum penalties to the data loss; p_kin denotes kinematic pressure and ν denotes kinematic viscosity. These terms are not applied to the saved prediction shown here.

Run `./presentation_demo/launch.sh` from the repository to view it locally, or open `Aneumo_Interactive_Demo.html` directly. Drag to rotate and scroll to zoom. Keys 1–5 select views; Space pauses flow; R resets the view.

The viewer uses saved predictions for **training vessel 4698**. Its 15.67% error uses all 30,000 interior velocity vectors, not the display subsample. It does not run model inference on GitHub Pages. The color scales for prediction and reference match; the Error view shows vector-difference magnitude in m/s. Animated dots illustrate direction in a steady field.

## Build and publish files

```sh
node presentation_demo/build_web.mjs
.venv/bin/python presentation_demo/prepare_pages.py
```

`github_pages/` contains only the public static viewer, one display case, editable JavaScript, and data provenance. The isolated publishing checkout is `/home/isaaclin/Downloads/aneumo-flow-demo`; the research repository remains private.

With `github_pages/` served at http://127.0.0.1:8766, run `node presentation_demo/check_demo.mjs`. Set `DEMO_URL` to check the published site.

The previous interface is preserved under `archive_before_simplification/`. Its old walkthrough and video describe that previous interface.
