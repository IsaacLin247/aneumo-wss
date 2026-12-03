# Aneumo presentation demo

Interactive 3D visualization of real vessel geometry, the project's saved AB-GATr predictions, and matching CFD references. Built for a short presentation, with a 40-second guided walkthrough and a separate genuine model-inference button.

## Open it

From the repository root:

```sh
./presentation_demo/launch.sh
```

This starts a local server at http://127.0.0.1:8765 and opens the viewer. Keep the terminal open. Use `--port 8766` if that port is occupied. The existing `.venv` supplies NumPy/SciPy/PyVista; the existing `.venv-abgatr` runs the frozen neural model. No installation or internet is required to present on this machine.

For another computer, open **Aneumo_Interactive_Demo.html** directly in Chrome or Edge. It includes all data, styles and Three.js in one file and runs offline. The standalone file supports every visualization control; fresh inference requires this repository and its Python environments, so that button is disabled offline.

## During the presentation

1. Click **Vessel** to show the input geometry. The amber opening is the inlet.
2. Click **Reveal prediction** to show the saved model field instantly.
3. Drag to rotate; scroll to zoom. **Compare** puts the prediction and CFD reference beside each other with linked cameras and the same speed scale.
4. Click **Error** to display vector-error magnitude at sampled interior points.
5. **Play walkthrough** demonstrates these four stages in 40 seconds.
6. **Run live CPU prediction** executes a fresh full-cloud model forward pass. It does not play a fake loading animation or substitute a cached answer. The first verified forward pass took 19.1 seconds for 30,000 points on this machine; loading and preparing graphics take additional time. Timing depends on system load.

Keyboard: **1–5** switch views; **Space** pauses flow; **R** resets the camera; **F** enters full screen; **G** starts/stops the walkthrough. The two sliders change presentation appearance only: vessel transparency and illustrative animation speed.

Suggested narration: “Here is a vessel shape. The model predicts the blood velocity inside it. On the right is the reference simulation. We can compare them and inspect the errors. This is a training example to demonstrate the workflow; our separate experiments measure how well it transfers to unfamiliar anatomies.”

## Scientific interpretation

- All three examples (4698, 1005, 3967) are existing **training cases**. No reserved-test payload is opened. Their example errors are not the presentation's held-out anatomy-diversity results.
- Saved predictions are the October 8 geometry-anchor replay's `candidate_baseline.npz` fields. Full-array alignment and source SHA-256 hashes are checked during asset generation.
- Colors show speed in **m/s**. Error colors show **the magnitude of the velocity-vector difference**, also in m/s. The displayed scalar percentage is full-field relative L2 error, not one minus classification accuracy.
- Streamlines use six-neighbor inverse-distance interpolation and short RK2 steps, clipped against the vessel surface. They are a visualization of a steady field. Moving dots convey direction at display speed; they are not measured blood-cell trajectories, pulsatile flow or time-resolved CFD.
- The surface is decimated for rendering. Displayed points are spatially subsampled; the live model still evaluates all 30,000 interior points and the full wall cloud.
- Live inference loads the existing checkpoint, changes only the evaluation-anchor policy to the already tested geometry FPS policy, and uses nearest-radius pooling. No training or new-method claim is made.
- Interior, wall and outlet solution columns and wall-shear labels are zeroed **before** feature construction. Prescribed inlet velocity remains a valid boundary input. Target tensors are removed before model inference. Fresh outputs are then compared with the archived prediction, with disagreement required to be below 1e-5.
- This demo does not establish clinical utility, wall-shear accuracy, real-time model throughput, or generalization to new anatomies. “Interactive 3D fps” measures rendering, not neural-network forward passes.

## Files and reproducibility

- `web/`: editable HTML/CSS/JavaScript and bundled browser assets.
- `build_assets.py`: loads the approved training cases, checks provenance, and packages fields and geometry.
- `inference.py`: one genuine forward pass, saved prediction and runtime/provenance record.
- `server.py`: local-only HTTP server; one bounded inference subprocess at a time; only three allowed case IDs.
- `data/provenance.json`: source hashes and visualization transformations.
- `output/browser-checks.json`: browser interaction and live-inference checks.
- `check_demo.mjs`: end-to-end checks, including offline behavior, linked cameras, pause, case switching and a fresh model run.

Rebuild assets and the standalone viewer:

```sh
.venv/bin/python presentation_demo/build_assets.py
npm ci --prefix presentation_demo
node presentation_demo/build_web.mjs
```

Run browser checks with the server running:

```sh
node presentation_demo/check_demo.mjs
```

The frontend uses pinned [Three.js](https://threejs.org/) 0.169.0 with OrbitControls; [official documentation](https://threejs.org/docs/) describes the rendering and camera APIs. Runtime dependencies are bundled locally; no CDN requests are made. The included Three.js license applies to its bundled code.
