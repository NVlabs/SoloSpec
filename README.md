# SoloSpec project page

Open `index.html` directly in a browser. The page and animation use local assets and vanilla JavaScript. The files can also be served from a GitHub Pages directory or another static host.

## Preview and publish

The `project-page` branch of `NVlabs/SoloSpec` contains the static website at its root. For local review, open `index.html` in a browser. When the team decides to publish, select **Settings → Pages → Deploy from a branch**, choose `project-page`, and select `/ (root)`. Pages visibility is configured separately from repository visibility.

## Update the release information

Edit `project.js`. The six resource entries accept the final HTTPS links for the paper, project repository, PyTorch trainer, NVIDIA Model Optimizer implementation, Hugging Face collection, and agent handoff. An empty URL displays the resource as forthcoming.

Add a model to `models` with its name, description, release state, and individual model-card URL. Add dated items to `news` in newest-first order. Qwen3.8-27B is currently listed as the first planned adapter. The PEFT snippet illustrates attachment to an already loaded, compatible base model.

## Figures and animation

- `animation.html` plays the three-stage, 15-second animation. A short token example connects the draft, causal verification, and committed output. The draft and verifier show their attention masks. The frozen and trainable markers refer to what changes during training.
- The Training recipe section in `index.html` shows the online draft–verify loop, which positions contribute to the loss, and how the adapter is compressed for serving.
- Selecting a technique title expands its animation beneath the title. Select it again to collapse it. The five animations have separate scene files in `clips/`. Each defines its step titles, captions, and moving SVG elements. `techniques.js` supplies playback, scrubbing, keyboard controls, and reduced-motion behavior.
- `results.js` contains the reported benchmark values and measurement details. The chart covers seven main targets. Each workload selector lists observations reported for the chosen target, metric, and GPU. Drafter-size labels distinguish adapter-only counts from counts that include LiteTree.
- Font licenses are in `assets/`.
