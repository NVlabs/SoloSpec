# SoloSpec project page

Open `index.html` directly in a browser. The page and animation use local assets and vanilla JavaScript. The files can also be served from a GitHub Pages directory or another static host.

## Preview and publish

The `project-page` branch of `NVlabs/SoloSpec` serves the static website from its root. For every website revision, update this branch. GitHub Pages deploys each push to the [public project page](https://nvlabs.github.io/SoloSpec/). Confirm the `github-pages` deployment and open the page signed out.

## Update project resources and releases

The five resource links under `id="resources"` in `index.html` each have an inline SVG and a single label. The Paper link serves `downloads/SoloSpec.pdf` directly. GitHub opens the SoloSpec repository, and Hugging Face opens the public SoloSpec Releases collection. The NVIDIA Model Optimizer button links to the [SoloSpec PR stack](https://github.com/NVIDIA/Model-Optimizer/pulls?q=is%3Apr+author%3Ah-guo18+head%3Ahaoguo%2Fsolospec) until the integration is ready. The [watcher](https://github.com/NVlabs/SoloSpec/actions/workflows/modelopt-guide.yml) checks every six hours and switches the button to the SoloSpec guide once the whole stack has merged and the guide is available on upstream `main`.

The Agent handoff chip opens the section below the Model zoo. Each topic links to a publicly readable Markdown file under `docs/` and to its GitHub source. Copy the three handoff guides and both Qwen3.8-27B SGLang guides from the public GitHub `main` commit used for the downloads. Use GitHub’s `blob/main/` URLs for reader guides and preserve their heading anchors. Pin links to source code to the commit used to build the downloads. The two-pass and one-pass SGLang guides are available in HTML and Markdown at `serving/sglang_qwen38/` and `serving/sglang_qwen38_onepass/`, respectively.

Both download URLs, `downloads/SoloSpec.zip` and `downloads/SoloSpec-SGLang.zip`, serve the same complete source tree, including the Qwen3-8B training example, Qwen3.8-27B inference, licenses and attributions. Build the ZIP with `git archive --format=zip --prefix=SoloSpec/ <public-main-commit>`. The static Git endpoint at `source/` serves a single snapshot with the same Git tree as that commit.

This revision packages [`8df81c4fbe37`](https://github.com/NVlabs/SoloSpec/tree/8df81c4fbe374c7015f9e648edcc5218da423d43).

The Model zoo in `index.html` has one row per base model. Use the downloadable adapter's LoRA parameter count for released modes and the evaluated configuration's count for other modes. The Qwen3.8-27B release links cover two-pass. Its one-pass entry reports the configuration evaluated in the paper. A black ✖ marks a mode with no reported result. The Checkpoint column links to each available model card and shows **Coming soon** for the others. Record releases in the `news` array in `project.js`, newest first. Date checkpoint announcements from the public Hugging Face release commit. Direct readers to the current model card or `/tree/main` file listing and keep exact weight revisions in reproducible commands. After changing a script or stylesheet, update its `?v=` value in `index.html` to the first 12 hexadecimal digits of its SHA-256. GitHub Pages serves these tracked files directly.

## Resource artwork

GitHub, NVIDIA and Hugging Face icons use the respective [GitHub](https://brand.github.com/foundations/logo), [NVIDIA](https://www.nvidia.com/en-us/about-nvidia/legal-info/logo-brand-usage/) and [Hugging Face](https://huggingface.co/brand) brand artwork. The paper and handoff icons are original SVG illustrations.

## Figures and animation

- `animation.html` plays the three-stage, 15-second animation. A short token example connects the draft, causal verification, and committed output. The draft and verifier show their attention masks. The frozen and trainable markers refer to what changes during training.
- The Training recipe section in `index.html` links to the standalone Qwen3-8B online trainer and the distributed recipes in the NVIDIA Model Optimizer pull request. Each recipe uses a corpus of continuations from its prepared base model. During offline training, the frozen verifier supplies targets for the adapter. Refresh the HTML and Markdown Qwen3-8B walkthroughs and the linked files under `training/qwen3-8b/files/` from the same public commit as the ZIPs.
- Selecting a technique title expands its animation beneath the title. Select it again to collapse it. The five animations have separate scene files in `clips/`. Each defines its step titles, captions, and moving SVG elements. `techniques.js` supplies playback, scrubbing, keyboard controls, and reduced-motion behavior.
- `results.js` contains the reported benchmark values. The chart covers seven main targets. Each workload selector lists observations reported for the chosen target, metric, and GPU. Drafter-size labels distinguish adapter-only counts from counts that include LiteTree.
- Font licenses are in `assets/`.
