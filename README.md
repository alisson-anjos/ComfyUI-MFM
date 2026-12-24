# ComfyUI-MFM (Mesh Face Motion)

ComfyUI nodes that turn a video into a tracked **3D head mesh** with **Google GNM v4**, and use it in many ways:
- render it on black or over the video;
- transfer its motion to a picture;
- swap the head shape;
- bake a face photo onto it;
- draw it over the heads of the original video;
- track several people at once;
- extract a **100% unified GNM v4 Body + Face** mesh (37,105 vertices, body + hands + face + 383 expressions, zero neck seam, native PyTorch);
- merge it with a full **MHR body** from ComfyUI's native SAM 3D Body.

The meshes work as guides for any video model or ControlNet-style workflow. Nothing here depends on a specific video model.

## Example workflows

Every workflow below is in [`example_workflows/`](example_workflows). Drag one into ComfyUI, or open it from the templates browser under *ComfyUI-MFM*. Each one uses only core ComfyUI nodes plus MFM nodes. Pick your own video or image in the *Load* nodes; short clips run fastest.

| Workflow | What it shows |
|---|---|
| `01_extract_face_mesh` | Video → 3D head mesh (`mesh_only`, `mesh_overlay`) with Mesh Options |
| `02_identity_swap_rerender` | Same motion, another head shape (`clean_prior` / donor) |
| `03_retarget_motion_to_image` | A video's face motion applied to a picture (output at the picture's size) |
| `04_bake_face_texture` | A face photo baked into the UV map, then used as the mesh texture |
| `05_head_mesh_over_video` | The mesh drawn over the head(s) of the original video |
| `06_multi_person_extract` | Several people, drawn in the Mesh Options color |
| `07_body_and_head_merge` | SAM 3D Body (MHR) body + GNM head as one mesh |
| `08_wireframe_landmarks` | Google's 729-point face wireframe |
| `09_vlm_pictures_and_key_frames` | Reference pictures + a few key frames batched for a VLM |
| `10_vlm_auto_refine` | **Untested (experimental).** A VLM (Molmo-3 from [SuperSAM](https://github.com/alisson-anjos/SuperSAM)) fixes the mesh with the Face Editor's controls, then the editor shows its keys. Model: [download `supersam_molmo3_4b_int8_convrot.safetensors`](https://huggingface.co/Alissonerdx/SuperSAM/resolve/main/unified/supersam_molmo3_4b_int8_convrot.safetensors) (7.5 GB) into `models/checkpoints` |
| `11_gnm_body_and_face` | 100% unified GNM v4 Body + Face mesh (37,105 verts, PyTorch, zero neck seam) |

## Install

1. **The nodes.** Clone this folder into `ComfyUI/custom_nodes/` and install `requirements.txt` into ComfyUI's Python (`numpy`, `opencv-python`, `scipy`, `ai-edge-litert`; PyTorch comes with ComfyUI):
   ```bash
   pip install -r requirements.txt
   ```
   Everything now runs **100% natively inside ComfyUI's own Python environment** (PyTorch CUDA/CPU for fitting & posing, lightweight CPU/XNNPACK `ai-edge-litert` for landmark & GMR `.tflite` inference) — **no separate venv, JAX, or TensorFlow required**.
2. **Legacy JAX / Mitsuba backend (optional).** Extraction nodes include an optional `backend` dropdown (`pytorch` by default, or `jax` for the legacy separate `~/.venvs/gnm_v4` worker installed from `requirements-gnm.txt`). You can also set `MFM_BACKEND=jax` globally or choose `renderer = mitsuba_cpu`. If `ai-edge-litert` isn't installed in ComfyUI's Python yet and `~/.venvs/gnm_v4` (or `MFM_GNM_PYTHON`) is present, ComfyUI-MFM automatically warns once and falls back to the legacy JAX worker.
3. **Models.** The GNM v4 weights download on first use into `ComfyUI/models/mfm_gnm_v4/gnm_cache/`; each file is logged as `[MFM] Downloading ...` / `[MFM] Downloaded ...`. Selecting `landmark_model = vit_large` also auto-downloads Google's GLR v4 ViT-Large checkpoint (~1.6 GB) on first use into the same folder. GNM v4 Body (`gnm_body_v4_0.npz`, ~79 MB, Apache-2.0) downloads automatically into `ComfyUI/models/mfm_gnm_v4/` the first time you run `MFM_GNMBodyFaceExtract` or `body_mode = gnm_body`. Workflows `07` and `11` (and Mesh Picker `body_mode = gnm_body`) also use ComfyUI's SAM 3D Body checkpoint in `models/detection/`.

4. **Disk use.** Fits (a few MB each, slow to redo) and posed vertices (float16, quick to redo) are cached in the system temp folder (`comfyui_mfm_cache`), trimmed to **2 GB**: posed vertices go first, then the oldest fits. Set `MFM_CACHE_MAX_GB` to change the limit (`0` keeps only the current job).

Restart ComfyUI after installing or updating.

## Nodes

All nodes are in the **MFM / FaceMotion** category.

### MFM GNM v4 Extract (`MFM_GNMExtractVideo`)
Tracks the face in a video `IMAGE` batch, fits the GNM v4 head and renders it.
- Outputs: `mesh_only` (black background), `mesh_overlay` (over the video) and `mfm_params` (the fit, used by the other nodes).
- `max_width` sets the working size.
- `expression_freedom` divides the expression prior: 10 follows big grimaces.
- `temporal_smoothing` below 1 keeps fast moves.
- Both default to 1, which is the official fit.
- `landmark_model`: `edge_xxs` (~33 MB, default, fast) or `vit_large` (~1.6 GB, auto-downloaded on first use). `vit_large` is Google's high-accuracy GLR model — much stronger on the 66 intraoral tongue landmarks, wide mouths, eyelids, and profiles. Tracking stays fast on `edge_xxs`.
- `gmr_expression_init`: `False` (default, fast 3-keyframe GMR identity warm start) or `True`. When enabled, GMR ViT-Large runs per frame to warm-start all 383 expression dims (including the 32 tongue coefficients) and eye gaze before fitting, letting tongue-out and extreme mouth shapes clear the lip/teeth collision barriers (slower on CPU).

### MFM GNM v4 Mesh Options (`MFM_GNMMeshOptions`)
Chooses what every render shows. Without it you get the default silky-blue look.
- Head cut: `head`, `head_and_neck`, `face_only` or `jaw`.
- Toggles: eyes, eye shells, mouth interior, ears, cast shadows.
- For **Face Motion V3 512**, set `color_mode` to `gnm_studio` for every subject. Mesh Picker overrides Mesh Options, so select it there when using the picker. Other Mesh Options modes include `silky_blue` (default), `regions`, `normals` and `flat_gray`.
- Supersampling, and the `gpu` or legacy `mitsuba_cpu` renderer.
- Optional `texture` input, from Bake Face Texture.

### MFM GNM v4 Identity Swap / Re-Render (`MFM_GNMIdentitySwap`)
Re-renders the extracted motion without fitting again.
- `identity_mode`: `clean_prior` (a neutral random head, `N(0, prior_std)`; change `prior_seed` for another head), `donor` (`donor_params` from another fit) or `original`.
- `expression_scale` multiplies the expressions.

### MFM GNM v4 Retarget Motion to Image (`MFM_GNMRetargetToImage`)
Fits the head in a reference image and drives it with the motion of a video (`driving_params` from Extract).
- The output has the reference image's size. With the defaults, frame 0 is exactly the reference: pose, place, size and expression.
- `head_motion`:
  - `relative` (default) applies the guide's rotation since its first frame, starting from the reference pose;
  - `absolute` uses the guide's head orientation as is;
  - `off` keeps the head still.
- On-screen movement and zoom follow the guide face's 2D landmarks, measured in face sizes. `translation_scale = 0` keeps the head in place.
- `expression`:
  - `blend` (default) goes from the reference expression to the guide's, over `blend_frames`;
  - `absolute` uses the guide's expressions as they are;
  - `relative` adds the guide's changes to the reference;
  - `reference` keeps the reference expression frozen.
- `eyes` (gaze) has the same options.
- `identity_mode`: `original` (the reference), `clean_prior` or `driving`.

### MFM GNM v4 Bake Face Texture (`MFM_GNMBakeTexture`)
Fits the head in a photo and bakes the face into the GNM v4 UV map.
- Visible triangles are warped from the photo and weighted by how much they face the camera. The hidden side is mirrored, and any gap left gets the median skin tone.
- Outputs:
  - `texture`: plug it into Mesh Options to render this face instead of the blue mesh;
  - `uv_map`;
  - `preview`;
  - `reference_params`: usable as `donor_params`.

### MFM Head Cutout + Mesh Overlay (`MFM_HeadCutoutOverlay`)
Draws the mesh over the head(s) of the original video. It handles several people, with one mask per head.
- `fill = none`: nothing is erased, and only the mesh covers the head.
- `gray`, `black`, `blur` or `background`: the head and hair area is erased first, then the mesh is drawn.
  - The erased area is set by `head_margin`, `hair_extent` and `below_chin`.
  - `background` builds a clean plate, which only works with static cameras.
- `mesh_edge_blur`: soft mesh edge, faded inside the outline so there is no dark halo.
- `feather`: soft edge of the erased area.
- `temporal_smooth`: steadies the mask over time.
- `extra_mask` (e.g. from SAM): adds hats or long hair to the erased area.
- `overlay_mesh` (optional): draw another mesh instead, e.g. Body + Head's `mesh_only`. The body outline is then erased too (`body_margin`).
- Outputs: `guide` and `head_mask`.

### MFM Mesh Picker (`MFM_MeshPicker`, Super SAM, two people)

The multi-person extractor with manual picking, in one node, with a panel built like the BFS Video Segment Picker. Up to two people: person 1 = `<Picture 1>`, person 2 = `<Picture 2>`. Blue and red identify the tracking masks. In `gnm_studio` both rendered faces are blue.

The node loads its model itself (`sam_model`, from `models/checkpoints`, kept loaded between runs); no loader node is needed. A missing SAM 3.1 or Super SAM checkpoint is downloaded from Hugging Face into `models/checkpoints` on first use, and the console log shows the source, destination, progress, size and time:
- **SAM 3.1** (default, [`sam3.1_multiplex_fp16.safetensors`](https://huggingface.co/Comfy-Org/sam3.1/blob/main/checkpoints/sam3.1_multiplex_fp16.safetensors), 1.7 GB): ComfyUI's own SAM 3.1 finds the people from the text `prompt`, segments and tracks them. Works with ComfyUI alone, no other node pack.
- **Super SAM** ([`supersam_molmo3_4b_int8_convrot.safetensors`](https://huggingface.co/Alissonerdx/SuperSAM/blob/main/unified/supersam_molmo3_4b_int8_convrot.safetensors), 7.5 GB): Molmo-3 finds the people, the SAM 3.1 inside the checkpoint segments and tracks them. Better in hard scenes: crowds, small or covered faces, a described person (`prompt = the woman in red`). Needs the [SuperSAM](https://github.com/alisson-anjos/SuperSAM) nodes installed.
- `super_sam_pipe` (optional) shares a Super SAM already loaded elsewhere in the workflow; `sam_model` is then ignored.
- The model loads only when something needs it: finding people on a frame, points or tracking. `unload_model` (on by default) frees it from VRAM after a normal run; Load frames and Track keep it, for clicking.
- Tracks are cached in memory and on disk (inside the MFM cache, which stays under `MFM_CACHE_MAX_GB`, 2 GB by default, oldest first). Running the workflow again, even after a ComfyUI restart, does not segment or track again unless the picks change.

1. Press **▶ Load frames** (runs only this node). The strip of frames and the whole-video scrubber fill in.
2. Choose person 1 or 2 at the top, click a frame, then click that person. The model outlines what it finds (`prompt`, default `person`): hover one to see it, click to pick it (click again, or × on its chip, to unpick; ✕ on a person clears all their picks). **All** / **None** give every object of the frame to the active person or unpick them there. The tools of the BFS Segment Picker fix a pick:
   - **📍 Points**: an object from keep / exclude points (SAM 3.1) for anyone the model missed.
   - **🔎 Find**: an object found by text on this frame (e.g. *the man on the left*).
   - **🖌 Brush**: paint into the mask (hair, a hat). Starting on a picked object it grows that object (shift erases from it; ↺ on its chip undoes the edits); elsewhere it makes a new object.
   - **➖ Remove** (points) and **🧽 Eraser** (paint): an object cut out of the person's mask.
3. Choose how to apply and press **↔ Apply tracking**. Picks are tracked with SAM 3.1's memory tracker; the last applied masks are kept per person (in memory and in the size-capped cache), so a fix only redoes what it has to:
   - **Fill only empty masks** (default): keeps every mask already there; new or changed picks replace their frame and are tracked into the empty frames next to them (the lost stretches).
   - **Only this frame**: the open frame only. **From this frame onward**: tracked again from the open frame, earlier frames kept. **From earliest picked frame**: tracked again from the first pick on.
   - **Recompute all frames**: each pick tracked forward and backward until halfway to that person's next pick, so people may enter and leave at any time.
   - The strip marks each frame for the active person: ✓ picked, ↔ tracked, ⚠ lost.
   - The scrubber shows the tracked people and red stretches where a person was lost. Click a stretch, or **＋ add this frame**, to put that frame in the strip and pick the person there (✕ takes an added frame out again while nobody is picked on it).
   - With **auto** on (off by default), a changed pick applies the chosen mode by itself.
4. Run the workflow for the meshes; the scrubber then shows them over the video. No mesh where a person's mask is empty (`when_lost = hide`).

Outputs `mesh_only`, `mesh_overlay`, `people`, `people_count`, the tracked `person_1_mask` / `person_2_mask`, a `report` and the input `fps` (to wire straight into Create Video). All the multi-person extractor's settings are on the node; `color_mode` is the look (it overrides the Mesh Options `color_mode`): `per_person` (default) is the look of the multi-person training guides (each person in its own soft palette: blue, red, green, gold, under a soft key light), or any look (`gnm_studio`, `silky_blue`, `flat_gray`, `regions`, `normals`). **`gnm_studio` always uses the same blue and soft studio lighting for everyone**, even with `person_colors` on. Use this uniform blue look for Face Motion V3 512 regardless of the number of people. That toggle tints `silky_blue` and `flat_gray` by person. With nobody picked it behaves like the multi-person extractor (up to max_people faces of the first frame, left to right; defaults to 1, or wire MFM Reference Pictures' count to follow 1 or 2 references).

#### Picker guides and datasets

- `mesh_background` fills the isolated mesh with black, gray or white. The overlay retains the input video. Use MFM Reference Background for photos only.
- `identity_marker` defaults to `off`. For experimental guides, `edge` outlines person 1 in yellow and person 2 in red. `numbering` draws a digit on each visible head. Connect `people` and the caption to MFM Mesh Marker Caption when conditioning on `mesh_only`. Leave markers off for the original V3 512 style.
- `reference_count` on MFM Mesh Marker Caption (optional, from MFM Reference Pictures `count`): with one reference picture the caption keeps only `<Subject 1>` / `<Picture 1>`. A second subject the VLM saw in the guide is folded into `<Subject 1>` and its definition is removed, so the generated person follows Picture 1.
- `mhr_pose_data` (optional, from Run SAM3D Body Prediction on the same video): every picked person gets the full MHR body with the GNM head on it, rendered as one mesh with one depth buffer, so hands in front of faces and people in front of each other are drawn correctly. Bodies are matched to heads on every frame by where their heads project. `body_neck_cut` sets where the MHR head is removed (raise it if a gap shows at the neck). The Face Editor does not redraw the bodies yet.
- `max_people` (optional, defaults to `1`): maximum number of people to segment and mesh (`1` or `2`). Wire `MFM Reference Pictures`' `count` here so 1-person runs never auto-detect a background face when nobody is picked.
- `body_mode` (optional, defaults to `head_only`): set to `gnm_body` to generate a **100% unified GNM v4 Body + Face** mesh (37,105 vertices, zero neck seam, fitted in PyTorch inside ComfyUI; auto-runs built-in SAM 3D Body if `mhr_pose_data` is not connected, downloading `gnm_body_v4_0.npz` ~79 MB on first use into `models/mfm_gnm_v4/`). Use `mhr_merge` for the legacy MHR body + GNM head cut merge. Standalone single-person node: **MFM GNM v4 Body + Face Extract (100% GNM)** (`MFM_GNMBodyFaceExtract`).
- `hands_mode` (optional, defaults to `full`): controls GNM Body hand/arm fitting. `full` (default) always tracks both arms and hands with anatomical finger joint constraints, 2-stage palm/finger alignment, and generously padded 1-person SAM 3D Body boxes (without a tight binary mask) so foreground props like microphones do not clip raised hands; `auto` relaxes arms straight down when elbows/hands are off-screen or hugging the bottom border (preventing phantom hands in bust/podcast close-ups); `relaxed_down` always keeps arms down at the sides for clean head + shoulders + chest close-ups.
- `landmark_model` (`edge_xxs` | `vit_large`) and `gmr_expression_init` (`False` | `True`): enable `gmr_expression_init` (and optionally `landmark_model = vit_large`) to capture tongue-out and extreme mouth expressions automatically.
- `landmarks_2d` defaults to `off`. Choose `data_only` to export `landmarks_json` without rendering. Green and TURBO also output `landmarks_image` on black. These are tracked observations before mesh edits.
- The JSON includes working width, height, fps and one track per Picker slot. Each frame has 729 pixel coordinates (x right, y down, origin at top left) and weights. Missing faces are null. When available, `edges` indexes the 729 points and `landmark_indices` maps them to GNM vertices. Keep the original NPZ files for full precision.

### MFM GNM v4 Extract Multi-Person (`MFM_GNMExtractMultiPerson`)
For one or several people in one video.
- It finds up to `max_people` faces in the first frame that has a face and numbers them left to right.
- It tracks them jointly: each person's search region masks the others, so identities do not swap.
- **Presence:** a person the tracker loses (turned away, out of frame, too small, another shot) is *absent* on those frames. `when_lost = hide` (default) draws no mesh there; `estimate` draws the pose the fit bridges from the frames around. A tracker blink of a few frames is bridged, and a stray detection of a few frames is ignored, so the mesh does not flicker.
- **Camera cuts** (`shot_cuts`, on by default): after each cut every person is searched for again in the whole frame, so someone who comes back elsewhere is picked up. Flashes and fades are not cuts.
- **Taking a person back:** inside their mask when masks are given; otherwise the biggest face for one person, or the face that looks most like them (a coarse color signature) for several.
- **`person_1_mask` / `person_2_mask` (optional):** where each person is on each frame. They decide whose face gets which mesh (person k = mask k = `<Picture k>`), follow people through exits and cuts, and hide the mesh where a mask is empty. With masks, the number of people is the number of masks. A good source is *Super SAM Segment (Advanced)* with that person's picture as `reference_image`, steadied by *Super SAM Video Track*; any per-frame MASK works.
- Each person is fitted separately, and all of them are drawn in one scene in the Mesh Options color_mode (gnm_studio uses the same studio blue for every person).
- Also exposes optional `body_mode`, `hands_mode` (`full` | `auto` | `relaxed_down`), `landmark_model` (`edge_xxs` | `vit_large`), and `gmr_expression_init` (`False` | `True`), with the same behavior as Mesh Picker.
- Outputs: `mesh_only`, `mesh_overlay`, `people` (with the per-frame presence) and `people_count`.

`identity_mode = clean_prior` gives every person a random synthetic head (`prior_seed`, `prior_std`; person k uses `prior_seed + k - 1`) with the same motion. The generated faces then follow the reference pictures instead of the nose and face shape of the people in the video.

### Editing two people from Mesh Picker

**One editor.** Connect Mesh Picker `people` to Face Editor `people`. Leave `mfm_params` disconnected. Connect the original frames to `images` to see the video. Press **Load** after picking the people. Use **Person 1** and **Person 2** to switch the visible face at the same frame. Each face has separate keyframes, marks, shape edits and undo history. Queue the workflow to render both faces together. The `people` output carries all edited fits and `mfm_params` carries the selected face.

**Separate editors.** Connect `people` to **MFM Split People**. Connect each numbered output to a different Face Editor's `mfm_params`. Route the edited `mfm_params` back to the same numbered inputs on **MFM Merge People**. To keep a face unchanged, connect it directly from Split to Merge. Connect the original video to Merge's `images` for the overlay. Use faces from the same clip in their original order. Split and Merge support up to four faces from Multi-Person Extract. The Picker provides up to two.

### MFM Face Editor (`MFM_GNMFaceEditor`)

Edit a fitted clip by hand, frame by frame, with every parameter GNM has. With the default fast settings (`edge_xxs`, `gmr_expression_init = False`), a tongue sticking out or extreme mouth shapes can stay behind the lip/teeth collision barrier; turn on `gmr_expression_init` (and optionally `landmark_model = vit_large`) to capture them automatically, or refine any frame by hand here. Connect `mfm_params` (and the original `images`) and press **▶ Load** on the node. Load runs only this node (and the fit feeding it), so the editor opens inside the node without rendering the clip. **⤢ Full** opens the same editor full screen (Esc to go back), and **↻ Reload** picks up a new video, fit or options.

The editor is a 3D view. The mesh is drawn over the video through the fit's own camera. Keyboard shortcuts work while the pointer is over the panel.

**Moving around**
- Right-drag or Alt+drag orbits around the head. **Side**, **Top** and **Camera** (F) jump to a view.
- The wheel zooms and the middle button pans.
- **x-ray** shows the teeth, the tongue and the eyeballs through a glass skin.

**Preview**
- GNM itself (the same function, in numpy) evaluates every change in the ComfyUI process. What you see is the mesh you get, apart from the GPU worker's own sub-millimetre rounding.

**Keys and the timeline**
- An edit on a frame creates a **key** there. A key eases in and out around its frame (`ease in`, `hold`, `ease out`, `strength`), and the edits of all keys add up. The timeline shows where the keys act.
- **M** marks the current frame as wrong (red on the timeline): the VLM agent's `marked` mode fixes those frames.

**Points (drag them)**
- The points are: mouth corners, lips, tongue tip, top and edges, lower teeth, chin and jaw, brows, eyelids, cheeks, nose tip and the **pupils**.
- In the camera view a point moves on screen. Orbit first to move it in depth.
- A point finds the smallest change of GNM's 383 expression parameters that takes it to the cursor. Points of related regions (mouth, jaw and tongue; brows and eyes) may follow, and the rest stay in place. A tongue tip pulled below the lip comes out of the mouth.
- A pupil turns both eyes, the gaze; with Shift it turns one eye.
- **drag moves** (View panel): `sliders` (default) solves the drag with the named controls, so the sliders move and stay easy to read and tweak (only the sliders of the dragged region change); `free values` uses any of the 383 parameters, the most exact.
- **all points** shows GNM's 729 landmarks: every one of them can be dragged (the named points above win when two are close). **lines** draws the landmark wireframe. Both are off by default.

**Left panel**
- **Controls**: named sliders by group:
  - Mouth: jaw_open, smile, frown, pucker, funnel, mouth_left, mouth_stretch, upper_lip_up, lower_lip_down, lips_press.
  - Jaw: jaw_side, jaw_forward.
  - Tongue: out, side, up, wide, curl.
  - Cheeks and nose: cheek_puff, cheek_raise, nose_wrinkle.
  - Eyes: blink, squint, eye_wide, pupil_size.
  - Brows: brow_up, brow_down, brow_inner_up, brow_up_L/R.
- **All 383**: every expression parameter of GNM, by region: each eye region, the lower face, the tongue and the pupils.
- **Shape**: GNM's 253 identity parameters for the whole clip. They are added to whichever identity `identity_mode` renders.
- A filter box searches every list. Double-click a slider to reset it.

**Right panel**
- GNM's skeleton per key:
  - **Gaze**: both eyes, or each eye.
  - **Head joint** and **Neck joint**: yaw, pitch and roll.
  - **Root**: translation in cm.
- **Camera offset**: move, scale and turn the whole head on screen after GNM, to put back a mesh that left the head.

**Output**
- The edits are saved in the node's `edits` field. Run the workflow again to get `mesh_only`, `mesh_overlay` and an edited `mfm_params`: expressions, joint rotations, root translation and `identity_edit`. The output mesh comes from the GNM worker.
- `identity_mode = clean_prior` draws a random synthetic head with the same motion, as in Identity Swap.
- When the `edits` input comes from the agent, **Follow agent** shows its keys and its current frame live while it runs.

### MFM Face Tools (`MFM_FaceTools`) and MFM VLM Agent (`MFM_VLMAgent`)

A vision-language model fixes the mesh by itself, with the Face Editor's controls as tools. It never writes coordinates: it looks at the video beside the mesh, calls a tool (`set` controls, `align`, `look`, `delete`, `next`), looks again, and so on. Every change is a Face Editor key that you can review and correct (example workflow `10_vlm_auto_refine`).

> **Untested.** The agent and the `10_vlm_auto_refine` workflow have not been validated end to end yet; expect rough edges and report what you find.

- **Model**: Molmo-3 by default, from **SuperSAM Load Molmo-3 (VLM only)** in the [SuperSAM nodes](https://github.com/alisson-anjos/SuperSAM), with the checkpoint [`unified/supersam_molmo3_4b_int8_convrot.safetensors`](https://huggingface.co/Alissonerdx/SuperSAM/blob/main/unified/supersam_molmo3_4b_int8_convrot.safetensors) in `models/checkpoints`. To find the wrong spans it points to events in the real video, one at a time, the way it was trained (`Point to the tongue sticking out of the mouth.`, `Point to the closed eyes.`, `Point to the wide open mouth.`, answers with times), and the agent compares them with the mesh measured in 3D at those frames (mouth opening in mm, eyes, tongue in front of the lip); it also watches the overlay clip. It points again to fix: `align` finds the nose, chin, mouth corners or tongue in the video and pulls the mesh there (head pose first, then expression). Any VLM from **Load CLIP** (Qwen3.5...) also works in the `clip` input: it judges contact sheets and moves the sliders, without `align`.
- **Face Tools** sets what the agent may change: `controls` (all, or a list such as `tongue_out, jaw_open`), `allow_head_pose`, the starting `edits` and `marked_frames`.
- **Agent** `mode`: `auto` finds the wrong spans (cheap checks for a mesh away from the detected face, jumps, low fit confidence and open mouths, plus the model's own look) and fixes them; `marked` fixes only the marked frames; `scan` only finds and marks them. `prompt_template` (fields `{task} {span_start} {span_end} {frames} {frame} {state} {problems} {measures} {tools} {history}`; `{measures}` is the mesh's mouth opening, eyes and tongue at that frame), `task`, `max_steps`, `steps_per_span`, `max_spans`, `max_new_tokens` and the sampling settings are on the node.
- `align` solves with the named sliders first (the next turns see and tune them) and adds free values only when the sliders cannot reach the points.
- `max_new_tokens` (default 768): a reply cut in the middle of its JSON is asked again once with twice as many. `thinking` turns on the thinking mode of CLIP models that have one (Qwen3.5...): slower, often more careful, and at least 4096 tokens are used. Molmo-3 has no thinking mode.
- The node shows live what the model sees, its reply as it types and each action, with **Pause**, **Resume** and **Stop**. The `edits` output goes to the Face Editor's `edits` input.

### MFM GNM v4 Body + Face Extract (100% GNM) (`MFM_GNMBodyFaceExtract`)
Fits a **100% unified GNM v4 Body + Face** mesh (37,105 vertices, 64 control joints + 24 swing-twist helpers = 88 LBS deformation joints: body, hands, fingers, head, eyes, teeth, gums and tongue — zero MHR triangles and zero neck seam) directly on GPU in ComfyUI's PyTorch, with no JAX worker changes or TensorFlow dependency.
- Auto-runs ComfyUI's built-in **SAM 3D Body** (`sam_3d_body_dinov3_bf16.safetensors` in `models/detection/`) for 3D body and hand keypoints, or accepts an optional precomputed `mhr_pose_data` input. Unloads SAM 3D Body from VRAM right after prediction. (Google's GNM v4 repo currently ships landmark and GMR predictors for `HEAD` only, so body/hand pose comes from SAM 3D Body while all 383 facial expressions — including tongue — and eye gaze come from GNM Head.)
- Transfers all **383 facial expression dimensions**, eye gaze rotations, and 3D head alignment directly from GNM Head.
- Supports `color_mode` (`gnm_studio`, `per_person`, etc.), `body_fit_steps` (default `80`), `identity_mode` (`original` / `clean_prior`), `run_hand_refinement`, `mesh_background`, optional `person_mask`, `hands_mode` (`full` | `auto` | `relaxed_down`, with anatomical finger limits and 2-stage palm/finger fitting), `landmark_model` (`edge_xxs` | `vit_large`), and `gmr_expression_init`.
- Outputs: `mesh_only`, `mesh_overlay`, `mfm_params`, `body_params` and `fps`.

### MFM Body (SAM 3D Body / MHR) + GNM Head (`MFM_BodyHeadMerge`)
A full-body mesh. It takes `mhr_pose_data` from ComfyUI's native *SAM 3D Body* prediction and `mfm_params` from Extract, both run on the same video.
- `unified_3d` (default): the GNM head moves into the body's camera space and both are rendered as one mesh. There is one depth buffer, so a hand in front of the face is drawn correctly.
- `overlay_2d`: the head is drawn over the body render instead.
- `neck_from = mhr` cuts the GNM head at the jaw and uses the MHR neck, which gives the cleanest seam. Lower `neck_cut` keeps less of the MHR neck.
- `person_index` picks which SAM 3D Body detection is the person.
- Outputs: `mesh_only`, `mesh_overlay` and `body_only`.

### MFM GNM v4 Wireframe Landmarks 2D (`MFM_GNMLandmarks2D`)
Renders Google's official 729-point / 637-edge wireframe from the fit.
- Styles: `wireframe_confidence_turbo`, `google_wireframe_green`, `wireframe_black_bg`.
- Leave `images` empty for a black background.

### MFM Key Frames (`MFM_KeyFrames`)
Picks a few frames of a video for a VLM.
- `uniform` spreads them evenly: `count = 3` gives the first, middle and last frame.
- `motion` picks where the picture changes most.

### MFM Reference Pictures (`MFM_ReferencePictures`)
Batches 1–2 pictures, and optionally the key frames, into equal-size images, letterboxed on gray. A VLM node then sees each one as a separate image. `count` is the number of pictures; it can drive `max_people`.

### MFM H3 FaceMotion Prompt Builder (`MFM_H3FaceMotionPrompt`)
Formats prompts in the caption layout of the MiniMax-H3 FaceMotion LoRAs: the `face_motion:` trigger, `<Subject 1>`, `<Picture 1>`, `[Shot 1]` and `<d>[Language] ...</d>`. It is only useful with those LoRAs.

## How it runs

**GNM worker** (`gnm_worker.py`) runs in its own venv. It stays loaded between runs when `keep_models_loaded` is on.
- Tracking: GLR v4 landmarks (`edge_xxs` on several LiteRT instances in parallel threads for tracking, plus optional `vit_large` for dense 729-point extraction).
- Warm start: GMR v4 (3-keyframe identity warm start by default, or per-frame identity + all 383 expressions + eye gaze when `gmr_expression_init` is enabled).
- Pose initialisation: threaded PnP.
- Fitting: the whole clip is fitted at once on the GPU with JAX. Each stage runs inside one compiled loop.

**Renderer** (`mfm_render.py`) is a pure-PyTorch rasterizer on ComfyUI's GPU.
- It reproduces the original Mitsuba look within about 48 dB PSNR.
- It takes about 11 ms per frame at 768×432 on an RTX 5090.
- It falls back to the CPU only when the GPU has no room.

**GPU first.** If JAX silently starts on the CPU, the worker restarts, up to 3 times. If the fitter runs out of VRAM, it retries on the CPU. Set `MFM_ALLOW_CPU=1` to accept a CPU-only JAX.

**Caching.** Fits are cached by frame content and settings, so re-running with only render changes is instant.

### Speed (RTX 5090 + 16 CPU threads, 768×432, temp_steps 400)

| Clip | Cold worker | Warm worker |
|---|---|---|
| 361 frames | ~34 s + ~4 s render | ~17 s + ~4 s render |

## Licenses

- GNM v4 (`google-gnm`) and its weights come under Google's terms. GNM Body v4 (`gnm_body.npz`) is Apache-2.0.
- MHR is Apache-2.0.
- This repository's code is Apache-2.0 (see LICENSE). No model weights are included.
- The SAM 3D Body weights have their own license.

Check those licenses before any commercial use of the outputs.

### MFM H3 Dialogue Guard

For externally generated prompts, connect the text generator to `generated_prompt` and the original user request to `manual_prompt`. Feed the guard's `prompt` output into the H3 encoder. The guard removes unsupported H3 dialogue tags and common attributed quotations. To request specific words, include `<d>[Portuguese] Olá!</d>` in the original request. Each supplied line can appear only as many times as it was provided. The guard does not transcribe audio or validate ordinary descriptive prose.
