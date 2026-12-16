# VisionTrack Studio – Railway Edition (v1.3)

Desktop software for **railway asset & defect tracking**:
images / 360° video → AI-assisted labelling → verify/edit → dataset → training → find, track & count assets in video → Excel asset register.

Assets covered by the built-in template: **Rails, Sleepers, Ballast, Fasteners & Clips, Points & Crossings, OHE, Signals, Track-side items** and **Defects** (missing clip, broken sleeper, ballast deficiency, vegetation, …).

---

## Gujarati ma quick guide

**Install / update (ek j vaar):**
1. Python **3.10 thi 3.14** maathi koi pan version install karo – https://www.python.org/downloads/ (install vakhte **"Add python.exe to PATH"** tick karo).
2. Aa folder ma **`setup.bat`** par double-click karo. Te jate:
   * PC no **graphics card** shodhe che ane te mate nu PyTorch muke che – **NVIDIA** (CUDA), **Intel Arc / Core Ultra** (XPU), **AMD Radeon RX 7000/9000, Ryzen AI** (ROCm, Python 3.10–3.13), nahi to CPU;
   * navi `.venv` sauthi nava installed Python thi banave che (juni `.venv` hoy to te j vapre che).
   * Biju Python version vaparvu hoy to command prompt ma: **`setup.bat 3.14`** (juni `.venv` `.venv_old_py…` naam thi sachvai rahe che).
3. Desktop par **"VisionTrack Studio"** shortcut athva **`run.bat`** thi app kholo. Niche dabi baju **"GPU · …"** dekhay to GPU par chale che.
4. Navo graphics card / navo driver install karyo hoy to `setup.bat` fari chalavo.

**GitHub – code upload / biji PC par levu:**
* GitHub ma **fakt code** jay che: `app\` na `.py` + icon, `tools\` na `.py`/`.bat`, `main.py`, `.bat` files, `requirements.txt`, `packaging\`, `README.md`.
  `.gitignore` pehla **badhu** rokey che ane pachhi fakt aa code ne j jaava de che – etle video, image, model, zip, `projects\`, `weights\`, `logs\`, `samples\`, `settings.json`, `.venv` kyarey bhul thi upload nahi thay.
  Top level par navo code folder banavo to `.gitignore` ma `!/folder-naam/` line umerjo.
* **Dhyan:** VS Code / GitHub Desktop ma **"Discard changes"** na dabavo – haju upload na thayeli files te delete kari nakhe che.
* **Upload (aa PC):** github.com par navi **khali** repository banavo (README / .gitignore tick **na** karo) → **`GITHUB_PUSH.bat`** double-click → pehli vaar repository nu address paste karo. Pachhi kai badlo tyare fari `GITHUB_PUSH.bat`.
* **Biji PC par pehli vaar:** [Git](https://git-scm.com/download/win) ane Python 3.10–3.14 install karo → je folder ma rakhvu hoy tya command prompt ma
  `git clone https://github.com/<tamaru-naam>/<repo>.git` → te folder ma **`setup.bat`** → **`run.bat`**. AI models pehli vaar vaparo tyare pota ni mele download thashe.
* **Navo code levo:** **`GITHUB_PULL.bat`** (= `git pull`). `requirements.txt` badlayu hoy to `setup.bat` ek vaar fari chalavo.
* **Navi PC par exe banavvu hoy** (`BUILD_SOFTWARE.bat`) to pehla app ma *Settings → Download all AI models now* karo, jethi models exe sathe pack thay.
* **Projects (images, labels, trained models):** git ma nathi – `projects\<naam>` folder pen-drive / Google Drive thi copy kari ne biji PC na `projects\` ma muko, pachhi app ma *Open project*.
* **Route pipeline (LALSOT):** biji PC par video / base model bija path par hoy to `tools\route\route_config.example.json` ne `route_config.json` naam thi copy kari ne path badlo.

**Railway workflow:**
1. **New Project** → Template: *Railway assets & defects* → je assets joie te tick karo (Rails, Sleepers, OHE, Signals, Defects…).
   Juna project ma: *Annotate → Classes* ma 🚆 button → *Add railway classes*.
2. **Images** page →
   * normal video: *From video*
   * **360° trolley camera**: *360° video* → Track / Left / Right / OHE views tick karo → darek view normal photo bani ne import thase.
     (Insta360 `.insv` hoy to pehla Insta360 Studio ma **360° MP4** export karo.)
3. **Annotate** → box ke polygon doro. Ghana classes hoy tyare *"Ask class after drawing"* on rakho ane **Q** thi class picker kholo.
   Rails, ballast, wires jeva lamba objects mate **polygon** (P) saru.
4. **Railway mate best AI rasto:** 30–50 images hathe label karo → **Train** (Quick / *Rail HD* preset) → Annotate ma
   *AI Assist → My trained model → Auto-label all images* → fakt sudharo ane Verify karo → fari train karo. Dar vakhte model vadhu saru thase.
   * **AI label sudharvu / delete karvu:** label par click → nani bar: **class ▾ · ✓ accept · 🗑 delete**. Corner khenchi ne size sudharo, **Ctrl + drag** thi khaseDo, **Del** thi delete. Ghana khota hoy to 🧹 menu athva *AI Assist → Remove AI labels…*
5. **Video Tracking** → video kholo (360° automatic detect thase, 360° panorama ma dekhase) → *Setup* tab ma assets/defects tick karo → *Analyze & track*.
   * *Results* tab: asset par click → photo; khotu detection hoy to **Reject**
   * *Export → Annotated video* → **360° video** tarike export (360 player ma sphere tarike chalse)
   * Player niche ➕ button → aa frame project images ma umerai jay (labels sathe) → fari train karo
   * *Saved results* → juno analysis fari kholo, video fari process karvani jarur nathi
   * Defect male to **laal alert**, asset register ma ID (OHE-0001, SLP-0012, DEF-0003…)
   * *Sleeper counter* button → track par line mukay, sleepers/clips gani shakay
   * *Export → Asset & defect report (.xlsx)* → Summary, Asset register (photo sathe), Defects sheet + photos folder

> GPU na hoy to pan chale – CPU par training dhimi thase. GPU hova chhata "CPU mode · GPU not used" dekhay to te lakhan par mouse rakho – karan ane upay lakhela aavse. Small parts (clips, fasteners) mate *Rail HD* (image size 960) ane video ma *Small-object mode* vapro.

---

## What is new in 1.2.1

* **Edit / delete AI labels easily** – after *Auto-label* the app switches to the Select tool. Click any label (also with the Box tool) → a small bar appears next to it: **class ▾ · ✓ accept · 🗑 delete**. Drag corners / points to fix it, **Ctrl + drag** moves a label with any tool, **Del** deletes. Dashed = AI label not checked yet; it turns solid once you accept or edit it.
* **"AI labels to check" banner** with *Accept all*; the label list shows *AI 0.62 · check* in orange; select several rows (Ctrl/Shift+click) to delete or re-class them together.
* **Clean-up menu** (broom icon): accept all, delete unchecked AI labels, delete AI labels below a confidence, delete all labels of one class.
* **AI Assist → Remove AI labels…** – undo a bad auto-label run on many images at once (only AI labels are removed, your own labels stay).
* **Fixed: image zooming in/out when the mouse enters or leaves it** – the mouse position is now drawn on the image itself, so nothing in the layout changes while you move the mouse. On narrow windows the bottom buttons become compact instead of being cut off.

## What is new in 1.2

* **Scrolling is safe** – the mouse wheel scrolls the page; drop-downs, sliders and number boxes no longer change by accident (spin boxes react to the wheel only after you click into them).
* **Less scrolling** – Video Tracking panel split into *Setup / Display / Results* tabs with the *Analyze* button always visible; Annotate panel split into *Labels / AI Assist* tabs; compact layout; small screens get the icon sidebar automatically.
* **360° in, 360° out** – a 360° video is shown as a 360° panorama and *Export → Annotated video* writes a real **360° MP4** (boxes, IDs, trails projected back onto the sphere, 360° metadata added – plays in VLC, Insta360 Player, YouTube). A flat "camera views grid" export is still available.
* **Review results** – click an asset to see its photo; *Reject* wrong detections (removed from counts, timeline and Excel report; can be restored).
* **Frame → dataset** – the ➕ image button under the player adds the current frame (each 360° view separately) to the project with the detections as labels to review → quick retraining on your own videos.
* **Saved results** – every analysis is saved automatically; *Saved results* re-opens it later without processing the video again.

## What is new in 1.1 (Railway Edition)

| Area | New |
|---|---|
| **Railway template** | 40 classes in 9 groups (Rails, Sleepers, Ballast, Fasteners & Clips, Points & Crossings, OHE, Signals, Track-side, Defects) with colours, preferred shape (box / polygon), AI descriptions and defect flags. Add to new or existing projects; existing classes are merged by name. |
| **Classes** | Group, preferred shape and defect flag per class; grouped class list with filter; class picker popup (**Q**) and "ask class after drawing"; rename-to-existing merges classes (labels are moved). |
| **360° camera** | Split equirectangular 360° videos / photos into virtual camera views (Front, Track ahead, Under trolley, Left, Right, Back, Up-OHE, Left-up, Right-up) with live previews and front-direction offset. |
| **Tracking** | Own detector + tracker loop (ByteTrack / BoT-SORT with camera-motion compensation), 360° multi-view mosaic tracking, small-object tiled mode, "confirm after N frames" to remove flicker, defect alerts in red, asset IDs per group, group statistics, sleeper counter line, best photo of every asset. |
| **Reports** | Excel asset & defect report with embedded photos + snapshot folder; asset register CSV with group / view columns. |
| **Training** | *Rail HD* preset (higher resolution for small parts). |
| **Dashboard / Dataset** | Objects per asset group, defect counts. |

## Tips for railway results

* Label **every** sleeper / clip that is clearly visible in an image – partly labelled images confuse the model.
* Keep one camera view per purpose: *Track ahead / Under trolley* for sleepers, clips, ballast; *Left/Right* for masts, signals, boards; *Up-OHE* for cantilevers, insulators, wires.
* Add defect examples whenever you see them; mark clean images as verified too (they teach the model what "OK" looks like).
* 100–300 verified images per view type give a solid first model; retrain as you add more.

## Keyboard shortcuts (Annotate)

`V` select · `B`/`W` box · `P` polygon · `S` AI magic · `Q` class picker · `Ctrl`+drag move label · `A`/`D` previous/next · `Ctrl+Enter` verify & next ·
`1–9` class · `Del` delete · arrows nudge · `Ctrl+Z`/`Ctrl+Y` undo/redo · `Ctrl+D` copy previous labels ·
`F` fit · `H` hide labels · mouse wheel zoom · middle-drag / Space+drag pan · `F1` help

## Files

```
VisionTrackStudio/
  setup.bat        one-time installer / updater (Python 3.10-3.14; picks PyTorch for the GPU: NVIDIA / Intel / AMD / CPU)
  tools/           detect_gpu.py (which PyTorch build fits this PC), setup_helper.py (setup checks)
  tools/route/     360° route pipeline (ROUTE_RUNNER.bat, route_runner.py, route_pipeline.py; local paths in route_config.json)
  BUILD_SOFTWARE.bat   build the standalone software (editions: NVIDIA, rtx50, intel, amd7000, amd9000, cpu)
  GITHUB_PUSH.bat  commit + upload the code to GitHub (first time: asks for the repository address)
  GITHUB_PULL.bat  get the newest code from GitHub (git pull)
  .gitignore       only the code goes to git: everything is ignored, then the code files are allowed
  samples/         optional demo video + starter model for the self-test (not in git; the self-test works without)
  run.bat          start the app
  run_debug.bat    start with a console (shows errors)
  main.py          entry point
  app/             source code (railway.py = asset template, ai/pano.py = 360° views, ai/tracking.py = tracking & reports)
  weights/         downloaded AI models (created automatically)
  projects/        default location for your projects
  logs/            error logs
```

## Troubleshooting

* **App does not start** → run `run_debug.bat` to see the error; check `logs/errors.log`.
* **"No module named openpyxl"** when exporting the report → run `setup.bat` again.
* **360° video not detected** → the video must be equirectangular (2:1, e.g. 5760×2880). Tick *360° video* manually if needed.
* **Training is slow** → CPU mode: *Quick* preset, Nano model. With a GPU, update its driver and re-run `setup.bat`; hover over "CPU mode · GPU not used" (bottom-left) to see why the GPU is not used.
* **Check which PyTorch fits this PC** → `.venv\Scripts\python tools\detect_gpu.py`; setup details are in `logs\setup_log.txt`.

Built with PySide6 (Qt) and Ultralytics YOLO26 / YOLOE / SAM. Ultralytics models are AGPL-3.0 licensed.
