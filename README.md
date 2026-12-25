# vloopmap

Photos in, point cloud and camera poses out. `vloopmap` is Meta's [LoopMap](https://github.com/facebookresearch/loopmap) run natively on an NVIDIA card: one executable of about 3 MB, no Python, no PyTorch, no CUDA toolkit on the machine that runs it. It is a tool of its own: nothing else has to be installed or running, and no other program drives it. The executable can be copied alone to another Windows computer: what it needs besides, the weights first of all, it downloads there once ([Downloads](#downloads)). A second build reaches cards CUDA does not run on, through Vulkan ([Other cards](#other-cards)). It follows the same habits as its sibling tools (vdvlt, vfold, vsky, vppisp, vground), so what it writes can be handed to them.

```
vloopmap C:\Photos\scene                 ->  C:\Photos\scene_out_loopmap
vloopmap C:\Photos\scene\vfold-60.txt    ->  C:\Photos\scene_vfold-60_out_loopmap
vloopmap C:\Photos\walk.mp4              ->  C:\Photos\walk_out_loopmap, from frames of the video
vloopmap C:\Photos\scene walk.mp4 -o D:\out   ->  the photos and the video as one set
vloopmap C:\Photos\scene D:\out -s 384   ->  work at 384 px on the long side
vloopmap C:\Photos\scene -f colmap,glb  ->  only these exports beside the cloud and the poses
vloopmap C:\Photos\scene --people        ->  the people vmask finds stay out of the points
vloopmap C:\Photos\scene --plan          ->  say what would run, run nothing
vloopmap C:\Photos\scene --no-fold --no-sky --no-people --no-ppisp   ->  the model alone, on every photo
vloopmap --fetch                         ->  gather all it can need in its folder now, run nothing
vloopmap --convert model.safetensors     ->  make the weight file oneself
```

**A menu.** `vloopmap-menu.bat` puts every setting on one screen: double-click it, or drop a folder of photos, videos or a list on it. A number changes a setting, `P` says what would run, `R` runs it, `S` keeps the settings for next time. It shows the command line it puts together. It wants `vloopmap.exe` beside it, in `target\release`, or on `PATH`.

**Noncommercial research use only.** That goes for this program, for the weights (Meta's own and the converted ones in the releases) and for every point cloud and camera pose made with them: all are under Meta's FAIR Noncommercial Research License. See [Licence](#licence).

## What it does

1. Reads the photos and brings them to the size the model was trained on, with the arithmetic of the reference loader (Pillow's 8-bit bicubic), so the model sees the pixels it expects.
2. Plans the run before anything is computed: from the memory free on the card, how many rows the wide steps take at a time and how many photos the encoder takes at a time; and a smaller working size (512, 448, 384, 320, 256) when the photos would not fit or a pass would take over a minute. It also checks that the output fits the disk it goes to.
3. Encodes each photo (DINOv3 ViT-L/16).
4. Loops: the aggregator's 24 layer pairs are run again and again over all photos together, each pass starting from the last one's result. After each pass it measures how far the result moved; under 0.2 it stops. That is the model's own rule. Small sets settle in 3 to 5 passes. A set that does not settle is stopped when a pass no longer moves the result a tenth less than the calmest pass before it, usually after 4 to 8 (see [Scenes that do not settle](#speed)). `-k` is the limit (32, the reference's); `--fixed` runs exactly `-k`.
5. Decodes cameras and a depth map per photo, refines the cameras (below), turns depth into world points, and writes `scene.ply`, `poses.json`, `frames.txt` and `run.txt`.
6. Finds which way is up, from the cameras and then from the ground and walls in the points, and writes the exports: a viewer file, a LAS file, a COLMAP model with the photos, `transforms.json`.

**Thirty minutes.** A run is held inside `--minutes` (default 30; 0 is no limit). A folder of thousands is thinned evenly before `vfold` reads it, the working size is chosen so that a pass takes at most a ninth of the budget (and never over a minute), and the passes end when another would not fit. Three passes are always run, so a small `--minutes` on a large set can be overrun (asked for 6 minutes on a set whose three passes and sibling steps take 9, the run took 9): the plan says so before anything is computed.

Three sibling tools are used on the way, each only where the photos call for it, and a fourth, `vmask` (`VMASK`), only when asked for. They are found beside `vloopmap`, in a source checkout next to it, on `PATH`, or where `VFOLD`, `VSKY`, `VPPISP` point; on Windows one of the three that is nowhere is [downloaded](#downloads). None is needed: without them the six steps above are the whole run, and one that cannot be had costs a line saying so.

- **vfold**, before step 1, for a set so large that keeping a pass under a minute would mean working under 384 px: it picks the views that cover the set (as many as stay quick at 512, about 173 for 3:2 photos) and those are worked at the full size. That goes for a folder, for several inputs given as one set, and for the frames of a video; photos named one by one or in a list are worked as named. `--fold N` names the number, `--no-fold` works every photo.
- **vsky**, before step 3: it finds the sky in each photo, and those pixels never become points. The model still sees the photos as they were shot; nothing is painted out. Under half a percent of sky, the step does nothing.
- **vmask**, before step 3, only with `--people` (or `people = on`): it finds the people in each photo and the bags they carry (a backpack, handbag or suitcase standing alone goes too), and those pixels, with a margin of 2 percent of the photo's long side around them (`--people-margin`), never become points. No match starts from the people themselves when the cameras are refined, but the margin is still matched: what stands beside somebody can be all that ties a few photos to the rest. It is not run unasked because people may be what was photographed, and because a statue can pass for one. As with the sky, the model still sees the photos as they were shot, and `colmap/images` holds them with the people in: a splat trained on them will have the people in it unless the trainer is given masks. `--keep-prep` keeps vmask's, full size and without the margin, in `prep/people` (white is keep, black is person). It looks at each photo four ways up, about a quarter of a second a photo. It takes what `vmask` is only 0.08 sure of (`--people-conf`), where `vmask` alone asks for 0.25: on 23 photos of a car with its owner walking round it, 0.25 left a jacket carried over an arm in the cloud (a backpack stayed in too, until bags were asked for as classes of their own). The price is that more is masked that is no person, and more statues and pictures of people in a gallery. It still misses some, and reflections of people are found in some photos and not in others. `vppisp` is still told where they stood, so that it does not read their clothes as the colour of what is behind them.
- **vppisp**, after step 5: it fits exposure and colour per photo on the cameras and points just made, and the cloud takes its colours from the evened photos. The geometry is not run again. The COLMAP model and `transforms.json` refer to the evened photos (never to masked ones). Left out when EXIF says every photo was shot at one exposure; `--ppisp` does it anyway.

**The cameras are refined** before the points are made ([src/refine.rs](src/refine.rs); `--no-refine` or `refine = off` leaves them as the model gave them). The model's poses are right to a pixel or two of its working size, which is ten to twenty pixels of the photo; a splat trainer wants better. No feature detector is used and nothing outside the executable. The model's own depth says where a corner of one photo lands in another and how its surroundings are turned and scaled there, so the patch is drawn as the other photo would show it and looked for by correlation near that place. Those matches go into a bundle adjustment, twice, over the poses, the points, and for each lens setting a focal scale, two radial distortion terms and how far the lens looks off the middle of the sensor. That last one mattered most: with the principal point pinned to the image centre, a phone's cameras stayed 10 px out however good the matches. Each point is held near the depth the model gave it, or a long row of photos stretches and bends. A photo with too few matches keeps its pose; if the adjustment does not improve on the model the cameras are left alone and the run says so.

A sibling that fails costs its own step and a line saying so, not the run. `--sky`, `--people` or `--ppisp` typed when the tool is missing and cannot be downloaded is an error before anything runs, and so is `--people` when `vmask` has no `yolo26x-seg.onnx` (it ships without) and cannot download it. A `vmask` that knows `--fetch` is asked to, with `vmask --fetch --model yolo26x-seg.onnx`, once it is known that the run can go ahead; an older one is not, and its README says where the file comes from and where it goes. What they write goes to `<output>/prep` and is removed after a good run (`--keep-prep` keeps it).

## Downloads

What a run needs and cannot find is downloaded before its thirty minutes start to count, and kept. Before the first download the run is gone through as `--plan` would: photos that cannot be read, too little memory on the card or too little disk (the weights' share included) end it there. For a video, ffmpeg comes before that look, because nothing can be said of the video without it; only the photos with it and the room for two frames are checked earlier.

| what | when | size | goes to |
|---|---|---|---|
| the weights | any run | 2.8 GB (4.2 GB of disk while the halves are joined) | `model\` beside the executable, else `~/.cache/vloopmap` |
| vsky, with its network | unless `--no-sky` | 91 MB | `runtime\` beside the executable, else `~/.cache/v-tools` |
| vppisp | when the photos were not all exposed alike, or `--ppisp` | 3 MB | the same |
| vfold, with its network | when the set is large enough for it, or `--fold N` | 162 MB | the same |
| ffmpeg 8.1 (GPLv3, a program of its own) | for a video | 109 MB | the same |

- Each file is pinned: its size and SHA-256 are in the source ([src/needs.rs](src/needs.rs), [src/siblings.rs](src/siblings.rs)), and a download that differs is not used. One that was cut off goes on where it stopped. The licence each comes under is printed before it is fetched.
- Somebody at the keyboard is asked before the weights; `-y` answers that. With nobody there they are fetched and the run says so.
- `--fetch` makes the folder of the executable complete and exits. All of the table goes into `model\` and `runtime\` there (when the folder can be written to), also what this machine already has in `~/.cache` or on `PATH`: the weights and the networks are copied from there, the rest is downloaded. That folder can be copied to a computer with no network. A folder that has only done a run may not be: a run uses what it finds elsewhere on the machine and does not copy it.
- `--no-fetch`, or `V_NO_FETCH=1`, downloads nothing: missing weights are then an error that says how to get them by hand. `V_FETCH_FROM` names a folder or an address that holds the same files and is used instead of where they are published.
- `--plan` downloads nothing and says what a run would. The plan of a video needs ffmpeg to be there.
- The sibling tools and ffmpeg are fetched on Windows only. `vmask` has no public release, so `--people` needs a copy of it put there by hand; its network it downloads itself (252 MB). `vloopmap --fetch --people` has it do so.
- **The fetched `vsky` and `vfold` (0.1.0) work on the CPU** unless the machine has the CUDA 12 toolkit and cuDNN 9 on `PATH`: their zips do not carry those libraries. They say that CUDA is unavailable and go on, with the same result. Timed on 60 photos of 1024x678, on a 12-thread machine that had other work: `vsky` 0.67 s a photo, `vfold` 0.48 s a photo. The plan counts with those figures for a fetched copy, so `vfold` is shown fewer photos of a very large set. `vppisp` uses the card through its graphics driver.
- The transfer is done by the `curl` and `tar` that Windows 10 and later carry.

## The weights

The weights are Meta's, not this project's, and are **for noncommercial research use only**, under the same [FAIR Noncommercial Research License](LICENSE) as the program. Converting them does not change that. Using them in any form is accepting that licence. There are three ways to get them.

**By running.** The first run downloads them, already converted, from the release below, or `vloopmap --fetch` does.

**Already converted, by hand.** The release [v0.1.0](../../releases/tag/v0.1.0) has `weights.loopmap` in two parts, because GitHub takes no file over 2 GiB. Put `weights.loopmap.part1`, `weights.loopmap.part2` and `join-weights.bat` in the folder of `vloopmap.exe` and run `join-weights.bat`: it joins them into `model\weights.loopmap` and checks the result's SHA-256. `WEIGHTS-LICENSE.txt`, beside them, is the licence they come under; pass it on with them if you pass them on.

**From Meta.** Meta publishes the checkpoint at [huggingface.co/facebook/loopmap](https://huggingface.co/facebook/loopmap) behind a form each user fills in. Get `model.safetensors` (4.6 GB) there, then:

```
vloopmap --convert C:\Downloads\model.safetensors
```

This writes `model\weights.loopmap` (2.8 GB) beside the executable; a second argument names another place. The checkpoint is not needed afterwards. All three end in the same file, byte for byte.

Weights are looked for in this order: `-w`, `VLOOPMAP_WEIGHTS`, `weights =` in `vloopmap.cfg`, `model\weights.loopmap` beside the executable or up to two folders above it, `~/.cache/vloopmap/weights.loopmap`. A path you gave that does not exist is an error.

## Memory

The run is four stages that never share the card: encoder, loop, camera head, depth head. Each stage's weights are loaded when its turn comes and freed when it ends.

| On the card, per token (1024 numbers) | Bytes |
|---|---|
| the stream, fp32 | 4 KB |
| what the encoder made, fp32 (every pass starts from it) | 4 KB |
| the last pass's result, fp32 (for the stopping rule and the next pass) | 4 KB |
| attention's q, k, v, bf16 | 6 KB |
| attention's output, bf16 | 2 KB |

Everything wider than that (the 4096-wide MLP layer, the fp32 q/k/v before rounding) exists only for a slice of rows at a time, 512 to 8192 of them depending on what is free. The four tapped layers the heads need are copied to ordinary RAM after each pass (32 KB a token) and overwritten by the next, because any pass may be the last. Keeping them on the card instead was tried and not kept: it saves 1 percent of a pass (53 photos: 8.9 s against 9.0 s) for 1.4 GiB more on the card. Spare memory does not buy speed here; a pass is tensor-core arithmetic, not copying. The depth head works one photo at a time.

Measured on an RTX 4060 Ti 16 GB, peak memory on the card:

| Photos | Size | Tokens | Peak |
|---|---|---|---|
| 6 | 512x336 | 4,134 | 1.3 GiB (PyTorch, same photos: 4.9 GiB) |
| 56 | 512x384 | 43,960 | 2.2 GiB |
| 100 | 512x384 | 78,500 | 2.8 GiB (the plan said 2.8) |

What the plan says for larger sets, not run: 200 photos 4.3 GiB, 400 photos 7.4 GiB. Memory is not what limits this model; time is (below).

- The plan uses the memory that is free now, as `nvidia-smi` reports it, and keeps 1/32 of the card (at least 256 MiB) clear. On Windows the driver hands out more than the card has and serves the rest from RAM at a tenth of the speed, so asking the driver is not enough.
- On Windows the plan has a third limit besides the card and the RAM: what Windows will still promise to programs (its commit limit: RAM plus page file, less what is promised already). Memory on the card is charged to it as RAM is, so a card with 9 GiB free refuses a 400 MiB request when the page file is spent. The plan keeps what a run holds on the card and in RAM together under that limit, steps the size down when it must, and says so; a machine with many programs open is short of this long before it is short of RAM.
- `--vram <MiB>` plans for a number you give. `vloopmap --vram` alone prints `total,free` in MiB.
- With `-s` given, the size is yours: if it does not fit the run stops with a line containing `out of memory` and exit code 1, before anything is computed. Without `-s`, the size steps down by itself and the plan says so.
- The output's size is estimated too (points, and the copies of the photos a COLMAP model comes with). If the disk it would go to is short, the run stops before anything is computed and says what `-f none` would need instead.
- `--plan` prints the working size, the peak per stage, the RAM needed, the time one pass will take and the size of the output, and exits.

## Speed

RTX 4060 Ti, nothing else on the card:

| Photos | Passes | One pass | Whole run |
|---|---|---|---|
| 6 at 512x336 | 4 | 0.30 s (PyTorch bf16: 0.29 s) | 3.7 s |
| 56 at 512x384 | 5 | 9.8 s | about 60 s (95 s measured, with another program on the card for three of the passes) |
| 100 at 512x384 | 4 | 27.7 s | 130 s |

Real sets, on the same card with a desktop and other programs on it, exports included:

| Photos | Passes | One pass | Whole run |
|---|---|---|---|
| 11 at 512x384 | 4, settled | 2.0 s | 13.5 s |
| 14 at 512x384 | 5, settled | 2.7 s | 21 s |
| 53 at 512x384 | not settled | 8.9 s | |
| 159 at 448x336 | 8 (`-k 8`), not settled | 43 s | 6.6 min |
| 172 at 448x336, drone grid | 5, settled | 47 s | 4.4 min |
| 170 at 512x336, picked by `vfold` from 1707 | 8 (`-k 8`), not settled | 60 s | 8.6 min |
| 170 at 512x336, of a set of 479 | 8 (`-k 8`), not settled | 61 s | 9.2 min, exports included |
| 170 at 512x336, of a set of 882 | 8 (`-k 8`), not settled | 60 s | 9.2 min, exports included |
| 416 at 320x208 | 8 (`-k 8`), not settled | 59 s | 10.2 min, exports included |
| 213 at 304x448 | 32, not settled | 61 s | 41 min |
| 239 at 384x256 | 32, not settled | 42 s | 25.5 min |

The whole-run times are without the exports, which add about half a second per million points.

A pass costs the square of the token count, because in 19 of the 24 layer pairs every token of every photo attends to every other. Twice the photos is four times the time; half the working size is a sixteenth of it.

`vloopmap` is meant to be the quick way to cameras and points, so a run that names no `-s` keeps its passes under a minute, or under a ninth of `--minutes` when that is less (by the plan's arithmetic for an RTX 4060 Ti on CUDA; on Vulkan by a measurement the run makes of its card as it starts): the working size steps down the ladder, as it does when memory is short, and the plan says so. It also says how many photos the full size is quick with, which is the number to give `vfold`:

```
[vloopmap] 479 photos at 320 would take about 73 s a pass (-s 320 takes the time): working at 256 instead
[vloopmap] at 512 a pass stays under a minute up to about 173 photos: vfold -k 173 picks the ones that cover the set
```

Fewer photos at the full size is the better trade than every photo at a small one. `-s` given is never stepped down, for time or for memory.

**Scenes that do not settle.** The model's rule stops when a pass no longer moves the result (below 0.2). Sets that get there do so in 3 to 8 passes: a dozen photos of one thing, and also 172 drone photos flown in a grid (5 passes). Handheld sets of 50 to 240 photos walked around buildings did not: the movement falls for 3 to 7 passes and then creeps, hovers or swings (213 photos: between 1.15 and 2.33 with a period of about nine passes). This is the model, not the port: on 12 photos `vloopmap` and Meta's code report the same movement to three digits for 12 passes. Those later passes buy nothing that could be measured. 53 handheld photos run for 3, 4, 5, 6, 8 and 12 passes: the colour disagreement of a point between the photos that see it (vppisp's figure, which wrong cameras or depths raise) was 12.9, 12.9, 13.1, 13.1, 12.9, 12.9 of 255, and the cameras after 4 passes sat within 0.44 percent of the cameras' spread and 0.15 degrees (median) of those after 12. So a run also stops when a pass does not move the result at least a tenth less than the calmest pass before it. Replayed on eleven recorded runs, that stops every unsettled set after 4 to 8 passes and none that went on to settle. `--fixed` runs exactly `-k` passes.

The default run on a folder of 1707 photos (24 megapixels, hard disk), with `vfold`, `vsky` and `vppisp` found: `vfold` 11 min (7 of them decoding the photos), sky masks 58 s, 173 photos at 512x336 for 5 passes (stopped, not settled) 7.5 min with another program on the card, `vppisp` 80 s (colour disagreement 13.2 to 7.8 of 255), 22 min in all. 24 percent of the pixels were sky and are not in the cloud.

What does not make a pass faster, measured: more memory (keeping the tapped layers on the card: 1 percent), and a cheaper softmax (the attention kernel runs at the same speed with its exponentials removed altogether; it is bound by its two matrix products). What does: fewer tokens, and nothing else on the card.

Reading the photos: files are read one at a time (a hard disk asked for twelve at once only seeks) and decoded on every core. A JPEG much larger than the working size is decoded at a half, quarter or eighth by its own transform, never under twice the working size, so the pixels the model sees are still the resampler's. 213 photos of 24 megapixels from a hard disk: 17 s.

`vloopmap bench` times the heavy kernels on the card it runs on. Here: the bf16 matrix product does 17e12 multiply-adds a second, attention 10e12 (both of its products counted as one), the plain fp32 product the heads use 1.2e12.

## How close it is to Meta's code

`tools/ref_dump.py` runs Meta's code on a set of photos and saves every stage; `vloopmap parity <dump dir>` compares. Six photos at 512x336, relative RMS error against Meta's code in full fp32 (on the CPU), with Meta's own bf16 run on the same card beside it:

| | vloopmap | Meta, bf16 |
|---|---|---|
| encoder output | 1.48e-2 | 1.86e-2 |
| camera head output | 6.2e-4 | 9.4e-4 |
| depth | 8.6e-4 | 1.06e-3 |
| how far the result moved, passes 2 3 4 (fp32: 0.9426 0.3188 0.1569) | 0.9459 0.3313 0.1666 | 0.9433 0.3187 0.1652 |

All three stop after pass 4. `vloopmap` multiplies the same bf16 numbers on tensor cores as the reference does, but keeps the fp32 sum wherever the reference rounds a result that nothing needs rounded (what goes back into the fp32 stream, what a LayerNorm or the rotary embedding takes next). Fewer roundings is why it lands nearer the fp32 answer than the reference's own bf16 run. The heads are fp32, as in the reference.

The photo loader agrees with Pillow to 3 parts in 1000 (at most 3 of 255 on a pixel); the difference is the JPEG decoder's, not the resampler's.

`vloopmap check` runs every kernel against the same computation on the CPU. `vloopmap check 30` then repeats the two heavy ones for 30 seconds each and compares every result with the first: a driver can be right once and wrong a few seconds later (see [Other cards](#other-cards)), and only repeating finds that.

## Other cards

```
cargo build --release --features vulkan     an executable with both drivers (8.5 MB)
vloopmap C:\Photos\scene --backend vulkan   use Vulkan though CUDA is there
vloopmap check 30 --backend vulkan          worth doing once on a new card or driver
```

The Vulkan build carries the same seventeen kernels a second time, as compute shaders (WGSL, through wgpu), behind the same model code. `--backend auto`, the default, takes CUDA where it opens and Vulkan where it does not; `cuda`, `vulkan` and `vulkan-plain` name one. Everything else is the same program: the plan, the siblings, the exports.

- **Tensor cores from a shader.** Where the card and its driver offer 16x16 cooperative matrices, the two heavy kernels (the bf16 matrix product and attention) run on them, the way `dvlt-vk` does it. Elsewhere, and with `--backend vulkan-plain`, they are ordinary shader arithmetic.
- **The plan measures instead of assuming.** A Vulkan card may be anything from a laptop's graphics to this one, so the run times the two heavy kernels for about a second as it opens, and plans the working size and the number of photos `vfold` picks from that.
- **Memory** is read from the driver (`VK_EXT_memory_budget`), and from `nvidia-smi` on an NVIDIA card. Where neither answers, `--vram` has to say.

Measured on the RTX 4060 Ti (driver 617.14), the three ways on the same photos:

| | CUDA | Vulkan, tensor cores | Vulkan, plain |
|---|---|---|---|
| bf16 matrix product, multiply-adds a second | 14 to 16e12 | 10.5 to 14e12 | 1.75e12 |
| attention | 9 to 10e12 | 4.8 to 5.7e12 | 0.5 to 0.6e12 |
| one pass, 6 photos at 512x336 | 0.31 s | 0.50 s | 2.75 s |
| one pass, 11 photos at 512x384 | 0.81 s | 1.33 s | 8.3 s |
| one pass, 53 photos at 512x384 | 9.5 s | 15.8 s | the plan works at 384 instead |
| camera head output against Meta's fp32, 6 photos | 5.5e-4 | 5.8e-4 | 6.9e-4 |
| depth against Meta's fp32 | 5.6e-4 | 6.1e-4 | 7.0e-4 |

Cameras from the Vulkan run with tensor cores against the CUDA run's: 11 photos after 12 passes, 0.06 percent of the cameras' spread and 0.06 degrees (median); 53 photos after 4 passes, 0.03 percent and 0.02 degrees. The movement after each pass agrees to the third digit.

**A driver fault this build works around.** With a sum carried round a loop of tile operations, NVIDIA's Vulkan driver (617.14) computed correctly for a few seconds and then, for about 0.65 s, returned zeros for the sums held by the first 16 of a subgroup's 32 threads, in every tile of every launch; then correctly again. On the day it was found it came once per kernel, 3 to 12 s into its use, in every run. A day later the same unfixed kernels (dvlt-vk's) failed in only some runs, as late as 18 s in, and one run failed twice, so a clean short run proves little: a fix is judged against the unfixed kernel in the same executable, over many runs. It came whether or not anything else was using the card, and since each pass starts from the last one's result a single such window ruined a run (the movement jumps from 0.28 to 9.5). Neither the CUDA kernels nor the plain shaders do it. What ends it is measured, not understood. For the matrix product, a barrier in every round of its loop: 200 seconds of repeats without one wrong result, where every run before failed within twelve. The attention kernel passes its sums through shared memory in every round and never failed (200 seconds likewise). A barrier is no general cure: the same fault in dvlt-vk's 3x3 convolution survived barriers placed every way and ended only when its sums were kept in shared memory. The note is at the top of the tile kernels in [src/wgsl.rs](src/wgsl.rs), and `vloopmap check <seconds>` exists because a single check passed throughout.

Not tested: any card but this one, AMD's and Intel's drivers, Linux, and the DX12 and Metal paths wgpu falls back to (plain shaders only). A buffer larger than the driver binds at once is refused with a line saying so, which a set of several hundred photos may meet.

## Beside the rest of the family

`vloopmap` needs none of these and none of them needs it. They meet only through files and command lines.

- **vfold, vsky, vppisp** are run by `vloopmap` itself (see [What it does](#what-it-does)). A list `vfold` wrote is taken as it is. A video is not handed to `vfold`: `vloopmap` takes the frames itself, by how far the picture has moved ([Video](#video)), and `vfold` sees them only if there are still too many.
- **By hand**: `vsky --strip`, `vsky --cull` and `vppisp --recon` read `poses.json` and `scene.ply` and assume DVLT's geometry (a 14-pixel grid, one frame size for the whole set). On a `vloopmap` folder that is within 4 pixels of 512 when every photo is held the same way, and off by about a quarter of the frame (82 of 341 pixels, measured) when upright and wide photos are mixed. The default run hands `vppisp` cameras rewritten for its arithmetic ([src/near.rs](src/near.rs), `for_vppisp`), so let `vloopmap` drive them.
- **Trainers and viewers**: the COLMAP model, `transforms.json`, glb and las come from `vloopmap` itself (see [What it writes](#what-it-writes)). The files are named and laid out as `vdvlt` names them, so whatever reads a `vdvlt` output folder reads this one.
- **Not an engine of vdvlt.** `vdvlt` drives DVLT and does not know `vloopmap`; that is on purpose. The flags happen to be the ones vdvlt's `docs/BACKEND.md` lists (`-b -w -o -c -s -k` and a frame list), so the two tools are typed the same way.

## What it writes

Always:

| File | What |
|---|---|
| `scene.ply` | the point cloud, in the first photo's camera frame: binary, float x y z, uchar red green blue |
| `poses.json` | per photo: camera-to-world 4x4 and intrinsics 3x3 at the working size, OpenCV axes |
| `frames.txt` | the photos, in the order of `poses.json` |
| `run.txt` | what was run and how it went |
| `frames/`, `frames/frames.tsv` | from a video only: the frames taken, as jpg at the video's own size, and a table of them ([Video](#video)) |

And, unless `-f` says otherwise (`-f none`, or a list such as `-f colmap,glb`), with the scene turned so that up is up:

| `-f` | File | For |
|---|---|---|
| `ply` | `scene_upright.ply` | point-cloud tools |
| `glb` | `scene.glb`, `scene_upright.glb` (Y up) | looking at it, in a glTF viewer |
| `las` | `scene_upright.las` (LAS 1.2, Z up) | QGIS, CloudCompare, PDAL |
| `colmap` | `colmap/sparse/0/` (text model), `colmap/images/` | Gaussian-splat and NeRF trainers, COLMAP itself |
| `transforms` | `transforms.json` | Nerfstudio, instant-ngp, gsplat |
| any | `poses_upright.json` | the upright poses and the rotation that was applied |

- **Up** is found in two steps. From the cameras: the direction every photo's horizontal edge is at right angles to, with the photographer's up deciding its sign. A grid of photos looking straight down is recognised and uses the plane the cameras lie in; a capture with the camera rolled every which way falls back to fitting the ground. Then from the points ([src/level.rs](src/level.rs)): the largest flat surface within 25 degrees of that guess is taken for the ground and the scene is levelled on it, and where the walls agree on a heading the scene is turned about up until they face the axes. Cameras are only as level as they were held; the second step took 0.7, 1.3 and 1.5 degrees out of three sets. It is the idea behind Spirula Studio's auto-align, which is why its models stood straighter. `vloopmap up <output>` finds up again for a finished run and says how.
- **The COLMAP model** is at the photos' full size, one camera per photo with square pixels (OPENCV with k1 and k2 once the cameras are refined, which trainers undistort; PINHOLE with `--no-refine`), with about 300,000 of the points to start a trainer from. `colmap/images/` holds copies of the photos as `frame_00000.jpg` onwards. The model gives each photo its own two fields of view, which are noisier than a lens is. Where the photos carry an EXIF focal length, a camera's pixels per millimetre is taken as the median over its photos and each photo's focal length is that times its own EXIF value, so every zoom setting is kept and all photos are pooled. A tag the photo contradicts by more than a quarter is not believed (seven photos of one set said 1.35 mm where the rest said 4.5, through the same lens): that photo joins the setting it looks like. Photos without one share the median of those within 5 percent of it; a photo further out keeps its own.
- **A photo stored sideways** with an EXIF rotation tag is not re-encoded: its camera is rolled to match the stored pixels and the tag on the copy is reset, so tools that honour the tag and tools that ignore it see the same thing.
- Against `vdvlt`'s exporter on the same scene, the files agree to the sixth decimal (the precision of `poses.json`, which is all `vdvlt` has to go on).

## Conventions

- stdout: the output folder, one line, on success. Nothing else.
- stderr: everything else, prefixed `[vloopmap]`, plain ASCII.
- exit code: 0 on success, 1 on any failure.
- Every output file is written under a temporary name and renamed when complete.
- No output is ever written into a folder of photos unless you name it.
- Two crates, both for reading photos (`jpeg-decoder`, `png`). The CUDA driver is called directly; there is no cuBLAS, cuDNN or CUDA runtime to install. The Vulkan build adds `wgpu`, `pollster` and `ash`.

`vloopmap --init` writes a commented `vloopmap.cfg` beside the executable. What is typed wins over the file.

## Mixed sets

A set need not come from one camera held one way. What happens to each kind of difference:

| The photos differ in | What `vloopmap` does |
|---|---|
| size, same shape | nothing to do: every photo is brought to the working size |
| the way the camera was held (upright among wide ones) | the photo is worked whole, on the same grid turned a quarter. Same number of tokens, no pixel lost |
| shape (4:3 among 3:2, a 16:9 video frame) | the middle of the photo is used, cut to the shape most photos have; its camera is exact, with the principal point off the centre of the full photo. `--stretch` squeezes the whole photo in instead, which no pinhole camera describes |
| camera, lens, zoom | nothing to declare, and nothing assumed: see below |
| a circular fisheye among the lenses | see Fisheye, below |

The grid has the shape most photos have, whichever way they are held, and lies the way most of those are held. The run says how many photos were turned and how many were cut.

Meta's loader refuses a set that mixes shapes or ways of holding the camera, so there is no reference to compare a mixed set with. What is checked: `vloopmap parity` runs the reference's frames a second time by the path a turned photo takes, and gets the same numbers.

**No two photos are taken to share a lens until they show it.** The run reads each photo's EXIF for the camera's make and model, the lens where it is named, and the focal length, and prints what it found, a line a camera. Photos are one camera when they have one size and one name. Within a camera, the model's own estimate of each photo's field of view checks the tags: a camera has one number of pixels to the millimetre whatever the zoom, so a photo whose estimate is more than a quarter off what its tag makes it is not believed (a converter lens screwed on the front changes the view and not the tag). Believed photos of one focal length are one lens setting, with one focal length in pixels and, when the cameras are refined, one distortion and one principal point. A photo with no tag to believe joins the setting its estimate is within 5% of; the rest share their median when they agree to 5%, and otherwise stand alone. Two cameras of the same resolution are two lenses; so are two zoom settings of one camera.

## Video

A video is an input like a photo. It can be named alone, among photos, or in a list, and a folder that holds videos and no photos is its videos. In a folder that holds both, the photos are the input and the run says the videos were left alone: name a video to have it worked. `ffmpeg` and `ffprobe` do the decoding: the ones beside `vloopmap` or on `PATH` (or `FFMPEG` names the first), else, on Windows, a build that is [downloaded](#downloads) once. Nothing is linked in.

```
vloopmap walk.mp4                 ->  walk_out_loopmap beside the video
vloopmap walk.mp4 --frames 90     ->  about 90 frames of it
vloopmap walk.mp4 --move 0.15     ->  a frame each time the picture has moved 15 percent of the frame
vloopmap walk.mp4 --no-thin       ->  close passes and turns on the spot taken like the rest
vloopmap frames walk.mp4          ->  look at the video and say what each step would take; run nothing
```

**Frames are taken by how far the picture has moved, not by the clock.** Every frame is decoded once, small (640 px on the long side, grey), and two things are measured: how sharp it is (the variance of its Laplacian), and where the picture has got to since the first frame. For the second a grid of 6 by 4 blocks is followed from frame to frame, and the movement between two frames is the median over the blocks of how far each one's picture went. A person walking through moves only the blocks they cross, and a shaking hand cancels, since each block's path is added up as a vector. One frame is then taken each time the picture has moved a step, and of the frames within half a step either way of that, the sharpest. A camera that waits gives one frame for the wait; a quick turn gives several a second.

A frame rate is the wrong thing to set, because one step is a different rate from one second to the next. On a hand-held phone clip of 65 s, a step of a tenth of the frame took 206 frames: 1.4 a second where the camera was slow and 10 a second where it was quick. `vloopmap frames <video>` prints that for a video, step by step, and runs nothing.

**How many.** As many as keep a pass under a minute at 512 px (about 200 for a 16:9 video), less the photos given with it. The step that gives that many is found and held between 0.05 and 0.3 of the frame. A short clip so gives fewer frames, since frames closer together than that show the model nothing new; a long one gives more, which are then worked smaller or thinned by `vfold`, as a large folder is. `--frames N` is met whatever step it takes. `--move x` names the step and takes what that gives.

**Where the picture slides by as one piece.** The same blocks say a second thing: how far the parts of the picture move against each other, as a share of how far the whole of it moves. Near things passing far ones is what a camera's place is found from. On a walk past things at different distances that share is 0.2 to 0.7. Where a flat side fills the frame, or the camera turns where it stands, it is under 0.15, and for the same walking the picture then runs past several times as fast: taken by movement alone such a stretch gets most of the frames and shows the model least. So under a share of 0.25 the step is widened by the cube of the shortfall (half the share, eight times the step), up to one whole frame, where each frame still begins about where the one before ended. A clip is thinned against its own best tenth, so one that is flat from end to end, a field from the air, is taken as it was. Blocks too plain to follow (a bare wall) are left out of the share, and where too few are left, or the camera stands still, nothing is changed. `--no-thin` takes every stretch alike. `vloopmap frames <video>` prints the share by tenths of the clip, with the frames each tenth gives and what it would give untouched.

**A video in which nothing moves** (a tripod, a turntable) has no step to go by and is taken by the clock: the sharpest frame of each stretch, two a second at most. The model needs the camera to move, so little can be expected of such a clip.

**The frames** are written at the video's own size, upright, to `<output>/frames/` as `<video>_<frame>.jpg` (frames count from 0), with `frames.tsv` beside them: photo, video, frame, seconds, sharpness, how far the picture moved since the frame before, how far its parts moved against each other as a share of that, and how many times the step the frame stands from its neighbours. No frame is dropped for being blurred, so a trainer that wants only sharp ones can cut on that column. Each frame is cut by seeking, and is byte for byte the frame a decode from the start gives: checked on 1080p60 H.264, on 4K HEVC, and on a phone's variable-rate clip stored a quarter turn round.

**Several inputs** are one set, in the order given, when `-o` names the output: `vloopmap scene walk.mp4 more.txt -o out`. A video's frames stand where the video was named. Without `-o`, two paths are input and output as before, and a second folder that holds photos or videos is refused with a pointer to `-o`, not written into.

**What was measured, and what it settled.** Six clips from three cameras: 1080p at 30 and at 60 frames a second (H.264), 4K at 30 (HEVC) of 84 s, 163 s and 610 s, and a phone's upright variable-rate clip. Two of them have cameras from another tool's COLMAP model to mark against (244 of 4896 frames of a walk round a parked van; 852 of 8670 frames of a hand-held clip round a table of gear). The trials are in the executable, `vloopmap trial` ([src/trial.rs](src/trial.rs)). A run of the same frames in the same order gives the same cameras; in another order it does not. One set of 40 frames of the van listed eleven ways (another frame first, or the rest turned about) gave medians from 0.46 to 0.90 percent and nine-tenths marks from 1.4 to 2.3; one of 60 of the table listed five ways, 0.44 to 0.60 and 1.8 to 2.1. The frame listed first decides whether the loop settles (it did in eight of the eleven), and a loop that settled gave cameras no better than one that did not. So nothing is done about which frame comes first, and differences under about half a percent below mean nothing.

*How to tell a sharp frame.* Of every stretch of the clip, one frame is picked by a rule, and its sharpness at the clip's full size is set against the best frame's in that stretch (the mean over the 60p clip):

| The frame picked | of 0.25 s | of 0.5 s | of 1 s |
|---|---|---|---|
| sharpest when measured at 320 px | 0.94 | 0.93 | 0.93 |
| sharpest when measured at 640 px | 0.97 | 0.97 | 0.97 |
| sharpest when measured at 960 px | 0.98 | 0.97 | 0.98 |
| the one where the picture moves least | 0.76 | 0.72 | 0.65 |
| the middle one | 0.70 | 0.64 | 0.59 |

So 640 px is enough, and how still the camera is says little about how sharp the frame is: sharpness is measured, not inferred from movement.

*What blur costs.* On the van clip, with 16 of the reference's frames in every run to mark by: 44 frames taken as the sharpest within reach of each step put those cameras 0.46 percent off (of the spread of the reference's cameras) with 0.28 px left after refining; the least sharp within the same reach, 0.82 percent and 0.80 px. Blur costs accuracy and does not break the run. That is why no frame is dropped for it: the tool that made the reference drops blurred frames, and its model has holes of a second and more exactly where the camera moved fastest.

*Movement or the clock.* Both rules were made to choose among the reference's own frames, so that every camera could be marked exactly. Centre off in percent of the spread, heading off in degrees, median and nine-tenths mark:

| Clip | Frames taken | Rule | Centre | Heading |
|---|---|---|---|---|
| van | 24 | clock | 0.32, 2.15 | 0.35, 0.97 |
| van | 24 | movement (a step of 0.67) | 0.92, 2.83 | 0.54, 1.11 |
| van | 24 | movement for 48, `vfold` keeps 24 | 0.89, 1.69 | 0.48, 0.67 |
| van | 39 | clock | 0.36, 1.08 | 0.27, 0.76 |
| van | 40 | movement (0.40) | 0.46, 1.77 | 0.36, 1.03 |
| table | 48 | clock | 0.45, 2.46 | 0.49, 1.89 |
| table | 60 | movement | 0.44, 1.90 | 0.61, 2.24 |
| table | 60 | movement for 120, `vfold` keeps 60 | 0.43, 1.40 | 0.53, 0.90 |
| table | 71 | clock | 0.47, 2.83 | 0.55, 1.27 |
| table | 100 | movement | 0.36, 1.30 | 0.47, 0.85 |

Where the camera moves slowly, which is all a reference without the blurred frames can test, the two are level. They differ where it cannot: `vloopmap frames` on three of the clips says that the frames of a step of 0.2 are never over 0.30 of the frame apart where the picture has depth in it, while as many at a fixed rate would be up to 0.60, 0.89 and 1.97 apart. At 1.97 two neighbours share no picture. That bound, and a count that follows the length of the walk and not of the recording, are what movement is the default for.

Left out of the table: two of the reference's cameras on the van, which it has on the far side (the two sides carry the same lettering; the frames and this tool's cameras both show a smooth slide along one side), and three stretches of the table clip, about a fifth of its cameras, where runs and reference are 14 to 260 percent apart whatever the rule: a close pass straight down over the gear with the camera rolling, a sweep under the table, and the last seconds. Which of the two is right there was not settled. A lone camera on the van that is 20 percent off in four of the five runs is left in. No rule for taking frames mends a stretch the model cannot tie to the rest.

*The bounds.* The step that gives about 200 frames came out at 0.1 to 0.3 of the frame on the five clips under three minutes and about 0.45 on the ten-minute one, while the rate it stands for varied about tenfold inside every clip (0.6 to 6 frames a second in one, 1.4 to 10 in another). At a step of 0.05 the quick stretches of four of the six already take every frame recorded, so nothing smaller can be kept: that is the least. With the most at 0.3, no two neighbours are over 0.45 apart, or a whole frame where the picture slides by as one piece; cameras were within half a percent at 0.4 and within one percent at 0.67, and nothing wider was tried.

**vfold and video.** `vfold` chooses by what the photos show and knows nothing of their order; a video's order is most of what there is to know, and following the picture costs one small decode and no model. So `vloopmap` thins a video in time itself, and `vfold` comes after, where it already did: when the frames (with any photos and other inputs) are more than a quick pass holds, or when `--fold N` asks. `vloopmap walk.mp4 --frames 400 --fold 200` is the recipe of the table's third and eighth rows, twice the frames by movement and `vfold` keeping half. It costs little (12 s for 120 frames) and in those two rows it had the smallest nine-tenths marks, so it was tried again as 16 pairs against movement alone, at 24 to 40 frames of the van and 48 to 80 of the table (`vloopmap trial pairs`). Its nine-tenths centre mark was the lower one in 9 of the 16 and 0.93 of movement's at the geometric mean; its median was lower in 11 and its residual after refining higher in 9. Pairs of one count share all their frames but one or two, so the six counts are the six that stand on their own, and those split three and three. That is no difference this many runs can show, and the two rows were chance: it stays an option and is not what a video gets by default.

**Photos and a video of one subject.** Tried on one set: 23 photos of a parked van, 13 of them from the driver's seat, and an 83 s clip that walks once round it and then goes over it close up (wheels, panels, the number plate). The order does not matter: photos then clip, and clip then photos, gave cameras 0.6 percent of their spread apart at the median and 1.6 at nine tenths. The photos from the driver's seat came out inside the walk and the ones from outside on it.

*Close passes.* Close up, the picture moves four times as fast as on the walk for the same walking. Taken by movement alone, the 38 s of close passes had three quarters of the frames and the 46 s of the walk 49 of 194. The loop then stopped at 1.5 after four passes, where the walk cut out by hand and given alone settled at 0.17 in six, and the walk and the photos stood 1.7 percent from that run's at the median and 3.5 at nine tenths. It is the share of close frames that does this, not their being there. The walk with 30 close frames among 201, a whole frame apart, settled at 0.17 and stood 0.4 and 2.1 percent from the walk alone, which is what another order of the same frames does; with 60 it stood 0.6 and 3.5 from it; with 123 the loop never settled. And the close frames stood where they stood in every mix: over five pairs of runs, 0.4 to 0.9 percent apart at the median and 1.2 to 3.9 at nine tenths.

What tells a close pass from the walk was looked for in what the one small decode measures. Not how fast the picture moves: the walk reaches 0.84 of the frame a second and the close passes begin at 0.77. Not how plain the frames are: the 60 close frames with most detail did no better than 60 taken evenly. Not going back over the same picture: the close passes run straighter than the walk. Not the picture growing: that adds up without end on any walk forward. It is that the picture slides by as one piece: its parts moved against each other by 0.19 to 0.48 of the whole movement on the walk and by 0.08 to 0.17 close up, and per second about as far in both. With the step widened by that, the whole clip gives the walk 108 of 178 frames and the close passes 70, the loop settles (0.19 in eight passes), and the walk and the photos stand 0.7 percent from the hand-cut run at the median and 2.2 at nine tenths with none lost (both runs of the whole clip were worked at 448 px, the card being short of memory). The clip no longer has to be cut. A bundle adjustment of the same clip placed 325 of 326 frames of the walk and 7 of 22 of the close passes, so the close cameras had nothing to be checked against but each other. A later adjustment of the whole clip placed 84 frames of the close passes. Of the 23 that a run of the whole clip at default settings shares with it, 21 stand 0.3 to 3.2 percent from its cameras, 1.6 at the median, and the other two are in the eight seconds between the walk and the first close pass. That adjustment is no judge of the walk at one corner of the van: for a second it holds the camera still, then puts it on the far side, and two seconds later it is back where the run has it. Away from that corner the walk stands 1.2 percent from it at the median and 2.1 at nine tenths.

*On other clips.* Flatness alone widens the step, wherever the flat stretch is and however fast it runs, so the rule also acts on clips with no close pass in them. On the two with reference cameras, 100 frames taken with it and 100 without were each run in several orders (four for the van, three for the table), with 16 and 24 of the reference's own frames among them to score. On the other walk round the van two fifths of the clip slides along its flat side: the cameras were 0.65 percent of their spread out on average with the rule and 1.10 without (medians 0.31 to 0.47 and 0.46 to 0.74), and the two that are worst without it, 2 to 9 percent out near the end of the clip, were under 2 in every order, though the frames next to them were much the same in both. A frame moved from a flat stretch to a deep one tightens the whole chain. On the table, where a tenth of the clip is flat, there was less to move and it cost a little: 0.69 on average against 0.58, and 1.4 to 1.9 at nine tenths against 0.95 to 1.4. Taking flat stretches by the clock instead, so that one which runs no faster than the rest is left alone, did less of both: 0.93 on the van and 0.76 on the table, and on the clip with the close passes a walk of 90 frames in 178 whose loop did not settle, with cameras 0.7 and 2.0 percent from the hand-cut run all the same. (One frame can undo a camera in such a trial: a frame the rule took a quarter of a second after the last scored one, almost the same picture, put that camera 2 to 29 percent out in every run that had it. The figures here are of runs without it; `skip:A-B` leaves a frame out.)

**Time.** Looking at every frame: 23 s for the 145 s of 1080p at 60 frames a second, 9 s for 115 s of 1080p at 30, 39 s for 84 s of 4K HEVC (decoded on the card through Direct3D 11 on Windows, in software where that fails). The ten minutes of 4K took 395 s with the card busy with other work. Writing the frames takes about 0.15 s each: 20 s for 140 frames of 1080p.

**Not done for video.** A 360 camera's .insv is refused with a pointer to exporting an equirectangular mp4; a video twice as wide as it is high is taken for panoramas like a photo of that shape, and none has been tried. A zoom that changes inside a clip, HDR (10-bit) video and anything over 4K have not been tried. Frames have no EXIF, so the lens is the model's own estimate. A camera that rolls right over or dives under a table is taken frame by frame like any other, and may come out wrong as above.

## Fisheye

A circular fisheye (a disc of light in a black frame: the TG-7 with the FCON-T02, a phone clip-on, one lens of a 360 camera) is found by its frame: the corners are black in every photo and the edge of the light is a circle, which may be wider than the frame and cut off by its sides. The model was trained on ordinary lenses and reads such a photo as a view some 100 degrees wide, and what it builds from that is bent. Three things are done about it, none of which needs the lens to be named.

1. **The model is shown ordinary views.** Each photo is drawn again as the view its middle holds, 110 degrees wide at the photo's own detail, into `<output>/flat`, and the model works on those. To draw them the lens is taken to spread angle evenly across the disc and to see 180 degrees across it (`--fisheye <degrees>` says otherwise; `--no-fisheye` works the photos as they are).
2. **The real lens is fitted, on the whole disc.** When the cameras are refined, a corner of one flat view is looked for in the others, and where another photo's flat view has left it out, in that photo as it was taken, out to the edge of its disc. Every match is taken to the pixel of the fisheye photo it lies on, and the bundle adjustment fits a fisheye lens there: pixels a radian, the lens's middle, and two terms for how far it is from spreading angle evenly. The guess of step 1 only has to be near enough for the model to see straight: the FCON-T02 came out at 895 px a radian, 164 degrees across its disc, where Spirula Studio's own calibration of those photos says 899 to 903; one lens of a 360 camera, taken as 180 degrees, came out at 214.
3. **Two datasets are written.** `colmap/` holds the flat views with an ordinary camera each, which any trainer reads, and has lost what the lens saw beyond 55 degrees off its axis. `colmap_fisheye/` holds the photos as they were taken with the fitted lens as COLMAP's OPENCV_FISHEYE, at the same poses and with the same points: nothing redrawn, nothing lost, for a trainer that cuts its own views from a fisheye (Spirula Studio does; vperf-gs reads it and keeps the middle).

Measured on 58 FCON-T02 photos of a table, against Spirula Studio's cameras of the same photos: as they are, camera centres 32% of the rig's spread out and headings 5.0 degrees; flattened, 2.6% and 1.1 degrees (3.0% before the matches beyond the flat views, a sixth of all sightings, were used). Splitting each photo into five tilted views before the model sees them gave 4.4% for 2.6 times the run: the model takes the five for five cameras and puts them 11% apart, and five times the views halve the working size. A splat trained from each, seen from the same three places, is in [tools/fisheye_methods.jpg](tools/fisheye_methods.jpg). The row to look at is the fourth: the flat view and four side views cut from the fisheye photos with the fitted lens, at the solved poses, hold together as one scene. With the lens's middle taken to be the disc's middle instead they did not.

335 frames of one lens of a 360 camera (832x832, the disc wider than the frame), a walk round a building: 7 minutes, 4 and a half of them the refinement; matches 0.29 px out at the end and the path one smooth loop. There is nothing to score it against.

**What this does not do.** Past 90 degrees off its axis a ray is not used: the lens model stops there, so a lens wider than a hemisphere is fitted on the hemisphere. A set that mixes a fisheye with other lenses is worked as ordinary photos. The lens's middle comes out 11 and 19 px from Spirula's on the FCON-T02 with or without the edge of the disc, and the headings differ by the degree that goes with it: one of the two is trading the lens's middle for a turn of the camera, and which is not known.

## Panoramas

A photo twice as wide as it is high is taken as a panorama of the whole sphere: what a 360 camera's own software writes (an Insta360 X4's are 11904x5952). No ordinary view holds a sphere, so each is drawn as the six faces of a cube about the camera (front, right, back, left, up, down; 90 degrees wide, a quarter of the panorama's width on a side) into `<output>/faces`, and the model works on those. `--no-pano` works such photos as they are.

The six faces of a panorama are one camera, and the model is not told: it places each on its own. The refinement puts them back together. A panorama's camera starts where its faces agree it is, and from there on the bundle adjustment moves the camera, six faces with it: one pose a panorama. The faces' lens is the one they were drawn with and none of it is fitted. Matches between two faces of one panorama are not looked for; they share a centre and say nothing about where it is.

What is written is the faces: `colmap/` and the other files list six ordinary cameras a panorama, at one place and at quarter turns to each other. Nothing is drawn twice and nothing is left out, so a trainer needs nothing special.

Measured: three panoramas of a hall, 18 faces, 68 s. Matches 2.6 px out before the refinement and 0.7 after; the six centres of each panorama are one point and its faces stand at 90.000 degrees; the cloud seen from above is a room with straight walls and its round table drawn once. Three is all there was: no larger set and no reference cameras yet.

**What this does not do.** Whoever holds the camera is in every panorama, in a different place each time, and is left in unless `--people` is given; how well that finds someone seen from straight above, cut by the edges of the faces, has not been measured. The margin around them is a percentage of a face, a quarter of the panorama's width, and does not carry over from one face to the next. A 360 camera's video (.insv) and its unstitched pair of fisheyes are not read: stitch them first, or give the frames of one lens as a fisheye set. vfold picks among panoramas, not faces, so a large set is six times as many views as it counts.

## Which points are kept

LoopMap gives a depth for every pixel and no confidence. `-c` (default 0.03) leaves out that fraction of the pixels, scene-wide, that `vloopmap` trusts least; `-c 0` keeps every pixel. Trust is measured by `doubt()` in [src/keep.rs](src/keep.rs): at present the largest jump in depth to a neighbouring pixel, relative to the nearer of the two, which picks out the stray points strung between an object's edge and what is behind it. The measure and the default are provisional.

## Limits worth knowing

- **The usual build is NVIDIA only**, Ampere or newer (RTX 30 series, A-series and later): the CUDA kernels use the bf16 tensor-core instruction. Other cards need the Vulkan build ([Other cards](#other-cards)), which has itself only been run on one NVIDIA card.
- **Tested on Windows 10 with one card**, an RTX 4060 Ti. The code for Linux is there (the driver library name, free RAM) and has never been run.
- **The largest set run is 239 photos** in one piece; 1707 by way of `vfold`. Sets of 479 and 882 photos have been planned, not run whole.
- **Photos of another shape lose their edges.** See [Mixed sets](#mixed-sets).
- **Video has been run on six clips from three cameras**, two of them against another tool's cameras. On one of those, about a fifth of the cameras (a close pass straight down, a sweep under a table) came out 14 to 260 percent from the reference's whatever frames were taken. See [Video](#video).
- **`-c` is not DVLT's `-c`.** There it is a confidence threshold. Here it is the fraction of points left out, so `-c 0.3` drops 30 percent.
- **EXIF rotation is read from JPEG only**, not PNG. CMYK JPEGs are converted but that path has not been tested on a real file.
- **Intrinsics** are the model's field of view, one per photo, with the principal point at the image centre. `poses.json` has them at the working size; the COLMAP model and `transforms.json` have them at each photo's full size.
- **A photo stored mirrored** (EXIF orientation 2, 4, 5 or 7) is reconstructed, but no camera pose can describe it: the COLMAP model and `transforms.json` are not written, the run says which photo, and exits 1 with everything else in place.
- **The exports are large.** With every format, a run writes about 100 bytes a point (two ply, two glb, one las), plus the copies of the photos: 109 MB for six photos, about 2 GB for a hundred. `-f` picks.
- **Scale is the model's**, not metres.
- **What refining buys, measured.** Against Spirula Studio's bundle-adjusted cameras of the same photos, in pixels of the full photo (median over photos, and the worst photo): 15 phone photos of a room, 14.5 and 174 as the model gave them, about 5 and 13 refined, in 3 s; 159 compact-camera photos, 16.5 at the median before and 9.4 after, in about 32 s (one photo of that set stays far out, and how far is not a stable figure: the scorer gave 194 and 1850 for the same poses). Trained with vperf-gs (balanced, 3,000 steps, every fifth view held out) the room scored 17.27 dB on the held-out views unrefined, 19.90 refined, and 19.21 from Spirula's own dataset, whose held-out views are not the same ones. Working size (384 to 1024) and the number of passes (4 to 32) made no difference to the poses. `tools/pose_score.py` measures the poses.
- **A set of 467 photos of one room came out wrong whole**: 80 px from Spirula's cameras at 256, 115 at 384, and 82 for 173 of them picked by `vfold` at 512. It fits the card (5.1 GiB at 384, 18 minutes); why the poses are that far out is not known.
- **The refinement's solver is dense**: 3 s for 15 photos, 32 s for 159, 3 to 4 minutes for 467.
- **The points do not know about the lens.** They are made from the depth maps through a pinhole at the refined pose; the distortion found is in the COLMAP model and `transforms.json` only.
- When another program takes the card mid-run, passes get several times slower (seen: 9.8 s to 26 s). The plan cannot know.

## Not done

- No xyz, pcd or npz export. `vdvlt --post <output folder> -f xyz,pcd,npz` writes them from a finished run.
- Sky removal, people removal and colour correction are not built in: they are `vsky`, `vmask` (with `--people`) and `vppisp`, run as programs of their own. Without `vsky` the sky becomes points.
- The masks are not handed on in the COLMAP folder or `transforms.json`.
- The heads run on a plain fp32 matrix product, 14 times slower per multiply-add than the bf16 one. They are a tenth to a quarter of a run. A tensor-core version would need its own accuracy check.
- Nothing is offloaded to RAM beyond that. A set whose stream does not fit the card at 256 px is refused, not paged.
- No stitching of several runs into one scene.
- No 360 video, no lens past a hemisphere: see Fisheye and Panoramas.

## Status

Early. The model itself is checked stage by stage against Meta's code and the checks are in the executable (`check`, `parity`), on CUDA and on Vulkan. The tool around it has been run on a dozen sets of 10 to 239 photos (phone, compact, full-frame, drone; mixed orientations and zooms) and on six videos, on one machine.

## Build

```
build.bat            kernels (needs the CUDA toolkit and MSVC), then cargo build --release
build.bat kernels    kernels only
cargo test --release
cargo build --release --features vulkan     the build with the Vulkan backend as well
```

`kernels/loopmap.fatbin` is embedded in the executable. The CUDA toolkit is needed to build it, not to run it. `.cargo/config.toml` links the C runtime in, so the executable starts on a Windows without the Visual C++ redistributable; a `RUSTFLAGS` environment variable replaces that setting.

## Licence

`vloopmap` re-implements LoopMap's model code and reads LoopMap's weights, so it is a derivative of both and is made available only under the [FAIR Noncommercial Research License](LICENSE), the licence LoopMap carries: noncommercial research use, for the program and for what it produces, and redistribution only under the same licence with a copy of it. The converted weights in the releases are Meta's weights in another layout and come under that licence too. This is not the Apache licence most of the family uses. `vmask` and the network it runs are AGPL-3.0: `vloopmap` starts it as a program of its own and carries nothing of it. So it does with ffmpeg, which is GPLv3. [NOTICE](NOTICE) says what came from where.

LoopMap: Linfei Pan and others, "Structure-from-Motion by Looping a Feedforward Transformer", 2026. If you publish work that used `vloopmap`, cite LoopMap.
