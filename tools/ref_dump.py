# Runs Meta's reference LoopMap on a few photos and writes what each stage
# produced as .npy files, for `vloopmap parity <out>`.
#
#   python tools/ref_dump.py <loopmap repo> <model.safetensors> <photo dir> <out dir> [passes] [cuda|cpu]
#
# passes 0 (default) = stop where the model's own rule stops. On cuda the two
# transformers run in bf16, as released; on cpu everything is fp32, which is
# the yardstick for how much of a difference is rounding.
import sys, time, glob, os
import numpy as np, torch
repo, ckpt, photos, out = sys.argv[1:5]
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 0
dev = sys.argv[6] if len(sys.argv) > 6 else 'cuda'
def sync():
    if dev == 'cuda':
        torch.cuda.synchronize()
sys.path.insert(0, repo)
from loopmap import LoopMap, load_images
from loopmap.models.adaptive_stopping import AdaptiveStoppingConfig, latent_stopping_signal
from loopmap.inference import decode_cameras_and_points
os.makedirs(out, exist_ok=True)
def save(name, t):
    np.save(os.path.join(out, name + '.npy'), t.detach().float().cpu().numpy())
paths = sorted(glob.glob(os.path.join(photos, '*')))
images = load_images(paths)
print('images', tuple(images.shape))
t0 = time.time()
model = LoopMap.from_checkpoint(ckpt, device=dev)
print('load s', round(time.time() - t0, 2), flush=True)
save('images', images)
open(os.path.join(out, 'frames.txt'), 'w').write(''.join(os.path.abspath(p) + '\n' for p in paths))
with torch.inference_mode():
    im = images.to(dev).unsqueeze(0)
    sync(); t0 = time.time()
    replay = model.initialize_latent_state(im)
    sync(); print('encode s', round(time.time() - t0, 3))
    save('x0', replay.original_tokens[0])
    latent = None; prev = None
    cfg = AdaptiveStoppingConfig()
    maxs = steps if steps else cfg.max_steps
    for step in range(1, maxs + 1):
        sync(); t0 = time.time()
        outputs, pts, latent = model.refine_latent_once(im, replay, latent)
        sync(); dt = time.time() - t0
        sig = None
        if prev is not None:
            sig = float(latent_stopping_signal(prev, latent, pts)[0])
        prev = latent
        print('pass', step, 'dtype', latent.dtype, 's', round(dt, 3), 'signal', sig, flush=True)
        save(f'latent_{step}', latent[0])
        stop = (not steps and sig is not None and sig < cfg.cutoff) or step == maxs
        if stop:
            for i in model.aggregator.cached_layer_indices:
                save(f'tap_{i}', outputs[i][0])
            sync(); t0 = time.time()
            pose, depth = model.decode_refinement(im, outputs, pts)
            sync(); print('decode s', round(time.time() - t0, 3))
            c2w, K, points = decode_cameras_and_points(pose, depth)
            save('pose_enc', pose[0]); save('depth', depth[0]); save('c2w', c2w[0]); save('K', K[0]); save('points', points[0])
            print('stop step', step)
            print('pose_enc\n', pose[0].cpu().numpy())
            break
if dev == 'cuda':
    print('peak GiB', round(torch.cuda.max_memory_allocated() / 2**30, 2))
