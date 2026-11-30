# Zaytracer

A raytracer implementation in Zig, following the "Ray Tracing in One Weekend" book series by Peter Shirley.

## About

This project implements a complete raytracer from scratch, building up features chapter by chapter:
- PPM image output
- Vector mathematics (Vec3)
- Ray-sphere intersection
- Surface normals and materials (Lambertian, metal, dielectric, emissive)
- Antialiasing with multisampling
- Positionable camera with depth of field
- Triangle meshes loaded from OBJ, accelerated with a BVH
- Area lights sampled directly, and caustics from a photon map
- Several scenes, selected at run time

## Development Environment

### Using Nix Flakes (Recommended)

If you have Nix with flakes enabled:

```bash
nix develop
```

This will provide a shell with Zig and ZLS (Zig Language Server) available.

### Manual Installation

Alternatively, install Zig 0.16.0 from [ziglang.org](https://ziglang.org/download/).

## Building

```bash
zig build
```

## Running

```bash
zig build run
```

This will generate an `image.ppm` file in the current directory.

## Scenes

The scene is chosen at run time, so switching between them costs no rebuild:

```bash
zig build run -- --scene=cornell-box
./zig-out/bin/zaytracer --list-scenes
make preview SCENE=cornell-box
```

| Scene | Needs | Description |
| --- | --- | --- |
| `cover` (default) | committed models | The book's cover: random spheres, a diamond teapot and a cube, under a sky |
| `cornell-box` | nothing | The closed Cornell box, lit only by a panel set into its ceiling, with a glass and a metal sphere |
| `glass-dragon` | `make models` | The XYZ RGB Asian Dragon in glass, 249,882 triangles, lit by a panel against a dark sky |
| `glass-bunny` | `make models` | The Stanford bunny in glass, 69,451 triangles: the same studio, quick enough to iterate on |
| `spot` | `make models` | Spot the cow under a daylit sky, with a glass sphere for company |

Without `--scene` the cover scene is rendered, which is also what CI renders,
so the default must never depend on a fetched model.

`glass-dragon` and `glass-bunny` are the same studio — one model on a floor
under a panel, against a near-black sky — pointed at different models. The
camera and the lamp are placed from the model's own fitted bounds, so aiming it
at something else needs no new constants. Reach for the bunny when changing
anything about caustics: it builds its BVH in 0.76s against the dragon's 3.6s
and still throws a proper caustic.

Two things a scene decides for itself, beyond geometry:

- **Its background.** `cornell-box` is only closed because its background is
  black; with the sky gradient, daylight would pour in through the open wall
  the camera looks through.
- **Its photon budget.** How much of the emitted light comes back as stored
  caustic photons varies by nearly a factor of five, so one global budget does
  not fit: about 41% for the closed Cornell box, 32% for the bunny and for
  Spot's single glass sphere, and roughly 7% for the open cover scene. Setting
  it too low is not silent — emission stops early and the renderer says the
  caustics are missing the light it never emitted.

## Models

`models/` holds two small models outright: `test_cube.obj` and `teapot.obj`.
Anything larger is fetched rather than committed:

```bash
make models          # fetch what is missing, verifying each sha256
make models-bunny    # fetch and verify only the small glass-bunny model
make models-verify   # re-check what is already there
```

For local or CI-style glass-bunny smoke coverage, use:

```bash
make glass-bunny-smoke
```

That command uses ReleaseFast, `-Dmultithreading=false`, a 320x180 image, and
16 samples per pixel. It writes `glass-bunny-smoke.ppm`/`.png`, prints a 4x3
grid of mean/noise metrics through `tools/ppm_inspect.py`, and probes a
representative center pixel to verify that none of its pure roulette terminations
returned black.

`models/manifest.tsv` lists a filename, a URL and the sha256 of the file's
bytes. Downloads land in a `.part` file and are only moved into place once the
checksum matches, so a failed or corrupted fetch never leaves behind something
that looks like a model. Sources are pinned to a commit, not a branch.

| Model | Triangles | Used by |
| --- | --- | --- |
| `test_cube.obj`, `teapot.obj` | 12, 6,320 | `cover` (committed) |
| `xyzrgb_dragon.obj` | 249,882 | `glass-dragon` |
| `stanford-bunny.obj` | 69,451 | `glass-bunny` |
| `spot.obj` | 5,856 | `spot` |

A test checks that every model a scene asks for is listed in the manifest, so a
scene pointing at something nobody can fetch fails the build rather than the
render. The manifest is embedded at compile time for this, which is why
`build.zig` hands it to the test module.

The OBJ loader takes positions, normals and faces, in any of the `v`, `v/vt`,
`v//vn` and `v/vt/vn` forms, with indices counted from 1 or counted back from
the end. Polygons are fanned into triangles. It ignores `vt`, `mtllib`,
`usemtl`, `o`, `g` and `s`, so a model with per-face materials loads as a single
one, and it does not read PLY.

Note that this sha256 is of the file itself, which is **not** the SHA the
GitHub API reports for a blob — that one is `sha1("blob <len>\0" + content)`.
Comparing against the wrong one fails every time.

Fetched models are gitignored. The Stanford-derived ones (the dragon and the
bunny) are for research and non-commercial use with attribution to the
[Stanford Computer Graphics Laboratory](https://graphics.stanford.edu/data/3Dscanrep/),
which is a good reason to link to them rather than redistribute them. They are
served from
[alecjacobson/common-3d-test-models](https://github.com/alecjacobson/common-3d-test-models),
which carries the classic test models already converted to OBJ.

## Build Options

Image size, sample count, multithreading and the `std.Io` backend are
compile-time and passed with `-D`. The scene is not: it is an argument, so
`--scene` needs no rebuild.

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `-Dwidth` | integer | `1200` | Image width in pixels |
| `-Dsamples` | integer | `100` | Samples per pixel (antialiasing) |
| `-Dmultithreading` | `true`/`false` | `true` | Tile-based multithreaded rendering |
| `-Dio` | `threaded`, `single_threaded`, `evented` | `threaded` | `std.Io` backend for file I/O and locking (not render parallelism) |

```bash
# Fast preview
zig build run -Doptimize=ReleaseFast -Dwidth=400 -Dsamples=10

# Single-threaded, deterministic output
zig build run -Doptimize=ReleaseFast -Dmultithreading=false

# Select the Io implementation
zig build run -Dio=single_threaded

# A different scene, at preview quality
zig build run -Doptimize=ReleaseFast -Dwidth=400 -Dsamples=10 -- --scene=glass-dragon

# Experimental 4-lane BVH ray-packet primary rays
zig build run -Doptimize=ReleaseFast -Dwidth=400 -Dsamples=10 -Dmultithreading=false -- \
  --scene=glass-bunny --ray-packets
```

### Experimental ray packets

`--ray-packets` opts fixed ordinary renders into a 4-lane primary-ray BVH path.
Four neighboring pixel rays share vectorized AABB slab tests; their active mask
keeps each lane's nearest hit and stops inactive lanes. Subsequent bounces remain
on the existing scalar path, and adaptive or diagnostic renders continue to use
scalar rendering.

```bash
zig build run -Doptimize=ReleaseFast -Dwidth=400 -Dsamples=10 \
  -Dmultithreading=false -- --scene=glass-bunny --ray-packets
```

Use the packet mode for benchmark comparisons, not as the only rendering path.
It is intended to make inactive-lane handling and packet/BVH equivalence visible
before expanding packets to scatter, photon, or full-path stages.

### Adaptive per-pixel sampling

Fixed `-Dsamples=N` rendering is the default and is unchanged unless adaptive
mode is explicitly enabled:

```bash
zig build run -Doptimize=ReleaseFast -Dwidth=400 -Dsamples=20 -- \
  --adaptive --adaptive-min=4 --adaptive-max=20 --adaptive-threshold=0.05
```

| CLI option | Default | Description |
| --- | --- | --- |
| `--adaptive` | off | Enables variance-aware per-pixel sampling; it must be present explicitly |
| `--adaptive-min=<n>` | `min(4, -Dsamples)` | Samples every pixel at least this many times; bounded by `-Dsamples` |
| `--adaptive-max=<n>` | `-Dsamples` | Hard upper bound for adaptive samples in each pixel; bounded by `-Dsamples` |
| `--adaptive-threshold=<x>` | `0.05` | Converges when relative luminance standard deviation is at or below this value |

Both adaptive bounds must be at or below the fixed `-Dsamples` budget. The CLI
rejects `--adaptive-min` or `--adaptive-max` above that budget; it also rejects
an inverted range, zero minimum, negative threshold, and NaN or infinite
threshold values. The threshold must be finite and non-negative.

The renderer starts with `--adaptive-min`, measures the luminance distribution,
and stops when the pixel converges or reaches `--adaptive-max`. Black pixels
and pixels whose samples have exactly equal brightness therefore converge at
the minimum; unusually bright pixels are judged by relative sample deviation,
not by absolute brightness. The threshold is a quality/speed tradeoff: values
near zero spend more samples to resolve noise, while larger values converge
earlier and can leave speckle.

### Reproducibility and seeds

The photon pass uses seed `12345`. Single-threaded camera rendering starts with
seed `42`, so `-Dmultithreading=false` is reproducible for the same executable,
options, scene and model files. Multithreaded camera rendering gives each
worker a separate seed (`42 + thread_id * 12345`) and feeds it tiles from a
shared queue. The output is therefore deterministic only when the same number
of workers claims tiles in the same order; scheduling differences, CPU-count
changes and worker timing can change which seed sees a pixel or sample
sequence. The adaptive loop may also stop at different sample counts for a
scheduling-induced sequence, so use `-Dmultithreading=false` for exact comparisons.
There is currently no user-facing RNG seed override.

### Adaptive render comparison

For a practical small comparison on the existing scenes, render the Cornell box
fixed and adaptive at preview size:

```bash
zig build run -Doptimize=ReleaseFast -Dwidth=400 -Dsamples=20 -Dmultithreading=false -- --scene=cornell-box
cp image.ppm /tmp/cornell-fixed.ppm
zig build run -Doptimize=ReleaseFast -Dwidth=400 -Dsamples=20 -Dmultithreading=false -- \
  --scene=cornell-box --adaptive --adaptive-min=4 --adaptive-max=20 --adaptive-threshold=0.05
cp image.ppm /tmp/cornell-adaptive.ppm
```

A 400×400 Cornell-box preview with `-Dsamples=20` and
`-Dmultithreading=false` gave fixed/adaptive mean RGB values of 104.905 and
104.798, with mean absolute channel difference 7.647 over 480,000 channels.
The adaptive and fixed PPM files were not byte-identical, as expected; at this
low threshold/noise level the Cornell-box comparison spent about the same wall
time (roughly 90 seconds for each pass), so this scene demonstrates quality
tradeoff rather than a guaranteed speedup.

Adaptive rendering spends less work on uniform and zero-radiance pixels, while
leaving noisy pixels to approach the fixed maximum. Its result is not pixel-for-
pixel identical to fixed rendering with the same `-Dsamples`: thresholding uses
a different stopping point and fewer independent samples on converged pixels.
Adaptive mode preserves the fixed maximum as a hard bound, so it cannot use
more samples than `--adaptive-max` even if a pixel remains noisy.

### About `-Dio`

`std.Io` is an interface, so the backing implementation is selectable:

- **`threaded`** (default) — `std.Io.Threaded` with a thread pool. Supports
  `Io.async`/`Io.concurrent`.
- **`single_threaded`** — `std.Io.Threaded.init_single_threaded`. No concurrency
  support, but blocking file I/O and the futex-based `Io.Mutex` still work, so
  it remains correct even with `-Dmultithreading=true`.
- **`evented`** — `std.Io.Evented` (io_uring on Linux, kqueue on BSD, Dispatch
  on Darwin). **Does not compile on Zig 0.16.0**: `std.Io.Uring` lets
  `error.ReadOnlyFileSystem` escape `dirOpenDir` and `dirRealPathFile`, whose
  declared error sets (`Dir.OpenError`, `Dir.RealPathFileError`) do not include
  it. This is an upstream standard library bug, tracked as
  [ziglang/zig#32023](https://codeberg.org/ziglang/zig/issues/32023) (duplicate
  of [#31828](https://codeberg.org/ziglang/zig/issues/31828)) and fixed on
  master by [PR #31764](https://codeberg.org/ziglang/zig/pulls/31764), merged
  after 0.16.0 was tagged. Selecting it on 0.16.0 produces an explicit error
  naming the upstream issue rather than confusing standard library errors.
  Note that Zig's issue tracker lives on Codeberg, not GitHub.

The Io implementation does not affect rendered output. With
`-Dmultithreading=false` (deterministic), `threaded` and `single_threaded`
produce byte-identical images.

### `-Dio` vs `-Dmultithreading`

These are independent knobs, and the names invite confusion:

- **`-Dmultithreading`** controls **render parallelism**. The renderer spawns
  workers directly with `std.Thread.spawn` and feeds them tiles from a shared
  queue.
- **`-Dio`** controls **which `std.Io` backend** services file I/O and
  `Io.Mutex`. It does not start, stop, or size the render thread pool.

In particular, `-Dio=single_threaded` does *not* make rendering
single-threaded. With `-Dmultithreading=true` the renderer still uses every
core; only I/O and locking go through the non-concurrent backend, which stays
correct because `Io.Mutex` reaches the backend solely on the contended path
and the underlying futex helpers are static.

All four combinations are therefore valid. The renderer does not currently use
`Io.async`/`Io.concurrent`; if it were ported to them, the Io implementation
would decide how render tasks execute and `-Dio` would subsume
`-Dmultithreading`.

## Viewing the Output

The raytracer writes `image.ppm` (plain-text PPM / Netpbm `P3`).

Note that many desktop image viewers cannot decode PPM at all. In particular
`imv` — the default handler for `image/x-portable-pixmap` on most Wayland
desktops — has no PNM backend, so it opens a window that decodes nothing and
looks like a completely black image. The PPM file itself is fine; the viewer
just cannot read it.

Options:
- `make png` — convert the render to `image.png` without opening anything
- `make view` — convert to PNG and open it in your default viewer
- `make run view` — render and then view, as two explicit steps
- `make view IMAGE=image-release` — view an already-rendered image (`image`,
  `image-debug` or `image-release`)
- Convert manually: `magick image.ppm image.png` (or `pnmtopng image.ppm > image.png`)
- Use a viewer with PPM support: GIMP, or ImageMagick's `display image.ppm`

Rendering and viewing are deliberately separate: the raytracer only ever writes
a `.ppm`, and `png`/`view` only act on a `.ppm` that already exists. Conversion
is a normal make rule, so re-viewing an unchanged render does not reconvert it.

## Diagnostics

Rendering bugs rarely announce themselves. A dielectric that has gone wrong
looks like a dielectric that is merely under-sampled, and both look like a
model that was exported badly. `--debug` and `--probe` exist to tell those
apart without changing the renderer to ask.

`--debug=<view>` renders a false-colour image in place of the photograph. The
views are traced by the ordinary renderer with a recorder attached, not by a
separate simplified one, so what they report is what the render did.

```sh
./zig-out/bin/zaytracer --scene=glass-dragon --debug=variance
./zig-out/bin/zaytracer --list-debug-views
```

| View | Question it answers |
| --- | --- |
| `normals` | What is the shading normal of the first surface seen? |
| `geometric-normals` | What normal does that triangle actually have? |
| `normal-flip` | Where do the shading and geometric normals disagree about which side a ray arrived on? Red emphasizes dielectric hits. |
| `bounces` | How long are the paths? Black through blue to red. |
| `termination` | How do paths end? Red hit the depth ceiling, green was Russian roulette, blue left the scene. |
| `material` | What is the camera actually looking at? Glass blue, metal yellow, matte grey, emitters white. |
| `variance` | Where do a pixel's samples disagree with each other? This is where speckle is. |
| `firefly` | Where is one rare bright sample carrying a whole pixel? |

`variance` is usually the one to reach for first: speckle *is* sample
disagreement, so it separates a noisy estimator from a surface that is
genuinely detailed. `material` settles arguments about geometry — a shape that
looks like the wrong material is often the right one, shaded oddly.

Debug views are written without gamma, because they are measurements rather
than pictures.

`--probe=<x>,<y>` stops before rendering and prints aggregate branch-tree
samples through a single pixel: every surface the branches touched, whether
glass transmitted or reflected, how the shading normal compared with the
geometric normal, and how the branches ended. Once dielectric lobes are split,
one camera sample is the sum of a tree of Fresnel branches, not one single
path. In probe output, `bounces`, Russian roulette/depth totals, and the
concatenated trace entries describe all of that sample's branches; they are not
one branch, one path, or separate samples. Paths far brighter than the pixel's
running mean are flagged and printed however late they occur, since finding a
firefly is usually the point.

```sh
zig build run -Doptimize=ReleaseFast -Dwidth=600 -Dsamples=512 -- \
  --scene=glass-dragon --probe=320,165
```

```
AGGREGATE BRANCH-TREE PROBE: pixel (320, 165) with 512 samples
sample 419: L=   25.140  bounces= 10  absorbed   *** FIREFLY ***
    [ 0] dielectric    t=  0.9883 refracted entering=true  n.ng= 0.993 F=0.960
    [ 1] dielectric    t=  1.4053 reflected entering=false n.ng= 1.000
    ...
  aggregate branch-tree totals:
mean L=0.3263  max L=25.1404  peak/mean=77.0x  relative deviation=5.88
  samples more than 10x the running mean: 3/512
  ended by roulette: 97/512 (0 of them returning pure black)
  ended by hitting the depth ceiling: 0/512
  samples with a normal flip on glass: 10/512
```

`n.ng` is the cosine between the shading normal and the triangle's own normal:
it measures normal disagreement, not the normal dielectric scattering used.
Dielectric rays always use the geometric normal for Fresnel and refraction;
`n.ng == 1.000` means the two normals agree (as on a flat-shaded hit), while a
lower value means they disagree. The `entering` field uses the triangle's
geometric side, and `NORMAL FLIP` separately flags when the shading side differed.
The sample count comes from `-Dsamples`; full traces stop after the first twelve
so the output stays readable. `F` on a dielectric trace entry is that lobe's
exact Fresnel weight (`R` or `1-R`, or `1.0` for total internal reflection); it
is retained in the output so the printed branch tree can be checked against the
aggregate radiance.
so the output stays readable. The probe format is human-readable by default.
Pass `--probe-format=json` for one machine-readable JSON document on stdout:

```sh
zig build run -Doptimize=ReleaseFast -Dwidth=600 -Dsamples=512 -- \
  --scene=glass-dragon --probe=320,165 --probe-format=json > probe.json
```

The JSON report includes the pixel coordinates and the shared sample summary:
mean/max radiance, relative deviation, firefly and termination totals, and
normal-disagreement counts. It also includes every sampled path, with its
bounces, luminance, stable ending name, and trace surfaces.

```json
{
  "pixel": { "x": 320, "y": 165 },
  "sample_count": 512,
  "mean_radiance": 0.3263,
  "max_radiance": 25.1404,
  "relative_deviation": 5.88,
  "firefly_outlier_count": 3,
  "roulette_termination_count": 97,
  "depth_termination_count": 0,
  "normal_disagreement_count": 10,
  "normal_fields": {
    "shading_front_face": "interpolated surface shading normal side facing the incoming ray",
    "geometric_front_face": "triangle geometric normal side facing the incoming ray; used by dielectric scattering",
    "normal_agreement": "dot(shading_normal, geometric_normal); 1.0 means agreement"
  },
  "samples": [
    {
      "index": 419,
      "bounces": 10,
      "radiance": 25.140,
      "ending": "absorbed",
      "outlier": true,
      "trace_surfaces": [
        {
          "material": "dielectric",
          "kind": "refracted",
          "shading_front_face": true,
          "geometric_front_face": true,
          "normal_agreement": 0.993,
          "transmitted": true,
          "scattered": true
        }
      ]
    }
  ]
}
```

`shading_front_face` records the interpolated normal's view of the ray's side;
`geometric_front_face` records the triangle normal's view. The latter is what
dielectric Fresnel/refraction uses. `normal_agreement` is their dot product,
and the JSON `normal_disagreement_count` is the number of samples with a
dielectric hit that disagreed in this front-face diagnostic, matching the
human `samples with a normal flip on glass` total.

The termination tallies are worth reading closely. A path ended by roulette
brings back only what the surface it died on contributed locally, and a
specular surface contributes nothing — so a roulette kill on glass is a black
sample, and `returning pure black` counts them. If that number is not zero,
the roulette is manufacturing salt-and-pepper noise rather than saving time.

`tools/ppm_inspect.py` measures the resulting images — crops regions, converts
to PNG, and reports neighbour-to-neighbour noise, which puts a number on how
speckled a region is. See `tools/README.md`.

### Why glass is noisy when the floor is not

Speckle on a glass model, next to a floor that is perfectly smooth, is the
usual outcome here and is worth understanding before treating it as a bug.

Both surfaces are lit by the same panel. The floor is diffuse, so it *samples
the panel directly*: every sample gets the same answer, and the floor converges
almost immediately. Glass cannot be sampled that way — a path through it is
bent by Fresnel choices at every boundary, and after a few of them its exit
direction is essentially random. It finds the panel only by chance, and when it
does it brings back the panel's full radiance.

With the original hard-light setup, the panel radiance is 26 against a floor
near 0.5, so a pixel on `glass-dragon` is a lottery between roughly 0.03, 0.5
and 26. Measured over 512 samples on the flank: mean 0.33, peak 25.1, relative
deviation 5.88 — and the variance attributable to those rare panel hits
accounts for essentially all of it. Reaching a 5% error per pixel from a
relative deviation of 5.88 needs on the order of 14,000 samples.

So glass has several unbiased variance-reduction levers:

1. **Split dielectric Fresnel lobes.** At a glass boundary the renderer now
   returns an aggregate branch-tree sample: each of the reflected and transmitted
   lobes is traced recursively and their weighted radiances are summed.  Probe
   `bounces`, roulette and depth counters therefore accumulate across branches,
   and the trace entries are concatenated branch records rather than a single
   path.  Russian roulette is applied within each branch and compensated, so it
   must not lose or double-apply the aggregate Fresnel weight.  The
   implementation evaluates both the reflected and transmitted directions and
   weights them by exact unpolarized Fresnel energy coefficients (`R` and
   `1-R`).  It therefore
   does not draw a random reflection/transmission branch whose rare outcome
   creates the strongest speckle.  It is not MIS: it is deterministic mixture
   sampling of two delta directions, with a weight on each branch.  Total
   internal reflection is handled as weight 1 on reflection and 0 on
   transmission.  The complementary weights sum to one, no branch is clamped or
   discarded, and each branch carries roulette compensation where roulette
   applies.  The tradeoff is cost: a camera path can now explore two rays at
   every dielectric boundary, while photon paths remain importance-sampled
   with the same exact Fresnel branch rule.  Scenes with little glass change
   little; thick nested glass takes substantially more work.  A deterministic
   single-threaded 200x113, 64-sample `cornell-box` A/B measured about 97s on
   origin/main and 129s with splitting (32% slower), so the cost is real even
   in this modest scene.  At 512 samples, the same probe pixel differed from
   baseline mean by 1.2% and produced zero roulette-black samples.
2. **Soften the light.** Widening the panel and dimming it by the square keeps
   the power, the exposure and the caustic's position while cutting the
   variance. `StudioOptions.panel_scale` and `.emission` do this, and the
   measured trade is tabulated beside them in `src/main.zig`. Going from
   `0.55`/`26.0` to `1.10`/`6.5` takes the flank from 25.7 to 19.5 and the
   relative deviation from 5.88 to 2.86. The shared studio helper still
   defaults to the hard light, for the smaller bunny's crisper shadow, but the
   `glass-dragon` scene uses the `1.10`/`6.5` setup. In a 600×337 A/B at 128
   samples, that cut neighbour noise on the dragon body from 25.3 to 18.1
   while changing its mean by about 0.5%.
3. **More samples.** Noise falls as the square root, so this is slow but exact.
   Doubling the softened dragon from 128 to 256 samples reduced whole-image
   neighbour noise by another 16%, while leaving its mean essentially fixed.
4. **Clamping** the brightest samples, which is what production renderers do,
   at the cost of quietly losing the energy it discards. Not implemented here.

What is *not* a cause, having been measured and ruled out on this scene:
the mesh is watertight and consistently wound; the shading normals are smooth
(`--debug=normals`) rather than aliasing; the smallest triangle is still 2.5x
the ray epsilon after the model is fitted; and no path reaches `max_depth`.

## Implementation Notes

- Uses full Zig idioms (error handling, tagged unions, comptime)
- Monolithic `main.zig` structure following the book's progression
- Optimized with ReleaseFast for performance

### Lighting

There are two ways light reaches the camera, and they must not overlap:

- **Direct sampling.** At every diffuse hit, each area light is sampled and a
  shadow ray is fired at it. Waiting for a bounce to stumble onto a panel that
  covers 9% of a ceiling is almost pure noise. Point lights are not sampled
  this way: they exist only to drive the caustic map, and always have.
- **Dielectric Fresnel splitting.** Camera rays at glass evaluate both exact
  Fresnel lobes, reflected and transmitted, with weights `R` and `1-R`.  This
  is an unbiased variance reduction rather than MIS or energy clamping: the
  weights sum to one and total internal reflection gives only the reflected
  lobe.  The extra branch is the cost of removing the Bernoulli choice; thick
  glass can be much slower.  Photon paths use the same exact Fresnel function
  with importance sampling of one lobe so the photon pass does not multiply
  paths exponentially.
- **Emissive geometry.** A `diffuse_light` material emits and scatters nothing.
  It emits from one face only — the one its geometry's normal points out of —
  because a lamp hung a few centimetres below a ceiling would otherwise light
  the gap above itself across almost no distance, and direct sampling divides
  by the square of that distance.

Paths end by Russian roulette rather than by running out of depth. After four
bounces a path survives with a probability equal to how much of its energy it
still carries, and survivors are divided by that probability, which leaves the
average untouched while cutting the work. It matters most where paths never
escape: the closed Cornell box renders in half the time, and a converged render
of it agrees with the old one to within 0.2% in every region, which is the
difference between an unbiased shortcut and simply rendering less.

The depth limit remains as a ceiling, and it is what stops a path that never
loses any energy: the survival probability is the throughput itself and is
never capped below 1, so a ray reflecting around inside glass is not killed at
random. Capping it used to end about a quarter of the paths through the glass
dragon, and because a specular surface contributes nothing locally, every one
of those came back black — salt-and-pepper noise generated by the very
mechanism meant to save time. Paths that have genuinely gone dim are still
ended, which is the whole point of roulette.

Emission is counted only while a path has been specular the whole way from the
camera: looking at the lamp, at its reflection, or at it through glass. Once a
path touches a diffuse surface, direct sampling has covered that light and the
caustic map covers it arriving through anything specular further on, so
counting it again would be both too bright and violently noisy — finding a
small lamp by chance through a specular bounce is exactly the rare,
high-energy sample that shows up as a white speck. Without a photon map
nothing covers specular paths, so there emission is counted and the renderer
degrades to plain path tracing.

### Caustics

Caustics come from a photon map built before rendering, on top of the path
tracer rather than inside it:

- Photons are emitted from a single light and stored where they land on a
  diffuse surface *after* at least one specular bounce (an `LS+D` path). A
  photon that reaches a diffuse surface directly is direct light rather than a
  caustic, and is dropped: storing it made this a global photon map whose
  energy was added on top of the path traced result. A photon that strikes a
  lamp is absorbed, since the emission already accounts for it.
- Emission is aimed with a projection map — a coarse grid of directions around
  the light that probes which ones reach specular geometry. Photon power is
  scaled by the fraction of the sphere those directions cover, so aiming
  redistributes the light's power without adding energy.
- Area lights emit their photons from a single point at their centre. This is
  an approximation an area light does not really deserve, but it keeps the
  projection map and the emission pass unchanged.
- Gathering is a fixed-radius density estimate scaled by the Lambertian BRDF
  (`albedo / pi`), so a caustic takes on the colour of the surface it lands on.

The grid the photons are looked up in is sized from the scene rather than
hardcoded. Using the scene's own bounding box is not enough: the cover scene's
ground is a sphere of radius 1000, so that box spans 2000 units and each of the
128 cells per axis would be about 15 across, against a gather radius of 0.2.
Since photons are only stored after a specular bounce, the box is anchored on
the specular geometry, grown to at least 32 units to catch the splash around
it, and clipped to the scene — unless the whole scene already fits, in which
case it is covered entirely, because a closed room throws caustics onto its
walls too. Photons landing outside the box are reported rather than silently
dropped.

The tuning constants (`photons_emitted`, `caustic_gather_radius`,
`photon_grid_size`, `min_photon_extent`, ...) sit together above `PhotonMap` in
`src/main.zig`, and a scene can override the budget. The photon pass is
deterministic; multithreaded rendering is not, so use `-Dmultithreading=false`
when comparing two renders.

### Cost

Stage timings at 500x281 and 80 samples on 16 threads, which is what the
`Scene built` / `BVH built` / `caustic pass` / `Rendered in` lines report:

| Scene | Primitives | Scene build | BVH build | Caustics | Render |
| --- | --- | --- | --- | --- | --- |
| `cover` | 6,817 | 3.7ms | 21.0ms | 705.9ms | 2.9s |
| `spot` | 5,859 | 3.9ms | 29.6ms | 756.0ms | 6.8s |
| `cornell-box` | 20 | 42.9us | 21.0us | 447.0ms | 1m14s |
| `glass-bunny` | 69,455 | 33.1ms | 771.9ms | 9.3s | 35.7s |
| `glass-dragon` | 249,886 | 175.9ms | 3.6s | 12.6s | 10.2s |

Parsing 11.3 MB of OBJ and generating smooth normals for a quarter of a million
triangles costs 176ms, which is nothing. The BVH build is the one to watch:
3.6s, single-threaded, and the reason the dragon takes longer to set up than to
render. The closed Cornell box is still the slowest render off just 20
primitives, because no path escapes it, though Russian roulette has roughly
halved what that costs.

Triangle count is not what makes a render slow, though. The bunny has a quarter
of the dragon's triangles and takes three times as long, because what costs is
how much glass a ray has to fight its way through: the bunny is a solid lump of
it, where the dragon is mostly thin limbs with background between them. Rays
that miss are cheap.

## References

- [Ray Tracing in One Weekend](https://raytracing.github.io/)
- Book by Peter Shirley, Trevor David Black, Steve Hollasch

## License

This implementation follows the public domain approach of the original book series.
