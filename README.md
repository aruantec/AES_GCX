# AruanGCX

A standalone, clean-room GameCube core in Rust embedded in [AES Oxide](https://github.com/aruantec/AES_Oxide).
**Experimental.** The NTSC Twilight Princess disc reached the first controllable
area in testing. Movement and the item menu responded to controller input.
Real-time gameplay, correct rendering across scenes and complete sound remain
open goals. The library has no frontend dependency.

## Quick start

Use a raw GameCube ISO or GCM, or a homebrew DOL. The built-in boot path loads
the DOL, BI2 and filesystem table directly. It needs no firmware. Compact
GameCube NKit v01 images require a directly readable relocated filesystem.
The disc stays open read-only.

Experimental Wii mode accepts a homebrew `.wii.dol`, an explicitly selected
DOL via `GameCube::load_wii_dol(path)` or a contiguous plain homebrew disc.
`WiiDisc::open` reads ISO, WBFS with matching continuation parts and Wii
CISO. Encrypted discs need the owner's common key from `GCX_WII_KEY` or the
host. The core contains no key. Full IOS and the System Menu are absent.
The GameCube pad and GX APIs remain available.

The first pad also drives a Wii Remote held upright towards the screen.
`set_wii_aim(Some([x, y]))` points at a place in the picture from 0 to 1.
`set_wii_pointer` places it on the remote's camera instead. A place far beside
the picture hides the sensor bar, as for a remote held sideways. C shakes the
remote, L is Minus and R adds a push along its top. A Nunchuk is off
by default. `set_wii_nunchuk(true)` connects one for games that need it. The
main stick, C and L are then the Nunchuk's stick, C and Z, the C stick moves
the pointer and Z shakes the remote. Keep it off for all other games, whose
controls stay the same.

The Wii core maps 64 MiB MEM2, runs MEM2 code through the interpreter and
uses a 729 MHz CPU clock. Synchronous IPC supports basic individual file
operations, plain partition reads and limited SD block I/O. The private
save store supports up to 1024 files and 16 MiB in total. It has no
directory or permission model. Use `wii_saves()` and `load_wii_saves()`
to export and restore this archive. The separate `mount_sd`, `sd_card`
and `eject_sd` APIs support raw images up to 64 MiB.

```powershell
cargo test --release --workspace
cargo run --release --example probe -- "path\to\disc.iso" 60
```

The headless probe prints one hardware report per video field and stops at
unsupported CPU instructions. A completed field alone says nothing about
whether the game advanced. Compare disc, FIFO and framebuffer activity and
inspect a capture. Environment switches apply to the probe only.

| Variable | Effect |
| --- | --- |
| GCX_INTERPRETER | Disable native execution |
| GCX_SYSTEM_SCHEDULER | Leave thread placement entirely to Windows. On homogeneous x64 SMT systems with at least six cores, long runs otherwise select one logical processor per core from a subset of the available cores and restore the calling thread's affinity afterward |
| GCX_SYNC_DSP | Force inline mailbox mixing for comparison with the default dsp-worker feature |
| GCX_GPU_LIGHT | Set to 0 to use host lighting for the default GPU rasterizer. The full GCX_GPU_XF experiment takes precedence |
| GCX_GPU_XF | Set to 1 to test the experimental vertex compute pass with GCX_GPU. The profile reports xf_triangles |
| GCX_GPU | Enable the compute rasterizer and scanout worker. Wait up to 15 seconds for initialization before timing |
| GCX_DIRECT | With GCX_GPU, exercise shared-device texture output instead of the readback worker |
| GCX_FALLBACKS | Print the 20 most common interpreter entries after warmup. Integer extended opcodes use bin 64 + XO. Fast device stores have a separate count |
| GCX_CARD_IN | Mount a private copy of a raw card in Slot A after loading a state |
| GCX_SAVE_DIR | Persist GameCube cards or Wii saves after a successful run. Use one writer per directory and omit individual save inputs and GCX_STATE |
| GCX_FORMATTED_CARD / GCX_FORMATTED_CARD_B | Insert a freshly formatted 512 KiB ANSI card in the chosen slot |
| GCX_CARD_B_IN / GCX_CARD_B_OUT | Import a private copy of Slot B or export it to a new file |
| GCX_IPL | Boot a temporary copy of an owner-supplied 2 MiB IPL first, run its DSP program and logo animation, and continue with the loaded disc when the IPL calls the apploader's close function. Retail dumps are descrambled in memory only |
| GCX_TRACE_MAIL | Print DSP mailbox traffic and control register writes to stderr |
| GCX_TRACE_IO | Print up to 3000 device register accesses from this cycle count to stderr. GCX_TRACE_IO_RANGE=lo-hi (hex register offsets, for example 201c-2028) limits them to a range |
| GCX_TRACE_IPC | Print every Wii IOS request (opened paths, other requests with their argument words), its result, later replies and Bluetooth HCI commands to stderr |
| GCX_TRACE_GX | Print the first 200 GX commands or vertices the core cannot use (reason, opcode or vertex descriptor, stream position) to stderr; the first two also print the vertex descriptor and attribute formats, the last 1 KiB of the command stream and the last 80 decoder events (register writes, commands, draws with their vertex size, display list calls) |
| GCX_TRACE_SCANOUT | Every 120 scaled fields, print how many showed the enhanced picture and how many fell back to the native one, with the recorded display copies next to the VI frame |
| GCX_TRACE_DSP | Report once per kind when a boot ROM's DSP program reaches IROM, COEF, unmapped memory, wrap registers or unknown opcodes |
| GCX_WII_DOL | Treat a DOL as Wii homebrew regardless of filename |
| GCX_WII_INFO | Inspect Wii container, ID, size, title and encryption flag, then exit |
| GCX_WII_SAVES_IN / GCX_WII_SAVES_OUT | Load a Wii save archive or export a new one |
| GCX_SD_IN / GCX_SD_OUT | Mount a private copy of a raw SD image or export to a new file |
| GCX_BLANK_CARD | Insert a temporary erased 512 KiB card when GCX_CARD_IN is absent |
| GCX_CARD_OUT | Export Slot A to a new path on successful completion. Existing files are never overwritten |
| GCX_SCALE | GPU scale from 1 to 8, default 1. If the adapter cannot hold the enhanced buffers for the requested scale, the native frame is presented at the requested size |
| GCX_FILTERS | Comma-separated options. Use nearest or smooth, aa, sharpen, deblur, and one of bob, weave, blend, adaptive |
| GCX_PREVIEW | Write the current presented image, including filters, to a new PNG file |
| GCX_PRESS_A | Press A on port one for six fields starting at this zero-based field |
| GCX_PRESS_START | Press Start for six fields at this zero-based field |
| GCX_INPUT | Comma-separated field=hexmask events lasting eight fields. Overrides both press switches |
| GCX_WARMUP | Exclude this many initial fields from profile, raster and PCM totals |
| GCX_WINDOW | Print wall-clock fields per second over successive complete intervals of this many fields after warmup |
| GCX_QUIET | Suppress intermediate hardware reports |
| GCX_DUMP | Create a fresh dump directory at this path after the run or a CPU fault |
| GCX_STATE | Restore a core.state file after loading the matching image |

For example, `GCX_INPUT=0=8008,8=8008,24=100` holds the main stick up
for 16 fields and presses A at field 24. Directions 1, 2, 4 and 8 drive left,
right, down and up on the stick and D-pad. Add 8000 to drive just the stick.
A is 100, B is 200 and Start is 1000. Event times start at zero on restore.

For F9, the host calls write_dump() with a new directory. The capture contains
core.state, native frame.png and efb.png, RGB-packed 24-bit depth.png,
registers.bin, big-endian XF words in xf.bin, texture palette memory in
tlut.bin and report.txt with processor state and recent graphics writes.
Dumps include guest RAM and game data. Keep them private and outside the
source tree. The standalone library has no keyboard handler.

To replay a capture and inspect the filtered display without advancing time,
use the same image and set the field count to zero. A restored state has
only native pixels until the next rendered XFB copy.

```powershell
$env:GCX_GPU = '1'
$env:GCX_SCALE = '2'
$env:GCX_FILTERS = 'smooth,aa,adaptive'
$env:GCX_STATE = 'D:\captures\example\core.state'
$env:GCX_PREVIEW = 'D:\captures\preview.png'
cargo run --release --example probe -- 'path\to\disc.iso' 0
```

## Embedding

```rust
use aruangcx::{GameCube, Pad, buttons};
fn step(path: &std::path::Path) -> Result<(), String> {
    let mut gc = GameCube::load(path)?;
    gc.set_renderer_gpu(true);
    gc.set_scale(2);
    gc.set_present_opts(aruangcx::PresentOpts {
        anti_alias: true,
        deinterlace: aruangcx::Deinterlace::Adaptive,
        ..Default::default()
    });
    gc.set_pad(0, Some(Pad { buttons: buttons::A, ..Pad::default() }));
    gc.run_frame()?;
    let (rgb, width, height) = gc.framebuffer();
    assert_eq!(rgb.len(), width * height);
    let stereo = gc.take_audio();
    let snapshot = gc.save_state();
    gc.load_state(&snapshot)?;
    Ok(())
}
```

Keep one machine per session. Use refresh_rate() for field pacing and
run_cycles(n) for finer stepping. Four zero-based pad slots accept Some(Pad)
or None for disconnect. Audio is signed 16-bit 48 kHz interleaved stereo.
Drain it each field. DSP output reaches this stream through the guest's PCM DMA.

The framebuffer is a borrowed slice of 0x00RRGGBB pixels. Software presentation
is the default. With host-gpu, set_renderer_gpu(true) initializes wgpu 30 on
a worker. poll_picture() collects finished frames while paused. During emulation
collection happens at submission. The last completed frame can lag the guest.
Until one is available, or on adapter failure, framebuffer() uses native software
conversion. gpu_note() reports the adapter or an error. Changing set_scale()
at runtime selects 1× to 8×. The software renderer stays at 1×. At higher
scales a second GPU target draws the same primitives with the hardware
rasterizer. Guest memory always gets the native EFB. A copy into a texture
also keeps a version from the enhanced picture on the GPU, which later draws
sample as long as the guest leaves the bytes alone. Up to
three tightly packed display copies are tracked by address, size and YUV
contents. Unmatched, modified or padded scanouts use native upscaling.
Depth copies and textures without room for a second version keep native detail.

Hosts using wgpu 30 may pass their own matching device and queue to
`set_gpu_device(&device, &queue)`. After `run_frame()`, sample
`gpu_texture()` on that queue. The RGBA8 unorm texture includes scaling and
filters. Reacquire it each frame because the size may change. In this mode
the core skips presentation readback, `framebuffer()` returns native-size
pixels and `write_preview()` reads back only on request. The worker and
shared-device modes are mutually exclusive. In the Windows AES host a
separate DX12 producer device hands completed RGBA textures to the UI
through a three-slot pool on the same adapter. The UI holds each slot
until its copy completes. Set AES_GCN_CPU_DISPLAY=1 for the readback path.

Both slots start empty. Use `formatted_card(bytes, japanese)` to initialize
an empty directory and allocation maps. Use `mount_card_in`, `card_in` and
`eject_card_in` with `Slot::A` or `Slot::B`. The original Slot A API is unchanged.
`mount_card(&bytes)` takes a private copy of a
raw 4 to 128 Mbit card with a power-of-two capacity. Read `memory_card()`
or take ownership with `eject_card()`. The host controls persistence.
A version 5 state restores the entire in-memory card and in-flight EXI command.
Loading it rewinds card changes too. Eject before loading a cardless state.
Use disposable images for testing. A blank image requires in-game formatting.

The probe creates missing `slot-a.raw` and `slot-b.raw` in `GCX_SAVE_DIR`
as formatted 512 KiB cards. Choose a separate folder for Japanese media.
Wii mode uses `wii.gcx` and mounts `sd.raw` if present. Changed files are
written to temporary siblings and renamed individually after a successful
run. Interrupting a run may lose changes since launch.

PresentOpts controls smooth or nearest native upscaling, anti-aliasing,
sharpness from 0 to 3, field-blur removal and deinterlacing. Modes are Off,
Weave, Bob, Blend and Adaptive. Adaptive uses a per-channel motion threshold
of 24. Progressive sources bypass deinterlacing. The presentation worker
uses integer GPU filters with software equivalents. Reloading resets field
history. native_preview() always reflects the current native scanout.
write_preview() waits for the current presentation when explicitly requested.

GPU objects and host timings stay outside snapshots. raster_ready() reports
whether the compute path is available. raster_stats() returns completed batches
and triangles. raster_ns() measures synchronous upload, dispatch and readback.
take_profile() resets the host work and instruction counts. It includes graphics
barriers and excludes asynchronous presentation. gpu_wait_ns is a subset
of synchronous work. readback_bytes counts raster transfers to the CPU.
hardware_triangles counts triangles sent to the enhanced graphics pipeline.
upload_bytes counts scene, texture and tile-list data. Neither includes
presentation or the initial framebuffer upload. For a speed estimate divide
profile frames by total_ns in seconds and compare with refresh_rate(). A field
can repeat the previous image. Check the XFB copy count for redraws.

## Implementation and limits

- cpu.rs executes a Gekko integer, system, floating-point and paired-single
  subset. The time base, decrementer and external interrupts are driven by
  guest cycles. Addressing uses direct aliases. MMU translation, cache behavior,
  floating-point exceptions and pipeline timing are incomplete.
- native.rs translates hot Gekko blocks to x86-64 and groups them on shared
  executable pages per machine. It supports integer and scalar operations,
  paired singles, optional FMA, branches and guarded memory access. Direct
  and register branches chain across hot blocks within interrupt deadlines.
  Chained loop exits reuse the remaining budget. Adjacent arithmetic can
  forward integer and floating-point results in host registers. Contiguous
  multi-register transfers can use SSSE3 byte shuffles in guarded RAM.
  Each entry rechecks its source bytes and full guest address. Stores
  overlapping the current block force revalidation. Direct paired transfers
  specialize on GQR values, including signed and unsigned 8/16-bit formats.
  Device accesses and unsupported instructions use the reference path. Each
  machine has a bounded cache. set_dynarec(false) selects the reference path.
  Native dispatch batches empty device ticks up to the next sample, disc DMA,
  mixer deadline or VI boundary. Device register writes restore the clock
  phase at the last service boundary and shorten the running block budget.
- bus.rs provides main RAM, ARAM, locked cache, interrupt routing, disc DMA,
  VI timing, linked FIFO breakpoint interrupts, controller replies and
  stereo PCM DMA with 32 to 48 kHz resampling. Locked-cache transfers use
  the CPU DMA registers and complete immediately. font.rs supplies an
  original bitmap Latin font through the EXI character-data window.
  Some accented characters use their base glyphs.
  Interlaced VI interrupts follow the frame line count and horizontal half.
  Both slots support immediate and DMA block access with synchronous completion.
  Full SRAM persistence, disc audio streaming and retail IPL boot remain incomplete.
- Both rasterizers support all 16 GX RGB logic operations. Destination-dependent
  draws stay in submission order. A constant source can reduce to two bit
  masks after the alpha test and write masks.
- mixer.rs models the observed 0x81 and 0x82 task messages at a high level.
  It decodes AFC and PCM voices from ARAM, tracks pitch, loop history and
  volume ramps, and writes planar stereo blocks into main memory. On the
  Wii, command 0x8e gives a main memory address and voices read their
  samples from there, mixed inline instead of ahead of time. Routing,
  spatial gain, filter behavior and timing are approximate. There is no
  general DSP instruction execution, reverb or complete AX support. Both
  indexed mask groups and packed voice masks are handled provisionally.
  ax.rs recognizes a second mailbox protocol with linked voice parameters.
  It decodes ADPCM, PCM8 and PCM16, updates sample history and gain in
  guest memory, and produces 160-frame stereo buffers. It gates channel
  sends and ramps and approximates peak compression with a stereo-linked
  soft knee above 28672. Effect sends and
  voice filtering remain unsupported.
  dsp.rs runs high-level tasks on a per-machine worker. It may start the
  next 80-sample block early, using private copies of voice parameters and
  shared read-only ARAM. The next strobe checks masks and parameter bytes
  before committing the result. ARAM writes invalidate pending work.
  AX tasks own RAM exclusively until the mailbox reply. Worker state stays
  outside snapshots and is reconstructed on demand.
- gx.rs and material.rs handle FIFO decoding, vertex transformation, basic XF
  lighting and texture generation, clipping, face culling, scissoring and
  tiled EFB copies. C4, C8 and C14X2 indexed textures use a snapshot of
  palette memory. Display lists reuse transformed vertices across matching
  draw records until the register state changes. The software renderer
  implements depth, alpha and a subset of TEV arithmetic for up to 16
  stages. Both rasterizers support two raster colors, TEV comparisons,
  independent texel scaling and the first four ST generators. Nearest mip
  selection uses native-resolution triangle gradients and tiled level sizes.
  Projective texture coordinates divide at each sample. Fog supports perspective and orthographic depth,
  linear and exponential curves. Range adjustment is absent. Texture
  filtering, indirect stages, shadowing,
  lighting and FIFO timing need more work.
- tiles.rs bins projected edges into 8 by 8 tiles on a per-machine worker.
  Large display lists submit prefixes while the CPU continues decoding.
  Scene uploads append to the current batch, preserving earlier texture versions.
  raster.rs and raster.wgsl run the ordered compute path for all native draws.
  Each GPU invocation handles one pixel in primitive order, including texture
  sampling, TEV, blending and depth. Guest copies, state saves and renderer
  changes flush pending draws. Color and depth remain resident between
  submissions. efb_copy.wgsl packs display and texture copies in guest
  byte order. Other copies synchronize only requested dirty bands. Large
  textures stay in a per-machine GPU cache validated by byte comparison.
  Overlapping versions in the same submission use separate storage.
  enhanced.rs and enhanced.wgsl draw the scaled picture through hardware
  render passes in FIFO order. Pipelines compile on worker threads. A draw
  whose pipeline is not ready uses a general one that blends in the shader
  and keeps the depth function, so new effects do not stall the game or
  disappear. Nothing in this pass is visible to the guest.
  shape.rs gives draw programs that fill a noticeable area a shader of
  their own. Stages, combiners, formats and tests become constants there,
  while addresses, sizes and colors are still read from the scene. The
  general shader in general.wgsl draws until it is ready.
  detail.rs tracks the enlarged versions of EFB copies. seam.rs closes gaps
  below one pixel between flat shapes if they hold no native pixel centre.
  EFB copies to memory stay on the GPU until the guest can observe them.
  submit.rs owns queue writes and submissions on its own thread.
  place.rs projects vertices with SSE and matches the scalar reference.
  Colors and texture coordinates are computed only for surviving triangles.
  The default path keeps geometry on the CPU and uses xf.wgsl to light
  eligible visible single-channel strip triangles. It snapshots normal
  matrices and lighting state and reuses the host eye-space position.
  GCX_GPU_LIGHT=0 retains the CPU reference for comparisons.
  With GCX_GPU_XF=1, xf.wgsl transforms visible strip triangles with
  resident materials before both raster passes. The host still determines
  coverage, clipping and mip levels. The shader handles position and normal
  matrices, projection, viewport, channel lighting and up to four texture
  generators. A clipped or unsupported primitive uses the host path.
  Extra uploads and floating-point differences make this experimental.
  Real scenes can differ slightly between CPU and GPU due to
  floating-point interpolation. gpu.rs and scanout.wgsl
  convert packed YUV and scale the result independently.
- GameCube states without cards use version 4. Slot A alone uses version 5.
  Slot B or Wii mode selects version 6 with both card transactions, optional
  MEM2, IPC, open files and SD contents. Loading a state rewinds storage.
  State version 4 preserves extra coordinates and secondary colors for
  partially submitted primitives. Versions 2 and 3 load with the new
  attributes zeroed. Version 2 also starts with an empty palette until the
  next upload. Version 1 is incompatible. state.rs validates magic, version,
  boot-memory fingerprint, checksum, sizes and timing before replacing the
  machine. Reload the same disc first. The fingerprint does not cover every
  disc sector. Treat states as trusted local data.

## Observed startup progress

| Raw disc | Last verified milestone |
| --- | --- |
| Twilight Princess US | First controllable area, walking and item menu |
| Double Dash PAL | Grand Prix race, HUD and acceleration to 31 mph. Racing remains slow |
| Wind Waker PAL | Name entry after continuing without saving |
| Super Mario Sunshine US and PAL | File selection with colored character and mipmapped ocean. Some input sequences stall and some poses lose geometry |
| Star Fox Assault PAL | Readable card prompt, main menu and player selection. Nonzero PCM and readable menu text |
| The Two Towers PAL | Continued without saving to publisher notices with nonzero PCM |

These are spot checks. Real-time speed varies by scene and machine.
A game reaching a menu does not establish gameplay compatibility.

## Validation

```powershell
cargo test --release --workspace --no-default-features
cargo clippy --release --all-targets -- -D warnings
cargo test --release --lib -- --ignored --nocapture
$env:GCX_GAME = 'path\to\disc.iso'
$env:GCX_FIELDS = '12'
cargo test --release --test media real_media -- --ignored --nocapture
```

Ordinary tests synthesize the media and instruction streams. The opt-in GPU
tests compare pixel output and exercise live scaling. The opt-in media test
compares CPU registers and audio each field, then checks the complete serialized
machine. Optionally set GCX_STATE to start both engines at a matching
checkpoint. Use release builds for performance measurements. PCM nonzero
counts and peaks are signal checks only. The full_scale counter counts
samples at either 16-bit limit. Use GCX_QUIET=1 when measuring wall time.

To reproduce the walking test, save a checkpoint in the first controllable
area using the NTSC disc. This PowerShell example uses relative fields.
It changes direction every 112 fields and can trigger dialogue.

```powershell
$env:GCX_GPU = '1'
$env:GCX_STATE = 'D:\captures\walk\core.state'
$env:GCX_SCALE = '4'
$env:GCX_QUIET = '1'
$env:GCX_WARMUP = '64'
$env:GCX_WINDOW = '64'
$directions = '8008','8002','8004','8001'
$env:GCX_INPUT = (0..83 | ForEach-Object {
    '{0}={1}' -f (32+8*$_), $directions[([int][Math]::Floor($_/14))%4]
}) -join ','
cargo run --release --example probe -- 'path\to\disc.iso' 704
```

Compare identical checkpoints and inputs at both scales. The field rate
includes repeated scanouts. Measure unique displayed images separately.

## Public hardware references

The Wii implementation follows WiiBrew descriptions of
[Broadway](https://wiibrew.org/wiki/Hardware/Broadway),
[low memory](https://www.wiibrew.org/wiki/Memory_Map),
[IPC](https://wiibrew.org/wiki/Hardware/IPC),
[disc layout](https://wiibrew.org/wiki/Wiidisc),
[disc I/O](https://wiibrew.org/wiki//dev/di),
[files](https://wiibrew.org/wiki//dev/fs) and
[SD I/O](https://wiibrew.org/wiki//dev/sdio).
The public [libogc GX declarations](https://github.com/devkitPro/libogc/blob/master/gc/ogc/gx.h)
define the logic operations. The card format follows
[YAGCD chapter 12](https://hitmen.c02.at/files/yagcd/yagcd/chap12.html).

[Yet Another GameCube Documentation](https://www.gc-forever.com/yagcd/)
covers the [CPU](https://www.gc-forever.com/yagcd/chap3.html),
[low memory](https://www.gc-forever.com/yagcd/chap4.html),
[EXI and font format](https://www.gc-forever.com/yagcd/chap10.html),
[hardware registers and graphics commands](https://www.gc-forever.com/yagcd/chap5.html),
[disc layout](https://www.gc-forever.com/yagcd/chap13.html) and
[executable format](https://www.gc-forever.com/yagcd/chap14.html).
[WiiBrew's Macronix DSP overview](https://wiibrew.org/wiki/Hardware/Macronix_DSP)
describes the audio processor. The [Gekko CPU register tables](https://datasheets.chipdb.org/IBM/PowerPC/Gekko/gekko_user_manual.pdf#page=77)
describe DMAU and DMAL. The [IBM 750CL manual, section 4.5.8](https://fail0verflow.com/media/files/ppc_750cl.pdf#page=175)
describes the floating-point unavailable exception used for lazy context
switching. Hardware assumptions are provisional.

## License

Copyright (c) 2026 aruantec

The original code in this revision is available under the
[PolyForm Noncommercial License 1.0.0](LICENSE). You can use, modify
and share it for noncommercial purposes under those terms. Include the
[license text or its URL](https://polyformproject.org/licenses/noncommercial/1.0.0)
and any required notices when sharing copies.

For commercial use outside the license, contact [aruantec](https://www.aruantec.com/).
Earlier releases retain their original terms. Third-party material remains
under its own licenses.
