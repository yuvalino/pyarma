# Buldozer links (`pyarma.buldozer`)

How the engine's editor viewer ("Buldozer") is started and driven.  Everything on this page was
observed on 2026-12-19 by running the retail `DayZDiag_x64.exe` 1.30.164484 (64-bit) from Steam
on Windows 11 with the work drive `P:\` holding unpacked vanilla data, and watching what it
does; "spec" is the first-pass description the package was written from, which describes an
older 32-bit engine generation.  Nothing here comes from reading the executable.

There are two unrelated links: the **terrain link** (records over pipes, `terrain.py`) and the
**model link** (window messages + shared memory, `object.py`).  Integers are little-endian.

## Starting the viewer

| Rule | Evidence |
|---|---|
| `-buldozer -window -nopause -noAsserts -name=Buldozer -profiles=<dir> -x=<w> -y=<h>` gives a window with a client area of exactly w x h | with `-x=1280 -y=720` the client rectangle is 1280 x 720; without them the window is a borderless 1920 x 1080 (the screen) |
| the `winW`/`winH`/`winX`/`winY` values of a `-cfg=` file are ignored (spec said they set the window) | a copy of `P:\buldozer.cfg` with 1280 x 720 still gave 1920 x 1080 |
| a model path as a bare argument is not shown (spec said it would be) | started with `dz\structures\...\house_1w01.p3d`: no model, loading screen only |
| the game's pause menu ("CONTINUE / OPTIONS / EXIT", plus logo and tips) covers the picture whenever the viewer is not the focused window; `-nopause` does not prevent it; posted Escape / mouse / activation messages do not close it | screenshots of every run without the define below |
| `-scrDef=NO_GUI_INGAME` removes that menu | the shipped mission script (`P:\scripts\5_Mission\someMission.c`) creates a menu-less mission when that script define is set; pictures are clean with it |
| model link needs `-noLand`; without it the first "show model" ends the viewer with `No world with name 'Intro'` | exit code 1 and that line in the report file |
| terrain link must not use `-noLand`; it starts on an empty sea | default picture: sea, with the editor's status text top-left |
| every instance gets its own `-profiles=` folder; the viewer writes `*.RPT`, `script_*.log`, `error_*.log`, after a crash `crash_*.log` + `*.mdmp`, and `Users\Buldozer\*` there | folder contents after runs; pyarma uses `P:\Buldozer_pyarma_<n>`, locks it and keeps the newest four files of each kind |
| the report file is buffered: after a kill it ends early; after a clean quit it is complete | compared both |
| start-up: window after 0.6 s, links answer after 2.2-3.0 s, first model on screen 2.9-5 s after that (scene load), later model swaps 0.05-0.4 s | timings in `examples/buldozer/manifest.json` |
| several viewers run at once | a terrain-link viewer and a model-link viewer ran together, each with its own profile (picture 12 of the showcase) |

## Capture

| Rule | Evidence |
|---|---|
| `PrintWindow(hwnd, dc, PW_CLIENTONLY \| PW_RENDERFULLCONTENT)` returns the viewer's Direct3D picture | 1280 x 720 frames, std-dev 40-60, checked by eye |
| it works while the window is covered by other windows, while it is not the foreground window, and while it is fully transparent (layered, alpha 0) and off-screen | all showcase pictures were taken that way |
| it returns a single colour when the window is off-screen, **not** layered and not active (the viewer stops presenting) | 14 consecutive blank frames; fixed by making the window layered |
| it returns a single colour for a viewer on another (non-input) desktop, as do `PrintWindow` without the flag and a copy from the window's DC | `CreateDesktop` experiment: all three 0.0 std-dev, with and without the layered style |
| a copy of the screen rectangle shows whatever is on top, i.e. another application when the viewer is covered | happened once; `grab` now refuses that method unless the viewer is the foreground window |
| the OS window-capture API was not tried | not needed |
| after "model on screen" the first frames show the model untextured and white-ish; textures arrive within about a second | contact sheets; use `screenshot(stable=True)` |
| after a world load the exposure is blown out for about 3 s | frame mean 243 falling to 175 |
| Steam's overlay toast appears bottom-right for the first seconds of a run | visible in early screenshots |

## Background mode (focus and mouse pointer)

This matters more than anything else on the page for whoever sits at the machine.

| Rule | Evidence |
|---|---|
| the viewer makes its splash dialog (0.15 s) and its main window (0.6 s) the foreground window itself; `STARTUPINFO` show states (`SW_SHOWNOACTIVATE`, `SW_SHOWMINNOACTIVE`) are ignored | foreground window sampled every 2 ms; rectangle and iconic state unchanged by the show state |
| whether Windows grants that depends on the foreground lock (granted when the user has been idle) | some runs: never foreground; others: twice at start and again later |
| it takes the foreground again by itself now and then: about 2.2 s after start, after a world load, after a model swap | `focus_grabs` lists in the manifest |
| the viewer has an "active" state that follows the keyboard focus **of its own thread** (`GetGUIThreadInfo().hwndFocus`), which a thread can hold without being the foreground window | active / pointer behaviour toggled by giving and clearing that focus through an attached input queue, with the foreground window unchanged throughout |
| **while active and showing a scene, the viewer sets the mouse pointer to the middle of its window many times a second** (40-160 per second measured); for a window parked off-screen Windows clamps that to the top-left corner of the desktop | pointer position sampled every 1-3 ms: jumps to (0, 0) at that rate; the pointer stays there for as long as the viewer stays active.  This is what the user experienced as the pointer being yanked to the corner "until alt-tabbing in and out" (which makes the viewer inactive) |
| while it shows only the loading screen it does not move the pointer | no jumps before the first model / before a load finishes |
| it does not change the pointer's clip rectangle | `GetClipCursor` identical before, during and after every run |
| inactive, it never moves the pointer, keeps rendering and keeps answering both links | minutes of samples with zero jumps |
| inactive, it is unreliable at swapping the viewed model: the data hand-over reply (+20) arrives, the "on screen" reply (+22) sometimes never does | 60 s time-outs in some runs, 0.05-0.3 s in others; once focused it answers at once |
| a world loaded while inactive, or by a viewer that is kept active afterwards, shows its objects as untextured boxes; loaded while active and made inactive right after, it shows them fully textured, also after later camera moves and edits | three pairs of otherwise identical runs |
| posted (fake) `WM_ACTIVATE` / `WM_ACTIVATEAPP` / `WM_KILLFOCUS` messages are not a reliable way to switch the state | posted "inactive" left it active in some runs; posted "active" at start left it blank or stuck in others |
| giving/clearing focus through `AttachThreadInput` must not be done from a thread that can then block: with the viewer busy the call waits, and once the viewer stopped reading its pipe for good | one hang; since then the attach runs on a helper thread with a 1.5 s limit after which the queue is detached from outside |
| a viewer on its own desktop (`STARTUPINFO.lpDesktop`) cannot take focus or touch the pointer, and answers window messages from a window on that desktop, but cannot be captured (see Capture) | `CreateDesktop` experiment; unusable for a tool whose product is pictures |
| the window can be made invisible and inert without stopping rendering: extended styles layered + transparent + no-activate + tool-window, alpha 0, moved to (-32000, -32000) | all later runs |
| disabling the window (`EnableWindow(FALSE)`) from the start leaves the viewer on its loading screen for ever | model never shown, also after re-enabling |

What `pyarma.buldozer` does with `background=True` (the default): hides the windows as above,
hands the foreground back to the window the user had in front whenever the viewer takes it
(measured 0-15 ms), and clears the viewer thread's focus whenever it has one, so the viewer
stays inactive and leaves the pointer alone.  It never sets the pointer position or clip
rectangle, never injects input and never makes the viewer the foreground window.
`allow_focus=True` additionally gives the viewer its thread focus while a world loads and while
a model is swapped; the viewer then moves the pointer during those moments and nothing undoes
it.

Verified live with the final code and the default settings (focus never given, pointer logged
with `GetCursorPos` / `GetClipCursor` before and after every step, three viewers in two runs):

| Rule | Evidence |
|---|---|
| the viewer never moved the pointer and never changed its clip rectangle | `pointer_jumps_seen` 0 and `pointer_clip_changes_seen` 0 on all three; logged positions only show the user's own movement |
| the viewer still takes the foreground when it starts, and without injected input Windows refuses to hand it back for a while: the viewer was the foreground window for roughly 0.4 to 2.5 s per launch, after which the previous window had it again | `restore_failures` 119, 325 and 418 guard ticks of about 3-6 ms; `GetForegroundWindow` equal to the pre-launch window at the end of each run |
| both links answer: world load (1873 objects: 2.8 s to send, 2.5 s in the viewer), camera, object edits, model swaps (first 3-5 s, then 0.03 s), controllers, environment | run logs |
| **pictures are degraded**: the terrain viewer shows the loaded objects as untextured boxes; the model viewer showed textured models in one run (it had been the real foreground window for a moment at start) and untextured ones in the other | `examples/buldozer/13_default_mode_two_viewers.png` |

So the retail viewer only produces good pictures when it has been active around a load, and an
active viewer moves the mouse pointer; with the pointer off limits there is no setting of this
package that gives both.  `allow_focus=True` was last exercised by development versions (the
showcase pictures 01-12); with the final code it was not run, because that run was stopped.
Not tried: running the viewer in another Windows session or a virtual machine, where it could be
active without owning the user's pointer.

## Terrain link

| Rule | Evidence |
|---|---|
| `-connect=pipe\<hwnd hex>,<msg hex>`: the viewer sends the message twice, 2.2 s after start: (0, 0) answered with the wanted buffer size (262144), then (read handle, write handle) valid in the editor's process, answered with 1 | `handshake` log: `(2.23 s, 0, 0)`, `(2.23 s, 760, 740)`; a message-only window is enough |
| the viewer then writes a version record (id 29, value 5) | first record on every run |
| it works without the editor sending a version record | never sent |
| record framing and structures T/S/C/R as in the spec | load, edits and export below all work with them |
| **one `WriteFile` per record**: the viewer reads a payload with a single read and closes its end of the pipe when that comes back short | a 1 MB heights record written as 64 KiB pieces: `ERROR_NO_DATA` on the next write, every time; written in one call: fine.  The reference editor's 256000-value records (1 MB) are bigger than the 256 KiB pipe buffer, so this is by design |
| set-up record (2): `textureRange, landRange, grid`: the height grid is `landRange` samples and its cell size is `grid * textureRange / landRange` (spec: "only gridX is used") | (256, 2048, 60.0) and (2048, 2048, 7.5) both gave 7.5 m: the status text shows `Tile=(826, 1040)` at x = 6200, z = 7800, and the cursor height there (302.8) is the world's (301.76) plus about a metre |
| set-up with texture range = land range = 256 and 60 m, followed by 2048 x 2048 heights, crashes the viewer | one run, access violation |
| the config class name (`ChernarusPlus`) is accepted; an empty name is too | both load |
| bulk heights (30) fill the grid x outer, z inner, in chunks of 256000 | `heights[z=1040, x=826]` = 301.76 is what the viewer has at that tile |
| a bulk load of the 2048 x 2048 heightfield + 3705 objects: 2.8 s to send, 2.3 s more until the loading screen is gone; about 1000 objects a second | manifest timings |
| the viewer sends nothing when a load is finished | pipe silent; `load_world(wait=True)` watches for the (nearly black) loading screen to come and go |
| objects (13) use the same transform as binarized WRP files (`World.objects` unchanged) | the village renders coherent; ids and matrices come back unchanged in the exported file |
| **the ground is drawn only when the map corner has ground materials**: land cells (x = 0, z = 0 upward), about two satellite tiles' worth, must carry real material ids. With those cells at id 0 the whole ground is invisible, silently (nothing in the report file) | inland Chernarus, same load three ways: materials only near the loaded area: no ground anywhere; all 7,192 materials: ground drawn (97 s); nearby materials plus the 48 corner cells: ground drawn (4.9 s, 87 materials) |
| cells left at id 0 elsewhere are drawn as untextured white ground | hills beyond the 500 m margin in the Chernogorsk capture |
| not the cause of an invisible ground (each tried alone and together, no change): relative vs absolute (`P:\...`) material paths, a leading backslash, registering a sea material as id 0, an empty world config name, a cursor record after the load, the viewer being the real foreground window | `gexp_*` runs |
| each registered material costs about 8 ms | 7192 registrations: 62 s to send |
| a bulk water record (32) makes the viewer close the pipe | `ERROR_NO_DATA` right after; `load_world(water=True)` raises `Unsupported` |
| cursor record (6): x and z are used, the cursor sits on the ground, the view keeps its orientation | camera sheets; after lowering the ground under the cursor to -30 m and re-sending the cursor the view is under water |
| the viewer does not echo a cursor record | no record 6 back in 30 s of sending them |
| create (13) and move (15): the cursor jumps to the object and takes its orientation (the viewer was never the foreground window in these runs) | view changes with each edit; a yawed matrix tilts the view |
| destroy (14), set heights (28 / 11), save landscape (3) work | the viewer wrote a 25.5 MB WRP which `pyarma.core.wrp.read_wrp` reads: 2048 x 2048, edited samples at -30.0, an untouched sample equal to the source, 3705 objects; in the live test a 64 x 64 world came back with the created, moved and destroyed objects exactly as edited |
| object selection (7 / 26) and land selection (23 / 27) are accepted; no highlight is visible | before/after frames identical |
| records received from the viewer: 29 (version) always; 6 (cursor) when the user's mouse moved the viewer's cursor while it was active | `raw_log`; no other record was seen, because nothing was ever clicked or typed in the viewer - selection, move, delete, duplicate and height events from the user are implemented from the spec and untested |
| the viewer's own cursor follows the real mouse while the viewer is active | cursor records drifting from (0, -50.6, 0) with nobody touching the viewer |

## Model link

All shared blocks use **32-bit fields** where the spec guessed 64-bit ones: the retail editors
are 32-bit programs (PE machine type 0x14c for `ObjectBuilder.exe` and `terrainBuilder.exe`)
and share these blocks with the 64-bit viewer.  Handle values fit: the kernel only uses the
low 32 bits.

| Rule | Evidence |
|---|---|
| messages are `WM_APP` (0x8000) + offset, posted to the viewer's main window; replies are posted to the notify window, which may be message-only | every row below |
| +17 (seconds to advance, notify window) is answered at once, also during loading, with lParam = seconds since midnight | `(0, 28803)` 2.9 s after start; used as the "link is up" probe |
| +20 show model: block = `uint32 notify window, float lodBias, float phase, uint32 size, bytes, zero-terminated path`; replies +20 (data copied) and +22 (on screen) | works for binarized vanilla models |
| the spec's 64-bit header (8-byte window, 8-byte size at offset 16) crashes the viewer: the phase bits (-1.0 = 0xBF800000) are read as the size | reply +20, then an access violation in a block copy, identically for real and junk data |
| the mutex and the mapping are closed by the viewer; a fresh pair per call works | hundreds of calls |
| +25 controller: block = `uint32 event, int version, float value, float min, float max, name`; the value is applied (doors open), the event is signalled, **min and max are not written back** | dump of the block after the event: the 7.0 / 7.0 put there are still there; door visibly open at 1.0, half open at 0.5 |
| controller names are the animation *source* names in the binarized model's animation table, case-insensitive; an unknown name is accepted and moves nothing | `doors1`, `Doors2`, `nosuch`; `pyarma.core.p3d` reads the table, `controllers_of()` returns it |
| version 0 and 1 in the controller block behave the same | both tried |
| +5 phase: accepted, no visible effect on the buildings tried | frames identical |
| +24 with 2 / 3 / 4 and float bits: overcast, fog, eye accommodation apply | sky and exposure change (showcase picture 5) |
| +24 with 5 and signed seconds advances the time of day | +17 afterwards: 28803 then 50407 after +21600 |
| +24 with 1 (write all): block = `uint32 event, int version, float overcast, fog, wind, eye, uint32 seconds, 6 floats`; applied, event signalled; the layout **with** `wind` is the right one | time 43200 at offset 24 read back 43201 through +17; with the wind-less layout the time landed on 0 |
| +24 with 0 (read all): the event is signalled and 52 bytes are written, but they are never filled in | three reads: zeros and pointer-like left-over values, different each time; `environment()` therefore reports the time from +17 and the weather last set through the link |
| +18 light colours: always answers ambient (12, 18, 193) and sun (62, 251, 143) | same at 08:00, 14:00 and overcast |
| without a landscape the viewer crashes when the sun is down: safe from 05:30 to 18:15 | stepping 15 minutes at a time: dead after 05:30 to 05:15 and after 18:15 to 18:30 (read at address 0x80); the API refuses times outside that range |
| +23 skeletal animation and +21 material reload: sent as the spec describes, **not tested** | no `.rtm` among the vanilla files on the work drive; material reload simply not reached |
| +6 script, +16 and +19 were not sent | spec advises against them |
| the viewer frames a newly shown model by itself; the link has no camera control | gallery |

## What made the viewer crash (the dump files in the profile folder)

All from deliberate probes: the 64-bit "show model" header (four times); a "write all"
environment block built from the garbage of a "read all" (time 00:10, i.e. night); time advanced
into the night (three times, while finding the limits); "show model" without `-noLand` (clean
exit, error dialog dump); and the 256-cell grid set-up followed by 2048 x 2048 heights.
