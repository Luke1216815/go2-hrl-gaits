# thirdparty/vlearn: the VSim engine

The VSim backend's engine (`vlearn`) is closed-source and licensed, so it is not in
the repository. Put these machine-local pieces in `thirdparty/vlearn/` (gitignored):

- `vlearn-0.3.15+cu130-cp311-cp311-linux_x86_64.whl`: the engine wheel.
  `[tool.uv.sources]` in `pyproject.toml` points here.
- `License.key`: your node-locked licence key (one line), found through
  `VL_LICENSE_KEY_PATH` in `.env.vsim`.
- `TurboActivate.dat`: the vendor's product-definition file, found through
  `VL_TURBO_ACTIVATE_PATH`.
- `cache/`: the engine's cache tree (`cache/tmp/` and the marker file
  `cache/donotremove.txt`). The backend recreates it if it is missing.
- `assets/go2/assets/*.obj`: the Go2 visual meshes from the vlearn SDK. Only the
  visuals are replaced; `resources/robots/go2/urdf/go2.urdf` stays the physical model.
- `shaders/` and `assets/{VsimTile,Skybox}.png`: renderer files, needed only for
  the viewer.

The engine also needs the system libraries `libczmq4` and `libassimp5`. If they are
not installed system-wide, unpack the `.deb` packages into
`thirdparty/vlearn/system-libs/usr/` and add
`thirdparty/vlearn/system-libs/usr/lib/x86_64-linux-gnu` to `LD_LIBRARY_PATH` in
`.env.vsim` (the error otherwise is `libassimp.so.5: cannot open shared object file`).

## Install and activate

From the repository root:

```bash
uv sync --frozen --extra vsim
```

Activate after the first install and whenever `License.key` changes (needs
internet access):

```bash
(
  cd thirdparty/vlearn
  LD_LIBRARY_PATH=../../.venv/lib/python3.11/site-packages/vlearn/lib \
  VL_WORKING_DIRECTORY="$PWD" \
  VL_TURBO_ACTIVATE_PATH="$PWD/TurboActivate.dat" \
  VL_LICENSE_KEY_PATH="$PWD/License.key" \
  ../../.venv/bin/python -c \
    'import vlearn as v; v.create_gym(with_render=False, with_window=False); v.delete_gym(); print("vsim activation probe succeeded")'
)
```

The last line printed should be `vsim activation probe succeeded`. Then run commands
from the repository root with `uv run --frozen --extra vsim --env-file .env.vsim ...`
(see the main README).
