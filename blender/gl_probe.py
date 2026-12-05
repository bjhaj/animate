"""Can this Blender render EEVEE here? Renders the default cube at 64x64 and prints the GPU it used.

    blender -b --factory-startup --python-exit-code 1 -P blender/gl_probe.py -- out.png
Prints "PROBE_OK <vendor> | <renderer> | <version>" on success (llvmpipe = software OpenGL on the CPU).
"""
import sys

import bpy

out = sys.argv[sys.argv.index("--") + 1]
sc = bpy.context.scene
sc.render.engine = "BLENDER_EEVEE"
sc.render.resolution_x = sc.render.resolution_y = 64
sc.render.use_freestyle = True          # pen lines go through the same path in ink_render.py
sc.render.filepath = out
bpy.ops.render.render(write_still=True)
try:
    import gpu
    info = f"{gpu.platform.vendor_get()} | {gpu.platform.renderer_get()} | {gpu.platform.version_get()}"
except Exception as e:  # noqa: BLE001
    info = f"(gpu info unavailable: {e})"
print("PROBE_OK", info)
