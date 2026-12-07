"""Harness: runs a pipeline script in Blender's Python. `bpy` is imported first because, with Blender as a
module, `bmesh` and `mathutils` only become importable after it."""
import sys, runpy
import bpy  # noqa: F401
script = sys.argv[1]; sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
