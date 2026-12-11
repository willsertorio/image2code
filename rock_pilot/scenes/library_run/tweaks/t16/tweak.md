Two changes.
1. Make these light values the starting (default) values of this library scene, so the page opens looking exactly as it does with these values set in the Light panel, and "Reset" returns to them. Store them in scene.json:
{"light_tweaks": {"exposure": 1, "contrast": 0.92, "saturation": 1, "temperature": 0, "ambient": 2.5, "window_daylight": 264, "window_light_dir_deg": 18.9, "window_light_angle_deg": 38.4, "window_light_width_deg": 15, "window_light_edge_softness": 0.47, "window_glow": 0.55, "lamp_light": 0.35, "shadow_strength": 1}}
If the page builder does not yet read every one of these from scene.json as panel defaults, make it do so. The values must mean exactly what the panel sliders mean (same units and ranges), with no rescaling.
2. The "Light" button and its panel must be hidden when the page opens, like the other controls: they appear only when the person presses H, together with the main control bar, and hide again on H.
Keep everything else unchanged.