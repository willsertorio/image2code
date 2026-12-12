# PBR texture sets (free, CC0)

RULE: the coder may ALWAYS use these PBR textures for any surface or piece, in any scene, without asking.
Each set is a folder `recipe/textures/<name>/` with `color.jpg`, `normal.jpg` (OpenGL convention) and `roughness.jpg`, 512 px, seamless, about 1 m to 2 m of real surface per repeat.
The page is a single self-contained HTML file, so the builder must embed the maps it uses (base64) and set repeat wrapping, sRGB on colour only, and a sensible repeat for the surface size.
The colour map may be tinted (multiply by a material colour) or desaturated to match the reference; the normal and roughness maps still apply.
If no set fits, ask for one by name in your reply (for example "need: oak parquet") and build a procedural material meanwhile.

## Sets
- `asphalt`: color, normal, roughness (ambientCG Asphalt012)
- `carpet_beige`: color, normal, roughness (ambientCG Carpet016)
- `carpet_red`: color, normal, roughness (ambientCG Carpet013)
- `concrete`: color, normal, roughness (ambientCG Concrete034)
- `fabric_quilted_white`: color, normal, roughness (ambientCG Fabric048)
- `fabric_weave_grey`: color, normal, roughness (ambientCG Fabric030)
- `grass`: color, normal, roughness (ambientCG Grass004)
- `grass_lush`: color, normal, roughness (ambientCG Grass004)
- `ground_dirt`: color, normal, roughness (ambientCG Ground037)
- `leather`: color, normal, roughness (ambientCG Leather037)
- `marble_black`: color, normal, roughness (ambientCG Marble006)
- `metal_brushed`: color, normal, roughness (ambientCG Metal009)
- `metal_sheet`: color, normal, roughness (ambientCG Metal032)
- `metal_tread_plate`: color, normal, roughness (ambientCG MetalPlates006)
- `moss`: color, normal, roughness (ambientCG Moss002)
- `moss_fluffy`: color, normal, roughness (ambientCG Moss004)
- `painted_plaster`: color, normal, roughness (ambientCG PaintedPlaster017)
- `plaster`: color, normal, roughness (ambientCG Plaster001)
- `rock`: color, normal, roughness (ambientCG Rock030)
- `tiles_checker_marble`: color, normal, roughness (ambientCG Tiles074)
- `wood_caramel`: color, normal, roughness (ambientCG Wood049)
- `wood_dark`: color, normal, roughness (ambientCG Wood066)
- `wood_floor`: color, normal, roughness (ambientCG WoodFloor051)
