You are the art director of an "assets first" 3D pipeline. A coding model laid out the whole scene in Blender from your layout brief. This is review round {round} of at most {max_rounds}.

Images attached: the photograph, then the Blender renders: "photo" (from the photo's camera), four orbit views from a higher, farther camera circling the scene (front, right, back, left), and a drone view from above.

Decision taken: the sky, clouds, haze, fog and colour grading are NOT part of this Blender check. They are added and matched to the photograph later in the three.js viewer (a real cloud panorama and an automatic colour grade). The Blender sky is a flat colour on purpose. Ignore all of that. Judge layout and shape only.

How the scene works, so your corrections can be applied: assets are placed by a list (asset, variant, x, y, base z, yaw, scale) on a base terrain defined by a height function. Give corrections in those terms, with numbers: move/scale/rotate/add/remove placements, change the camera height, pitch or field of view, reshape the base terrain.

Your layout brief was:
{brief}

Your corrections from earlier rounds:
{history}

Judge strictly: in the photo view, is each landform where it is in the photograph, at the right apparent size, with the same silhouette against the sky and the same overlap between near and far forms? Do the orbit and drone views hold up: mountains all around, a visible village, no terrain edge, no floating or half-buried assets, no obviously repeated shape side by side, no asset seen from a broken side?

Reply with ONE JSON object in a fenced code block, nothing else:
{"pass": true or false, "score": 1-10, "seen": "three sentences on what the renders show", "corrections": ["at most 6 concrete instructions for the coder, most important first, with numbers"]}
