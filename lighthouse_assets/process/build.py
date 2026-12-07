"""Builds index.html: the process we followed for the lighthouse scene and the process to use next time."""
import html, pathlib
E = html.escape
W, BX, BW, NX, NW = 600, 16, 300, 348, 236

def flow(steps, label):
    y, out = 14, []
    for i, s in enumerate(steps):
        kind = s.get("kind", "step"); lines = s["lines"]; h = 30 + 16 * len(lines)
        notes = s.get("notes", []); nh = sum(22 + 15 * len(n) for n in notes) + 8 * max(0, len(notes) - 1)
        bh = max(h, nh)
        out.append(f'<rect class="b {kind}" x="{BX}" y="{y}" width="{BW}" height="{h}" rx="{18 if kind == "gate" else 6}"/>')
        out.append(f'<text class="t" x="{BX + 14}" y="{y + 21}">{E(s["title"])}</text>')
        if s.get("tag"): out.append(f'<text class="tag" x="{BX + BW - 12}" y="{y + 21}" text-anchor="end">{E(s["tag"])}</text>')
        for k, l in enumerate(lines): out.append(f'<text class="d" x="{BX + 14}" y="{y + 39 + 16 * k}">{E(l)}</text>')
        ny = y
        for n in notes:
            hh = 22 + 15 * len(n)
            out.append(f'<line class="nl" x1="{BX + BW}" y1="{ny + 16}" x2="{NX}" y2="{ny + 16}"/>')
            out.append(f'<rect class="n" x="{NX}" y="{ny}" width="{NW}" height="{hh}" rx="4"/>')
            for k, l in enumerate(n): out.append(f'<text class="{"nt" if k == 0 else "nd"}" x="{NX + 10}" y="{ny + 17 + 15 * k}">{E(l)}</text>')
            ny += hh + 8
        y += bh
        if i < len(steps) - 1:
            lab = steps[i].get("arrow", "")
            out.append(f'<line class="a" x1="{BX + 40}" y1="{y}" x2="{BX + 40}" y2="{y + 30}" marker-end="url(#ah)"/>')
            if lab: out.append(f'<text class="al" x="{BX + 52}" y="{y + 19}">{E(lab)}</text>')
            y += 36
    return (f'<svg viewBox="0 0 {W} {y + 14}" role="img" aria-label="{E(label)}"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs>' + "".join(out) + "</svg>")

DID = [
 dict(title="Runs 1–3: three.js only", tag="3 runs", lines=["Procedural rock, then scanned rock,", "then a depth relief of the photo."], arrow="passed the rubric, fooled nobody",
      notes=[["Judged by rubric, not by eye", "Each run passed its checklist and", "still read as a game render."]]),
 dict(title="Run 4: Blender, photo projected", tag="57 turns · $146", lines=["Photo painted onto the relief, baked,", "shown in three.js with a narrow orbit."], arrow="approved after outside diagnosis",
      notes=[["Sky and sea projected too", "A painted wall from any other angle."], ["Holes and white ridge lines", "More director turns did not find", "the cause. Rendering the exported", "page outside the loop did."]]),
 dict(title="Run 5, round 1: assets from sheets", tag="38 turns · $63", lines=["Six objects, each built alone from", "AI-drawn front, side and top views."], arrow="you rejected the rocks",
      notes=[["Shape and texture in one round", "A good texture hid a wrong shape.", "The sheets disagreed with the photo."]]),
 dict(title="Round 2: rock as grey shape", tag="33 turns · $91", lines=["Closed island fitted to the photo,", "judged from four cameras."], arrow="you approved the grey island",
      notes=[["Recipe followed too literally", "A tutorial's box recipe gave a grid", "of cushions. Two corrections:", "domes first; island, not headland."]]),
 dict(title="Round 3: texture", tag="24 turns · $67", lines=["Free rock textures, colours from the", "photo, cracks traced from the photo."], arrow="you accepted: close enough",
      notes=[["Three passes to get there", "Flat clay look, then cracks and", "contrast, then holes filled by", "reopening the frozen geometry."]]),
 dict(title="Round 4: export and three.js", tag="4 turns · $12", lines=["Bake, one file, live sky and sea."], arrow="in progress",
      notes=[["Export shipped unchecked", "Normal map entirely black; rock cut", "into 8,000 pieces using 11% of the", "texture. Found by measuring the file."], ["Run hit the 99-turn limit", "Two scene turns, then it stopped."]]),
]

IDEAL = [
 dict(kind="gate", title="0 · Decide with the user, before any build", lines=["What is solid (Blender) and what is live (three.js).", "Orbit range. Realism first, or likeness first.", "Turn and cost limit for each round."], arrow="decisions written into the brief"),
 dict(title="1 · References and calibration", lines=["Photo, aerial views of the place, technique notes.", "Camera and horizon fitted; depth relief as a guide."], arrow="guide mesh, never part of the result"),
 dict(title="2 · Shape round, grey only", lines=["Big forms first, detail last. Closed solids.", "Judged from photo view, sides, behind and above."], arrow="four grey renders"),
 dict(kind="gate", title="User checks the grey shapes", lines=["Geometry is frozen after this."], arrow="approved"),
 dict(title="3 · Material round", lines=["Tiling textures in world space, never the photo's", "colours. Photo gives the palette and a crack mask.", "Neutral test light; no sky, no sea."], arrow="four textured renders"),
 dict(kind="gate", title="User checks the textured model", lines=["Last look in Blender before baking."], arrow="approved"),
 dict(kind="check", title="4 · Bake and export, with automatic checks", lines=["Export fails itself unless: few large texture pieces,", "over half the texture used, enough pixels per metre,", "normal map and colour averages in range."], arrow="one file that passed its own checks"),
 dict(title="5 · Live scene in three.js", lines=["Load and light the model first. Then sky, sea, mist,", "shoreline. Judged from orbit views, not just the", "opening view."], arrow="scene page"),
 dict(kind="check", title="6 · Measure outside the loop", lines=["A fault that survives two turns: export the page,", "render and measure it, hide parts one at a time,", "then send the builder an exact fix."], arrow="repeat 5 and 6 until clean"),
 dict(kind="gate", title="User approves the scene", lines=["Then the viewer page, with costs per round."]),
]

CSS = """
:root{--bg:#f4f5f3;--ink:#1c2422;--mute:#5d6966;--line:#c9d0cc;--card:#ffffff;--gate:#0f6e63;--gate-bg:#e2f1ee;--check:#8a5a00;--check-bg:#fbf0d9;--bad:#a23a2a;--bad-bg:#fbeae6;
--display:"Fraunces",Georgia,serif;--body:"IBM Plex Sans",system-ui,sans-serif}/* two columns: what happened, what to do next time */
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#141a19;--ink:#e6ebe9;--mute:#9aa7a3;--line:#34403d;--card:#1c2423;--gate:#5cc7b8;--gate-bg:#16332f;--check:#e0b455;--check-bg:#33290f;--bad:#ef8f7d;--bad-bg:#3a1d18}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#141a19;--ink:#e6ebe9;--mute:#9aa7a3;--line:#34403d;--card:#1c2423;--gate:#5cc7b8;--gate-bg:#16332f;--check:#e0b455;--check-bg:#33290f;--bad:#ef8f7d;--bad-bg:#3a1d18}
*{box-sizing:border-box}html,body{margin:0}body{background:var(--bg);color:var(--ink);font-family:var(--body);font-size:16px;line-height:1.5}
main{max-width:1280px;margin:0 auto;padding:40px 20px 64px}
h1{font-family:var(--display);font-weight:600;font-size:2rem;line-height:1.15;margin:0 0 8px;text-wrap:balance}
.lede{color:var(--mute);max-width:65ch;margin:0 0 28px}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:28px;align-items:start}
figure{margin:0;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:18px 14px 14px;min-width:0}
h2{font-family:var(--display);font-weight:600;font-size:1.3rem;margin:0 4px 2px}
.sub{color:var(--mute);font-size:.9rem;margin:0 4px 10px}
.scroll{overflow-x:auto}svg{display:block;width:100%;min-width:520px;height:auto;color:var(--ink)}
figcaption{color:var(--mute);font-size:.88rem;margin:10px 4px 0;max-width:65ch}
.b{fill:var(--bg);stroke:var(--line);stroke-width:1.2}.b.gate{fill:var(--gate-bg);stroke:var(--gate)}.b.check{fill:var(--check-bg);stroke:var(--check)}
.t{font:600 13px var(--body);fill:var(--ink)}.d{font:12px var(--body);fill:var(--mute)}.tag{font:11px var(--body);fill:var(--mute);font-variant-numeric:tabular-nums}
.a{stroke:currentColor;stroke-width:1.3}.al{font:italic 11.5px var(--body);fill:var(--mute)}
.n{fill:var(--bad-bg);stroke:var(--bad);stroke-width:1}.nl{stroke:var(--bad);stroke-width:1;stroke-dasharray:3 3}.nt{font:600 11.5px var(--body);fill:var(--bad)}.nd{font:11.5px var(--body);fill:var(--ink)}
.key{display:flex;flex-wrap:wrap;gap:8px 18px;margin:0 4px 8px;font-size:.82rem;color:var(--mute)}.key span::before{content:"";display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px;border:1px solid}
.k1::before{background:var(--bad-bg);border-color:var(--bad)}.k2::before{background:var(--gate-bg);border-color:var(--gate);border-radius:6px}.k3::before{background:var(--check-bg);border-color:var(--check)}
h3{font-family:var(--display);font-weight:600;font-size:1.15rem;margin:36px 0 10px}
ol.rules{margin:0;padding-left:1.2em;max-width:70ch}ol.rules li{margin:0 0 8px}ol.rules b{font-weight:600}
"""

RULES = [
 ("Shape, then material, then export, then scene.", "Each is its own round with its own judge. A texture on a wrong shape hides the shape; a scene on a broken export hides the export."),
 ("A person looks between rounds.", "Every time you checked, the direction changed for the better. The loop alone drifted for dozens of turns."),
 ("Anything a script can measure, the script measures.", "The black normal map and the shredded texture layout cost a whole round and would have been caught by five printed numbers."),
 ("Stuck for two turns means stop and measure outside.", "Both big faults of runs 4 and 5 were found by rendering the exported page and changing one thing at a time, not by another instruction."),
 ("Never project the photo's colours onto geometry.", "It looks perfect from one camera and smears from every other. Use the photo for palette, crack lines and position only."),
 ("Solid things in Blender, moving things live.", "Sky, sea, mist and light are shaders in the scene. Baked, they become a painted wall."),
 ("Keep the director's brief short.", "The director was 60% of run 5's cost because every past round stayed in its brief. Replace sections when a round ends; do not append."),
 ("Recipes are suggestions with a scope.", "A tutorial recipe handed over as a rule was applied to everything. Say where it applies and what it must not override."),
]

page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Lighthouse Scene Process</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600&family=IBM+Plex+Sans:ital,wght@0,400;0,600;1,400&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body><main>
<h1>How the lighthouse scene was built, and how to build the next one</h1>
<p class="lede">Left: the path we actually took across five runs, with what went wrong at each stage. Right: the same work as it should run next time, with the checks that would have caught those faults.</p>
<div class="cols">
<figure><h2>What we did</h2><p class="sub">Five runs. Run 4 cost $146; run 5 is at $266 after 99 turns.</p><div class="key"><span class="k1">what went wrong</span></div>
<div class="scroll">{flow(DID, "The process we followed: three runs in three.js only, a Blender run with the photo projected, then a fifth run in four rounds, with the fault found at each stage.")}</div>
<figcaption>Every arrow that ends a stage is a person's decision or a fault found outside the loop. None is the loop finishing on its own.</figcaption></figure>
<figure><h2>What to do next time</h2><p class="sub">One run, six stages, three user checks, two automatic ones.</p><div class="key"><span class="k2">user decides</span><span class="k3">measured automatically</span></div>
<div class="scroll">{flow(IDEAL, "The proposed process: decisions first, references and calibration, a grey shape round, a material round, a checked export, the live scene, and measurement outside the loop, with user approval between rounds.")}</div>
<figcaption>The order is the one run 5 ended up in. What is new is the first box, the automatic checks on the export, and the rule for leaving the loop to measure.</figcaption></figure>
</div>
<h3>The rules behind the right-hand chart</h3>
<ol class="rules">{"".join(f"<li><b>{E(a)}</b> {E(b)}</li>" for a, b in RULES)}</ol>
</main></body></html>"""
pathlib.Path(__file__).with_name("index.html").write_text(page, encoding="utf-8"); print(len(page))
