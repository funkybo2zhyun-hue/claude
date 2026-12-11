// 하늘을 달리다 chorus test - AE composite of Blender layers
// Run: AfterFX.exe -noui -r haneul_ae.jsx   (BASE folder written by the runner into haneul_ae_base.txt next to this file)
(function () {
    var here = File($.fileName).parent;
    var bf = new File(here.fsName + "/haneul_ae_base.txt"); bf.open("r"); var BASE = bf.readln(); bf.close();
    var LOG = new File(BASE + "/ae_log.txt"); LOG.open("w");
    function log(s) { LOG.writeln(s); }
    app.beginSuppressDialogs();
    try {
        if (app.project) { app.project.close(CloseOptions.DO_NOT_SAVE_CHANGES); }
        app.newProject();
        var vf = new File(BASE + "/blender/vp.json"); vf.open("r"); var vp = eval("(" + vf.read() + ")"); vf.close();
        var W = 2640, H = 960, FPS = 60, NF = vp.NF, DUR = NF / FPS;
        var VX = vp.vp_x, VY = vp.vp_y;
        log("VP " + VX + "," + VY + " NF " + NF);
        var comp = app.project.items.addComp("haneul_chorus_test", W, H, 1, DUR, FPS);
        comp.motionBlur = false;

        function importSeq(name) {
            var f = new File(BASE + "/blender/" + name + "/f_0000.png");
            var io = new ImportOptions(f); io.sequence = true; io.forceAlphabetical = true;
            var it = app.project.importFile(io);
            it.mainSource.conformFrameRate = FPS;
            try { it.mainSource.alphaMode = AlphaMode.STRAIGHT; } catch (e) { log("alpha " + String(e)); }
            it.name = name; return it;
        }
        function fx(layer, match, disp) {
            var p = layer.property("ADBE Effect Parade");
            try { return p.addProperty(match); } catch (e) {
                if (disp) { try { return p.addProperty(disp); } catch (e2) { log("FX fail " + match + "/" + disp + ": " + String(e2)); } }
                else log("FX fail " + match + ": " + String(e));
            }
            return null;
        }
        function setp(eff, names, val) {   // try several property names
            if (!eff) return;
            for (var i = 0; i < names.length; i++) {
                try { eff.property(names[i]).setValue(val); return; } catch (e) { log("  set " + names[i] + " -> " + String(e)); }
            }
            log("prop fail " + eff.name + " " + names.join("|"));
        }
        function dumpProps(eff) {
            if (!eff) return; var s = "PROPS " + eff.matchName + ": ";
            for (var i = 1; i <= eff.numProperties; i++) { try { s += i + "=" + eff.property(i).name + "(" + eff.property(i).matchName + "); "; } catch (e) {} }
            log(s);
        }
        function deepGlow(layer, radius, exposure) {
            var g = fx(layer, "Deep Glow 2", "Deep Glow 2");
            if (!g) g = fx(layer, "Deep Glow", "Deep Glow");
            if (g) { dumpProps(g); setp(g, ["Radius", "반경"], radius); setp(g, ["Exposure", "노출"], exposure); log("DeepGlow on " + layer.name); return g; }
            var b = fx(layer, "ADBE Glo2"); setp(b, ["ADBE Glo2-0003"], radius); setp(b, ["ADBE Glo2-0004"], 1.0); log("built-in Glow on " + layer.name);
            return b;
        }

        // 1 sky gradient (deep blue top -> pale at horizon)
        var sky = comp.layers.addSolid([1, 1, 1], "sky", W, H, 1, DUR);
        var r = fx(sky, "ADBE Ramp");
        setp(r, ["ADBE Ramp-0001"], [W / 2, 0]);
        setp(r, ["ADBE Ramp-0002"], [0.13, 0.33, 0.86]);
        setp(r, ["ADBE Ramp-0003"], [W / 2, VY + 40]);
        setp(r, ["ADBE Ramp-0004"], [0.68, 0.83, 1.0]);

        // 2 light rays from the source: fractal noise stretched -> polar coords, cycle evolution = exact loop
        var rays = comp.layers.addSolid([0, 0, 0], "rays", W * 2, W * 2, 1, DUR);
        rays.property("ADBE Transform Group").property("ADBE Position").setValue([VX, VY]);
        var fn = fx(rays, "ADBE Fractal Noise");
        dumpProps(fn);
        setp(fn, ["ADBE Fractal Noise-0004", "Contrast", "대비"], 160);
        setp(fn, ["ADBE Fractal Noise-0005", "Brightness", "명도", "밝기"], -45);
        var tr = null; try { tr = fn.property("Transform") || fn.property("변형"); } catch (e) {}
        if (!tr) { try { tr = fn.property(5); } catch (e) {} }
        if (true) {
            setp(fn, ["ADBE Fractal Noise-0009", "Uniform Scaling", "균일 비율", "균일 크기 조정"], false);
            setp(fn, ["ADBE Fractal Noise-0011", "Scale Width", "폭 비율", "비율 폭"], 6);
            setp(fn, ["ADBE Fractal Noise-0012", "Scale Height", "높이 비율", "비율 높이"], 3000); }
        setp(fn, ["ADBE Fractal Noise-0025", "Cycle Evolution", "에볼루션 순환", "순환 에볼루션"], true);
        setp(fn, ["ADBE Fractal Noise-0026", "Cycle (in Revolutions)", "순환(회전)", "순환 (회전수)"], 1);
        try { var ev = fn.property("ADBE Fractal Noise-0023"); ev.expression = "time/" + DUR + "*360"; } catch (e) { log("evo " + String(e)); }
        var pc = fx(rays, "ADBE Polar Coordinates");
        dumpProps(pc);
        setp(pc, ["ADBE Polar Coordinates-0001", "Interpolation", "보간"], 1);
        setp(pc, ["ADBE Polar Coordinates-0002", "Type of Conversion", "변환 유형"], 2);
        rays.blendingMode = BlendingMode.SCREEN;
        rays.property("ADBE Transform Group").property("ADBE Opacity").setValue(55);
        // radial falloff mask
        var m = rays.property("ADBE Mask Parade").addProperty("ADBE Mask Atom");
        var sh = new Shape(); var R = 1500, k = 0.5523;
        var cx = W, cy = W;
        sh.vertices = [[cx, cy - R], [cx + R, cy], [cx, cy + R], [cx - R, cy]];
        sh.inTangents = [[-R * k, 0], [0, -R * k], [R * k, 0], [0, R * k]];
        sh.outTangents = [[R * k, 0], [0, R * k], [-R * k, 0], [0, -R * k]];
        sh.closed = true; m.property("ADBE Mask Shape").setValue(sh); m.property("ADBE Mask Feather").setValue([1300, 1300]);

        // 3 source glow core
        var sun = comp.layers.addSolid([1, 1, 1], "source", W, H, 1, DUR);
        var sr = fx(sun, "ADBE Ramp");
        setp(sr, ["ADBE Ramp-0001"], [VX, VY]); setp(sr, ["ADBE Ramp-0002"], [1, 0.98, 0.92]);
        setp(sr, ["ADBE Ramp-0003"], [VX + 420, VY]); setp(sr, ["ADBE Ramp-0004"], [0, 0, 0]);
        try { sr.property("ADBE Ramp-0005").setValue(2); } catch (e) { log("radial " + String(e)); }   // radial
        sun.blendingMode = BlendingMode.SCREEN;
        sun.property("ADBE Transform Group").property("ADBE Opacity").expression = "85 + 10*Math.sin(time/" + DUR + "*Math.PI*2*3)";
        deepGlow(sun, 260, 0.6);

        // 4 clouds
        var cl = comp.layers.add(importSeq("clouds"));
        // 5 rainbow road (glow)
        var rd = comp.layers.add(importSeq("road"));
        deepGlow(rd, 90, 0.35);
        // 6 streaks + sparks (add)
        var st = comp.layers.add(importSeq("streaks"));
        st.blendingMode = BlendingMode.ADD;
        deepGlow(st, 40, 0.5);
        // 7 finish: gentle vibrance + highlight bloom
        var adj = comp.layers.addSolid([1, 1, 1], "finish", W, H, 1, DUR); adj.adjustmentLayer = true;
        var vb = fx(adj, "ADBE Vibrance"); setp(vb, ["ADBE Vibrance-0001"], 18);

        // render queue -> lossless with alpha off, default template; output path set
        var rq = app.project.renderQueue.items.add(comp);
        var om = rq.outputModule(1);
        var TL = om.templates; log("TEMPLATES " + TL.join(" | ")); var pick = null; var pref = [/ProRes 422 HQ/i, /^Lossless$/i, /^손실 없음$/, /무손실/, /ProRes/i]; for (var pi = 0; pi < pref.length && !pick; pi++) { for (var ti = 0; ti < TL.length; ti++) { if (pref[pi].test(TL[ti])) { pick = TL[ti]; break; } } } if (pick) { try { om.applyTemplate(pick); log("template " + pick); } catch (e) { log("tmpl " + String(e)); } }
        om.file = new File(BASE + "/ae_out/haneul_chorus_test" + (pick && /ProRes/i.test(pick) ? ".mov" : ".avi"));
        app.project.save(new File(BASE + "/haneul_chorus_test.aep"));
        log("SAVED");
    } catch (err) {
        log("ERROR " + err.toString() + " line " + err.line);
    }
    app.endSuppressDialogs(false);
    LOG.close();
    app.quit();
})();
