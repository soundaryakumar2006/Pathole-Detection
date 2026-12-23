import cv2
import numpy as np
import tkinter as tk
import os

from tkinter import filedialog, messagebox
from PIL import Image, ImageTk


class PotholeEngine:
    """Pure OpenCV/NumPy pothole detector (no GUI) so it can be tested alone."""

    def _init_(self, debug=False):
        self.debug = debug

    # ---------- helpers ----------
    @staticmethod
    def ell(k):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    @staticmethod
    def fill_holes(mask):
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = np.zeros_like(mask)
        cv2.drawContours(out, cnts, -1, 255, -1)
        return out

    @staticmethod
    def smooth_contour(contour, window_size=15):
        pts = contour[:, 0, :].astype(np.float32)
        n = len(pts)
        if n < window_size * 2:
            eps = 0.01 * cv2.arcLength(contour, True)
            return cv2.approxPolyDP(contour, eps, True)
        pad = window_size // 2
        padded = np.vstack([pts[-pad:], pts, pts[:pad]])
        k = np.ones(window_size, np.float32) / window_size
        xs = np.convolve(padded[:, 0], k, mode="valid")
        ys = np.convolve(padded[:, 1], k, mode="valid")
        return np.stack([xs, ys], 1).astype(np.int32).reshape((-1, 1, 2))

    # ---------- feature maps ----------
    def feature_maps(self, bgr, gray):
        blurred = cv2.GaussianBlur(gray, (9, 9), 0)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(blurred)
        bh = cv2.max(
            cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, self.ell(45)),
            cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, self.ell(95)))
        g = gray.astype(np.float32)
        hp = g - cv2.GaussianBlur(g, (0, 0), 2)
        tex = np.sqrt(cv2.GaussianBlur(hp ** 2, (0, 0), 6))
        lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (0, 0), 4),
                           cv2.COLOR_BGR2LAB).astype(np.float32)
        # thin-structure response (rim shadows / cracks)
        thin = cv2.max(
            cv2.morphologyEx(cv2.GaussianBlur(gray, (5, 5), 0), cv2.MORPH_BLACKHAT, self.ell(15)),
            cv2.morphologyEx(cv2.GaussianBlur(gray, (5, 5), 0), cv2.MORPH_BLACKHAT, self.ell(35)))
        return dict(blurred=blurred, enhanced=enhanced, bh=bh, tex=tex,
                    lab=lab, thin=thin.astype(np.float32))

    # ---------- candidate generators ----------
    def candidates_dark_water(self, fm, road):
        """Original detector: dark cavity rims + water-filled puddles."""
        blurred, bh = fm["blurred"], fm["bh"]
        h, w = blurred.shape
        w_area = h * w
        _, dark = cv2.threshold(bh, 26, 255, cv2.THRESH_BINARY)
        dark = cv2.bitwise_and(dark, road)

        gf = blurred.astype(np.float32)
        m = cv2.blur(gf, (15, 15))
        sq = cv2.blur(gf ** 2, (15, 15))
        std = np.sqrt(np.maximum(sq - m ** 2, 0))
        smooth = np.uint8(std < 6.5) * 255
        smooth = cv2.erode(cv2.bitwise_and(smooth, road), self.ell(9))
        rim_zone = cv2.dilate(dark, self.ell(29))
        wc, _ = cv2.findContours(smooth, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        water = np.zeros_like(blurred)
        for c in wc:
            a = cv2.contourArea(c)
            if a < w_area * 0.004 or a > w_area * 0.40:
                continue
            t = np.zeros_like(blurred)
            cv2.drawContours(t, [c], -1, 255, -1)
            if cv2.countNonZero(cv2.bitwise_and(t, rim_zone)) / float(a) > 0.12:
                cv2.drawContours(water, [c], -1, 255, -1)

        comb = cv2.bitwise_or(dark, water)
        comb = cv2.morphologyEx(comb, cv2.MORPH_CLOSE, self.ell(33), iterations=2)
        comb = cv2.morphologyEx(comb, cv2.MORPH_OPEN, self.ell(11))
        cnts, _ = cv2.findContours(comb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in cnts:
            hull = cv2.convexHull(c)
            m = np.zeros_like(blurred)
            cv2.drawContours(m, [hull], -1, 255, -1)
            out.append(("dark/water", m))
        return out

    def candidates_rim_ring(self, gray, road, sens):
        """Closed dark rim (crumbled edge) compared with the local road surface.
        Great for water-filled / shadow-rimmed potholes. Returns scored masks."""
        h, w = gray.shape
        g = gray.astype(np.float32)
        local = cv2.GaussianBlur(g, (0, 0), 3)
        bg = cv2.GaussianBlur(g, (0, 0), max(15, max(h, w) / 25.0))
        out = []
        for thr in (22, 16, 11):
            dk = np.uint8((bg - local) > thr) * 255
            dk = cv2.bitwise_and(dk, road)
            dk = cv2.morphologyEx(dk, cv2.MORPH_OPEN, self.ell(3))
            closed = cv2.morphologyEx(dk, cv2.MORPH_CLOSE, self.ell(21), iterations=2)
            cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                a = cv2.contourArea(c)
                if a < h * w * 0.02 or a > h * w * 0.55:
                    continue
                m = np.zeros_like(gray)
                cv2.drawContours(m, [c], -1, 255, -1)
                hull_a = cv2.contourArea(cv2.convexHull(c)) + 1e-6
                if a / hull_a < 0.80:
                    continue
                # the filled area must be mostly EMPTY of rim pixels (a ring, not a blob)
                inner = cv2.erode(m, self.ell(max(9, int(0.08 * min(h, w)))))
                if cv2.countNonZero(inner) < 200:
                    continue
                if cv2.countNonZero(cv2.bitwise_and(dk, inner)) / float(cv2.countNonZero(inner)) > 0.25:
                    continue
                # how much of the outline is really backed by rim pixels?
                edge = cv2.subtract(m, cv2.erode(m, self.ell(3)))
                near = cv2.dilate(dk, self.ell(11))
                cov = cv2.countNonZero(cv2.bitwise_and(edge, near)) / float(cv2.countNonZero(edge) + 1e-6)
                # does the outline touch the image border?
                border = np.zeros_like(m)
                border[:3, :] = border[-3:, :] = 255
                border[:, :3] = border[:, -3:] = 255
                if cv2.countNonZero(cv2.bitwise_and(edge, border)) > 0.15 * cv2.countNonZero(edge):
                    continue
                need = 0.80 - 0.15 * sens
                if cov >= need:
                    out.append((3.0 + cov, "rim ring", m))
        return out

    def candidates_water_rays(self, gray, road, sens):
        """Finds a smooth, compact pool (water) and measures the dark crumbled rim
        around it with rays. Median-filtering the radii ignores cracks that touch
        the rim, so the outline follows the real pothole edge."""
        h, w = gray.shape
        blurred = cv2.GaussianBlur(gray, (9, 9), 0)
        gf = blurred.astype(np.float32)
        m = cv2.blur(gf, (15, 15))
        std = np.sqrt(np.maximum(cv2.blur(gf * 2, (15, 15)) - m * 2, 0))
        smooth = np.uint8(std < 7.5) * 255
        loose = np.uint8(std < 11.0) * 255
        smooth = cv2.bitwise_and(smooth, road)
        smooth = cv2.morphologyEx(smooth, cv2.MORPH_OPEN, self.ell(9))
        smooth = cv2.morphologyEx(smooth, cv2.MORPH_CLOSE, self.ell(15))
        loose = cv2.bitwise_and(loose, road)

        local = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 3)
        bg = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), max(15, max(h, w) / 25.0))
        dk = np.uint8((bg - local) > (16 - 4 * sens)) * 255

        out = []
        n, lab, st, cen = cv2.connectedComponentsWithStats(smooth)
        for i in range(1, n):
            area = st[i, cv2.CC_STAT_AREA]
            if area < h * w * 0.012 or area > h * w * 0.40:
                continue
            blob = self.fill_holes(np.uint8(lab == i) * 255)
            # grow into slightly rougher water (e.g. muddy / brown part of the pool)
            req0 = np.sqrt(area / np.pi)
            grow = cv2.dilate(blob, self.ell(int(0.5 * req0) | 1))
            ext = cv2.bitwise_or(blob, cv2.bitwise_and(loose, grow))
            ext = cv2.morphologyEx(ext, cv2.MORPH_OPEN, self.ell(13))
            ext = cv2.morphologyEx(ext, cv2.MORPH_CLOSE, self.ell(25))
            ne, el, es, _ = cv2.connectedComponentsWithStats(ext)
            ov = [j for j in range(1, ne) if np.count_nonzero((el == j) & (blob > 0)) > 0.3 * area]
            if ov:
                j = max(ov, key=lambda t: es[t, cv2.CC_STAT_AREA])
                big = self.fill_holes(np.uint8(el == j) * 255)
                bc = max(cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                         key=cv2.contourArea)
                if cv2.contourArea(bc) / (cv2.contourArea(cv2.convexHull(bc)) + 1e-6) >= 0.88 \
                        and cv2.countNonZero(big) < h * w * 0.40:
                    blob = big
            cnt = max(cv2.findContours(blob, cv2.RETR_EXTERNAL,
                      cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
            ba = cv2.contourArea(cnt)
            if ba / (cv2.contourArea(cv2.convexHull(cnt)) + 1e-6) < 0.85:
                continue
            x, y, bw, bh_ = cv2.boundingRect(cnt)
            if bw / float(bh_) > 7 or bh_ / float(bw) > 7:
                continue
            if x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh_ >= h - 2:
                continue
            M = cv2.moments(cnt)
            cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
            req = np.sqrt(ba / np.pi)

            N = 96
            th = np.linspace(0, 2 * np.pi, N, endpoint=False)
            rr = np.arange(0, int(max(req * 2.2, max(bw, bh_) * 1.1)))
            xs = np.clip((cx + np.outer(np.cos(th), rr)).astype(int), 0, w - 1)
            ys = np.clip((cy + np.outer(np.sin(th), rr)).astype(int), 0, h - 1)
            inblob = blob[ys, xs] > 0
            isdk = dk[ys, xs] > 0
            radii = np.zeros(N)
            r0s = np.zeros(N)
            found = np.zeros(N, bool)
            for k in range(N):
                # last blob pixel along the ray = water edge
                idx = np.where(inblob[k])[0]
                r0 = idx.max() if len(idx) else int(req)
                r0s[k] = r0
                end = r0
                win = int(max(1.4 * req, 0.8 * r0))      # how far out a rim may sit
                start = r0 + 2
                stop = min(len(rr) - 1, r0 + win)
                seg = isdk[k, start:stop + 1].astype(np.uint8)
                if seg.size:
                    # close tiny gaps, then keep the THICKEST dark run (the crumbled rim;
                    # cracks are thinner)
                    seg = np.convolve(seg, np.ones(5), mode="same") > 0
                    d = np.diff(np.concatenate([[0], seg.astype(int), [0]]))
                    st_ = np.where(d == 1)[0]
                    en_ = np.where(d == -1)[0]
                    good = [(a_, b_) for a_, b_ in zip(st_, en_) if b_ - a_ >= 8]
                    if good:
                        a_, b_ = max(good, key=lambda ab: ab[1] - ab[0])
                        end = start + b_ - 3
                        found[k] = True
                radii[k] = end
            cov = found.mean()
            if self.debug: print("rays", found.astype(int).tolist(), [int(x) for x in radii[::8]], "req", int(req))
            if self.debug: print("water blob cov", round(cov,2), round(area/(h*w),3))
            if cov < 0.65 - 0.20 * sens:
                continue
            # work with the rim/water ratio so the filtering follows the ellipse shape
            ratio = radii / np.maximum(r0s, 1.0)
            if 3 <= found.sum() < N:
                fi = np.where(found)[0]
                ratio = np.interp(np.arange(N), np.concatenate([fi - N, fi, fi + N]),
                                  np.concatenate([ratio[fi]] * 3))
            ext = np.concatenate([ratio[-6:], ratio, ratio[:6]])
            ratio = np.array([np.median(ext[j:j + 13]) for j in range(N)])
            ext = np.concatenate([ratio[-4:], ratio, ratio[:4]])
            ratio = np.convolve(ext, np.ones(9) / 9, mode="valid")[:N]
            ext = np.concatenate([r0s[-4:], r0s, r0s[:4]])
            r0sm = np.convolve(ext, np.ones(9) / 9, mode="valid")[:N]
            sm = r0sm * np.maximum(ratio, 1.0)
            pts = np.stack([cx + sm * np.cos(th), cy + sm * np.sin(th)], 1).astype(np.int32)
            mk = np.zeros_like(gray)
            cv2.fillPoly(mk, [pts.reshape(-1, 1, 2)], 255)
            fa = cv2.countNonZero(mk) / float(h * w)
            if fa < 0.02 or fa > 0.55:
                continue
            out.append((2.8 + 0.5 * cov, "water+rim", mk))
        # a real pool has a clearly better-defined rim than a smooth patch of road
        if out:
            best = max(o[0] for o in out)
            out = [o for o in out if o[0] >= best - 0.05]
        return out

    def candidates_clusters(self, fm, road, bgr):
        """Colour + texture clustering: finds the rough 'gravel/dirt' interior."""
        h, w = road.shape
        sc = 320.0 / max(h, w)
        sc = min(sc, 1.0)
        lab = cv2.resize(fm["lab"], (0, 0), fx=sc, fy=sc)
        tex = cv2.resize(fm["tex"], (0, 0), fx=sc, fy=sc)
        sh, sw = tex.shape
        F = np.dstack([lab[:, :, 0] * 0.5, lab[:, :, 1] * 3,
                       lab[:, :, 2] * 3, tex * 2]).reshape(-1, 4)
        F = (F - F.mean(0)) / (F.std(0) + 1e-6)
        F = F.astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.2)
        cv2.setRNGSeed(7)
        out = []
        for K in (3, 4, 5):
            _, lb, _ = cv2.kmeans(F, K, None, crit, 2, cv2.KMEANS_PP_CENTERS)
            lb = lb.reshape(sh, sw).astype(np.uint8)
            lb = cv2.resize(lb, (w, h), interpolation=cv2.INTER_NEAREST)
            for k in range(K):
                m = np.uint8(lb == k) * 255
                m = cv2.bitwise_and(m, road)
                m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.ell(9))
                m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.ell(21))
                n, comp, st, _ = cv2.connectedComponentsWithStats(m)
                for i in range(1, n):
                    if st[i, cv2.CC_STAT_AREA] < h * w * 0.02:
                        continue
                    cm = self.fill_holes(np.uint8(comp == i) * 255)
                    out.append((f"cluster K{K}", cm))
        return out

    # ---------- scoring ----------
    def score(self, mask, fm, road):
        h, w = mask.shape
        area = cv2.countNonZero(mask)
        ring = cv2.subtract(cv2.dilate(mask, self.ell(41)), cv2.dilate(mask, self.ell(7)))
        ring = cv2.bitwise_and(ring, road)
        inner = cv2.erode(mask, self.ell(9))
        if cv2.countNonZero(ring) < 200 or cv2.countNonZero(inner) < 100:
            return None
        tex_in = fm["tex"][inner > 0].mean()
        tex_out = fm["tex"][ring > 0].mean() + 1e-6
        L = fm["lab"][:, :, 0]
        L_in, L_out = L[inner > 0].mean(), L[ring > 0].mean() + 1e-6
        edge = cv2.subtract(cv2.dilate(mask, self.ell(9)), cv2.erode(mask, self.ell(9)))
        # border contact
        border = np.zeros_like(mask)
        border[:3, :] = border[-3:, :] = 255
        border[:, :3] = border[:, -3:] = 255
        touch = cv2.countNonZero(cv2.bitwise_and(cv2.dilate(mask, self.ell(5)), border))
        perim = cv2.arcLength(max(cv2.findContours(mask, cv2.RETR_EXTERNAL,
                              cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea), True)
        thin = fm["thin"]
        rim = thin[edge > 0].mean() / (thin[road > 0].mean() + 1e-6)
        cnt = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                  key=cv2.contourArea)
        hull_a = cv2.contourArea(cv2.convexHull(cnt)) + 1e-6
        return dict(area=area / float(h * w), tex=tex_in / tex_out,
                    dark=L_out / (L_in + 1e-6), rim=rim,
                    border=touch / max(perim, 1.0),
                    solidity=cv2.contourArea(cnt) / hull_a)

    def accept(self, s, sens):
        """sens in [0..1]; higher = more permissive."""
        if s is None:
            return False, 0
        if not (0.02 <= s["area"] <= 0.50) or s["solidity"] < 0.62:
            return False, 0
        if s["border"] > 0.35:
            return False, 0
        t_rim = 1.45 - 0.3 * sens
        t_tex = 1.30 - 0.35 * sens
        t_dark = 1.12 - 0.20 * sens
        ok_rim = s["rim"] >= t_rim
        # rough interior (loose gravel / crumbled asphalt) is the key cue for clusters
        ok_look = (s["tex"] >= t_tex) or (s["dark"] >= t_dark * 1.15 and s["tex"] >= 1.0)
        sc = s["rim"] + s["tex"] + s["dark"] + 0.5 * s["solidity"]
        return ok_rim and ok_look, sc

    # ---------- GrabCut refinement ----------
    def refine_with_grabcut(self, bgr, rough):
        h, w = rough.shape
        gc = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
        gc[cv2.dilate(rough, self.ell(45)) == 0] = cv2.GC_BGD
        gc[rough == 255] = cv2.GC_PR_FGD
        core = cv2.erode(rough, self.ell(25))
        if cv2.countNonZero(core) > 100:
            gc[core == 255] = cv2.GC_FGD
        bg = np.zeros((1, 65), np.float64)
        fg = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(bgr, gc, None, bg, fg, 4, cv2.GC_INIT_WITH_MASK)
            ref = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        except cv2.error:
            return rough
        ref = cv2.morphologyEx(ref, cv2.MORPH_OPEN, self.ell(7))
        ref = cv2.morphologyEx(ref, cv2.MORPH_CLOSE, self.ell(15))
        ref = self.fill_holes(ref)
        # keep the largest blob only
        n, comp, st, _ = cv2.connectedComponentsWithStats(ref)
        if n <= 1:
            return rough
        best = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
        ref = np.uint8(comp == best) * 255
        # safety: if GrabCut collapsed or exploded, keep the rough mask
        ra, oa = cv2.countNonZero(ref), cv2.countNonZero(rough)
        if ra < 0.5 * oa or ra > 1.6 * oa:
            return rough
        return ref

    # ---------- main entry ----------
    def detect(self, bgr, gray, road, sensitivity=0.5, seeds=()):
        """Returns list of dicts: {contour (orig-res, smoothed), area, source, conf}."""
        H, W = gray.shape
        scale = min(1.0, 800.0 / max(H, W))
        if scale < 1.0:
            wb = cv2.resize(bgr, (0, 0), fx=scale, fy=scale)
            wg = cv2.resize(gray, (0, 0), fx=scale, fy=scale)
            wr = cv2.resize(road, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        else:
            wb, wg, wr = bgr, gray, road
        wh, ww = wg.shape
        w_area = wh * ww
        fm = self.feature_maps(wb, wg)

        pool = []   # (score, source, mask)
        # 1) original dark / water detector (same filters as before)
        for src, m in self.candidates_dark_water(fm, wr):
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            c = cnts[0]
            area = cv2.contourArea(c)
            x, y, w, h = cv2.boundingRect(c)
            if area < w_area * 0.004 or area > w_area * 0.45 or w < 35 or h < 35:
                continue
            if w > ww * 0.90 and h < wh * 0.25:
                continue
            ar = w / float(h)
            if ar < 0.35 or ar > 2.8:
                continue
            perim = cv2.arcLength(c, True)
            if perim == 0 or 4 * np.pi * area / perim ** 2 < 0.30:
                continue
            pool.append((2.0 + area / w_area, src, m))

        # 1b) closed dark-rim ring detector (water-filled / shadow-rimmed potholes)
        for sc, src, m in self.candidates_rim_ring(wg, wr, sensitivity):
            pool.append((sc, src, m))

        # 1c) water pool + rim measured by rays (handles rims joined to cracks)
        for sc, src, m in self.candidates_water_rays(wg, wr, sensitivity):
            pool.append((sc, src, m))

        # 2) colour/texture cluster detector (finds dry rough potholes)
        for src, m in self.candidates_clusters(fm, wr, wb):
            s = self.score(m, fm, wr)
            ok, sc = self.accept(s, sensitivity)
            if self.debug:
                print(src, s, ok)
            if ok:
                pool.append((sc, src, m))

        # 3) manual seeds: best cluster component containing the click
        for (sx, sy) in seeds:
            px, py = int(sx * scale), int(sy * scale)
            best = None
            for src, m in self.candidates_clusters(fm, wr, wb):
                if m[min(py, wh - 1), min(px, ww - 1)] == 0:
                    continue
                a = cv2.countNonZero(m) / float(w_area)
                if a > 0.5:
                    continue
                s = self.score(m, fm, wr)
                sc = (s["rim"] + s["tex"]) if s else 0
                if best is None or sc > best[0]:
                    best = (sc, "manual", m)
            if best is None:
                m = np.zeros_like(wg)
                cv2.circle(m, (px, py), int(0.12 * max(wh, ww)), 255, -1)
                best = (9.0, "manual", m)
            pool.append((9.0, best[1], best[2]))

        pool.sort(key=lambda t: -t[0])
        kept = []
        for sc, src, m in pool:
            ma = cv2.countNonZero(m)
            dup = False
            for _, _, km in kept:
                inter = cv2.countNonZero(cv2.bitwise_and(m, km))
                if inter / float(min(ma, cv2.countNonZero(km)) + 1e-6) > 0.55:
                    dup = True
                    break
            if not dup:
                kept.append((sc, src, m))
        kept = kept[:5]

        results = []
        for sc, src, m in kept:
            if src in ("rim ring", "water+rim"):
                k = max(15, int(0.07 * min(m.shape)))
                ref = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.ell(k))   # trim bumps
                if cv2.countNonZero(ref) < 0.6 * cv2.countNonZero(m):
                    ref = m            # the rim itself is the boundary
            else:
                ref = self.refine_with_grabcut(wb, m)
            cnts, _ = cv2.findContours(ref, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            c = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(c) < w_area * 0.003:
                continue
            oc = (c.astype(np.float32) / scale).astype(np.int32)
            sm = self.smooth_contour(oc, 19)
            area = cv2.contourArea(sm)
            if area < H * W * 0.003:
                continue
            results.append(dict(contour=sm, area=area, source=src, conf=sc))
        return results


class RoadCrackDetection:

    def __init__(self, root):

        self.root = root
        self.root.title("Road Crack & Pothole Detection")
        self.root.geometry("1200x850")

        self.img = None
        self.image_path = None
        self.manual_seeds = []      # (x, y) in original-image pixels
        self.thumb_scale = 1.0
        self.engine = PotholeEngine()

        self.base_folder = os.path.dirname(os.path.abspath(__file__))
        self.output_folder = os.path.join(self.base_folder, "output_images")
        os.makedirs(self.output_folder, exist_ok=True)

        tk.Label(
            root, text="ROAD CRACK & POTHOLE DETECTION",
            font=("Arial", 24, "bold")
        ).pack(pady=15)

        tk.Button(
            root, text="Upload Road Image",
            font=("Arial", 12), command=self.upload_image
        ).pack(pady=10)

        self.image_frame = tk.Frame(root)
        self.image_frame.pack(pady=20)

        self.original_label = tk.Label(
            self.image_frame, text="Original Image", font=("Arial", 14)
        )
        self.original_label.grid(row=0, column=0, padx=20)
        self.original_label.bind("<Button-1>", self.on_click_image)

        self.result_label = tk.Label(
            self.image_frame, text="Detected Cracks and Potholes",
            font=("Arial", 14)
        )
        self.result_label.grid(row=0, column=1, padx=20)

        # ---- extra controls ----
        controls = tk.Frame(root)
        controls.pack(pady=5)

        tk.Label(controls, text="Pothole sensitivity:",
                 font=("Arial", 11)).grid(row=0, column=0, padx=5)
        self.sensitivity = tk.Scale(
            controls, from_=0, to=100, orient=tk.HORIZONTAL, length=220
        )
        self.sensitivity.set(50)
        self.sensitivity.grid(row=0, column=1, padx=5)

        tk.Button(
            controls, text="Clear marked potholes",
            command=self.clear_seeds
        ).grid(row=0, column=2, padx=15)

        self.hint = tk.Label(
            root,
            text="Tip: if a pothole is missed, click on it in the ORIGINAL image "
                 "to mark it, then press detect again.",
            font=("Arial", 10), fg="gray30"
        )
        self.hint.pack()

        tk.Button(
            root, text="DETECT CRACKS & POTHOLES",
            font=("Arial", 14, "bold"), command=self.detect_cracks
        ).pack(pady=12)

        self.stats = tk.Label(
            root, text="Upload an image to begin", font=("Arial", 12)
        )
        self.stats.pack(pady=10)

    # --------------------------------
    # UPLOAD IMAGE
    # --------------------------------

    def upload_image(self):

        path = filedialog.askopenfilename(
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff")]
        )

        if not path:
            return

        self.image_path = path
        self.img = cv2.imread(path)

        if self.img is None:
            messagebox.showerror("Error", "Unable to read image.")
            return

        self.manual_seeds = []
        self.display_image(self.img, self.original_label)

        self.result_label.config(image="", text="Detected Cracks and Potholes")
        self.result_label.image = None

        self.stats.config(
            text="Image uploaded successfully!\n"
                 "Click DETECT CRACKS & POTHOLES."
        )

    # --------------------------------
    # DISPLAY IMAGE
    # --------------------------------

    def display_image(self, image, label):

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)
        orig_w = pil_image.width
        pil_image.thumbnail((500, 350))

        if label is self.original_label:
            self.thumb_scale = pil_image.width / float(orig_w)

        photo = ImageTk.PhotoImage(pil_image)
        label.config(image=photo, text="")
        label.image = photo

    # --------------------------------
    # MANUAL POTHOLE MARKING
    # --------------------------------

    def on_click_image(self, event):
        if self.img is None:
            return
        x = int(event.x / self.thumb_scale)
        y = int(event.y / self.thumb_scale)
        h, w = self.img.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            return
        self.manual_seeds.append((x, y))

        preview = self.img.copy()
        for sx, sy in self.manual_seeds:
            cv2.circle(preview, (sx, sy), max(6, w // 100), (0, 255, 255), -1)
        self.display_image(preview, self.original_label)
        self.stats.config(
            text=f"{len(self.manual_seeds)} pothole(s) marked manually.\n"
                 "Press DETECT CRACKS & POTHOLES."
        )

    def clear_seeds(self):
        self.manual_seeds = []
        if self.img is not None:
            self.display_image(self.img, self.original_label)

    # --------------------------------
    # DIRECTIONAL KERNEL
    # --------------------------------

    def create_kernel(self, angle):

        size = 25
        kernel = np.zeros((size, size), dtype=np.uint8)
        center = size // 2
        length = 11
        radians = np.deg2rad(angle)

        x1 = int(center - length * np.cos(radians))
        y1 = int(center - length * np.sin(radians))
        x2 = int(center + length * np.cos(radians))
        y2 = int(center + length * np.sin(radians))

        cv2.line(kernel, (x1, y1), (x2, y2), 1, 2)
        return kernel

    # --------------------------------
    # ROAD MASK
    # --------------------------------

    def get_road_mask(self, bgr_image):

        hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)

        low_saturation = cv2.inRange(s, 0, 85)
        valid_brightness = cv2.inRange(v, 15, 245)

        foliage_mask = cv2.inRange(hsv, (25, 35, 20), (95, 255, 255))
        non_foliage = cv2.bitwise_not(foliage_mask)

        road_candidate = cv2.bitwise_and(low_saturation, valid_brightness)
        road_candidate = cv2.bitwise_and(road_candidate, non_foliage)

        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
        road_candidate = cv2.morphologyEx(
            road_candidate, cv2.MORPH_CLOSE, close_kernel
        )

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            road_candidate
        )
        road_mask = np.zeros_like(road_candidate)

        if num_labels > 1:
            largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            road_mask[labels == largest_label] = 255
        else:
            road_mask[:] = 255

        contours, _ = cv2.findContours(
            road_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(road_mask, contours, -1, 255, -1)

        # Safety net: if the mask covers too little (e.g. strongly tinted or
        # colourful photos), fall back to the whole frame so nothing is lost.
        if cv2.countNonZero(road_mask) < 0.25 * road_mask.size:
            road_mask[:] = 255

        return road_mask

    # --------------------------------
    # POTHOLE DETECTION (uses PotholeEngine)
    # --------------------------------

    def detect_potholes(self, bgr_image, gray, road_mask, result):

        found = self.engine.detect(
            bgr_image, gray, road_mask,
            sensitivity=self.sensitivity.get() / 100.0,
            seeds=self.manual_seeds
        )

        pothole_area = 0
        pothole_mask = np.zeros_like(gray)
        overlay = result.copy()

        for i, p in enumerate(found, start=1):
            contour = p["contour"]

            single = np.zeros_like(gray)
            cv2.drawContours(single, [contour], -1, 255, -1)
            padded = cv2.dilate(
                single, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
            )
            pothole_mask = cv2.bitwise_or(pothole_mask, padded)

            cv2.drawContours(overlay, [contour], -1, (255, 120, 0), -1)
            pothole_area += p["area"]

        # light translucent fill so the pothole region stands out
        cv2.addWeighted(overlay, 0.18, result, 0.82, 0, result)

        thick = max(3, int(max(gray.shape) / 250))
        for i, p in enumerate(found, start=1):
            cv2.drawContours(
                result, [p["contour"]], -1, (255, 0, 0), thick,
                lineType=cv2.LINE_AA
            )
            x, y, w, h = cv2.boundingRect(p["contour"])
            cv2.putText(
                result, f"Pothole {i}", (x, max(25, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.6, max(gray.shape) / 1200.0),
                (255, 0, 0), 2, cv2.LINE_AA
            )

        return len(found), pothole_area, pothole_mask

    # --------------------------------
    # CRACK FINDER (same pipeline as before, now resolution-normalised)
    # --------------------------------

    def find_cracks(self, gray_full, road_full, pothole_full):
        """Original crack pipeline. It runs on a copy whose longest side is at most
        1000 px, so the fixed pixel sizes (kernel length, min length, ...) behave
        the same on a phone photo and on a 20 MP photo. Contours are scaled back."""

        H, W = gray_full.shape
        scale = min(1.0, 1000.0 / max(H, W))
        if scale < 1.0:
            gray = cv2.resize(gray_full, (0, 0), fx=scale, fy=scale,
                              interpolation=cv2.INTER_AREA)
            road = cv2.resize(road_full, (0, 0), fx=scale, fy=scale,
                              interpolation=cv2.INTER_NEAREST)
            poth = cv2.resize(pothole_full, (0, 0), fx=scale, fy=scale,
                              interpolation=cv2.INTER_NEAREST)
        else:
            gray, road, poth = gray_full, road_full, pothole_full

        smoothed = cv2.bilateralFilter(gray, d=9, sigmaColor=50, sigmaSpace=50)
        blurred = cv2.medianBlur(smoothed, 5)

        combined = None
        for angle in [0, 30, 60, 90, 120, 150]:
            kernel = self.create_kernel(angle)
            resp = cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, kernel)
            combined = resp if combined is None else cv2.max(combined, resp)

        adaptive_binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 41, 12
        )

        # Safety net: on very grainy asphalt the default threshold can flag the
        # grain itself. If an absurd number of "cracks" appears, tighten and retry.
        thresh, min_len = 25, 35
        cracks = []
        for _ in range(4):
            _, bh_bin = cv2.threshold(combined, thresh, 255, cv2.THRESH_BINARY)
            binary = cv2.bitwise_and(bh_bin, adaptive_binary)
            binary = cv2.bitwise_and(binary, road)
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            binary = cv2.morphologyEx(
                binary, cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            )
            binary = cv2.bitwise_and(binary, cv2.bitwise_not(poth))

            contours, _ = cv2.findContours(
                binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            cracks = []
            for contour in contours:
                area = cv2.contourArea(contour)
                perimeter = cv2.arcLength(contour, True)
                (w, h) = cv2.minAreaRect(contour)[1]
                if w == 0 or h == 0:
                    continue
                longest, shortest = max(w, h), min(w, h)
                if area < 60 or longest < min_len or longest / shortest < 3.0:
                    continue
                if perimeter > 0 and (4 * np.pi * area) / (perimeter * perimeter) > 0.25:
                    continue
                cracks.append((contour, area))

            if len(cracks) <= 120:
                break
            thresh += 12
            min_len = int(min_len * 1.4)

        out = []
        for contour, area in cracks:
            if scale < 1.0:
                contour = (contour.astype(np.float32) / scale).astype(np.int32)
                area = area / (scale * scale)
            out.append((contour, area))
        return out

    # --------------------------------
    # CRACK DETECTION
    # --------------------------------

    def detect_cracks(self):

        if self.img is None:
            messagebox.showwarning("Warning", "Please upload an image first.")
            return

        self.stats.config(text="Processing...")
        self.root.update_idletasks()

        road_mask = self.get_road_mask(self.img)
        gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)

        # Potholes first, so their rims are excluded from crack detection
        result = self.img.copy()

        pothole_count, pothole_area, pothole_mask = self.detect_potholes(
            self.img, gray, road_mask, result
        )

        crack_list = self.find_cracks(gray, road_mask, pothole_mask)

        count = 0
        total_area = 0
        for contour, area in crack_list:
            cv2.drawContours(
                result, [contour], -1, (0, 0, 255), 2, lineType=cv2.LINE_AA
            )
            count += 1
            total_area += area

        road_area = cv2.countNonZero(road_mask)
        if road_area == 0:
            road_area = gray.shape[0] * gray.shape[1]

        percentage = ((total_area + pothole_area) / road_area) * 100

        if percentage < 5:
            severity = "Low"
        elif percentage < 15:
            severity = "Moderate"
        elif percentage < 30:
            severity = "High"
        else:
            severity = "Severe"

        self.display_image(result, self.result_label)

        self.stats.config(
            text=f"Detected Cracks: {count}\n"
                 f"Detected Potholes: {pothole_count}\n"
                 f"Crack Area: {int(total_area)} pixels\n"
                 f"Pothole Area: {int(pothole_area)} pixels\n"
                 f"Road Damage Percentage: {percentage:.2f}%  ({severity})"
        )

        filename = os.path.splitext(os.path.basename(self.image_path))[0]
        output_path = os.path.join(self.output_folder, filename + "_detected.jpg")

        number = 2
        while os.path.exists(output_path):
            output_path = os.path.join(
                self.output_folder, f"{filename}detected{number}.jpg"
            )
            number += 1

        cv2.imwrite(output_path, result)

        messagebox.showinfo(
            "Detection Complete",
            f"Processing completed!\n\n"
            f"Detected Cracks: {count}\n"
            f"Detected Potholes: {pothole_count}\n"
            f"Road Damage Percentage: {percentage:.2f}% ({severity})\n\n"
            f"Saved at:\n{output_path}"
        )


# --------------------------------
# RUN APPLICATION
# --------------------------------

if __name__ == "__main__":
    root = tk.Tk()
    app = RoadCrackDetection(root)
    root.mainloop()