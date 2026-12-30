"""Matched full-station maps and descriptive peak-neighbour statistics.

Row 0 is at the top. Neither map is treated as unobserved ground truth.
Importing this module or recomputing hourly statistics needs no plotting stack.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


LABELS = {"no2": r"NO$_2$", "o3": r"O$_3$", "pm25": r"PM$_{2.5}$"}
H, W = 27, 37
WINDOW = 5


def _inputs(pol, gfsc, idw, pos, hours):
    if pol not in LABELS:
        raise ValueError(f"Unexpected pollutant {pol!r}")
    gfsc, idw = np.asarray(gfsc, float), np.asarray(idw, float)
    pos, hours = np.asarray(pos), np.asarray(hours)
    if (pos.shape != (55, 2) or pos.dtype.kind not in "iu" or (pos < 0).any()
            or (pos >= [H, W]).any() or len(np.unique(pos, axis=0)) != 55):
        raise ValueError("Expected 55 distinct station cells on a 27 by 37 grid")
    if (hours.shape != (108,) or hours.dtype.kind not in "iu"
            or np.any(hours[1:] <= hours[:-1])):
        raise ValueError("Expected 108 ascending time indices")
    if (gfsc.shape != (108, H, W) or idw.shape != gfsc.shape
            or not np.isfinite(gfsc).all() or not np.isfinite(idw).all()):
        raise ValueError("Expected complete, finite 108 by 27 by 37 concentration fields")
    pos = pos.astype(int)
    rr, cc = pos.T
    if not np.allclose(gfsc[:, rr, cc], idw[:, rr, cc], atol=1e-5, rtol=1e-6):
        raise ValueError("Station measurements must agree between the two maps")
    return gfsc, idw, pos, hours


def _neighbors(pos):
    empty = np.ones((H, W), bool)
    empty[tuple(pos.T)] = False
    cells = []
    for r, c in pos:
        rc = [(i, j) for i, j in ((r-1, c), (r+1, c), (r, c-1), (r, c+1))
              if 0 <= i < H and 0 <= j < W and empty[i, j]]
        if not rc:
            raise ValueError(f"No unmonitored edge-neighbours at station cell {(r,c)}")
        cells.append(tuple(np.array(rc).T))
    return cells


def _window(center):
    return np.clip(np.asarray(center, int) - WINDOW // 2, [0, 0], [H-WINDOW, W-WINDOW])


def _ring_cells(pos):
    """Precompute exact equal-distance groups inside centred 5 x 5 windows.

    A cropped/shifted window changes angular coverage. Border stations may
    still be plotted, but only complete windows enter the radial statistic.
    """
    unobserved = np.ones((H, W), bool)
    unobserved[tuple(pos.T)] = False
    rr, cc = np.indices((H, W))
    masks = []
    for r, c in pos:
        if not (2 <= r < H-2 and 2 <= c < W-2):
            masks.append(None)
            continue
        squared = (rr-r)**2 + (cc-c)**2
        rings = [np.flatnonzero((squared == d) & unobserved) for d in (1, 2, 4, 5, 8)]
        masks.append(rings if min(map(len, rings)) >= 2 else None)
    return masks


def _radial_r2(field, rings):
    """Fraction of local variance explained by nonincreasing radius-only means.

    Fit one mean per distance with a monotone nonincreasing constraint using
    weighted pool-adjacent-violators. Every unmonitored cell carries unit
    weight. A uniform field has no spatial variance and is not scored.
    """
    groups = [field.ravel()[idx] for idx in rings]
    values = np.concatenate(groups)
    if np.ptp(values) <= 1e-12 * max(1., float(np.max(np.abs(values)))):
        return None
    total = ((values - values.mean())**2).sum()
    blocks = []
    for x in groups:
        blocks.append((len(x), x.mean()))
        while len(blocks) > 1 and blocks[-2][1] < blocks[-1][1]:
            b, mb = blocks.pop()
            a, ma = blocks.pop()
            blocks.append((a+b, (ma*a + mb*b) / (a+b)))
    fitted = np.repeat([m for n, m in blocks], [n for n, m in blocks])
    return float(np.clip(1 - ((values - fitted)**2).sum() / total, 0., 1.))


def hourly(pol, gfsc, idw, pos, hours, *, smoke=False):
    """Return one row per hour and the matched-map summary, without plotting.

    A tied maximum contributes one equally weighted station mean per tied
    station, even when these stations have different numbers of neighbours.
    The first maximum in row-major order determines only the displayed crop.
    peak_time_idx marks the maximum hourly station median, not an individual
    station maximum. This matches the original manuscript figure selection.
    """
    gfsc, idw, pos, hours = _inputs(pol, gfsc, idw, pos, hours)
    obs = idw[:, pos[:, 0], pos[:, 1]]  # copied readings, no estimated cells
    means, peaks, medians = obs.mean(axis=1), obs.max(axis=1), np.median(obs, axis=1)
    # If the same hour qualifies for both examples,
    # keep the high hour and choose the next closest distinct typical hour.
    peak = int(np.argmax(medians))
    distances = np.abs(medians - np.median(medians))
    distances[peak] = np.inf
    typical = int(np.argmin(distances))
    cases = {typical: "typical", peak: "peak"}
    cells = _neighbors(pos)
    rings = _ring_cells(pos)
    records = []
    for t, hour in enumerate(hours):
        tied = np.flatnonzero(obs[t] == peaks[t])
        k = min(tied, key=lambda i: tuple(pos[i]))
        gm, im = np.array([(gfsc[t][cells[i]].mean(), idw[t][cells[i]].mean())
                           for i in tied]).mean(axis=0)
        included, pair = [], []
        for i in tied:
            if rings[i] is None:
                continue
            scores = [_radial_r2(a[t], rings[i]) for a in (gfsc, idw)]
            if None not in scores:
                pair.append(scores)
                included.append(i)
        gr, ir = np.mean(pair, axis=0) if pair else (np.nan, np.nan)
        records.append(dict(
            pollutant=pol, smoke=bool(smoke), test_hour=t+1, time_idx=int(hour),
            example=cases.get(t, ""), station_mean=means[t], station_max=peaks[t],
            station_median=medians[t],
            n_max_stations=len(tied), zoom_station=int(k),
            zoom_row=int(pos[k, 0]), zoom_col=int(pos[k, 1]),
            gfsc_neighbor_mean=gm, idw_neighbor_mean=im, gfsc_minus_idw=gm-im,
            max_stations="|".join(map(str, tied)),
            gfsc_drop=peaks[t]-gm, idw_drop=peaks[t]-im,
            n_radial_pairs=len(pair), radial_stations="|".join(map(str, included)),
            gfsc_radial_r2=gr, idw_radial_r2=ir, radial_r2_diff=gr-ir,
        ))
    table = pd.DataFrame(records)
    d = table.gfsc_minus_idw.to_numpy()
    selected = [typical, peak]
    vmin = min(gfsc[selected].min(), idw[selected].min())
    vmax = max(gfsc[selected].max(), idw[selected].max())
    if vmin == vmax:
        vmin, vmax = vmin - .5, vmax + .5
    valid = table.n_radial_pairs > 0
    radial = table.loc[valid, "radial_r2_diff"]
    def average(key):
        return float(table.loc[valid, key].mean()) if valid.any() else None

    summary = dict(
        pollutant=pol, smoke=bool(smoke), n_hours=len(hours), n_valid=len(d),
        gfsc_lower_hours=int((d < 0).sum()), equal_hours=int((d == 0).sum()),
        gfsc_higher_hours=int((d > 0).sum()),
        mean_gfsc_minus_idw=float(d.mean()), median_gfsc_minus_idw=float(np.median(d)),
        mean_gfsc_drop=float(table.gfsc_drop.mean()), mean_idw_drop=float(table.idw_drop.mean()),
        radial_valid_hours=int(valid.sum()), radial_pairs=int(table.n_radial_pairs.sum()),
        radial_lower_hours=int((radial < -1e-12).sum()),
        radial_equal_hours=int((radial.abs() <= 1e-12).sum()),
        radial_higher_hours=int((radial > 1e-12).sum()),
        mean_gfsc_radial_r2=average("gfsc_radial_r2"),
        mean_idw_radial_r2=average("idw_radial_r2"),
        mean_radial_r2_diff=average("radial_r2_diff"),
        radial_statistic=(
            "R2 of a decreasing isotonic fit by squared distance 1, 2, 4, 5, 8 in centred "
            "5 x 5 windows. Only unmonitored cells. Require full windows, two or more "
            "unmonitored cells per ring, and nonconstant fields for both methods. Average "
            "over eligible tied maxima within each hour, then over paired hours. Differences "
            "are GFSC minus IDW, with numerical ties within 1e-12. Smaller values indicate "
            "weaker monotone radial decay, not greater accuracy or proof of artifact removal."
        ),
        typical_time_idx=int(hours[typical]), peak_time_idx=int(hours[peak]),
        typical_test_hour=typical+1, peak_test_hour=peak+1,
        vmin=float(vmin), vmax=float(vmax),
        selection="Peak is the hour with the highest median over 55 stations. Typical is the distinct hour whose station median is nearest the median of all 108 hourly medians. Choose the earliest ties.",
        statistic="GFSC minus IDW for unmonitored edge neighbours of the hourly maximum. Average within each station, then equally over all tied stations. Display the first maximum in row-major order.",
        units="ug/m3", indexing="Zero-based station, row, column and time_idx. Test hour starts at 1.",
    )
    return table, summary


def _panel(ax, values, pos, center, norm, cmap, detail):
    """Display raw grid cells with no smoothing. In the zoom, label every cell."""
    from matplotlib.patches import Rectangle
    from matplotlib import patheffects

    row, col = _window(center)
    ink = "#172833"
    station_cells = {tuple(rc) for rc in pos}
    border = [patheffects.withStroke(linewidth=1.9, foreground="white")]
    image = values[row:row+WINDOW, col:col+WINDOW] if detail else values
    ax.imshow(image, cmap=cmap, norm=norm, origin="upper", interpolation="nearest",
              resample=False, aspect="equal")
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set(color=ink, linewidth=.35)
    if not detail:
        for color, width in ((ink, 1.45), ("white", .80)):
            ax.plot(pos[:, 1], pos[:, 0], "o", ms=2.8, mew=width,
                    mfc="none", mec=color, zorder=3)
        box = Rectangle((col-.5, row-.5), WINDOW, WINDOW, fill=False, edgecolor=ink,
                        lw=.8, path_effects=border, clip_on=False, zorder=4)
        ax.add_patch(box)
        return
    for j in np.arange(1, WINDOW)-.5:
        ax.axvline(j, color="white", lw=.4, alpha=.72)
        ax.axhline(j, color="white", lw=.4, alpha=.72)
    for (i, j), value in np.ndenumerate(image):
        observed = (row+i, col+j) in station_cells
        rgb = np.array(cmap(norm(value))[:3])
        linear = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
        dark = linear @ [.2126, .7152, .0722] < .18
        ax.text(j, i, f"{value:.1f}", color="white" if dark else "#071118",
                ha="center", va="center", fontsize=7.7, weight="bold" if observed else "normal")
        if observed:
            ax.plot(j, i-.32, marker="o", ms=2.7, mfc="none", mec="white" if dark else ink,
                    mew=.7)
    r, c = center - [row, col]
    ax.add_patch(Rectangle((c-.45, r-.45), .9, .9, fill=False, edgecolor=ink,
                           lw=.85, path_effects=border))


def _draw(folder, pol, gfsc, idw, pos, table, summary):
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    ink = "#172833"
    styles = {"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink,
              "xtick.color": ink, "pdf.fonttype": 42, "text.usetex": False}
    with rc_context(styles):
        width, height = 11.1, 6.48
        fig = Figure(figsize=(width, height), facecolor="white")
        FigureCanvasAgg(fig)
        norm = Normalize(vmin=summary["vmin"], vmax=summary["vmax"])
        bar = ScalarMappable(norm=norm, cmap="viridis")
        cmap = bar.cmap
        panel = 3.0
        detail = panel * H / W
        gap = .09
        pair = panel + gap + detail
        starts = (.125, width - pair - .125)
        for left, label in zip(starts, ("IDW", "GFSC")):
            fig.text((left+pair/2)/width, .974, label, ha="center", va="center",
                     weight="bold", fontsize=12)
            fig.add_artist(Line2D(
                [left/width, (left+pair)/width], [.948, .948], transform=fig.transFigure,
                color="#9ca9ae", lw=.6))
        for key, y, title in (("typical", 3.56, "(a) Typical hour"),
                              ("peak", .91, "(b) Highest network median")):
            t = int(table.index[table.example == key][0])
            row = table.loc[t]
            center = pos[int(row.zoom_station)]
            header = (y+detail+.18)/height
            fig.text(.012, header, title, ha="left", va="center", weight="bold")
            fig.text(.988, header, f"Time index {row.time_idx}      Station median {row.station_median:.1f}"
                     f"      Maximum {row.station_max:.1f}      Zoom at row {center[0]}, column {center[1]}",
                     ha="right", va="center", fontsize=9.2)
            for left, fields in zip(starts, (idw, gfsc)):
                for zoom, x, size in ((False, left, panel), (True, left+panel+gap, detail)):
                    ax = fig.add_axes([x/width, y/height, size/width, detail/height])
                    _panel(ax, fields[t], pos, center, norm, cmap, zoom)
        cax = fig.add_axes([.018, .074, .454, .023])
        cb = fig.colorbar(bar, cax=cax, orientation="horizontal")
        cb.locator = MaxNLocator(nbins=7, min_n_ticks=3)
        cb.update_ticks()
        cb.ax.tick_params(labelsize=9, width=.6, length=2.5)
        cb.outline.set_linewidth(.4)
        cax.set_title(LABELS[pol] + r" concentration ($\mu$g m$^{-3}$)", fontsize=9.5, pad=5)
        fig.text(.512, .099, "Open circles indicate measured station cells.", fontsize=9.5)
        fig.text(.512, .051, "Squares mark the enlarged 5 × 5 area and its selected peak.", fontsize=9.5)
        if summary["smoke"]:
            fig.text(.5, .5, "SMOKE TEST ONLY", fontsize=34, weight="bold", color="#952d26",
                     alpha=.7, ha="center", va="center", rotation=18)
        fig.savefig(folder/"comparison.pdf", dpi=300, metadata={"CreationDate": None})
        fig.savefig(folder/"comparison.png", dpi=300)
        fig.clear()


def make_figures(folder, pol, gfsc, idw, pos, hours, *, smoke=False, power=None):
    """Write paired examples, hourly diagnostics, metadata and an offline viewer."""
    from viewer import write_viewer
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    table, summary = hourly(pol, gfsc, idw, pos, hours, smoke=smoke)
    _draw(folder, pol, np.asarray(gfsc), np.asarray(idw), np.asarray(pos, int), table, summary)
    write_viewer(folder/"viewer.html", gfsc, idw, pos, hours, power, pollutant=pol,
                 smoke=smoke, table=table, summary=summary)
    table.to_csv(folder/"hourly.csv", index=False)
    (folder/"summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def _curve(ax, x, y, *, fraction=False):
    """Plot paired differences without trimming unusually large excursions."""
    from matplotlib.ticker import MaxNLocator
    ok = np.isfinite(y)
    ylim = (-1., 1.)
    if not fraction and ok.any():
        lo, hi = min(0., np.min(y[ok])), max(0., np.max(y[ok]))
        margin = max(1e-4, .095*(hi-lo))
        ylim = (lo-margin, hi+margin)
    ax.set(xlim=(.5, 108.5), ylim=ylim, xticks=[1, 36, 72, 108])
    ax.tick_params(length=2.2, labelsize=8, width=.5, pad=3)
    if fraction:
        ax.set_yticks([-1, -.5, 0., .5, 1])
    else:
        ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis="y", color="#d8e0e2", lw=.55)
    ax.axhline(0., color="#556a76", lw=.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set(color="#839599", linewidth=.55)
    if not ok.any():
        ax.text(.5, .61, "No paired windows", ha="center", transform=ax.transAxes, fontsize=8.5)
        return
    # Missing paired windows are blanks, never zero-filled or connected.
    ax.vlines(x[ok], 0, y[ok], color="#99a8b3", lw=.65)
    color = np.where(y[ok] < -1e-12, "#00776c", np.where(y[ok] > 1e-12, "#bd522f", "#607582"))
    ax.scatter(x[ok], y[ok], c=color, s=9.5, linewidths=0, clip_on=False)


def combined(folder, directories, *, smoke=False):
    """Two journal plates assembled only from checked, co-registered map arrays.

    directories is a dict keyed by no2/o3/pm25. Axis limits are computed from
    both methods and both displayed hours within each pollutant. Statistics
    use the full arrays rather than any display crops or plotted pixels.
    """
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    ink = "#172833"
    styles = {"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink,
              "xtick.color": ink, "ytick.color": ink, "pdf.fonttype": 42, "text.usetex": False}
    with rc_context(styles):
        w, h = 12.6, 8.25
        fields = Figure(figsize=(w, h), facecolor="white")
        peaks = Figure(figsize=(w, h), facecolor="white")
        for fig in (fields, peaks):
            FigureCanvasAgg(fig)
        def header(fig, start, end, label):
            fig.text((start+end)/2/w, .969, label, weight="bold", fontsize=11,
                     va="center", ha="center")
            fig.add_artist(Line2D([start/w, end/w], [.949, .949], transform=fig.transFigure,
                                  color="#899b9f", lw=.65))

        fw = 2.68
        fh = fw*H/W
        xs = [.53, 3.32, 6.24, 9.03]
        zoom_x = [.53, 2.64]
        curve_x = [5.30, 9.12]
        for j, label in enumerate(("Typical hour", "Highest network median")):
            header(fields, xs[2*j], xs[2*j+1]+fw, label)
        header(peaks, zoom_x[0], zoom_x[1]+fh, "Peak neighbourhood")
        header(peaks, curve_x[0]-.18, w-.13, "Hourly differences (GFSC minus IDW)")
        for fig, starts, span in ((fields, xs, fw), (peaks, zoom_x, fh)):
            for j, left in enumerate(starts):
                fig.text((left+span/2)/w, .916, ("IDW", "GFSC")[j%2],
                         ha="center", fontsize=10.5, weight="bold")
        for j, lab in enumerate((r"Adjacent concentration ($\mu$g m$^{-3}$)", r"Radial $R^2$")):
            peaks.text((curve_x[j]+1.64)/w, .916, lab, ha="center", fontsize=10.1, weight="bold")
        fields.text(.962, .916, r"$\mu$g m$^{-3}$", ha="center", fontsize=9.4)
        for row_i, pol in enumerate(LABELS):
            with np.load(Path(directories[pol])/"fields.npz", allow_pickle=False) as pack:
                g, i, pos, hours = _inputs(pol, pack["gfsc"], pack["idw"], pack["pos"], pack["hours"])
            table, summary = hourly(pol, g, i, pos, hours, smoke=smoke)
            bar = ScalarMappable(norm=Normalize(summary["vmin"], summary["vmax"]), cmap="viridis")
            y = 5.47-row_i*2.4
            for fig in (fields, peaks):
                fig.text(.019, (y+fh/2)/h, LABELS[pol], rotation=90,
                         weight="bold", va="center", ha="center", fontsize=12.5)
            for j, key in enumerate(("typical", "peak")):
                t = int(table.index[table.example == key][0])
                row = table.loc[t]
                center = pos[int(row.zoom_station)]
                for k, image in enumerate((i[t], g[t])):
                    ax = fields.add_axes([xs[2*j+k]/w, y/h, fw/w, fh/h])
                    _panel(ax, image, pos, center, bar.norm, bar.cmap, False)
                    if j == 1:
                        ax2 = peaks.add_axes([zoom_x[k]/w, y/h, fh/w, fh/h])
                        _panel(ax2, image, pos, center, bar.norm, bar.cmap, True)
                fields.text((xs[2*j]+xs[2*j+1]+fw)/2/w, (y-.205)/h,
                            f"Test hour {t+1}    ·    Station median {row.station_median:.1f}",
                            ha="center", fontsize=9.4)
                if j == 1:
                    peaks.text((zoom_x[0]+zoom_x[1]+fh)/2/w, (y-.205)/h,
                               f"Test hour {t+1}    ·    Maximum {row.station_max:.1f} "+r"$\mu$g m$^{-3}$",
                               ha="center", fontsize=9.4)
            cb = fields.colorbar(bar, cax=fields.add_axes([11.86/w, y/h, .126/w, fh/h]))
            cb.locator = MaxNLocator(nbins=5, min_n_ticks=3)
            cb.update_ticks()
            cb.ax.tick_params(labelsize=8.6, length=2.25, width=.55)
            cb.outline.set_linewidth(.45)
            for k, column in enumerate(("gfsc_minus_idw", "radial_r2_diff")):
                ax = peaks.add_axes([curve_x[k]/w, (y+.086)/h, 3.22/w, (fh-.18)/h])
                _curve(ax, table.test_hour.to_numpy(), table[column].to_numpy(), fraction=bool(k))
        fields.text(.5, .013, "Circles mark the 55 stations. Squares locate each 5 × 5 detail. "
                    "A common colour scale applies across each row.", fontsize=9.3, ha="center")
        peaks.text(.205, .013, "Circles mark stations. Squares mark selected maxima.",
                   fontsize=9.2, ha="center")
        peaks.text(.699, .013, "Test hour (1–108). Gaps indicate unavailable paired windows.",
                   fontsize=9.2, ha="center")
        for fig, name in ((fields, "manuscript_fields"), (peaks, "manuscript_peaks")):
            if smoke:
                fig.text(.5, .5, "SMOKE TEST ONLY", fontsize=36, weight="bold", color="#952d26",
                         alpha=.72, ha="center", va="center", rotation=18)
            fig.savefig(folder/(name+".pdf"), dpi=300, metadata={"CreationDate": None})
            fig.savefig(folder/(name+".png"), dpi=300)
            fig.clear()



def profiles(folder, directories, *, smoke=False):
    """First test hour maps, and east-west profiles excluding observed cells."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    width = 4.15 * len(directories)
    fig = Figure(figsize=(width, 6.1), facecolor="white")
    FigureCanvasAgg(fig)
    panels = fig.subplots(2, len(directories), squeeze=False, gridspec_kw={"height_ratios": [1.55, 1]})
    fig.subplots_adjust(left=.64/width, right=1-.17/width, bottom=.19, top=.94,
                        hspace=.31, wspace=.22)
    tables = []
    for col, (pol, path) in enumerate(directories.items()):
        with np.load(Path(path) / "fields.npz", allow_pickle=False) as pack:
            a = pack["gfsc"][0]
            background = pack["background"][0]
            local = pack["local_effect"][0]
            pos = pack["pos"]
            first_hour = int(pack["hours"][0])
        query = np.ones_like(a, dtype=bool)
        query[tuple(pos.T)] = False
        n = query.sum(axis=0)
        if not np.all(n):
            raise ValueError("Each profile column requires at least one unobserved cell.")
        y, bg, effect = [np.where(query, v, 0).sum(axis=0) / n for v in (a, background, local)]
        np.testing.assert_allclose(y - bg, effect, atol=1e-4, rtol=1e-5)
        km = np.arange(W) * 0.5
        tables.append(pd.DataFrame(dict(
            pollutant=pol, time_idx=first_hour, column=np.arange(W), distance_km=km,
            unmonitored_cells=n, reconstruction=y, background=bg, local_effect=effect, smoke=smoke,
        )))
        ax, profile = panels[:, col]
        image = ax.imshow(a, cmap="viridis", interpolation="nearest")
        ax.scatter(pos[:, 1], pos[:, 0], s=10, edgecolor="white", facecolor="none", linewidth=.75)
        ax.set(xticks=[], yticks=[])
        ax.set_title(LABELS[pol] + r"  ($\mu$g m$^{-3}$)", loc="left", fontsize=11)
        cb = fig.colorbar(image, ax=ax, pad=.045, aspect=35, fraction=.08, orientation="horizontal")
        cb.locator = MaxNLocator(5)
        cb.update_ticks()
        cb.ax.tick_params(labelsize=8)
        for is_positive, color in [(True, "#ebb193"), (False, "#90c0d6")]:
            profile.fill_between(km, y, bg, where=effect >= 0 if is_positive else effect < 0,
                                 interpolate=True, color=color)
        profile.plot(km, y, color="#132d3e", linewidth=1.4)
        profile.plot(km, bg, color="#c34c22", linestyle="--", linewidth=1.1)
        profile.grid(axis="y", color="#c6ced4", lw=.5)
        profile.set_axisbelow(True)
        profile.set(xlim=(0, km[-1]), xticks=np.arange(0, 19, 3))
        profile.tick_params(labelsize=8)
        profile.yaxis.set_major_locator(MaxNLocator(5))
        profile.spines[["top", "right"]].set_visible(False)
        if col == 0:
            profile.set_ylabel(r"Mean ($\mu$g m$^{-3}$)", fontsize=9)
    fig.text(.5, .094, "Distance from the first column (km)", ha="center", fontsize=9)
    fig.legend(handles=[
        Line2D([], [], color="#132d3e", lw=1.4, label="Reconstruction"),
        Line2D([], [], color="#c34c22", lw=1.1, linestyle="--", label="Background")],
        loc="lower center", ncol=2, frameon=False, fontsize=9)
    if smoke:
        fig.text(.5, .5, "SMOKE TEST ONLY", fontsize=19, color="#952d26",
                 alpha=.8, ha="center", va="center", rotation=17)
    pd.concat(tables, ignore_index=True).to_csv(folder / "profiles.csv", index=False)
    fig.savefig(folder / "manuscript_profiles.pdf", dpi=300, metadata={"CreationDate": None})
    fig.savefig(folder / "manuscript_profiles.png", dpi=300)
    fig.clear()
