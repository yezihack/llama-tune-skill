#!/usr/bin/env python3
"""Generate the unified llama-tune HTML benchmark report.

One template for every model (MoE and dense). The visual language follows the
approved "hardware lab" style: grid-paper background, monospace readouts, and
a per-layer stack diagram that answers "which layers go where" at a glance.

Input is a JSON spec (see --spec-example) plus an optional --input that points
at the tuned model (a directory or a .gguf file). When --input is given the
model metadata (name, size, architecture, layers, experts, MoE flag) is read
straight from the GGUF header and merged into the report, so the numbers in
the spec never drift from the file that was actually measured.

Usage
-----
  # full spec
  python make_report.py --spec quality.json --out report.html

  # auto-fill model metadata from the gguf (dir or file)
  python make_report.py --spec quality.json --input /path/to/models --out report.html

  # metadata-only skeleton to fill in by hand
  python make_report.py --input m.gguf --out skeleton.html

Spec sections (all optional; missing sections are skipped):
  meta      : [chip, ...]                            header chips
  readout   : {big, unit, dl:[[k,v],...], cap}       hero numbers
  trap      : {lead, head, num_cols, rows, note}     "can it run" table
  ncmoe     : {lead, layers, rows:[{n,tg,overflow,note,best}], note}
              -> stack diagram (MoE only)
  tables    : [{h2, lead, head, num_cols, rows, note}]  extra tables
  comments  : {lead, items:[{who, text}]}            external intel cross-check
  verdict   : {lead, items:[...], commands:"..."}    conclusions + launch cmd
  footer    : "..."                                  fine print
Row format everywhere: ["a","b",...] or {"c":[...], "tag":"optimal",
"tagcls":"", "hot":true}. Numeric columns auto-right-align.
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inspect_model import resolve_model, read_gguf_kv  # noqa: E402

CSS = """
  :root{
    --bg:#E8EDF1; --panel:#FDFEFE; --ink:#12212B; --ink-2:#55676F;
    --line:#C7D2D8; --tick:#9FB1BA;
    --blue:#0B5FFF; --blue-soft:#D6E3FF;
    --hot:#E8491D; --amber:#B87514; --cpu:#8A5A2B;
  }
  *{margin:0;padding:0;box-sizing:border-box}
  body{background:var(--bg);
    background-image:linear-gradient(var(--line) 1px,transparent 1px),linear-gradient(90deg,var(--line) 1px,transparent 1px);
    background-size:56px 56px;color:var(--ink);
    font-family:"Noto Sans SC","Saira",sans-serif;line-height:1.75;font-size:16px}
  .wrap{max-width:880px;margin:0 auto;padding:64px 28px 96px}
  header{border-top:3px solid var(--ink);padding-top:18px;margin-bottom:56px}
  .meta-row{display:flex;flex-wrap:wrap;gap:8px 28px;font-family:"IBM Plex Mono",monospace;font-size:12.5px;color:var(--ink-2);margin-bottom:26px}
  h1{font-family:"Saira","Noto Sans SC",sans-serif;font-weight:700;font-size:clamp(30px,5.4vw,46px);line-height:1.2;letter-spacing:-0.01em;margin-bottom:10px}
  .sub{color:var(--ink-2);font-size:15.5px;max-width:56ch}
  .readout{display:flex;align-items:flex-end;gap:34px;flex-wrap:wrap;background:var(--panel);border:1px solid var(--line);padding:34px 36px 30px;margin:44px 0}
  .big-num{font-family:"IBM Plex Mono",monospace;font-weight:600;font-size:clamp(72px,13vw,124px);line-height:.92;color:var(--hot);letter-spacing:-0.04em}
  .big-num small{font-size:.34em;color:var(--ink);font-weight:400;letter-spacing:0}
  .readout dl{display:grid;grid-template-columns:auto auto;gap:4px 18px;font-size:14px;padding-bottom:8px}
  .readout dt{color:var(--ink-2)} .readout dd{font-family:"IBM Plex Mono",monospace;text-align:right}
  .readout-cap{font-size:13px;color:var(--ink-2);margin-top:14px;border-top:1px dashed var(--line);padding-top:10px;flex-basis:100%}
  section{margin:64px 0}
  h2{font-family:"Saira","Noto Sans SC",sans-serif;font-weight:500;font-size:24px;letter-spacing:.01em;margin-bottom:6px}
  h2::before{content:"";display:inline-block;width:14px;height:14px;background:var(--ink);margin-right:12px;vertical-align:baseline}
  .lead{color:var(--ink-2);font-size:15px;margin-bottom:22px;max-width:62ch}
  .stack-card{background:var(--panel);border:1px solid var(--line);padding:26px 28px 20px;overflow-x:auto}
  .stack-row{display:grid;grid-template-columns:110px 1fr 128px;align-items:center;gap:16px;padding:9px 0;border-bottom:1px dashed var(--line)}
  .stack-row:last-child{border-bottom:none}
  .stack-ngl{font-family:"IBM Plex Mono",monospace;font-size:13.5px;font-weight:600;white-space:nowrap}
  .cells{display:flex;gap:2.5px}
  .cell{width:12px;height:20px;flex:0 0 auto;background:var(--blue);border:1px solid var(--blue)}
  .cell.c{background:#EFE3D3;border-color:var(--cpu)}
  .cell.bad{background:#C9CDD0;border-color:var(--tick)}
  .cell.best{background:var(--hot);border-color:var(--hot)}
  .stack-ts{font-family:"IBM Plex Mono",monospace;font-size:15px;text-align:right;white-space:nowrap}
  .stack-ts .u{color:var(--ink-2);font-size:11.5px}
  .stack-ts.best{color:var(--hot);font-weight:600}
  .legend{display:flex;gap:24px;font-size:13px;color:var(--ink-2);margin-top:16px;flex-wrap:wrap}
  .legend i{display:inline-block;width:12px;height:12px;margin-right:7px;vertical-align:-1px}
  .stack-note{font-size:13.5px;color:var(--ink-2);margin-top:14px}
  .chart{background:var(--panel);border:1px solid var(--line);padding:22px 18px 14px;margin-bottom:18px;overflow-x:auto}
  .chart svg{display:block;min-width:700px}
  .tbl-scroll{overflow-x:auto;margin-bottom:18px;-webkit-overflow-scrolling:touch}
  .tbl-scroll table{margin:0}
  table{width:100%;border-collapse:collapse;background:var(--panel);border:1px solid var(--line);font-size:14.5px}
  th{font-family:"Saira","Noto Sans SC",sans-serif;font-weight:500;text-align:left;padding:12px 16px;border-bottom:2px solid var(--ink);white-space:nowrap}
  td{padding:11px 16px;border-bottom:1px solid var(--line)}
  tr:last-child td{border-bottom:none}
  td.num,th.num{font-family:"IBM Plex Mono",monospace;text-align:right;font-variant-numeric:tabular-nums}
  td.hot{color:var(--hot);font-weight:600}
  .tag{display:inline-block;font-size:12px;padding:1px 9px;border:1px solid var(--hot);color:var(--hot);margin-left:10px;vertical-align:1px}
  .tag.warn{border-color:#A62620;color:#A62620}
  .tag.alt{border-color:var(--amber);color:var(--amber)}
  .tbl-note{font-size:13px;color:var(--ink-2);margin-top:10px}
  .verdict{background:var(--panel);border-left:4px solid var(--hot);padding:26px 30px}
  .verdict ol{margin:14px 0 0 22px}
  .verdict li{margin-bottom:12px}
  .cmd{background:var(--ink);color:#DCE9F5;font-family:"IBM Plex Mono",monospace;font-size:13.5px;line-height:1.9;padding:20px 24px;margin-top:24px;overflow-x:auto;white-space:pre}
  .cmd .c{color:#7FA6C4}
  .comments{background:var(--panel);border:1px solid var(--line);padding:26px 30px}
  .comment{padding:14px 0;border-bottom:1px dashed var(--line)}
  .comment:last-child{border-bottom:none}
  .comment .who{font-size:12.5px;color:var(--ink-2);font-family:"IBM Plex Mono",monospace;margin-bottom:6px}
  .comment p{font-size:14.5px}
  code.inline{font-family:"IBM Plex Mono",monospace;font-size:.9em;background:var(--blue-soft);padding:1px 6px}
  footer{margin-top:80px;border-top:1px solid var(--tick);padding-top:14px;font-size:12.5px;color:var(--ink-2);font-family:"IBM Plex Mono",monospace}
  @media (max-width:640px){
    .readout{gap:18px;padding:26px 22px}
    .stack-row{grid-template-columns:88px 1fr 104px}
    .cell{width:8px}
    td,th{padding-left:10px;padding-right:10px}
  }
"""

FONTS = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
    '<link href="https://fonts.googleapis.com/css2?family=Saira:wght@300;500;700'
    '&family=IBM+Plex+Mono:wght@400;600&family=Noto+Sans+SC:wght@400;500;700'
    '&display=swap" rel="stylesheet">'
)

NUM_RE = re.compile(r"^\s*[-+]?\d")

PAL = {"blue": "#0B5FFF", "hot": "#E8491D", "amber": "#B87514",
       "gray": "#C9CDD0", "cpu": "#8A5A2B", "ink": "#12212B",
       "ink2": "#55676F", "line": "#C7D2D8", "panel": "#FDFEFE",
       "warn": "#A62620"}
FONT = "'IBM Plex Mono','Noto Sans SC',monospace"


def _esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))


def _clean(s):
    return re.sub(r"<[^>]+>", "", str(s)).strip()


def _fmt(v):
    if v is None:
        return "-"
    if abs(v - round(v)) < 0.005 and abs(v) < 10000:
        return "%d" % round(v)
    return ("%.1f" % v).rstrip("0").rstrip(".")


def parse_metric(cell):
    """'55~59' -> (57.0, '55~59');  '10.95' -> (10.95, '10.95') or None."""
    nums = re.findall(r"-?\d+(?:\.\d+)?", str(cell).replace(",", ""))
    if not nums:
        return None
    vals = [float(x) for x in nums]
    return sum(vals) / len(vals), str(cell).strip()


def find_metric_col(head, rows):
    """Column index holding the generation metric (tg), else None."""
    for j, h in enumerate(head):
        hl = _clean(h).lower()
        if ("生成" in hl or "tg" in hl.split()[0:1]) and j > 0:
            return j
    for j in range(len(head) - 1, 0, -1):
        if all(parse_metric(cells_of(r)[j]) for r in rows
               if len(cells_of(r)) > j and _clean(cells_of(r)[j])):
            return j
    return None


def _bar_color(row, default=PAL["blue"]):
    if isinstance(row, dict):
        if row.get("hot"):
            return PAL["hot"]
        if (row.get("tag") or "") in ("陷阱", "warn"):
            return PAL["gray"]
    if "纯 CPU" in _clean(cells_of(row)[0]) or "CPU only" in _clean(cells_of(row)[0]):
        return PAL["cpu"]
    return default


def svg_hbar(items, unit="t/s", W=780):
    """items: [(label, display, value, color)] -> horizontal bar chart SVG."""
    LW, RW, BH, GAP, T = 252, 86, 26, 13, 14
    H = T + len(items) * (BH + GAP) + 30
    BA = W - LW - RW
    maxv = max((it[2] for it in items), default=1) or 1
    e = [_esc(it[0]) for it in items]
    s = ['<svg viewBox="0 0 %d %d" xmlns="http://www.w3.org/2000/svg" '
         'style="width:100%%;height:auto">' % (W, H),
         '<g font-family="%s">' % FONT,
         '<text x="%d" y="11" font-size="11.5" fill="%s">%s</text>'
         % (LW, PAL["ink2"], _esc(unit))]
    # vertical grid + tick labels
    for frac, lab in ((0, "0"), (0.5, _fmt(maxv / 2)), (1.0, _fmt(maxv))):
        gx = LW + frac * BA
        s.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" '
                 'stroke-width="1" stroke-dasharray="%s"/>'
                 % (gx, T + 6, gx, H - 26, PAL["line"],
                    "0" if frac == 0 else "3 4"))
        s.append('<text x="%.1f" y="%d" font-size="11" fill="%s" '
                 'text-anchor="middle">%s</text>'
                 % (gx, H - 12, PAL["ink2"], lab))
    for i, (lab, disp, val, color) in enumerate(items):
        y = T + 6 + i * (BH + GAP)
        bw = max(2.0, val / maxv * BA)
        s.append('<text x="%d" y="%.1f" font-size="12.5" fill="%s" '
                 'text-anchor="end">%s</text>'
                 % (LW - 10, y + BH / 2 + 4.5, PAL["ink"], e[i]))
        s.append('<rect x="%d" y="%.1f" width="%.1f" height="%d" rx="2" '
                 'fill="%s"/>' % (LW, y, bw, BH, color))
        tx = LW + bw + 8
        anchor, fill = "start", PAL["ink"]
        if bw > BA - 66:
            tx, anchor, fill = LW + bw - 8, "end", "#FFFFFF"
        s.append('<text x="%.1f" y="%.1f" font-size="13" font-weight="600" '
                 'fill="%s" text-anchor="%s">%s</text>'
                 % (tx, y + BH / 2 + 4.5, fill, anchor, _esc(disp)))
    s.append("</g></svg>")
    return "".join(s)


def svg_line(series, zones=(), W=780, H=330, xlabel=""):
    """Multi-series line chart. series: [{name,color,points[[x,y]..],axis?}].
    zones: [{x0,x1,label,color}] shaded vertical bands."""
    import math
    L, R, T, B = 62, 62, 40, 48
    has_right = any(s.get("axis") == "right" for s in series)
    if not has_right:
        R = 24
    xs = [p[0] for s in series for p in s["points"]]
    x0, x1 = min(xs), max(xs)
    span = (x1 - x0) or 1
    xa, xb = x0 - 0.055 * span, x1 + 0.055 * span

    def X(x):
        return L + (x - xa) / (xb - xa) * (W - L - R)

    left = [s for s in series if s.get("axis") != "right"]
    lmax = max(p[1] for s in left for p in s["points"]) * 1.16 or 1

    def Yl(y):
        return T + (1 - y / lmax) * (H - T - B)

    right = [s for s in series if s.get("axis") == "right"]
    yrt = []
    if right:
        ys = [p[1] for s in right for p in s["points"]]
        rmin, rmax = min(ys) * 0.7, max(ys) * 1.3

        def Yr(y):
            t = ((math.log10(max(y, 1e-9)) - math.log10(rmin))
                 / (math.log10(rmax) - math.log10(rmin)))
            return T + (1 - t) * (H - T - B)

        yrt = [(v, Yr(v)) for v in (100, 200, 500, 1000, 2000, 5000, 10000)
               if rmin <= v <= rmax]

    def Y(s_, p):
        return Yr(p[1]) if s_.get("axis") == "right" else Yl(p[1])

    s = ['<svg viewBox="0 0 %d %d" xmlns="http://www.w3.org/2000/svg" '
         'style="width:100%%;height:auto">' % (W, H),
         '<g font-family="%s">' % FONT]
    # zone bands
    for z in zones:
        zx0, zx1 = X(z["x0"]), X(z["x1"])
        s.append('<rect x="%.1f" y="%d" width="%.1f" height="%d" fill="%s"/>'
                 % (zx0, T, zx1 - zx0, H - T - B, z.get("color", "rgba(0,0,0,.06)")))
        if z.get("label"):
            s.append('<text x="%.1f" y="%d" font-size="11.5" fill="%s" '
                     'text-anchor="middle">%s</text>'
                     % ((zx0 + zx1) / 2, T - 6, z.get("tcolor", PAL["ink2"]),
                        _esc(z["label"])))
    # left grid + labels
    for i in range(5):
        v = lmax * i / 4
        gy = Yl(v)
        s.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="%s" '
                 'stroke-width="1" stroke-dasharray="%s"/>'
                 % (L, gy, W - R, gy, PAL["line"], "0" if i == 0 else "3 4"))
        s.append('<text x="%d" y="%.1f" font-size="11" fill="%s" '
                 'text-anchor="end">%s</text>'
                 % (L - 8, gy + 4, PAL["ink2"], _fmt(v)))
    if yrt:
        for v, gy in yrt:
            s.append('<text x="%d" y="%.1f" font-size="11" fill="%s" '
                     'text-anchor="start">%s</text>'
                     % (W - R + 8, gy + 4, PAL["ink2"], _fmt(v)))
    # x ticks
    ticks = sorted(set(xs))
    if len(ticks) > 12:
        step = max(1, len(ticks) // 10)
        ticks = ticks[::step] + ([x1] if ticks[-1] != x1 else [])
    for x in ticks:
        s.append('<text x="%.1f" y="%d" font-size="11" fill="%s" '
                 'text-anchor="middle">%s</text>'
                 % (X(x), H - B + 20, PAL["ink2"], _fmt(x)))
    if xlabel:
        s.append('<text x="%.1f" y="%d" font-size="11.5" fill="%s" '
                 'text-anchor="middle">%s</text>'
                 % ((L + W - R) / 2, H - 8, PAL["ink2"], _esc(xlabel)))
    # series
    for s_ in series:
        pts = sorted(s_["points"])
        col = s_.get("color", PAL["blue"])
        pline = " ".join("%.1f,%.1f" % (X(p[0]), Y(s_, p)) for p in pts)
        s.append('<polyline points="%s" fill="none" stroke="%s" '
                 'stroke-width="2.6" stroke-linejoin="round"/>' % (pline, col))
        side = s_.get("label_side")
        show = s_.get("labels", True) and len(pts) <= 12
        prev_x = None
        for i, p in enumerate(pts):
            cx, cy = X(p[0]), Y(s_, p)
            peak = p[1] == max(q[1] for q in pts) and s_.get("mark_peak", True)
            r = 6 if peak else 4.2
            s.append('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="%s" '
                     'stroke="#FFF" stroke-width="1.6"/>'
                     % (cx, cy, r, PAL["hot"] if peak else col))
            if show:
                if side in ("above", "below"):
                    above = side == "above"
                elif prev_x is not None and cx - prev_x < 46:
                    above = i % 2 == 0
                else:
                    above = True
                dy = -13 if above else 22
                wgt = ' font-weight="700" fill="%s"' % PAL["hot"] if peak \
                    else ' fill="%s"' % PAL["ink2"]
                s.append('<text x="%.1f" y="%.1f" font-size="12"%s '
                         'text-anchor="middle">%s</text>'
                         % (cx, cy + dy, wgt, _esc(_fmt(p[1]))))
            prev_x = cx
    # legend
    lx = L
    for s_ in series:
        s.append('<rect x="%.1f" y="%d" width="11" height="11" fill="%s"/>'
                 % (lx, T - 26, s_.get("color", PAL["blue"])))
        nm = s_.get("name", "") + ("（右轴 log）" if s_.get("axis") == "right" else "")
        s.append('<text x="%.1f" y="%d" font-size="12" fill="%s">%s</text>'
                 % (lx + 17, T - 16.5, PAL["ink"], _esc(nm)))
        lx += 30 + 6.2 * len(nm)
    s.append("</g></svg>")
    return "".join(s)


def chart_div(svg):
    return '<div class="chart">%s</div>' % svg


def cells_of(row):
    if isinstance(row, dict):
        return row.get("c") or []
    return row


def is_num(cell):
    if isinstance(cell, (int, float)):
        return True
    return bool(NUM_RE.match(str(cell))) and not re.match(r"^\s*-\D", str(cell))


def resolve_num_cols(num_cols, head, rows):
    """Return (set_of_numeric_col_idx, auto_flag)."""
    if num_cols == "auto":
        auto = []
        for j in range(len(head)):
            vals = [cells_of(r)[j] for r in rows
                    if len(cells_of(r)) > j and cells_of(r)[j] != ""]
            if vals and all(is_num(v) for v in vals):
                auto.append(j)
        return set(auto), False
    if num_cols is None:
        return set(), True
    return set(num_cols), False


def render_row(row, num_set, auto):
    cells = cells_of(row)
    hot = isinstance(row, dict) and row.get("hot")
    tag = row.get("tag") if isinstance(row, dict) else None
    tagcls = (row.get("tagcls") or "") if isinstance(row, dict) else ""
    tds = []
    for j, cell in enumerate(cells):
        cls = []
        if (j in num_set) or (auto and is_num(cell)):
            cls.append("num")
        if hot:
            cls.append("hot")
        inner = str(cell)
        if tag and j == 0:
            inner += '<span class="tag %s">%s</span>' % (tagcls, tag)
        attr = ' class="%s"' % " ".join(cls) if cls else ""
        tds.append("<td%s>%s</td>" % (attr, inner))
    return "<tr>" + "".join(tds) + "</tr>"


def render_table(head, rows, num_cols="auto", note=None):
    num_set, auto = resolve_num_cols(num_cols, head, rows)
    ths = []
    for j, h in enumerate(head):
        numeric = (j in num_set) or (auto and j > 0
                                     and all(is_num(cells_of(r)[j])
                                             for r in rows
                                             if len(cells_of(r)) > j))
        ths.append("<th%s>%s</th>" % (' class="num"' if numeric else "", h))
    body = "".join(render_row(r, num_set, auto) for r in rows)
    # Wrap in a scroll container: nowrap headers make wide tables exceed the
    # viewport on phones; without this the whole page scrolls sideways.
    html = ['<div class="tbl-scroll"><table><thead><tr>%s</tr></thead>'
            '<tbody>%s</tbody></table></div>' % ("".join(ths), body)]
    if note:
        html.append('<p class="tbl-note">%s</p>' % note)
    return "\n".join(html)


def render_ncmoe(sec):
    layers = int(sec.get("layers", 41))
    prefix = sec.get("prefix", "ncmoe")
    out = ['<div class="stack-card">']
    for row in sec.get("rows", []):
        n = int(row.get("n", 0))
        tg = row.get("tg")
        overflow = row.get("overflow")
        best = row.get("best")
        note = row.get("note")
        label = "%s %d" % (prefix, n)
        if note:
            label += ' <span style="color:var(--ink-2)">(%s)</span>' % note
        cells = []
        for i in range(layers):
            if i < n:
                cells.append('<span class="cell c"></span>')
            elif overflow:
                cells.append('<span class="cell bad"></span>')
            elif best:
                cells.append('<span class="cell best"></span>')
            else:
                cells.append('<span class="cell"></span>')
        ts = ('<span class="stack-ts best">%.1f <span class="u">t/s</span></span>'
              % tg if best else
              '<span class="stack-ts">%.1f <span class="u">t/s</span></span>' % tg)
        out.append('<div class="stack-row"><span class="stack-ngl">%s</span>'
                   '<div class="cells">%s</div>%s</div>'
                   % (label, "".join(cells), ts))
    out.append('<div class="legend">'
               '<span><i style="background:#EFE3D3;border:1px solid var(--cpu)"></i>'
               'Layers in RAM (%s)</span>'
               '<span><i style="background:var(--blue)"></i>Fully in VRAM</span>'
               '<span><i style="background:#C9CDD0;border:1px solid var(--tick)"></i>'
               'VMM overflow (driver used RAM silently)</span>'
               '<span><i style="background:var(--hot)"></i>Best</span></div>' % prefix)
    out.append("</div>")
    if sec.get("note"):
        out.append('<p class="stack-note">%s</p>' % sec["note"])
    return "\n".join(out)


def render_commands(cmd_text):
    lines = []
    for line in cmd_text.rstrip("\n").split("\n"):
        if line.lstrip().startswith("#"):
            lines.append('<span class="c">%s</span>' % line)
        else:
            lines.append(line)
    return '<div class="cmd">%s</div>' % "\n".join(lines)


def _cpu_name():
    """Cross-platform CPU model string, or None."""
    import platform
    import subprocess
    try:
        if sys.platform == "win32":
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True, text=True, timeout=5).stdout.strip()
            if out:
                return out
        elif sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                 capture_output=True, text=True,
                                 timeout=5).stdout.strip()
            if out:
                return out
        name = platform.processor()
        if name:
            return name
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return None


def _ram_gib():
    """Cross-platform physical RAM in GiB, or None."""
    import subprocess
    try:
        if sys.platform == "win32":
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "[math]::Round((Get-CimInstance Win32_ComputerSystem)."
                 "TotalPhysicalMemory/1GB,1)"],
                capture_output=True, text=True, timeout=5).stdout.strip()
            return float(out) if out else None
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            size = os.sysconf("SC_PAGE_SIZE")
            if pages and size:
                return pages * size / 1024 ** 3
    except Exception:
        pass
    return None


def auto_meta(model_kv, model_path):
    chips = []
    try:
        import subprocess
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total",
             "--format=csv,noheader"], capture_output=True, text=True,
            timeout=5).stdout.strip().splitlines()[0]
        name, mib = [x.strip() for x in out.split(",")]
        chips.append("GPU %s %.0fGB" % (name, float(mib.replace(" MiB", "")) / 1024))
    except Exception:
        pass
    cpu, ram = _cpu_name(), _ram_gib()
    parts = []
    if cpu:
        parts.append("CPU %s" % cpu)
    if ram:
        parts.append("RAM %.0fGB" % ram)
    if parts:
        chips.append(" · ".join(parts))
    if model_kv:
        size = os.path.getsize(model_path) / 1024**3
        arch = model_kv.get("general.architecture", "?")
        n = model_kv.get("expert_count")
        moe = (" · %d experts" % n) if n else ""
        chips.append("%s %.2f GiB (%s%s)" % (
            os.path.basename(model_path), size, arch, moe))
    return chips


def build(spec, model_path=None):
    kv = None
    if model_path:
        try:
            kv = read_gguf_kv(resolve_model(model_path))
        except Exception:
            kv = None
    if kv and not spec.get("meta"):
        spec["meta"] = auto_meta(kv, resolve_model(model_path))

    parts = ['<!DOCTYPE html>\n<html lang="zh-CN">\n<head>\n<meta charset="UTF-8">',
             '<meta name="viewport" content="width=device-width, initial-scale=1.0">',
             "<title>%s</title>" % spec.get("title", "llama-tune report").replace("<br>", " "),
             FONTS, "<style>%s</style>\n</head>\n<body>\n" % CSS,
             '<div class="wrap">', "<header>"]
    chips = spec.get("meta") or []
    if chips:
        parts.append('<div class="meta-row">%s</div>'
                     % "".join("<span>%s</span>" % c for c in chips))
    parts.append("<h1>%s</h1>" % spec.get("title", ""))
    if spec.get("subtitle"):
        parts.append('<p class="sub">%s</p>' % spec["subtitle"])
    parts.append("</header>")

    ro = spec.get("readout")
    if ro:
        dl = "".join("<dt>%s</dt><dd>%s</dd>" % (k, v) for k, v in ro.get("dl", []))
        parts.append('<div class="readout">'
                     '<div class="big-num">%s<small>%s</small></div>'
                     '<dl>%s</dl>%s</div>'
                     % (ro.get("big", ""), ro.get("unit", ""), dl,
                        '<div class="readout-cap">%s</div>' % ro["cap"]
                        if ro.get("cap") else ""))

    def section(sec_id, sec):
        if not sec:
            return ""
        buf = ['<section id="%s">' % sec_id, "<h2>%s</h2>" % sec["h2"]]
        if sec.get("lead"):
            buf.append('<p class="lead">%s</p>' % sec["lead"])
        buf.append(sec["body"])
        buf.append("</section>")
        return "\n".join(buf)

    def table_with_chart(sec):
        """Table + auto bar chart of the generation-metric column."""
        body = render_table(sec["head"], sec["rows"],
                            sec.get("num_cols", "auto"), sec.get("note"))
        ci = find_metric_col(sec["head"], sec["rows"])
        if ci is not None:
            items = []
            for r in sec["rows"]:
                cells = cells_of(r)
                if len(cells) <= ci:
                    continue
                m = parse_metric(cells[ci])
                if not m:
                    continue
                lab = _clean(cells[0])
                if len(lab) > 17:
                    lab = lab[:17] + "…"
                if isinstance(r, dict) and r.get("hot"):
                    lab += " ★"
                items.append((lab, m[1], m[0], _bar_color(r)))
            if len(items) >= 2:
                body = chart_div(svg_hbar(items)) + body
        return body

    trap = spec.get("trap")
    if trap:
        trap["body"] = table_with_chart(trap)
    ncmoe = spec.get("ncmoe")
    if ncmoe:
        series = ncmoe.get("series")
        if not series:
            series = [{"name": "生成 t/s", "color": PAL["blue"],
                       "points": [[r.get("n", 0), r.get("tg", 0)]
                                  for r in ncmoe.get("rows", [])]}]
        chart = svg_line(series, ncmoe.get("zones", ()),
                         xlabel="%s N" % ncmoe.get("prefix", "ncmoe"))
        ncmoe["body"] = (chart_div(chart) + render_ncmoe(ncmoe))
    for i, tb in enumerate(spec.get("tables", [])):
        tb["body"] = table_with_chart(tb)
        if not tb.get("id"):
            tb["id"] = "table%d" % i

    comments = spec.get("comments")
    if comments:
        items = "".join('<div class="comment"><div class="who">%s</div><p>%s</p></div>'
                        % (c.get("who", ""), c.get("text", ""))
                        for c in comments.get("items", []))
        comments["body"] = '<div class="comments">%s</div>' % items

    verdict = spec.get("verdict")
    if verdict:
        buf = ['<div class="verdict">']
        if verdict.get("items"):
            buf.append("<ol>%s</ol>" % "".join("<li>%s</li>" % li
                                               for li in verdict["items"]))
        if verdict.get("commands"):
            buf.append(render_commands(verdict["commands"]))
        buf.append("</div>")
        verdict["body"] = "\n".join(buf)

    order = [("trap", trap), ("ncmoe", ncmoe)]
    order += [(tb.get("id"), tb) for tb in spec.get("tables", [])]
    order += [("comments", comments), ("verdict", verdict)]
    for sid, sec in order:
        if sec:
            parts.append(section(sid, sec))

    if spec.get("footer"):
        parts.append("<footer>%s</footer>" % spec["footer"])
    parts.append("</div>\n</body>\n</html>")
    return "\n".join(parts)


SPEC_EXAMPLE = {
    "title": "Model name, <br>the one-line question this report answers",
    "subtitle": "One-paragraph verdict: can it run, what is the trap, what is optimal.",
    "meta": ["BENCH DATE 2026-11-03", "GPU RTX 4060 Ti 16GB",
             "CPU i5-13600KF · RAM 64GB DDR5-6400", "LLAMA.CPP b12065 CUDA 12.4"],
    "readout": {"big": "55.0", "unit": "t/s @ 32K",
                "dl": [["Optimal 32K config", "-ncmoe 14"]],
                "cap": "One-line takeaway under the hero number."},
    "trap": {"h2": "Can it run?",
             "lead": "The hidden VMM overflow explanation.",
             "head": ["Option", "Prefill t/s", "Gen t/s", "Verdict"],
             "rows": [["CPU only", "8.8", "9.5", "baseline"],
                      {"c": ["-ngl 42 full GPU", "195", "10.95", "silent overflow"],
                       "tag": "trap", "tagcls": "warn"},
                      {"c": ["-ncmoe 12-14", "558~1441", "55~59", "correct"],
                       "tag": "recommended", "hot": True}]},
    "ncmoe": {"h2": "-ncmoe sweep", "layers": 41,
              "lead": "First N expert layers stay in RAM, the rest go to VRAM.",
              "rows": [{"n": 8, "tg": 16.9, "overflow": True},
                       {"n": 12, "tg": 59.2, "best": True, "note": "short ctx"}],
              "series": [{"name": "short ctx (bench)", "color": "#0B5FFF",
                          "points": [[6, 15.3], [8, 16.9], [10, 18.9],
                                     [12, 59.2], [14, 56.1], [16, 55.5],
                                     [18, 52.9], [22, 49.6], [26, 46.4],
                                     [30, 40.2]]}],
              "zones": [{"x0": 5, "x1": 11, "label": "VMM overflow",
                         "color": "rgba(166,38,32,.10)"}],
              "note": "bench conditions."},
    "tables": [{"h2": "32K context sweep", "head": ["Config", "pp", "tg"],
                "rows": [["-ncmoe 14", "1441", "54.97"]], "note": "server measured."}],
    "comments": {"lead": "Cross-check of external claims.",
                 "items": [{"who": "UP pinned comment", "text": "..."}]},
    "verdict": {"items": ["Conclusion one.", "Conclusion two."],
                "commands": "# recommended 32K command\nllama server -m model.gguf -ngl 42 -ncmoe 14"},
    "footer": "build · quant · layers · source of external data",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spec", help="JSON report spec (see --spec-example)")
    ap.add_argument("--input", help="model: a directory or a .gguf file")
    ap.add_argument("--out", help="output html path")
    ap.add_argument("--spec-example", action="store_true",
                    help="print a full spec example and exit")
    a = ap.parse_args()

    if a.spec_example:
        print(json.dumps(SPEC_EXAMPLE, ensure_ascii=False, indent=2))
        return
    if not a.out:
        sys.exit("--out is required")
    spec = {}
    if a.spec:
        with open(a.spec, "r", encoding="utf-8") as f:
            spec = json.load(f)
    if not spec and not a.input:
        sys.exit("nothing to render: pass --spec and/or --input")
    html = build(spec, a.input)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(html)
    print("wrote %s (%d bytes)" % (a.out, len(html)))


if __name__ == "__main__":
    main()
