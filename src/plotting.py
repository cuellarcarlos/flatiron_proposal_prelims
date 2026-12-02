import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb, ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory
from scipy.interpolate import CubicSpline
from .occupancy import true_metrics
from .structures import n_chains
from .numbering import auth_num, region

# small fonts, thin axes, no top/right spines, embedded pdf fonts
style = {'font.size': 7.5, 'axes.labelsize': 7.5, 'axes.titlesize': 8,
         'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
         'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6,
         'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
         'xtick.bottom': True, 'ytick.left': True,
         'xtick.direction': 'out', 'ytick.direction': 'out',
         'axes.spines.top': False, 'axes.spines.right': False,
         'font.family': 'sans-serif', 'mathtext.default': 'regular',
         'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300}

# pi orange, lpa teal
lipid_colors = {'pi': 'tab:orange', 'lpa': '#13848B'}

# color, marker and legend name of each method
meth_style = {'counting': ('tab:blue', 's', 'Hard counting'),
              'diagonal': ('tab:orange', 'X', 'Per-site likelihood'),
              'calibrated': ('tab:green', 'o', 'Calibrated likelihood'),
              'oracle': ('tab:red', 'D', 'Known-model likelihood'),
              'full known geometry': ('tab:red', 'D', 'Known geometry')}

# x tick label of each error mode / view distribution
mode_ticks = {'independent': 'None', 'uniform': 'Uniform', 'first harmonic': 'Harmonic',
              'alternating': 'Alternating', 'isotropic': 'Isotropic',
              'side-biased': 'Side-rich'}

def save_fig(fig, path):
    for ext in ['pdf', 'png']:
        fig.savefig(f'{path}.{ext}', facecolor='white', bbox_inches='tight', pad_inches=.04)

def est_panel(ax, df, metric, truth, modes, methods, ylim, xlabel):
    # median (marker) and 10-90% range (line) of kappa or C
    lo, hi = ylim
    pad = .05 * (hi - lo)
    width = .8 / len(methods)
    for i, mode in enumerate(modes):
        for j, method in enumerate(methods):
            color, marker, name = meth_style[method]
            # only fits that pass the optimality check
            fits = df[(df['mode'] == mode) & (df.truth == truth) & (df.method == method)
                      & df.success]
            q10, q50, q90 = np.quantile(100 * fits[metric], [.1, .5, .9])
            x = i + (j - (len(methods) - 1) / 2) * width
            ax.vlines(x, *np.clip([q10, q90], lo + pad, hi - pad), color=color, lw=1.0,
                      zorder=2)

            if lo <= q50 <= hi:
                ax.plot(x, q50, marker, color=color, ms=4.2, mec='white', mew=.4, zorder=3)
            else:
                # median off the axis: triangle at the edge + its value
                if abs(q50) >= 10:
                    label = f'{q50:.0f}'
                else:
                    label = f'{q50:.1f}'
                label = label.replace('-', '−')
                if q50 > hi:
                    ax.plot(x, hi - pad, '^', color=color, ms=4.2, zorder=3)
                    ax.text(x, hi - pad - 1.3 * pad, label, fontsize=5.5, color=color,
                            rotation=90, ha='center', va='top')
                else:
                    ax.plot(x, lo + pad, 'v', color=color, ms=4.2, zorder=3)
                    ax.text(x, lo + pad + 1.3 * pad, label, fontsize=5.5, color=color,
                            rotation=90, ha='center', va='bottom')

            # open triangles: the 10-90% range goes past the axis
            if q10 < lo and q50 >= lo:
                ax.plot(x, lo + pad, 'v', mfc='white', mec=color, ms=3.5, zorder=3)
            if q90 > hi and q50 <= hi:
                ax.plot(x, hi - pad, '^', mfc='white', mec=color, ms=3.5, zorder=3)

    if metric == 'C':
        true_val = true_metrics(truth)[1]
        ax.set_ylabel(r'Estimated $C$ ($\times 10^{-2}$)', labelpad=2)
    else:
        true_val = true_metrics(truth)[2]
        ax.set_ylabel(r'Estimated $\kappa$ ($\times 10^{-2}$)', labelpad=2)
    ax.axhline(100 * true_val, color='#222222', lw=.8, ls=(0, (3, 2)), zorder=1)
    if true_val != 0:
        ax.axhline(0, color='#C8C8C8', lw=.6, zorder=0)

    ax.set_xticks(range(len(modes)), [mode_ticks[m] for m in modes], rotation=30,
                  ha='right', rotation_mode='anchor')
    ax.set_xlim(-.5, len(modes) - .5)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(xlabel, labelpad=2)
    ax.tick_params(axis='x', bottom=True, length=2.5, pad=2)

def add_legend(fig, methods, anchor, ncol):
    handles = []
    for method in methods:
        color, marker, name = meth_style[method]
        handles.append(Line2D([0], [0], marker=marker, color=color, mec='white', mew=.4,
                              ls='-', lw=1, ms=4.5, label=name))
    handles.append(Line2D([0], [0], color='#222222', lw=.8, ls=(0, (3, 2)),
                          label='True value'))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=anchor, ncol=ncol,
               frameon=False, columnspacing=1.3, handletextpad=.4, handlelength=1.6)

def draw_mol(ax, scene):
    ax.set_aspect('equal')
    ax.set_axis_off()
    traces = scene['traces']
    lipids = scene['lipids']

    # square box (in A)
    points = np.vstack(traces + [lipid['coords'] for lipid in lipids])
    low = points[:, :2].min(axis=0)
    high = points[:, :2].max(axis=0)
    mid = (low + high) / 2
    half = .54 * np.max(high - low)  # .54 leaves a small margin
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)

    # scale to the panel size
    box = ax.get_position()
    panel_in = min(box.width * ax.figure.get_figwidth(),
                       box.height * ax.figure.get_figheight())
    pts_per_A = 72 * panel_in / (2 * half)

    # smooth each trace, then draw short pieces back to front
    pieces = []
    for trace in traces:
        t = np.arange(len(trace))
        fine = np.linspace(0, t[-1], 5 * (len(trace) - 1) + 1)
        smooth = CubicSpline(t, trace, axis=0, bc_type='natural')(fine)
        pieces.append(np.stack([smooth[:-1], smooth[1:]], axis=1))
    pieces = np.concatenate(pieces)
    z = pieces[:, :, 2].mean(axis=1)
    order = np.argsort(z)
    depth = (z[order] - z.min()) / np.ptp(z)
    shade = .58 + .25 * depth  # light grays so the lipids pop
    shades = np.column_stack([shade, shade, np.minimum(shade + .025, 1)])
    width = max(.65, 1.85 * pts_per_A)  # protein width, 1.85 looked best
    ax.add_collection(LineCollection(pieces[order, :, :2], colors=shades, linewidths=width,
                                     capstyle='round', zorder=1))

    # lipid sticks
    stick = max(.75, 1.05 * pts_per_A)  # thinner sticks look cleaner
    depths = [lipid['coords'][:, 2].mean() for lipid in lipids]
    for k in np.argsort(depths, kind='stable'):
        coords = lipids[k]['coords']
        color = lipid_colors[lipids[k]['kind']]
        rgb = np.array(to_rgb(color))
        sticks = coords[lipids[k]['bonds'], :2]
        ax.add_collection(LineCollection(sticks, colors=[rgb * .62], linewidths=stick + .45,
                                         capstyle='round', zorder=3))
        ax.add_collection(LineCollection(sticks, colors=[rgb], linewidths=stick,
                                         capstyle='round', zorder=4))
        ax.scatter(coords[:, 0], coords[:, 1], s=(stick * 1.10)**2, color=color,
                   edgecolors='none', zorder=5)

def draw_barcode(ax, ax_top, system, b, pocket, manifest, numbering, cax):
    # heatmap of the subunits w a modeled contact + segment/pocket track
    cols = [c for c in b.columns if b[c].max() > 0]
    nchains = n_chains[system]
    counts = np.rint(b[cols].to_numpy(float) * nchains)

    # one color per number of subunits (0 = light gray)
    levels = np.concatenate([[0.], np.linspace(.38, .95, nchains)])
    colors = plt.get_cmap('Blues')(levels)
    colors[0] = (.955, .962, .972, 1)  # 0 subunits = light gray
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(nchains + 2) - .5, nchains + 1)
    im = ax.imshow(counts, aspect='auto', cmap=cmap, norm=norm, interpolation='nearest')

    # row labels: pdb id + shorter condition name
    shorter = {'Empty pocket': 'Empty VP', 'adjacent': 'Adj.', 'opposite': 'Opp.',
               ' consensus': '', 'closed': 'Closed', 'dilated': 'Dilated', 'open': 'Open',
               'asolectin': 'Asolectin', 'VP 4 C': 'VP 4 °C', 'VP 25 C': 'VP 25 °C'}
    meta = manifest.set_index('pdb')
    labels = []
    for pdb_id in b.index:
        cond = meta.loc[pdb_id, 'condition']
        for old, new in shorter.items():
            cond = cond.replace(old, new)
        labels.append(f'{pdb_id}  {cond}')
    ax.set_yticks(range(len(b)), labels)
    ax.tick_params(axis='y', length=0, pad=2)

    # white lines between series
    series = meta.loc[b.index, 'series'].to_numpy()
    for i in range(len(series) - 1):
        if series[i] != series[i + 1]:
            ax.axhline(i + .5, color='white', lw=1.6)

    # runs of columns in the same segment or linker: [name, first, last]
    auths = [auth_num(numbering, c) for c in cols]
    groups = []
    for j, author in enumerate(auths):
        name = region(numbering, author)
        if len(groups) == 0 or groups[-1][0] != name:
            groups.append([name, j, j])
        groups[-1][2] = j
    for name, first, last in groups[1:]:
        ax.axvline(first - .5, color='white', lw=1.0)

    # tick the 1st column of each segment
    # plus linkers if there's room
    segments = [s[0] for s in numbering['segments']]
    ticks = [first for name, first, last in groups if name in segments]
    for name, first, last in groups:
        if name not in segments and all(abs(first - t) >= 2.5 for t in ticks):
            ticks.append(first)
    ticks = sorted(ticks)
    ax.set_xticks(ticks, [str(auths[j]) for j in ticks], rotation=90, fontsize=6)
    ax.tick_params(axis='x', bottom=True, length=2.5, pad=1.5)
    ax.set_xlabel('Residue (contact positions only)', labelpad=1)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # top track: tm segments, linkers (thin) and pocket residues
    ax_top.set_xlim(ax.get_xlim())
    ax_top.set_ylim(0, 2)
    ax_top.set_axis_off()
    for name, first, last in groups:
        if name in segments:
            ax_top.add_patch(Rectangle((first - .45, 1.15), last - first + .9, .7,
                                       color='#8C96A3', lw=0))
            if last - first >= 1:
                ax_top.text((first + last) / 2, 1.5, name, ha='center', va='center',
                            fontsize=6, color='white', fontweight='bold')
        else:
            ax_top.add_patch(Rectangle((first - .45, 1.42), last - first + .9, .16,
                                       color='#D5D9DE', lw=0))
    for j, c in enumerate(cols):
        if c in pocket:
            ax_top.add_patch(Rectangle((j - .42, .25), .84, .55, color=lipid_colors['pi'],
                                       lw=0))
    ax_top.text(-.8, .5, 'Pocket', ha='right', va='center', fontsize=6.5,
                color=lipid_colors['pi'])

    cb = plt.colorbar(im, cax=cax, ticks=range(nchains + 1))
    cb.ax.set_title('Subunits', fontsize=6, pad=3, loc='left')
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=6, length=2, pad=1.5)
    cb.outline.set_visible(False)

def disagree_panel(ax, pairs, seed):
    # pairwise disagreement within series vs between conditions
    rng = np.random.default_rng(seed)
    pairs = pairs[pairs.site_class == 'all']
    x = 0
    ticks = []
    labels = []
    for system, name in [('trpv1', 'TRPV1'), ('glic', 'GLIC')]:
        first = x
        for pair_type, label, color in [('within series', 'Same', 'tab:blue'),
                                        ('between groups', 'Different', 'tab:orange')]:
            d = pairs[(pairs.system == system) & (pairs.pair_type == pair_type)].distance
            d = d.dropna()
            jitter = rng.uniform(-.2, .2, len(d))  # small x jitter so pts don't stack
            ax.scatter(x + jitter, d, s=8, color=color, alpha=.85, edgecolors='none')
            ax.plot([x - .32, x + .32], [d.median()] * 2, color='#222222', lw=1.3)
            ticks.append(x)
            labels.append(f'{label}\n({len(d)})')
            x += 1.2
        ax.text((first + x - 1.2) / 2, 1.06, name, ha='center', va='bottom', fontsize=6.5,
                fontweight='bold')
        x += .4

    ax.set_xticks(ticks, labels, fontsize=6)
    ax.tick_params(axis='x', bottom=True, length=2.5, pad=2)
    ax.set_xlim(-.6, x - 1.0)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, .5, 1])
    ax.set_ylabel('Weighted Jaccard\ndisagreement', labelpad=2)
    ax.grid(axis='y', lw=.4, alpha=.3)
    ax.set_axisbelow(True)

def row_title(fig, ax, x, text):
    # title at a fig x position so the titles line up
    transform = blended_transform_factory(fig.transFigure, ax.transAxes)
    ax.text(x, 1.04, text, transform=transform, fontsize=8, fontweight='bold', ha='left',
            va='bottom')
