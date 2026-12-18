import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.path import Path
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Affine2D

FINGERS = ['thumb', 'index', 'middle', 'ring', 'little']  # finger 1-5

# slender triangle pointing to +x, centred on the origin
ARROWHEAD = Path([[1, 0], [-.5, .55], [-.5, -.55], [1, 0]], closed=True)

# anatomical direction of the finger-frame axes (fingers 2-5): +Fy extension, -Fy flexion,
# +Fx radial (towards the thumb), -Fx ulnar
DIRECTIONS = {(0, 1): 'ext', (0, -1): 'flx', (1, 0): 'rad', (-1, 0): 'uln'}


def arrowhead(angle):
    """
    Marker: ARROWHEAD centred on the point, its tip `angle` degrees counter-clockwise from +x.

    The rotation is applied after matplotlib scales the marker, so every direction has the same size.
    """
    return MarkerStyle(ARROWHEAD, transform=Affine2D().rotate_deg(angle))


def force_pattern_stats(data, epoch='Hold'):
    """
    Mean and SD across trials of each finger's Fx and Fy in one epoch, per condition.

    :param data: force table, one row per trial (columns finger, angle, forceLevel, fx1<epoch>..fy5<epoch>)
    :param epoch: 'Hold' or 'Peak'
    :return: DataFrame with columns shown (finger whose force is given, 1-5), finger (instructed), angle,
             forceLevel, fx_mean, fx_std, fy_mean, fy_std
    """
    cond = ['finger', 'angle', 'forceLevel']
    force = pd.concat([data[cond + [f'f{ax}{f}{epoch}' for ax in 'xy']]
                       .rename(columns={f'fx{f}{epoch}': 'fx', f'fy{f}{epoch}': 'fy'}).assign(shown=f)
                       for f in range(1, 6)])
    force = force.groupby(['shown'] + cond)[['fx', 'fy']].agg(['mean', 'std'])
    force.columns = [f'{c}_{s}' for c, s in force.columns]
    return force.reset_index()


def draw_task_layout(ax, levels, angles, tol, color='grey', lw=.8):
    """
    Task screen on `ax`, in force units (N): a solid circle at each force level, a dotted tolerance circle
    (radius `tol`) around each target (every level x angle) and around the origin.
    """
    for level in levels:
        ax.add_patch(plt.Circle((0, 0), level, fill=False, color=color, lw=lw, zorder=0))
        for a in np.radians(angles):
            ax.add_patch(plt.Circle((level * np.cos(a), level * np.sin(a)), tol, fill=False, color=color, lw=lw,
                                    ls=':', zorder=0))
    ax.add_patch(plt.Circle((0, 0), tol, fill=False, color=color, lw=lw, ls=':', zorder=0))


def add_direction_key(fig, leg, axs, h=.26, gap=.05, fontsize=8, color='grey'):
    """
    Arrows naming the anatomical directions (DIRECTIONS), placed above the legend `leg`; key and legend together
    are centred vertically on the axes `axs` (one row).

    Lays out the figure and then switches its layout engine off, so call it last.

    :param h: key height, figure fraction
    :param gap: gap between key and legend, figure fraction
    :return: the key's axes
    """
    w = h * fig.get_figheight() / fig.get_figwidth()
    fig.canvas.draw()  # lay out the figure, then freeze it to place legend and key by hand
    fig.set_layout_engine('none')
    to_fig = fig.transFigure.inverted()
    bb = leg.get_window_extent().transformed(to_fig)
    panel = axs[0].get_position()
    leg.set_loc('lower left')
    leg.borderaxespad = 0  # anchor the legend box itself, with no padding
    leg.set_bbox_to_anchor((bb.x0, (panel.y0 + panel.y1) / 2 - (bb.height + gap + h) / 2), transform=fig.transFigure)
    fig.canvas.draw()
    bb = leg.get_window_extent().transformed(to_fig)
    key = fig.add_axes([bb.x0 + (bb.width - w) / 2, bb.y1 + gap, w, h])
    key.set(xlim=(-1, 1), ylim=(-1, 1), aspect='equal')
    key.axis('off')
    for (dx, dy), label in DIRECTIONS.items():
        key.annotate('', xy=(.55 * dx, .55 * dy), xytext=(0, 0), arrowprops=dict(arrowstyle='->', color=color, lw=1))
        key.text(.65 * dx, .65 * dy, label, fontsize=fontsize, color=color,
                 ha={1: 'left', -1: 'right', 0: 'center'}[dx], va={1: 'bottom', -1: 'top', 0: 'center'}[dy])
    return key


def plot_force_patterns(fig, axs, data, epoch='Hold', title=None, ms=9, alpha=.6):
    """
    Force of each finger per condition, in the task's Fx-Fy space, over the task layout.

    One panel per finger (the finger whose force is shown), in hand order from left to right. Colour = instructed
    finger; each marker is a triangle pointing in the target direction, open for the lower force level(s) and
    filled for the highest. Markers: mean Fx, Fy across trials; bars: SD of Fx and Fy. Circles: target force
    levels (solid), tolerance around each target and around the origin (dotted). A key above the legend names
    the anatomical directions.

    Draws the legend and the key at the right of the figure, then switches the figure's layout engine off
    (see add_direction_key): set the figure up beforehand, e.g.
    fig, axs = plt.subplots(1, 5, figsize=(11, 3), layout='constrained').

    :param fig: figure with a constrained layout (for the legend outside the panels)
    :param axs: 5 axes in a row, one per finger
    :param data: force table, one row per trial (columns hand, finger, angle, forceLevel, tolerance,
                 fx1<epoch>..fy5<epoch>), e.g. successful trials only
    :param epoch: 'Hold' or 'Peak'
    :param title: figure title; default '<Hand> hand force patterns'
    :return: leg, key (the legend and the axes of the direction key)
    """
    axs = np.ravel(axs)
    if len(axs) != 5:
        raise ValueError(f'plot_force_patterns needs 5 axes, one per finger; got {len(axs)}')
    force = force_pattern_stats(data, epoch)
    hand = data['hand'].iloc[0]
    levels = sorted(force['forceLevel'].unique())
    angles = sorted(force['angle'].unique())
    tol = data['tolerance'].iloc[0]
    fill = dict(zip(levels, ['white'] * (len(levels) - 1) + [None]))  # open markers for the lower level(s)
    colors = sb.color_palette('colorblind', 5)
    order = range(5, 0, -1) if hand == 'left' else range(1, 6)  # panels in hand order, left to right
    lim = max((np.abs(force[['fx_mean', 'fy_mean']].to_numpy()) + force[['fx_std', 'fy_std']].to_numpy()).max(), max(levels) + tol) * 1.05

    for ax, shown in zip(axs, order):
        draw_task_layout(ax, levels, angles, tol)
        for (k, a, level), s in force[force['shown'] == shown].groupby(['finger', 'angle', 'forceLevel']):
            c = colors[k - 1]
            ax.errorbar(s['fx_mean'], s['fy_mean'], xerr=s['fx_std'], yerr=s['fy_std'], marker=arrowhead(a),
                        ms=ms, alpha=alpha, color=c, mfc=fill[level] or c, mec=c if fill[level] else 'none',
                        elinewidth=.8)
        ax.set_title(f'{FINGERS[shown - 1]} force')
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect='equal')
        ax.axis('off')

    handles = [Line2D([], [], ls='', marker='o', ms=6, alpha=alpha, color=colors[f - 1], mec='none',
                      label=FINGERS[f - 1]) for f in order]
    handles += [Line2D([], [], ls='', marker=arrowhead(90), ms=ms, color='grey', mfc=fill[l] or 'grey',
                       mec='grey' if fill[l] else 'none', label=f'{l} N') for l in levels]
    leg = fig.legend(handles=handles, loc='outside right center', frameon=False,)

    fig.suptitle(title, fontweight='bold')
    key = add_direction_key(fig, leg, axs)
    return leg, key


def plot_behav_polar(fig, axs, data, columns, styles=None, estimator='median', colors=('#6BAED6', '#08306B'),
                     lw=1.5, title=None):
    """
    Per-trial measures (e.g. individuation index, execution time) per target direction, one polar panel per
    instructed finger (hand order, left to right).

    Angle = target direction; radius = each measure across trials (`estimator`) for each target direction, as a
    closed line. Colour = force level; line style = measure (see `styles`), only with more than one measure:
    with one, all lines are solid and its label is the legend title.
    All panels share the radial scale (centre at 0, or below if any value is negative).

    :param fig: figure with a constrained layout (for the legend outside the panels)
    :param axs: 5 polar axes in a row, one per instructed finger, e.g.
                plt.subplots(1, 5, subplot_kw=dict(projection='polar'), layout='constrained')
    :param data: force table, one row per trial (columns hand, finger, angle, forceLevel and `columns`)
    :param columns: {legend label: column}, in legend order, e.g. {'peak': 'individuationPeak', 'hold': 'individuationHold'};
                    or one column name (label = the name)
    :param styles: {legend label: line style}, e.g. {'peak': ':'}; labels not given use the defaults ('hold' solid,
                   'peak' dashed), any other label the first style not in use
    :param estimator: aggregation across trials, any pandas aggregation name ('median', 'mean', ...)
    :param colors: one colour per force level, lowest first
    :param title: figure title (suptitle); none if None
    :return: legend
    """
    if isinstance(columns, str):
        columns = {columns: columns}
    styles = {e: s for e, s in {'hold': '-', 'peak': '--', **(styles or {})}.items() if e in columns}  # by label
    spare = iter(s for s in ['-', '--', ':', '-.'] if s not in styles.values())  # any other column
    styles = {e: styles.get(e) or next(spare) for e in columns}
    axs = np.ravel(axs)
    if len(axs) != 5:
        raise ValueError(f'plot_behav_polar needs 5 axes, one per finger; got {len(axs)}')

    ensl = data.groupby(['finger', 'forceLevel', 'angle'])[list(columns.values())].agg(estimator).reset_index()
    levels = sorted(ensl['forceLevel'].unique())
    if len(colors) < len(levels):
        raise ValueError(f'{len(levels)} force levels but {len(colors)} colours')
    colors = dict(zip(levels, colors))
    angles = sorted(ensl['angle'].unique())
    vals = ensl[list(columns.values())].to_numpy()
    rmin, rmax = min(0, vals.min() * 1.05), vals.max() * 1.05  # centre below 0 if any value is negative
    order = range(5, 0, -1) if data['hand'].iloc[0] == 'left' else range(1, 6)  # panels in hand order

    for ax, finger in zip(axs, order):
        for (level, ), s in ensl[ensl['finger'] == finger].groupby(['forceLevel']):
            s = s.sort_values('angle')
            theta = np.radians(np.append(s['angle'], s['angle'].iloc[0]))  # close the line
            for epoch, col in columns.items():
                ax.plot(theta, np.append(s[col], s[col].iloc[0]), color=colors[level], ls=styles[epoch], lw=lw)
        ax.set_title(f'{FINGERS[finger - 1]}')
        ax.set_xticks(np.radians(angles), [f'{a}°' for a in angles], fontsize=7)
        ax.set_ylim(rmin, rmax)
        ax.set_rlabel_position(22.5)
        ax.yaxis.set_major_locator(MaxNLocator(3))
        #ax.yaxis.set_major_formatter('{x:.0f}%')
        ax.tick_params(axis='y', labelsize=7,)

    handles = [Line2D([], [], color=colors[l], lw=lw, label=f'{l} N') for l in levels]
    if len(columns) > 1:  # line styles tell the measures apart
        handles += [Line2D([], [], color='grey', ls=styles[e], lw=lw, label=e) for e in columns]
        leg_title = None
    else:  # one measure: lines all solid, its label as the legend title
        handles = [h.set_linestyle(styles[next(iter(columns))]) or h for h in handles]
        leg_title = next(iter(columns))
    if title:
        fig.suptitle(title, fontweight='bold', )
    return fig.legend(handles=handles, loc='outside right center', frameon=False)
