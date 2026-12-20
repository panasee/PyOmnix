"""
This file is for normal matplotlib plots, no tex rendering.

"""

import matplotlib.pyplot as plt

from . import static_style as style

# mpl.use("pgf")
plt.rcParams.update(
    {
        "text.usetex": False,
        "font.family": "serif",  # use serif/main font for text elements
        "font.serif": style.FONT,
        # Arial is widely used as a sans-serif font
        #'mathtext.rm': 'serif',
        #'mathtext.it': 'serif:italic',
        #'mathtext.bf': 'serif:bold',
        "mathtext.fontset": style.MATH_FONT,
        # the following bold settings don't work in tex cases
        #'font.weight': 'bold',
        #'axes.labelweight': 'bold',
        "font.size": style.FONT_SIZE,
        "text.antialiased": True,
        "figure.dpi": style.PLOT_DPI,
        "savefig.dpi": style.PLOT_DPI,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.labelsize": style.FONT_SIZE,
        "ytick.labelsize": style.FONT_SIZE,
        "xtick.top": True,
        "xtick.bottom": True,
        "ytick.left": True,
        "ytick.right": True,
        "xtick.major.size": style.MAJOR_LENGTH,
        "xtick.minor.size": style.MINOR_LENGTH,
        "ytick.major.size": style.MAJOR_LENGTH,
        "ytick.minor.size": style.MINOR_LENGTH,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "xtick.major.width": style.MAJOR_WIDTH,
        "ytick.major.width": style.MAJOR_WIDTH,
        "xtick.minor.width": style.MINOR_WIDTH,
        "ytick.minor.width": style.MINOR_WIDTH,
        "axes.linewidth": style.SPINE_WIDTH,
        #'axes.formatter.limits': -3, 4,
        "axes.spines.left": True,
        "axes.spines.right": True,
        "axes.spines.bottom": True,
        "axes.spines.top": True,
    }
)

# define font dicts for modifiable legends' "prop" parameter
# thus to allow different font settings for legends
legend_font = style.LEGEND_FONT.copy()
# legend_font_tiny = {'family': 'Times New Roman', 'weight':'normal', 'size': 8}


## Use this commands title to plot
# fig, ax = plt.subplots(1,1,figsize=(8.3 * cm_to_inch, 8.3 * cm_to_inch))
# fig.subplots_adjust(left=.19, bottom=.13, right=.97, top=.85)
# =================#
# fig = plt.figure(figsize=(8.3 * cm_to_inch, 8.3 * cm_to_inch))
# ax = fig.add_subplot(a, b, c, projection='3d') # a rows, b columns, no. c(1~a*b)
# ax.view_init(*,*) # set view angle
