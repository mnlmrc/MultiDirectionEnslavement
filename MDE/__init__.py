import matplotlib as mpl

# default font for every figure made after importing MDE (or any of its modules); falls back to matplotlib's
# sans-serif fonts where Arial is not installed
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial'] + [f for f in mpl.rcParams['font.sans-serif'] if f != 'Arial']
