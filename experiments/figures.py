"""Два графика для статьи. Все значения берутся из CSV."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / 'figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({
    'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.spines.left': False, 'axes.edgecolor': '#777777',
    'axes.linewidth': .6, 'xtick.major.size': 2.5, 'ytick.major.size': 0,
    'xtick.color': '#263342', 'ytick.color': '#263342',
    'axes.labelcolor': '#172b3a', 'pdf.fonttype': 42,
})
NAVY, RUST, TEAL = '#132e48', '#aa431d', '#007672'


def table(file):
    return np.genfromtxt(ROOT / 'results' / file, names=True, delimiter=',', encoding='utf-8')


def save(fig, ax, name):
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#d7dce0', lw=.55)
    fig.savefig(OUT / name, metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def thresholds():
    data = table('thresholds.csv')
    t = data['threshold']
    fig, ax = plt.subplots(figsize=(3.55, 2.35))
    fig.subplots_adjust(left=.126, bottom=.22, right=.959, top=.82)
    ax.plot(t, data['cost'], lw=1.6, color=NAVY, label='Всего')
    ax.plot(t, data['fp'], '--', lw=1.25, color=TEAL, label='Отказы')
    ax.plot(t, 5*data['fn'], ':', lw=1.5, color=RUST, label='Пропуски × 5')
    ax.set(xlim=(0, .6), ylim=(0, 315), yticks=range(0, 301, 60), xlabel='Порог решения')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'.replace('.', ',')))
    for point, caption, offset in [(1/6, '1/6', 24), (.5, '0,5', 23)]:
        k = np.abs(t-point).argmin()
        value = data['cost'][k]
        ax.vlines(point, 0, value, lw=.75, color='#747f86', linestyles='--')
        ax.scatter(point, value, color=NAVY, s=22, zorder=5, edgecolor='white', linewidth=.55)
        ax.text(point-.005, value+offset, f'Порог {caption}', ha='center',
                fontsize=7.6, color=NAVY, fontweight='bold',
                bbox=dict(facecolor='white', edgecolor='none', pad=.5))
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=3, borderaxespad=0,
              handlelength=1.6, handletextpad=.45, columnspacing=.94, fontsize=7.5, frameon=False)
    save(fig, ax, 'thresholds.pdf')


def differences():
    d = table('repeats.csv')
    values = np.sort(d['weighted'] - d['threshold'])
    fig, ax = plt.subplots(figsize=(3.55, 1.97))
    fig.subplots_adjust(left=.125, bottom=.255, right=.97, top=.83)
    x = np.arange(1, len(values) + 1)
    ax.bar(x, values, width=.8, color=np.where(values < 0, TEAL, RUST))
    ax.axhline(0, color=NAVY, lw=.65)
    ax.scatter(x[values == 0], np.zeros((values == 0).sum()), color=NAVY, s=11, zorder=4)
    ax.set(xlim=(.35, 30.65), ylim=(-21, 21), xticks=[1, 5, 10, 15, 20, 25, 30],
           yticks=[-20, -10, 0, 10, 20], xlabel='Разбиения по возрастанию разности')
    ax.text(.01, 1.065, 'Выгоднее веса', color=TEAL, transform=ax.transAxes, ha='left')
    ax.text(.995, 1.065, 'Выгоднее порог', color=RUST, transform=ax.transAxes, ha='right')
    save(fig, ax, 'differences.pdf')


if __name__ == '__main__':
    thresholds()
    differences()
