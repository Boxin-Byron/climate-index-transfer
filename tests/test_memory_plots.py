import csv
import tempfile
import unittest
from pathlib import Path

try:
    import matplotlib
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name not in ("matplotlib", "numpy"):
        raise
    plots = None
else:
    from ocean_memory import plots


@unittest.skipIf(plots is None, 'numpy and matplotlib are required')
class PlotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'run'
        self.root.mkdir()
        self.out = Path(self.tmp.name) / 'figures'
        self.summary = []
        for model in ('D0','D1','D2','D3'):
            for mode in ('full','head'):
                for step in plots.STEPS:
                    self.summary.append(dict(model=model, epoch='4', mode=mode, step=step,
                        primary=model=='D2' and mode=='head' and step==72,
                        mean_fit_rmse=1+step/1000, mean_seed_val_rmse_all=2+step/1000))
        self.write('dev_summary.csv', self.summary)
        self.write('previous_scores/leads.csv', [dict(model=m,lead=l,r=i+l/1000,rmse=i+l/1000)
                   for i,m in enumerate(('Ham','B','C')) for l in range(2,24)])
        self.write('previous_scores/origins.csv', [dict(model=m,band=b,origin_season=q,r=i+j/10+k/100)
                   for i,m in enumerate(('Ham','B','C')) for j,b in enumerate(plots.BANDS)
                   for k,q in enumerate(plots.QUARTERS)])
        models = ('D2','Ham','B','C','Hu')
        self.write('scores/leads.csv', [dict(model=m,lead=l,r=i+l/1000,rmse=5-i+l/1000)
                   for i,m in enumerate(models) for l in range(2,24)])
        self.write('scores/cells.csv', [dict(model=m,lead=l,season=s,r=i+l/1000+s/10000,rmse=5-i)
                   for i,m in enumerate(models) for l in range(2,24) for s in range(1,13)])
        physical = ('D2','Dalt','B','C')
        self.write('signals/memory.csv', [dict(model=m,band=b,quarter='ALL',truth_partial_r=.4,
                   forecast_partial_r=i/10) for i,m in enumerate(physical) for b in plots.BANDS])
        self.write('signals/pairs.csv', [dict(model=m,band=b,all_truth=.1,all_forecast=i/10,
                   warm_truth=.2,warm_forecast=i/10+.2,cold_truth=.3,cold_forecast=i/10+.3)
                   for i,m in enumerate(physical) for b in plots.BANDS])

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, rows):
        path = self.root/name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w',newline='',encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    def test_mapping(self):
        fig = plots.gap(self.root)
        np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), 1)
        np.testing.assert_allclose(fig.axes[2].images[0].get_array(), 1)
        plots.plt.close(fig)
        fig = plots.skill(self.root,'D2')
        np.testing.assert_allclose(fig.axes[2].images[0].get_array(), -1)
        self.assertEqual(len(fig.axes[2].collections[0].get_offsets()), 0)
        plots.plt.close(fig)
        summary = plots.read(self.root/'dev_summary.csv', ('primary',))
        fig = plots.transfer(self.root,summary,plots.selected(summary))
        np.testing.assert_allclose(fig.axes[2].lines[0].get_xdata(), plots.STEPS)
        self.assertEqual([len(a.collections) for a in fig.axes], [0,0,1,0])
        plots.plt.close(fig)
        fig = plots.physics(self.root,'D2')
        np.testing.assert_allclose(fig.axes[0].lines[4].get_ydata(), .4)
        np.testing.assert_allclose(fig.axes[2].lines[4].get_ydata(), .2)
        plots.plt.close(fig)

    def test_outputs_and_exclusivity(self):
        plots.main(['--root',str(self.root),'--out',str(self.out)])
        self.assertEqual({p.name for p in self.out.iterdir()}, {f'{n}.{e}' for n in ('gap','skill','transfer','physics') for e in ('png','svg')})
        second = self.out.parent / 'figures_again'
        plots.main(['--root',str(self.root),'--out',str(second)])
        for name in ('gap','skill','transfer','physics'):
            first_svg = (self.out / f'{name}.svg').read_bytes()
            self.assertEqual(first_svg, (second / f'{name}.svg').read_bytes())
            self.assertNotIn(b'<dc:date>', first_svg)
        with self.assertRaises(FileExistsError):
            plots.main(['--root',str(self.root),'--out',str(self.out)])

    def test_symmetric_colorbar_has_finite_label_and_tick_positions(self):
        fig = plots.gap(self.root)
        try:
            norm = fig.axes[2].images[0].norm
            self.assertEqual(norm.vmin, -norm.vmax)
            np.testing.assert_allclose(norm([norm.vmin, 0.0, norm.vmax]), [0.0, 0.5, 1.0])
            self.assertTrue(np.isfinite(norm([1.1 * norm.vmin, 1.1 * norm.vmax])).all())
            fig.canvas.draw()
            axis = fig.axes[-1].yaxis
            self.assertEqual(axis.get_label_text(), 'Δr')
            self.assertTrue(np.isfinite(axis.label.get_position()).all())
        finally:
            plots.plt.close(fig)

    def test_missing_origin_values_use_neutral_scale(self):
        rows = plots.read(self.root/'previous_scores/origins.csv', ('r',))
        for row in rows:
            row['r'] = ''
        self.write('previous_scores/origins.csv', rows)
        fig = plots.gap(self.root)
        self.assertEqual(fig.axes[2].images[0].norm.vmax, 1)
        plots.plt.close(fig)

    def test_missing_columns(self):
        self.write('scores/leads.csv', [dict(model='D2',lead=2,r=.2)])
        with self.assertRaisesRegex(ValueError,'missing columns'):
            plots.main(['--root',str(self.root),'--out',str(self.out)])
        self.assertFalse(self.out.exists())


if __name__ == '__main__':
    unittest.main()
