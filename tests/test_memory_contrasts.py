import tempfile
import unittest
from pathlib import Path
try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    np = None

if np is not None:
    from ocean_memory import contrasts as c
    from ocean_memory import metrics as m


@unittest.skipIf(np is None, "NumPy is required for contrast tests")
class ContrastsTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(18)
        self.truth = rng.normal(size=(34,12,22))
        names = {'Ham','B','C','B0','BU','C2','BH','CH','D0','D1','D2','D3','Dalt'} | set(c.PROBES)
        self.pred = {name: self.truth * rng.uniform(.5,1.5) + rng.normal(size=self.truth.shape)
                     for name in sorted(names)}

    def test_paired_draws_and_factorial(self):
        rows,_ = c.calculate(self.pred,self.truth,'D2','full',n_boot=5,seed=31)
        mask = dict(c.groups())['8-19']
        starts = np.random.default_rng(31).integers(0,34,size=(5,12))
        indices = ((starts[:,:,None] + np.arange(3)) % 34).reshape(5,36)[:,:34]
        for name,terms in [('B - Ham',{'B':1,'Ham':-1}),
                           ('D difference-in-differences: D3-D2-D1+D0',{'D3':1,'D2':-1,'D1':-1,'D0':1})]:
            for metric in c.METRICS:
                draws=[]
                for ix in indices:
                    draws.append(sum(v*np.mean(m._cell_stats(self.pred[k][ix],self.truth[ix],np)[metric][mask])
                                     for k,v in terms.items()))
                row = next(r for r in rows if r['contrast']==name and r['group']=='8-19' and r['metric']==metric)
                np.testing.assert_allclose([row['ci_low'],row['ci_high']],np.percentile(draws,[2.5,97.5]),rtol=1e-10,atol=1e-10)
        self.assertEqual(c.definitions('D2','full')[14][1],{'Dalt':1.,'D2':-1.})
        self.assertEqual(c.definitions('D2','head')[14][1],{'D2':1.,'Dalt':-1.})

    def test_origin_month_and_undefined(self):
        mask = dict(c.groups())['input_JAS_8-19']
        for s in range(12):
            for l in range(2,24):
                self.assertEqual(bool(mask[s,l-2]), 8 <= l <= 19 and 7 <= m._origin_month(s+1,l) <= 9)
        self.truth[:,0,0]=1
        rows,inf = c.calculate(self.pred,self.truth,'D0','head',n_boot=2)
        row = next(r for r in rows if r['contrast']=='B - Ham' and r['group']=='2-6' and r['metric']=='r')
        self.assertTrue(np.isnan(row['delta']))
        self.assertEqual(row['n_invalid'],2)
        r = next(r for r in inf if r['contrast']=='B - Ham' and r['group']=='2-6')
        self.assertEqual(r['r_valid'],0)
        self.assertEqual(r['both_better'],0)

    def test_input_and_output_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); out=root/'out'; out.mkdir(); (out/'keep').write_text('keep')
            with self.assertRaises(FileExistsError): c.run(root/'missing',root/'missing2','D0','full',out,n_boot=1)
            self.assertEqual((out/'keep').read_text(),'keep')
            shape=(5,34,12,22)
            raw={k:np.zeros(shape) for k in ('B','C','Hu','D0','D1','D2','D3','Dalt','B0','BU','C2','BR','CR','BH','CH')}
            raw.update(truth=np.zeros((34,12,22)),Ham=np.zeros((34,12,22)))
            np.savez(root/'pred.npz',**raw)
            probes={k:np.zeros(shape) for k in c.PROBES}
            probes['B_base'][0,0,0,0]=.001
            np.savez(root/'probe.npz',**probes)
            with self.assertRaises(ValueError): c.run(root/'pred.npz',root/'probe.npz','D0','head',root/'fresh',n_boot=1)
            self.assertFalse((root/'fresh').exists())
            probes['B_base'][0,0,0,0]=np.nan
            np.savez(root/'probe.npz',**probes)
            with self.assertRaises(ValueError): c.run(root/'pred.npz',root/'probe.npz','D0','head',root/'fresh',n_boot=1)
            del probes['C_repeat']
            np.savez(root/'probe.npz',**probes)
            with self.assertRaises(ValueError): c.run(root/'pred.npz',root/'probe.npz','D0','head',root/'fresh',n_boot=1)

if __name__ == '__main__': unittest.main()
