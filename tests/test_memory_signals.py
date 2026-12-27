import unittest
try:
    import numpy as np
    from ocean_memory import signals
except ImportError:
    np = None


@unittest.skipIf(np is None, 'NumPy unavailable')
class SignalTests(unittest.TestCase):
    def test_entrypoint_follows_definitions(self):
        import ast
        from pathlib import Path
        tree = ast.parse(Path(signals.__file__).read_text(encoding='utf-8'))
        entries = [n for n in tree.body if isinstance(n, ast.If) and '__name__' in ast.unparse(n.test)] if hasattr(ast, 'unparse') else [n for n in tree.body if isinstance(n, ast.If)]
        self.assertEqual(len(entries), 1)
        self.assertIs(entries[0], tree.body[-1])

    def test_cross_year_alignment_and_issue(self):
        cube = np.arange(4*12*22).reshape(4,12,22)
        a,b = signals.aligned(cube, 2, 6)
        np.testing.assert_array_equal(a, cube[1:,2,6])
        np.testing.assert_array_equal(b, cube[:-1,8,0])
        a,b = signals.aligned(cube, 8, 6)
        np.testing.assert_array_equal(a, cube[:,8,6])
        np.testing.assert_array_equal(b, cube[:,2,0])
        self.assertEqual(signals.issue_quarter(2,6), signals.issue_quarter(8,0))

    def test_pair_order_and_common_thresholds(self):
        s = np.array([.5, .55, -.5, -.6])
        h = np.array([.4, .1, .0, .3])
        n = signals.pair_cell(s,h,(h,))
        self.assertEqual([a for a,b in n], [2,1,1])
        self.assertAlmostEqual(n[1][1][0], .3)
        self.assertAlmostEqual(n[2][1][0], .3)

    def test_memory_and_evolution(self):
        s=np.array([-1.,-1.,1.,1.]); h=np.array([-2.,2.,-2.,2.]); t=2*h+3*s; f=h+5*s
        a=signals.memory_cell(s,h,t,f)
        np.testing.assert_allclose(a, [1,1,2,1,.5])
        v=signals.evolution_cell(np.array([1.,-1.,1.]),np.array([-1.,1.,1.]), np.array([2.,-1.,-1.]),np.array([-1.,1.,1.]))
        self.assertAlmostEqual(v[4],1.)
        self.assertAlmostEqual(v[5],0.)
        self.assertEqual(v[6:9],[1,1,1])
        self.assertEqual(v[11:14],[1,2,1])
        self.assertEqual(v[16:19],[2,3,2])

    def test_weighted_missing_and_reproducibility(self):
        np.testing.assert_array_equal(signals.bootstrap_weights(5,3), [[0,2,2,1,0],[1,0,1,1,2],[1,1,1,1,1]])
        w=signals.bootstrap_weights(5,10,42)
        np.testing.assert_array_equal(w, signals.bootstrap_weights(5,10,42))
        np.testing.assert_array_equal(w.sum(axis=1),np.full(10,5))
        x=np.array([[np.nan],[1.],[2.],[3.],[4.]])
        r,rmse=signals.weighted_stats(np.ones((1,5)),x,2*x)
        self.assertAlmostEqual(r[0,0],1)
        self.assertAlmostEqual(rmse[0,0],np.sqrt(7.5))

    def test_bands_and_primary_duplicate(self):
        self.assertEqual(len(signals.cell_selection(2,6,evolution=True)),0)
        x=np.arange(5*12*22,dtype=float).reshape(5,12,22)
        result=signals.bootstrap(x, x+np.arange(5)[:,None,None]**2, x+np.arange(5)[:,None,None]**3, {'B':x,'C':x,'Ham':x}, 'B', draws=4)
        self.assertTrue(all(0 <= row['invalid_draws'] <= 4 for row in result))
        self.assertFalse(any(row['contrast'] == 'B-B' for row in result))
        empty = [row for row in result if row['band'] == '2-6' and row['metric'].startswith('evolution_')]
        self.assertTrue(all(np.isnan(row['actual_lead_start']) and row['invalid_draws'] == 4 for row in empty))




@unittest.skipIf(np is None, 'NumPy unavailable')
class ArchiveTests(unittest.TestCase):
    def test_legacy_identity_dynamic_models_and_alignment(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        rng = np.random.RandomState(9)
        shape=(34,12,22)
        truth=rng.normal(size=shape); ham=rng.normal(size=shape)
        old={k:rng.normal(size=(5,)+shape) for k in ('B','C','Hu')}
        years=np.arange(34)[:,None,None]; seasons=np.arange(12)[None,:,None]; leads=np.arange(2,24)[None,None,:]
        state=np.broadcast_to(12*years+seasons-leads,shape).astype(float).copy()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'pred.npz'
            arrays=dict(truth=truth,Ham=ham,**old); arrays['D0']=old['B']+1
            np.savez(p,**arrays)
            previous=(truth,ham,old,('B','C','Hu'),'digest',False,None)
            physical=(state,state*2,{},0.,[],None)
            with patch.object(signals.analogs,'_load_predictions',return_value=previous), patch.object(signals.analogs,'_validate_and_load_physical',return_value=physical):
                s,h,t,models=signals.load_inputs(Path(d),p,'D0')
                np.testing.assert_allclose(models['D0'], arrays['D0'].mean(axis=0))
                arrays['C']=arrays['C'].copy(); arrays['C'][0,0,0,0]+=1
                np.savez(p,**arrays)
                with self.assertRaisesRegex(ValueError, 'Historical forecast mismatch: C'):
                    signals.load_inputs(Path(d),p,'D0')





if __name__ == '__main__': unittest.main()
