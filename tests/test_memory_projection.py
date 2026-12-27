import unittest

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    np = None
else:
    from ocean_memory import projection


@unittest.skipIf(np is None, 'NumPy unavailable')
class ProjectionTests(unittest.TestCase):
    def test_hand_computation(self):
        s = np.array([-1., -1., 1., 1.])
        h = np.array([-1., 1., -1., 1.])
        r = s * h
        y = 2*s + 3*h + 4*r + 2
        f = s - 2*h + 5*r + 3
        data, n, rank = projection.decompose(np.ones((1, 4)), s[:, None],
                                             (3*s+h)[:, None], y[:, None], {'B': f[:, None]})
        data = data['B']
        self.assertEqual(rank.item(), 2)
        self.assertEqual(n.item(), 4)
        denom = np.sqrt(29.*30.)
        expected = dict(r=16/denom, r_s0=2/denom, r_h_given_s0=-6/denom,
                        r_state=-4/denom, r_residual=20/denom, r_residual_only=1.,
                        obs_varfrac_s0=4/29, obs_varfrac_h_given_s0=9/29,
                        obs_varfrac_residual=16/29, pred_varfrac_s0=1/30,
                        pred_varfrac_h_given_s0=4/30, pred_varfrac_residual=25/30,
                        mse=28., mse_bias2=1., mse_s0=1., mse_h_given_s0=25., mse_residual=1.)
        for name, value in expected.items():
            self.assertAlmostEqual(data[name].item(), value, msg=name)
        self.assertNotAlmostEqual(data['r_h_first'].item(), data['r_s0'].item())
        self.assertAlmostEqual(data['r_state_h_first'].item(), data['r_state'].item())

    def test_reestimated_weighted_projection_matches_direct_qr(self):
        rng = np.random.default_rng(7)
        s, h, y, f = rng.normal(size=(4, 7, 2))
        h += 2*s
        w = projection.bootstrap_weights(7, 12)
        data, _, _ = projection.decompose(w, s, h, y, {'B': f})
        data = data['B']
        for i, weights in enumerate(w):
            sampled = np.repeat(np.arange(7), weights.astype(int))
            for j in range(2):
                sx, hx, yy, ff = [z[sampled, j] for z in (s, h, y, f)]
                error = ff - yy
                yy, ff = yy-yy.mean(), ff-ff.mean()
                for columns, first, second, suffix in (
                    ((sx, hx), 's0', 'h_given_s0', ''),
                    ((hx, sx), 'h_first', 's0_given_h', '_h_first'),
                ):
                    design = np.column_stack([v-v.mean() for v in columns])
                    q, _ = np.linalg.qr(design)
                    obs, pred, err = q.T @ yy, q.T @ ff, q.T @ error
                    obs_res, pred_res = yy-q@obs, ff-q@pred
                    err_res = error-error.mean()-q@err
                    denom = np.linalg.norm(yy)*np.linalg.norm(ff)
                    expected = {
                        'r_'+first: obs[0]*pred[0]/denom,
                        'r_'+second: obs[1]*pred[1]/denom,
                        'r_state'+suffix: obs@pred/denom,
                        'r_residual'+suffix: obs_res@pred_res/denom,
                        'obs_varfrac_'+first: obs[0]**2/(yy@yy),
                        'pred_varfrac_'+second: pred[1]**2/(ff@ff),
                        'mse_'+first: err[0]**2/len(error),
                        'mse_'+second: err[1]**2/len(error),
                        'mse_residual'+suffix: np.mean(err_res**2),
                        'mse_bias2': error.mean()**2,
                        'mse': np.mean(error**2),
                    }
                    for name, value in expected.items():
                        self.assertAlmostEqual(data[name][i, j], value, msg=name)

    def test_collinear_constant_and_missing(self):
        z = np.arange(5., dtype=float)
        s = np.column_stack((z, np.ones(5), z, np.ones(5)))
        h = np.column_stack((2*z+1, z, np.ones(5), np.ones(5)))
        y = np.broadcast_to(z[:, None], s.shape).copy()
        f = y.copy()
        f[:, 0] = 5.
        missing = y.copy()
        missing[0, 1] = np.nan
        data, n, rank = projection.decompose(np.ones((1, 5)), s, h, y, {'B': f, 'C': missing})
        np.testing.assert_array_equal(rank[0], [1, 1, 1, 0])
        np.testing.assert_array_equal(n[0], [5, 4, 5, 5])
        b = data['B']
        self.assertTrue(np.isnan(b['r'][0, 0]))
        self.assertTrue(np.isnan(b['r_residual_only'][0, 1]))
        self.assertAlmostEqual(b['r_h_given_s0'][0, 1], 1.)
        self.assertAlmostEqual(b['r_s0_given_h'][0, 2], 1.)
        self.assertAlmostEqual(b['r_residual'][0, 3], 1.)
        self.assertAlmostEqual(b['mse'][0, 0], 11.)
        self.assertAlmostEqual(b['mse'][0, 0], b['mse_bias2'][0, 0] + b['mse_s0'][0, 0])
        self.assertAlmostEqual(b['mse_state_h_first'][0, 0], b['mse_state'][0, 0])
        empty, n, _ = projection.decompose(np.array([[1, 0, 0, 0, 0.]]), s, h, y, {'B': missing})
        self.assertEqual(n[0, 1], 0)
        self.assertTrue(np.isnan(empty['B']['mse'][0, 1]))
        self.assertTrue(np.isnan(empty['B']['r'][0, 0]))

    def test_tiny_nonconstant_and_numerically_collinear(self):
        s = np.arange(5.)[:, None]*1e-150
        h = 3*s + 1e-165*np.array([1., -1., 1., -1., 1.])[:, None]
        y = 2*s
        f = -3*s
        values, _, rank = projection.decompose(np.ones((1, 5)), s, h, y, {'B': f})
        b = values['B']
        self.assertEqual(rank.item(), 1)
        self.assertAlmostEqual(b['r'].item(), -1.)
        self.assertAlmostEqual(b['r_s0'].item(), -1.)
        self.assertTrue(np.isnan(b['r_residual_only'].item()))
        np.testing.assert_allclose(b['mse'], b['mse_bias2']+b['mse_state'], atol=0., rtol=1e-12)

    def test_issue_quarters_and_bootstrap_intervals(self):
        masks = {(band, q): mask.reshape(12, 22) for band, q, mask in projection.groups()}
        self.assertTrue(masks['2-23', 'OND'][0, 0])  # January target start, L=2, December issue
        self.assertTrue(masks['2-23', 'JAS'][0, 5])  # January target start, L=7, July issue
        self.assertTrue(masks['2-23', 'JFM'][6, 4])  # July target start, L=6, February issue
        self.assertEqual(masks['8-19', 'JAS'].sum(), 36)

        rng = np.random.default_rng(5)
        s, h, y, b, c, hu, ham = rng.normal(size=(7, 5, 1, 1))
        shape = (5, 12, 22)
        s, h, y, b, c, hu, ham = [np.broadcast_to(x, shape).copy() for x in (s, h, y, b, c, hu, ham)]
        models = dict(B=b, C=c, Hu=hu, Ham=ham, extra=y)
        bands, differences = projection.calculate(s, h, y, models, 'B', draws=4)
        self.assertEqual(len(bands), 4*8*5)
        self.assertEqual({r['contrast'] for r in differences}, {'B-Ham', 'C-B'})
        target = next(r for r in differences if (r['band'], r['quarter'], r['contrast'], r['metric'])
                      == ('8-19', 'JAS', 'B-Ham', 'r'))
        direct = []
        direct_s0 = []
        for w in projection.bootstrap_weights(5, 4):
            ix = np.repeat(np.arange(5), w.astype(int))
            yy, bb, hh, ss = [v[ix, 0, 0] for v in (y, b, ham, s)]
            direct.append(np.corrcoef(yy, bb)[0, 1]-np.corrcoef(yy, hh)[0, 1])
            u = (ss-ss.mean()) / np.linalg.norm(ss-ss.mean())
            yy, bb, hh = [v-v.mean() for v in (yy, bb, hh)]
            direct_s0.append((u@yy)/np.linalg.norm(yy) * ((u@bb)/np.linalg.norm(bb)-(u@hh)/np.linalg.norm(hh)))
        np.testing.assert_allclose([target['lower_95'], target['upper_95']], np.quantile(direct, [.025, .975]))
        self.assertEqual(target['valid_draws'], 4)
        state = next(r for r in differences if (r['band'], r['quarter'], r['contrast'], r['metric'])
                     == ('8-19', 'JAS', 'B-Ham', 'r_s0'))
        np.testing.assert_allclose([state['lower_95'], state['upper_95']], np.quantile(direct_s0, [.025, .975]))

        models['B'] = np.ones(shape)
        _, differences = projection.calculate(s, h, y, models, 'B', draws=2)
        target = next(r for r in differences if r['contrast'] == 'B-Ham' and r['metric'] == 'r')
        self.assertEqual(target['invalid_draws'], 2)
        self.assertEqual(target['valid_cells'], 0)
        self.assertTrue(np.isnan(target['lower_95']))


if __name__ == '__main__':
    unittest.main()
