"""Small synthetic checks for response calculations and mask alignment."""
import unittest
try:
    import numpy as np
    import torch
    from ocean_memory import response
    from ocean import perturb
    AVAILABLE = True
except ImportError:
    AVAILABLE = False


@unittest.skipUnless(AVAILABLE, "numpy and torch required")
class TestResponse(unittest.TestCase):
 def test_linear_bilinear_response_and_component_sum(self):
    # f = 2*S + 3*H + 4*S*H at S=.3, H=-.1.
    def f(s, h):
        return np.array([2*s, 3*h, 4*s*h, 0.], dtype=float)[:, None, None]
    s, h, d = .3, -.1, .2
    vals = {'hp': f(s,h+d), 'hm': f(s,h-d),
            'tp': f(s,h+d), 'tm': f(s,h-d),
            'pp': f(s+d,h+d), 'pm': f(s+d,h-d),
            'mp': f(s-d,h+d), 'mm': f(s-d,h-d)}
    result = response.finite_differences(vals)
    np.testing.assert_allclose(result['G_H'][:,0,0], [0,3,1.2,0], atol=1e-12)
    np.testing.assert_allclose(result['mixed'][:,0,0], [0,0,4,0], atol=1e-12)
    assert np.isclose(result['mixed'].sum(), 4)


 def test_patterns_use_separate_wet_masks(self):
    lat = np.arange(-55, 65, 5); lon = np.arange(0, 360, 5)
    wet = np.ones((1, 2, 24, 72), dtype=bool)
    wet[0,0,11,38] = False
    wet[0,1,11,40] = False
    m = perturb.build_spatial_masks(lat, lon, wet)
    p = perturb.build_perturbation_patterns(lat, lon, m['wet_t300'])
    assert not m['s0_wet'][11,38] and m['s0_wet'][11,40]
    assert p['heat_unit'][11,38] == 1 and p['heat_unit'][11,40] == 0
    assert abs(np.sum(p['tilt_unit'] * m['h_weights'])) < 1e-12


 def test_cell_pair_and_bootstrap(self):
    y = np.arange(34.)[:,None,None]
    rms, sd, ratio, r, rmse = response.cell_scores(2*y, y)
    assert np.isclose(ratio.item(), 2) and np.isclose(r.item(), 1)
    assert np.isclose(sd.item(), np.std(2*y))
    s = np.zeros((34,12,22)); h = np.broadcast_to(y, s.shape)
    values = np.stack((np.broadcast_to(y,s.shape), 2*np.broadcast_to(y,s.shape)))
    all_mean, contrast, count, common = response.pair_diagnostics(s,h,values,2,2)
    assert count == 12 and common == 0 and np.isnan(contrast).all()
    assert np.isclose(all_mean[1], 2*all_mean[0])
    idx = response.bootstrap_indices()
    assert idx.shape == (10000,34) and np.array_equal(idx, response.bootstrap_indices())
    assert np.all((idx[:,1:3] - idx[:,:2]) % 34 == 1)


 def test_real_component_interface(self):
    from ocean_memory import models
    torch.set_num_threads(1)
    x = torch.zeros((1,3,2,24,72), dtype=torch.float32)
    wet = torch.ones((1,2,24,72), dtype=torch.bool)
    month = torch.tensor([3], dtype=torch.int64)
    for name in ('D0', 'D3'):
        model = models.build(name).eval()
        with torch.inference_mode():
            terms = response.components(model, x, month, wet)
            np.testing.assert_allclose(terms.sum(0).numpy(), model(x, month, wet).numpy(), atol=1e-4)
            if name == 'D0':
                assert torch.count_nonzero(terms[2:]).item() == 0

 def test_issue_cube_alignment(self):
    from ocean import data
    from types import SimpleNamespace
    # Each lead has exactly one issue in every target month.
    season = np.broadcast_to(np.arange(12)[:,None], (12,22)).copy()
    issues = SimpleNamespace(member=np.zeros(12, dtype=np.int64),
        row=np.zeros((12,22), dtype=np.int64), season=season,
        valid=np.ones((12,22), dtype=bool), first=0, stop=1)
    values = np.arange(12*22).reshape(12,22)
    cube = data.cube(issues, values)
    np.testing.assert_array_equal(cube[0], values)
