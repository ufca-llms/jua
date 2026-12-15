import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import leaderboard_app as app


class ScalingFamiliesTest(unittest.TestCase):
    def test_discovers_and_orders_families_ignoring_invalid_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            for model, size in [('large', 2_000_000_000), ('small', 300_000_000), ('unknown', None), ('invalid', -1)]:
                folder = Path(tmp) / model
                folder.mkdir()
                (folder / 'model_meta.json').write_text(json.dumps({
                    'meta': {'n_parameters': size, 'extra': {'family': 'New family'}}
                }))
            self.assertEqual(app._scaling_families(tmp), {
                'New family': [(300, 'small'), (2000, 'large')]
            })

    def test_dynamic_panels_and_mean_require_full_coverage(self):
        families = {f'Family {i}': [(100 * (i + 1), f'model-{i}')] for i in range(4)}
        rows = [dict(model_id=f'model-{i}', benchmark='A', **{'ndcg@10': .4}) for i in range(4)]
        with patch.object(app, '_scaling_families', return_value=families), patch.object(app, '_collect_results', return_value=rows):
            fig = app._scaling_plot(['A', 'Missing'], 'ndcg@10')
            self.assertEqual(len([key for key in fig.layout if key.startswith('yaxis')]), 5)
            means = [trace for trace in fig.data if trace.mode == 'lines+markers' and trace.yaxis == 'y']
            self.assertEqual(len(means), 4)
            self.assertTrue(all(list(trace.y) == [None] for trace in means))
            self.assertTrue(any(trace.yaxis == 'y5' for trace in fig.data))
            app._scaling_plot([], 'ndcg@10')


if __name__ == '__main__':
    unittest.main()
