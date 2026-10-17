import itertools
import unittest
import numpy as np
from prepare import fit, top, score
from study import metrics, compare, choose, match, strata, train


class Checks(unittest.TestCase):
    def test_average_over_all_reassignments(self):
        f = metrics(np.array([1, 0, 3, 10, 0]))
        s = metrics(np.array([2, 1, 0, 1, 7]))
        z = np.array([1., 0., 1., 0., 1.])
        g = np.array([0, 0, 1, 1, 1])
        a = compare(f, s, z, g)
        all_masks = np.array([m for m in itertools.product((0, 1), repeat=5) if sum(m)==3])
        def evaluate(masks):
            return (f + masks[:,:,None]*(s-f)).mean(axis=(0,1))
        np.testing.assert_allclose(evaluate(all_masks), a['uniform'])
        np.testing.assert_allclose(evaluate(all_masks[all_masks[:,:2].sum(1)==1]), a['matched'])
        np.testing.assert_allclose(a['within']+a['between'], a['total'], atol=1e-14)

    def test_controls(self):
        groups = np.array([0,0,1,1])
        z = np.array([1,1,0,0.])
        np.testing.assert_allclose(match(z,groups),z)
        a = np.array([1.,0.,1.,0.])
        self.assertAlmostEqual(np.mean((a-match(a,groups))*np.array([1,-1,1,-1])),.5)
        self.assertEqual(choose(np.ones(8),3,np.arange(8)).sum(),3)

    def test_rank_and_fallback(self):
        np.testing.assert_allclose(metrics(np.array([0,1,10])),[[0,0],[1,1],[1/np.log2(11),1]])
        pop = np.arange(16)
        values = np.zeros(16)
        values[[3,5]] = .7
        ids = top(values, np.array([15,14]), (pop, np.arange(15,0,-1)))
        self.assertEqual(ids.tolist(),[5,3,13,12,11,10,9,8,7,6])

    def test_held_out_targets_never_in_graph(self):
        seq = [np.array([1,2,3,4,5]),np.array([2,3,1,6,7])]
        pop, sim, order = fit(seq,18)
        self.assertEqual(pop[4:].sum(),0)
        self.assertAlmostEqual(sim[1,2],1)
        h = np.array([4,5,6,7])
        features, f, s, _ = score(h, pop, sim, order)
        self.assertEqual(len(features),10)
        for ids in (f,s):
            self.assertFalse(set(ids)&set(h))
            self.assertEqual(len(set(ids)),10)

    def test_seed_reproducibility(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(120,10))
        y = rng.normal(size=120)
        np.testing.assert_array_equal(train(x,y,x,11),train(x,y,x,11))
        self.assertTrue(np.all(strata(np.ones(10),np.ones(10))==0))


if __name__ == '__main__':
    unittest.main()
