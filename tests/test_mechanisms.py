"""Small CPU interface checks. No network access or optimization steps."""
import unittest
try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"Install PyTorch to run model tests")
class LearnerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(10031)

    def test_support_splits(self):
        from lucy_rt.world import splits
        x=splits()
        self.assertEqual([len(x[v]) for v in ("train","dev","test")],[339,36,120])
        self.assertEqual(len(torch.cat(list(x.values())).unique(dim=0)),495)
        for v in x.values():
            self.assertTrue(v.sum(0).eq(len(v)/3).all())
            self.assertEqual(set(map(tuple,v.tolist())),set(map(tuple,v.roll(1,1).tolist())))

    def test_target_freeze_and_solver_update(self):
        from lucy_rt.writers import V14
        with torch.inference_mode():
            for arm in "BCDE":
                m=V14(arm).eval()
                y=torch.ones(3)
                state=m.init_state(3)
                w=m.init_W(3)
                z=torch.randn(3,12)
                _,s,_,_=m.step(z,y,w,state,True)
                if arm=="D":
                    self.assertTrue(torch.equal(s[:,12:],state[:,12:]))
                elif arm in "CE":
                    self.assertFalse(torch.equal(s[:,12:],state[:,12:]))
                snapshot=s.clone()
                w1,s1,_,_=m.step(z,y,w,s,False)
                self.assertTrue(torch.equal(s1,snapshot))
                self.assertFalse(torch.equal(w1,w))

    def test_teacher_stop_gradient(self):
        from lucy_rt.writers import bernoulli_kl_with_logits
        teacher=torch.tensor([1.,-1.],requires_grad=True)
        pupil=torch.zeros_like(teacher,requires_grad=True)
        bernoulli_kl_with_logits(teacher,pupil).backward()
        self.assertIsNone(teacher.grad)
        self.assertTrue(pupil.grad.abs().sum()>0)

    def test_matched_training_objective(self):
        from lucy_rt import lifetime, world
        from lucy_rt.writers import V14
        z=world.splits()["train"][:2]
        _,x,y=world.draw(z,7,24,world.gen(90))
        model=V14("B")
        result=lifetime.run_life_episode(model,x,y,return_states=True)
        self.assertTrue(torch.isfinite(result["loss"]))
        self.assertTrue(all(torch.equal(result["hist_states"][-1],s)
                            for s in result["target_states"]))
        result["loss"].backward()
        self.assertTrue(torch.isfinite(model.kvb.grad).all())

    def test_repair_and_dose(self):
        from lucy_rt import intervene,world
        z=world.masks("test").bool()
        doses=intervene.build_dose_masks(z,131)
        for d in range(5):
            self.assertTrue((z*doses[f"d{d}"]).sum(1).eq(d).all())
        b=torch.randn(144,12,dtype=torch.double)
        _,_,inv,_=intervene.fit_centered_subspace(b)
        x=torch.randn(480,144,dtype=torch.double)
        updated,_,_=intervene.compute_repair(x,x@b,z,inv)
        self.assertTrue(torch.equal(intervene.topk_mask(updated@b).bool(),z))

    def test_query_ties(self):
        from lucy_rt.evaluate import score_hits
        score=torch.tensor([[1.,0.,-1.,1.]])
        self.assertEqual(int(score_hits(score,torch.ones_like(score))),5)
