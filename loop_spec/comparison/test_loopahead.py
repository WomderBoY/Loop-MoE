"""CPU-only contract tests; synthetic tensors, no target model loading."""
import unittest
import torch
from .loopahead_head import BlockDrafter
from .loopahead_train import batch,pairs

class LADContracts(unittest.TestCase):
    def test_initial_residual_frozen_readout_and_gradients(self):
        torch.manual_seed(42)
        cfg=dict(window=4,hidden_size=8,intermediate_size=16,num_heads=2,num_layers=2,max_drafts=3)
        embedding=torch.randn(17,12,requires_grad=True)
        head=torch.randn(17,12,requires_grad=True)
        model=BlockDrafter(cfg,'r1',embedding,head)
        x=torch.randn(2,4,3,12)
        a=torch.tensor([1,2])
        result=model(x,a)
        expected=torch.nn.functional.linear(x[:,-1:,0].expand(-1,3,-1),head.detach())
        torch.testing.assert_close(result,expected)
        result.square().mean().backward()
        self.assertIsNone(embedding.grad);self.assertIsNone(head.grad)
        self.assertGreater(float(model.output.weight.grad.abs().sum()),0)
        self.assertNotIn('head_weight',model.state_dict())

    def test_future_labels_and_short_tail_mask(self):
        d=dict(window=4,features=torch.arange(7*12).view(7,12).float(),token_ids=torch.tensor([9,8,7,6]),anchor_top1=torch.tensor([9,8,7]))
        x,a,y,p=batch([d],[(0,2)],3,'cpu')
        self.assertEqual(y.tolist(),[[6,-100,-100]])
        self.assertEqual(a.tolist(),[7])
        self.assertEqual(x.shape,(1,4,3,12))
        self.assertEqual(pairs([d],8,42),pairs([d],8,42))
if __name__=='__main__':unittest.main()
