import unittest
import torch
from bacag.semantic_layout_model import SemanticLayoutPlanner, BrandSetAggregator, masked_layout_loss, masked_presence_loss


class SemanticLayoutModelTests(unittest.TestCase):
    def test_output_has_one_box_per_semantic_class(self):
        model=SemanticLayoutPlanner(embed_dim=32,num_heads=4,num_layers=1,num_classes=7)
        x=torch.randn(2,32)
        out=model(x,x,x,x)
        self.assertEqual(tuple(out.shape),(2,7,4))
        self.assertTrue(torch.all(out>=0).item() and torch.all(out<=1).item())


    def test_predicted_boxes_are_inside_normalized_canvas(self):
        model=SemanticLayoutPlanner(embed_dim=32,num_heads=4,num_layers=1,num_classes=7)
        x=torch.randn(64,32)
        boxes=model(x,x,x,x)
        self.assertTrue(torch.all(boxes >= 0).item())
        self.assertTrue(torch.all(boxes <= 1).item())
        self.assertTrue(torch.all(boxes[...,0] + boxes[...,2] <= 1.0 + 1e-6).item())
        self.assertTrue(torch.all(boxes[...,1] + boxes[...,3] <= 1.0 + 1e-6).item())
        target=torch.rand_like(boxes)
        target[...,2]=torch.minimum(target[...,2],1-target[...,0])
        target[...,3]=torch.minimum(target[...,3],1-target[...,1])
        loss,_=masked_layout_loss(boxes,target,torch.ones(64,7,dtype=torch.bool))
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertIsNotNone(model.box_head[-1].weight.grad)

    def test_presence_head_and_masked_bce(self):
        model=SemanticLayoutPlanner(embed_dim=32,num_heads=4,num_layers=1,num_classes=7)
        x=torch.randn(2,32)
        boxes,logits=model(x,x,x,x,return_presence=True)
        self.assertEqual(tuple(boxes.shape),(2,7,4))
        self.assertEqual(tuple(logits.shape),(2,7))
        targets=torch.tensor([[1.,0.],[0.,1.]])
        mask=torch.tensor([[True,True],[True,False]])
        loss=masked_presence_loss(logits[:,:2],targets,mask)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(model.presence_head[-1].weight.grad)

    def test_presence_loss_rejects_unreviewed_batch(self):
        with self.assertRaises(ValueError):
            masked_presence_loss(torch.zeros(1,7),torch.zeros(1,7),torch.zeros(1,7,dtype=torch.bool))

    def test_masked_loss_ignores_unannotated_slots(self):
        pred=torch.tensor([[[.1,.1,.2,.2],[.8,.8,.1,.1]]],requires_grad=True)
        target=torch.tensor([[[.1,.1,.2,.2],[0.,0.,0.,0.]]])
        mask=torch.tensor([[True,False]])
        loss,ious=masked_layout_loss(pred,target,mask)
        self.assertAlmostEqual(float(loss.detach()),0.0,places=5)
        self.assertAlmostEqual(float(ious[0,0]),1.0,places=5)
        loss.backward()
        self.assertIsNotNone(pred.grad)

    def test_all_missing_annotations_rejected(self):
        with self.assertRaises(ValueError):
            masked_layout_loss(torch.zeros(1,7,4),torch.zeros(1,7,4),torch.zeros(1,7,dtype=torch.bool))


    def test_brand_set_aggregator_is_permutation_invariant(self):
        torch.manual_seed(7)
        aggregator=BrandSetAggregator(embed_dim=32,num_heads=4,num_layers=2).eval()
        refs=torch.randn(5,32)
        with torch.no_grad():
            original=aggregator([refs])
            permuted=aggregator([refs[torch.tensor([3,0,4,1,2])]])
            mixed=aggregator([refs[:1],refs[:3],refs])
        self.assertTrue(torch.allclose(original,permuted,atol=1e-6,rtol=1e-6))
        self.assertEqual(tuple(mixed.shape),(3,32))

    def test_brand_set_aggregator_receives_gradients(self):
        aggregator=BrandSetAggregator(embed_dim=32,num_heads=4,num_layers=1)
        refs=[torch.randn(1,32),torch.randn(3,32),torch.randn(5,32)]
        output=aggregator(refs)
        output.square().mean().backward()
        self.assertIsNotNone(aggregator.pool_query.grad)
        self.assertTrue(torch.isfinite(aggregator.pool_query.grad).all().item())

if __name__=="__main__": unittest.main()
