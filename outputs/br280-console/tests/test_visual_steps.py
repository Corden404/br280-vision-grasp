import itertools
import unittest
from unittest.mock import patch
import numpy as np
from auto_grasp import AutoGrasp

class VisualStepTests(unittest.TestCase):
    def arm(self):
        arm=AutoGrasp(None,None)
        arm.record_timing=lambda *args,**kw:None
        arm.wait=lambda *args:None
        arm.require_camera=lambda:None
        arm.prepare_grasp_height=lambda:None
        arm.wait_after_motion=lambda:None
        arm.robot_status=lambda:{'coords':[200,0,125.4,0,0,0]}
        ids=itertools.count()
        arm.frame_provider=lambda:(b'frame',next(ids),0)
        arm.sent=[]
        arm.command=lambda action,**kw:arm.sent.append((action,kw))
        return arm
    def test_supported_distance_rounding(self):
        arm=self.arm()
        for value,expected in [(0.7,1),(2,2),(4,5),(12,10),(18,20),(26,30),(60,30)]:
            self.assertEqual(arm.visual_step(value,'left'),expected)
            self.assertEqual(arm.visual_step(-value,'back'),expected)
        self.assertEqual(arm.visual_step(38,'forward'),40)
        with self.assertRaises(ValueError):arm.visual_step(float('nan'),'left')
    def test_high_alignment_sends_measured_large_step(self):
        arm=self.arm();counter=itertools.count()
        def marker(*args,**kw):
            arm.current_gripper_gap=[100,300]
            arm.current_target_y_extent=[320,360] if next(counter)==0 else [180,220]
            arm.current_gripper_center=np.array([400,200])
            arm.current_mm_per_pixel=.2
            return np.array([400,300])
        arm.marker=marker
        arm.align_target('purple',15)
        self.assertEqual(arm.sent,[('auto_move',{'direction':'right','step':20})])
    @patch('auto_grasp.cv2.imdecode',return_value=np.zeros((480,640,3),np.uint8))
    def test_descent_y_sends_30mm(self,decode):
        arm=self.arm()
        with patch('auto_grasp.tracked_gripper_observation',side_effect=[{'error_px':-150,'mm_per_pixel':.2}]*3+[{'error_px':0,'mm_per_pixel':.2}]*3):
            arm.correct_descent_y('purple')
        self.assertEqual(arm.sent,[('auto_move',{'direction':'left','step':30})])
    @patch('auto_grasp.cv2.imdecode',return_value=np.zeros((480,640,3),np.uint8))
    def test_preclose_x_and_y_use_distance(self,decode):
        inside={'x_error_px':0,'inside_jaw_gap':True,'mm_per_pixel':.2}
        outside=dict(inside,inside_jaw_gap=False,target_fits_gap=True,y_gap_error_px=50)
        xwrong=dict(inside,x_error_px=-100)
        arm=self.arm()
        with patch('auto_grasp.tracked_gripper_observation',side_effect=[outside]*3+[xwrong]*3+[inside]*3):
            arm.correct_grasp_x('purple')
        self.assertEqual(arm.sent,[('auto_move',{'direction':'right','step':10}),('auto_move',{'direction':'back','step':20})])

    @patch('auto_grasp.cv2.imdecode', return_value=np.zeros((480, 640, 3), np.uint8))
    def test_preclose_stalled_small_steps_increase_once_per_observation_and_stop(self, decode):
        arm = self.arm()
        outside = {'x_error_px': 0, 'inside_jaw_gap': False, 'mm_per_pixel': .103,
                   'target_fits_gap': True, 'y_gap_error_px': 11.4}
        with patch.object(arm, 'observe_grasp_target', return_value=outside):
            with self.assertRaisesRegex(RuntimeError, 'Y 轴连续修正无进展.*未闭合夹爪'):
                arm.correct_grasp_x('blue')
        self.assertEqual(arm.sent, [
            ('auto_move', {'direction': 'right', 'step': step}) for step in (1, 2, 5)
        ])

    @patch('auto_grasp.cv2.imdecode', return_value=np.zeros((480, 640, 3), np.uint8))
    def test_preclose_resumes_when_the_second_step_brings_target_inside(self, decode):
        arm = self.arm()
        outside = {'x_error_px': 0, 'inside_jaw_gap': False, 'mm_per_pixel': .103,
                   'target_fits_gap': True, 'y_gap_error_px': 10.5}
        inside = dict(outside, inside_jaw_gap=True, y_gap_error_px=0)
        with patch.object(arm, 'observe_grasp_target', side_effect=[outside] * 6 + [inside] * 3):
            arm.correct_grasp_x('blue')
        self.assertEqual(arm.sent, [
            ('auto_move', {'direction': 'right', 'step': step}) for step in (1, 2)
        ])

if __name__=='__main__':unittest.main()
